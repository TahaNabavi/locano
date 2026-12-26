"""Performance page: live hardware telemetry, charts, inference speed and history."""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QScrollArea,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...services.system import CSV_HEADER, GpuInfo, SystemSample
from ..charts import ChartSeries, LineChart
from ..theme import active_palette
from ..widgets import (
    Card, PageHeader, Pill, StatTile, caption, clear_layout, elide, fmt_clock, fmt_uptime,
    human_bytes, make_button, muted, refresh_icons,
)
from .common import fmt_tps

_WINDOWS = (
    ("Last 1 minute", 60),
    ("Last 3 minutes", 180),
    ("Last 5 minutes", 300),
    ("Last 10 minutes", 600),
    ("Last 30 minutes", 1800),
)

_KIND_LABELS = {
    "chat": "Chat",
    "playground": "Playground",
    "completion": "Raw completion",
}


def _gib(value: int | None) -> float | None:
    return None if value is None else value / (1024 ** 3)


class PerformancePage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._live_mode = True
        self._live_samples: list[SystemSample] = []
        self._history_samples: list[SystemSample] = []
        self._history_label = ""
        self._activity: dict[str, Any] = {}
        self._sessions: list[dict[str, Any]] = []
        self._refreshing_combo = False
        self._dirty = False

        self._paint_timer = QTimer(self)
        self._paint_timer.setSingleShot(True)
        self._paint_timer.setInterval(120)
        self._paint_timer.timeout.connect(self._refresh_view)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        self.header = PageHeader(
            "Performance",
            "Live CPU, memory, GPU and inference telemetry sampled on this computer. "
            "Missing hardware sensors are shown as unavailable rather than estimated.",
        )
        self.state_pill = Pill("Live", "success")
        self.header.add_action(self.state_pill)
        self.pause_btn = make_button("Pause sampling", variant="secondary", icon_name="pause",
                                     tooltip="Temporarily pause metric collection (does not stop the server)")
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.header.add_action(self.pause_btn)
        self.export_btn = make_button("Export CSV", variant="secondary", icon_name="download",
                                      tooltip="Export the samples currently shown to a CSV file")
        self.export_btn.clicked.connect(self._export_csv)
        self.header.add_action(self.export_btn)
        self.refresh_btn = make_button("Refresh", variant="ghost", icon_name="refresh",
                                       tooltip="Re-read the latest samples and session list now")
        self.refresh_btn.clicked.connect(self._manual_refresh)
        self.header.add_action(self.refresh_btn)
        root.addWidget(self.header)

        # ---- selectors ---------------------------------------------------------------
        selector_card = QFrame()
        selector_card.setObjectName("Card")
        sel = QHBoxLayout(selector_card)
        sel.setContentsMargins(14, 10, 14, 10)
        sel.setSpacing(10)
        sel.addWidget(caption("DATA SOURCE"))
        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(240)
        self.source_combo.setToolTip("View live samples from this session or a saved historical session")
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        sel.addWidget(self.source_combo)
        sel.addSpacing(12)
        sel.addWidget(caption("CHART WINDOW"))
        self.window_combo = QComboBox()
        for label, seconds in _WINDOWS:
            self.window_combo.addItem(label, seconds)
        self.window_combo.setFixedWidth(160)
        self.window_combo.currentIndexChanged.connect(self._window_changed)
        sel.addWidget(self.window_combo)
        sel.addStretch(1)
        self.gpu_pill = Pill("GPU checking…", "neutral")
        sel.addWidget(self.gpu_pill)
        root.addWidget(selector_card)

        # ---- stat tiles --------------------------------------------------------------
        self.tiles_layout = QGridLayout()
        self.tiles_layout.setContentsMargins(0, 0, 0, 0)
        self.tiles_layout.setHorizontalSpacing(8)
        self.tiles_layout.setVerticalSpacing(8)
        self.tile_cpu = StatTile("cpu", "CPU usage", "accent")
        self.tile_ram = StatTile("memory", "Memory usage", "info")
        self.tile_gpu = StatTile("gpu", "GPU usage", "success")
        self.tile_temp = StatTile("activity", "GPU temperature", "warning")
        self.tile_vram = StatTile("layers", "VRAM used", "accent")
        self.tile_server = StatTile("server", "Server memory", "info")
        self.tile_live = StatTile("bolt", "Live generation speed", "success")
        self.tile_last = StatTile("clock", "Last generation", "neutral")
        self._tiles = [
            self.tile_cpu, self.tile_ram, self.tile_gpu, self.tile_temp,
            self.tile_vram, self.tile_server, self.tile_live, self.tile_last,
        ]
        self._tile_columns = 4
        self._reflow_tiles()
        root.addLayout(self.tiles_layout)
        for tile in (self.tile_cpu, self.tile_ram, self.tile_gpu, self.tile_temp, self.tile_vram):
            tile.set_loading(True, "Waiting for the first hardware sample…")

        # ---- charts + generations ----------------------------------------------------
        scroll = QScrollArea()
        scroll.setObjectName("PlainScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 8, 12)
        body.setSpacing(12)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        chart_grid = QGridLayout()
        chart_grid.setContentsMargins(0, 0, 0, 0)
        chart_grid.setHorizontalSpacing(10)
        chart_grid.setVerticalSpacing(10)
        self.chart_cpu_ram = LineChart("CPU & memory usage", unit="%", window_s=300, fixed_max=100, min_height=160)
        self.chart_gpu = LineChart("GPU utilization", unit="%", window_s=300, fixed_max=100, min_height=160)
        self.chart_temp = LineChart("GPU temperature", unit="°C", window_s=300, fixed_max=None, min_height=160)
        self.chart_vram = LineChart("VRAM usage", unit="%", window_s=300, fixed_max=100, min_height=160)
        self.chart_tps = LineChart("Generation speed during inference", unit="tok/s", window_s=300, fixed_max=None, min_height=160)
        self.chart_mem = LineChart("llama-server memory (RSS)", unit="MB", window_s=300, fixed_max=None, min_height=160)
        self._charts = {
            "cpu_ram": self.chart_cpu_ram,
            "gpu": self.chart_gpu,
            "temp": self.chart_temp,
            "vram": self.chart_vram,
            "tps": self.chart_tps,
            "mem": self.chart_mem,
        }
        for index, chart in enumerate(self._charts.values()):
            host = QFrame()
            host.setObjectName("Card")
            host.setStyleSheet("QFrame#Card { background: transparent; }")
            hl = QVBoxLayout(host)
            hl.setContentsMargins(10, 8, 10, 6)
            hl.addWidget(chart)
            chart_grid.addWidget(host, index // 2, index % 2)
        chart_grid.setColumnStretch(0, 1)
        chart_grid.setColumnStretch(1, 1)
        body.addLayout(chart_grid)

        # generations card
        gen_card = Card(
            "Inference activity (this session)",
            "Every completed chat, playground and completion request tracked by the local server.",
            "activity", margins=(16, 13, 16, 14), spacing=8,
        )
        self.gen_count_pill = Pill("No generations yet", "neutral")
        gen_card.add_action(self.gen_count_pill)
        self.gen_table = QTableWidget(0, 8)
        self.gen_table.setHorizontalHeaderLabels(
            ["Time", "Source", "Model", "Tokens", "tok/s", "First token", "Duration", "Result"]
        )
        self.gen_table.verticalHeader().setVisible(False)
        self.gen_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.gen_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.gen_table.setShowGrid(False)
        self.gen_table.verticalHeader().setDefaultSectionSize(30)
        self.gen_table.setMinimumHeight(120)
        self.gen_table.setMaximumHeight(200)
        hh = self.gen_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        for col in range(3, 8):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        gen_card.body.addWidget(self.gen_table)
        self.gen_empty = muted(
            "No inference requests yet. Send a chat message or run a prompt in the Playground to see speed and token counts here.",
            small=True, wrap=True,
        )
        gen_card.body.addWidget(self.gen_empty)
        body.addWidget(gen_card)

        notes = muted(
            "CPU and memory come from the operating system; GPU data is read from the NVIDIA driver. "
            "Live generation speed is calculated from streamed token chunks and is approximate while a request is running.",
            small=True, wrap=True,
        )
        body.addWidget(notes)
        body.addStretch(1)

        # ---- wiring ------------------------------------------------------------------
        ctx.monitor.sample_ready.connect(self._on_sample)
        ctx.monitor.gpu_info_ready.connect(self._on_gpu_info)
        ctx.monitor.tracker.activity_changed.connect(self._on_activity)
        ctx.settings_changed.connect(lambda _s: self._settings_changed())
        ctx.model_loaded.connect(lambda _e: self._schedule_refresh())
        ctx.model_unloaded.connect(lambda: self._schedule_refresh())

        self._activity = ctx.monitor.tracker.snapshot()
        self._live_samples = list(ctx.monitor.samples())
        self._reload_sources()
        self._refresh_activity_table()
        self._refresh_view()

    # ================================================================== lifecycle

    def on_show(self, payload: Any = None) -> None:
        self._live_samples = list(self.ctx.monitor.samples())
        self._reload_sources()
        self._refresh_activity_table()
        self._refresh_view()
        self._reflow_tiles()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        self._refresh_view()

    def _manual_refresh(self) -> None:
        self.ctx.flush_metrics()
        self._live_samples = list(self.ctx.monitor.samples())
        self._reload_sources()
        self._refresh_activity_table()
        self._refresh_view()
        self.ctx.notify("Performance data refreshed.", "info")

    def _settings_changed(self) -> None:
        # Keep the chart window in sync with the configured default if the user hasn't picked another.
        self._refresh_view()

    # ================================================================== source selection

    def _reload_sources(self) -> None:
        ctx = self.ctx
        try:
            sessions = ctx.metrics.list_sessions(limit=12)
        except Exception:
            sessions = []
        # Hide the currently running session from history (it is the Live entry).
        sessions = [s for s in sessions if s.get("session_id") != ctx.metric_session_id]
        self._sessions = sessions
        current = self.source_combo.currentData()
        self._refreshing_combo = True
        try:
            self.source_combo.clear()
            self.source_combo.addItem("Live · current session", "")
            for s in sessions:
                started = s.get("started_at") or 0
                when = datetime.fromtimestamp(started).strftime("%b %d, %H:%M") if started else "Unknown"
                ended = s.get("ended_at")
                duration = (ended - started) if (started and ended) else 0
                samples = int(s.get("samples") or 0)
                label = f"{when} · {fmt_uptime(duration) if duration > 0 else 'incomplete'} · {samples} samples"
                self.source_combo.addItem(label, s.get("session_id") or "")
            if current:
                idx = self.source_combo.findData(current)
                if idx >= 0:
                    self.source_combo.setCurrentIndex(idx)
        finally:
            self._refreshing_combo = False

    def _source_changed(self, _index: int) -> None:
        if self._refreshing_combo:
            return
        session_id = self.source_combo.currentData() or ""
        if not session_id:
            self._live_mode = True
            self._history_samples = []
            self._history_label = ""
            self._state_pill_refresh()
        else:
            self._live_mode = False
            self._history_label = self.source_combo.currentText()
            try:
                rows = self.ctx.metrics.fetch_session(session_id)
            except Exception as exc:
                rows = []
                self.ctx.notify(f"Could not load historical session: {exc}", "error")
            self._history_samples = [SystemSample.from_db_row(r) for r in rows]
            self.ctx.monitor.resume()
        self._refresh_view()
        self._reflow_tiles()

    def _window_changed(self, _index: int) -> None:
        seconds = int(self.window_combo.currentData() or 300)
        for chart in self._charts.values():
            chart.set_window(seconds)
        self._refresh_view()

    def _reflow_tiles(self) -> None:
        """Reflow stat tiles into 2 or 4 columns based on available width."""
        width = self.width()
        cols = 2 if width < 1150 else 4
        if cols == self._tile_columns:
            return
        self._tile_columns = cols
        # Remove all widgets from the grid
        while self.tiles_layout.count():
            item = self.tiles_layout.takeAt(0)
            if item is not None and item.widget() is not None:
                self.tiles_layout.removeWidget(item.widget())
        # Re-add with new column count
        for index, tile in enumerate(self._tiles):
            self.tiles_layout.addWidget(tile, index // cols, index % cols)
        for col in range(cols):
            self.tiles_layout.setColumnStretch(col, 1)
        # Hide unused column stretches
        for col in range(cols, 4):
            self.tiles_layout.setColumnStretch(col, 0)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._reflow_tiles()

    # ================================================================== live events

    def _on_sample(self, sample: Any) -> None:
        if not isinstance(sample, SystemSample):
            return
        self._live_samples.append(sample)
        cutoff = time.time() - 3600
        if len(self._live_samples) > 4000 or (self._live_samples and self._live_samples[0].ts < cutoff and len(self._live_samples) > 900):
            self._live_samples = [s for s in self._live_samples if s.ts >= cutoff][-4000:]
        if self._live_mode:
            self._schedule_refresh()

    def _on_gpu_info(self, info: Any) -> None:
        if isinstance(info, GpuInfo):
            self._schedule_refresh()

    def _on_activity(self, snapshot: Any) -> None:
        if isinstance(snapshot, dict):
            self._activity = snapshot
            self._schedule_refresh()

    def _schedule_refresh(self) -> None:
        if not self._paint_timer.isActive():
            self._paint_timer.start()

    # ================================================================== pause / resume

    def _toggle_pause(self) -> None:
        if not self._live_mode:
            return
        monitor = self.ctx.monitor
        if monitor.paused:
            monitor.resume()
            self.ctx.notify("Metric sampling resumed.", "info")
        else:
            monitor.pause()
            self.ctx.notify("Metric sampling paused. The server and chat keep working.", "info")
        self._state_pill_refresh()
        self._refresh_view()

    def _state_pill_refresh(self) -> None:
        monitor = self.ctx.monitor
        if not self._live_mode:
            self.state_pill.set("Historical session", "info")
            self.pause_btn.setEnabled(False)
            self.pause_btn.setText("Pause sampling")
            self.pause_btn.setIcon(self._icon("pause", active_palette().text2))
            self.pause_btn.setToolTip("Pause is only available for the live session")
        elif monitor.paused:
            self.state_pill.set("Paused", "warning")
            self.pause_btn.setEnabled(True)
            self.pause_btn.setText("Resume sampling")
            self.pause_btn.setIcon(self._icon("play", active_palette().text))
            self.pause_btn.setToolTip("Resume collecting hardware metrics")
        else:
            self.state_pill.set("Live", "success")
            self.pause_btn.setEnabled(True)
            self.pause_btn.setText("Pause sampling")
            self.pause_btn.setIcon(self._icon("pause", active_palette().text2))
            self.pause_btn.setToolTip("Temporarily pause metric collection (does not stop the server)")

    @staticmethod
    def _icon(name: str, color: str):
        from ..icons import icon

        return icon(name, color, 15)

    # ================================================================== view refresh

    def _current_samples(self) -> list[SystemSample]:
        if self._live_mode:
            return self._live_samples
        return self._history_samples

    def _gpu_reason(self) -> str:
        info = getattr(self.ctx.monitor, "gpu_info", None)
        if not self.ctx.settings.performance.monitor_gpu:
            return "GPU monitoring is turned off in Settings → Performance."
        if isinstance(info, GpuInfo) and not info.available and info.reason:
            return info.reason
        samples = self._current_samples()
        for s in reversed(samples[-10:]):
            if s.gpu_reason:
                return s.gpu_reason
        return "No NVIDIA GPU sensor was detected on this computer."

    def _gpu_available(self, samples: list[SystemSample]) -> bool:
        if not self.ctx.settings.performance.monitor_gpu and self._live_mode:
            return False
        info = getattr(self.ctx.monitor, "gpu_info", None)
        if isinstance(info, GpuInfo):
            if info.available:
                return True
            if not self._live_mode and any(s.gpu_available for s in samples):
                return True
            return False
        return any(s.gpu_available for s in samples)

    def _refresh_view(self) -> None:
        if not hasattr(self, "tile_cpu"):
            return
        ctx = self.ctx
        samples = self._current_samples()
        latest = samples[-1] if samples else None
        gpu_ok = self._gpu_available(samples)
        reason = self._gpu_reason()
        info = getattr(ctx.monitor, "gpu_info", None)
        p = active_palette()

        # ----- state / selectors
        self._state_pill_refresh()
        if self._live_mode:
            win = int(self.window_combo.currentData() or 300)
            # GPU info refresh (pooled from monitor)
            if isinstance(info, GpuInfo) and info.available:
                full = f"GPU: {info.name}" + (f" · driver {info.driver}" if info.driver else "")
                shown = f"GPU: {elide(info.name, 26)}" + (f" · driver {info.driver}" if info.driver else "")
                self.gpu_pill.set(shown, "success")
                self.gpu_pill.setToolTip(full)
            elif not ctx.settings.performance.monitor_gpu:
                self.gpu_pill.set("GPU monitoring off", "neutral")
            else:
                self.gpu_pill.set("GPU metrics unavailable", "warning")
            del win
        else:
            count = len(samples)
            self.gpu_pill.set(
                f"History · {count} sample{'s' if count != 1 else ''} · {self._history_label}",
                "info",
            )

        # ----- stat tiles
        live_wait = self._live_mode and latest is None
        if live_wait:
            self.tile_cpu.set_loading(True, "Waiting for CPU telemetry…")
            self.tile_ram.set_loading(True, "Waiting for memory telemetry…")
        elif latest is not None:
            self.tile_cpu.set_value(f"{latest.cpu_percent:.1f} %", f"{ctx.monitor.sampler.cpu_count} logical CPUs")
            if latest.ram_total:
                self.tile_ram.set_value(
                    f"{latest.ram_percent:.1f} %",
                    f"{human_bytes(latest.ram_used)} of {human_bytes(latest.ram_total)}",
                )
            else:
                self.tile_ram.set_value("Unavailable", "Memory size could not be read.", tone="neutral")
        else:
            self.tile_cpu.set_value("No samples", "Sampling has not produced a reading yet.")
            self.tile_ram.set_value("No samples", "Sampling has not produced a reading yet.")

        gpu_wait = live_wait and gpu_ok
        if gpu_wait:
            self.tile_gpu.set_loading(True, "Detecting GPU utilisation…")
        elif latest is not None and gpu_ok and latest.gpu_util is not None:
            sub = info.name if isinstance(info, GpuInfo) and info.available and info.name else "NVIDIA GPU"
            self.tile_gpu.set_value(f"{latest.gpu_util:.1f} %", sub, tone="success")
        elif not gpu_ok:
            self.tile_gpu.set_value("Unavailable", reason, tone="neutral")
        else:
            self.tile_gpu.set_value("Not reported", "The GPU driver returned no utilization value for this sample.", tone="neutral")

        if gpu_wait:
            self.tile_temp.set_loading(True, "Reading GPU temperature…")
        elif latest is not None and gpu_ok and latest.gpu_temp is not None:
            self.tile_temp.set_value(f"{latest.gpu_temp:.0f} °C", "Read from the GPU sensor.")
        elif not gpu_ok:
            self.tile_temp.set_value("Unavailable", reason, tone="neutral")
        else:
            self.tile_temp.set_value("Not reported", "The GPU driver returned no temperature for this sample.", tone="neutral")

        if gpu_wait:
            self.tile_vram.set_loading(True, "Reading VRAM usage…")
        elif latest is not None and gpu_ok and latest.vram_total:
            used = latest.vram_used or 0
            pct = latest.vram_percent if latest.vram_percent is not None else (used / latest.vram_total * 100.0)
            self.tile_vram.set_value(
                f"{human_bytes(used)}",
                f"{pct:.1f} % of {human_bytes(latest.vram_total)} total",
            )
        elif not gpu_ok:
            self.tile_vram.set_value("Unavailable", reason, tone="neutral")
        else:
            self.tile_vram.set_value("Not reported", "No VRAM reading is available for this sample.", tone="neutral")

        if latest is not None and latest.server_rss is not None:
            state = ctx.server.state
            sub = "llama-server process" if state == "running" else f"llama-server process (server {state})"
            self.tile_server.set_value(human_bytes(latest.server_rss), sub)
        elif latest is not None:
            self.tile_server.set_value("Not running", "No server process memory to measure while the server is stopped.", tone="neutral")
        else:
            self.tile_server.set_value("—", "No sample yet.", tone="neutral")

        activity = self._activity if self._live_mode else {}
        if not self._live_mode:
            self.tile_live.set_value("—", "Live generation speed is tracked only for the current session.", tone="neutral")
            self.tile_last.set_value("—", "Historical sessions store hardware samples, not requests.", tone="neutral")
        else:
            active = int(activity.get("active") or 0)
            live_tps = float(activity.get("live_tps") or 0.0)
            if active > 0:
                self.tile_live.set_value(fmt_tps(live_tps) if live_tps > 0 else "Starting…", f"{active} active request{'s' if active != 1 else ''}")
            else:
                self.tile_live.set_value("Idle", "No generation in progress.")
            last = activity.get("last_result")
            if isinstance(last, dict):
                tps = last.get("tps")
                tokens = last.get("completion_tokens")
                status = "cancelled" if last.get("cancelled") else ("error" if last.get("error") else "finished")
                bits = []
                if isinstance(tokens, (int, float)):
                    bits.append(f"{int(tokens):,} tokens")
                if isinstance(last.get("duration_s"), (int, float)):
                    bits.append(f"{last['duration_s']:.2f} s")
                if last.get("ttft_s") is not None:
                    bits.append(f"TTFT {last['ttft_s']:.2f} s")
                self.tile_last.set_value(
                    fmt_tps(float(tps)) if isinstance(tps, (int, float)) else "—",
                    f"{_KIND_LABELS.get(str(last.get('kind', '')), str(last.get('kind', 'request')))} · {status}"
                    + (" · " + " · ".join(bits) if bits else ""),
                    tone="success" if status == "finished" else "warning",
                )
            else:
                self.tile_last.set_value("—", "No completed generation yet this session.", tone="neutral")

        # ----- charts
        self._update_charts(samples, gpu_ok, reason)

        # ----- inference activity table (live session only)
        if self._live_mode:
            self._refresh_activity_table()
        else:
            self.gen_table.setVisible(False)
            self.gen_empty.setText("Inference request history is kept in memory for the current session only.")
            self.gen_empty.setVisible(True)
            self.gen_count_pill.setText("Live session only")

    def _update_charts(self, samples: list[SystemSample], gpu_ok: bool, reason: str) -> None:
        p = active_palette()
        window = int(self.window_combo.currentData() or 300)
        cutoff = (samples[-1].ts - window) if samples else 0.0
        # A series can include one sample before the cutoff so the left edge connects.
        visible = [s for s in samples if s.ts >= cutoff]
        before = [s for s in samples if s.ts < cutoff]
        if before and visible:
            visible = [before[-1]] + visible
        if not visible:
            visible = samples[-1:]

        self.chart_cpu_ram.set_series([
            ChartSeries("CPU", p.accent, [(s.ts, s.cpu_percent) for s in visible]),
            ChartSeries("Memory", p.info, [(s.ts, s.ram_percent) for s in visible]),
        ])
        self.chart_cpu_ram.set_empty_message(
            "Waiting for the first sample…" if self._live_mode else "This session has no samples."
        )

        if gpu_ok:
            gpu_series = [(s.ts, s.gpu_util) for s in visible]
            self.chart_gpu.set_series([ChartSeries("GPU util", p.success, gpu_series)])
            self.chart_gpu.set_empty_message(
                "Waiting for the first GPU reading…" if self._live_mode
                else "No GPU utilization values were recorded in this session."
            )
            temp_series = [(s.ts, s.gpu_temp) for s in visible]
            self.chart_temp.set_series([ChartSeries("GPU temp", p.warning, temp_series)])
            self.chart_temp.set_empty_message(
                "Waiting for the first GPU reading…" if self._live_mode
                else "No GPU temperature values were recorded in this session."
            )
            vram_series = [
                (s.ts, s.vram_percent if s.vram_percent is not None else (
                    (s.vram_used / s.vram_total * 100.0) if s.vram_used is not None and s.vram_total else None
                ))
                for s in visible
            ]
            self.chart_vram.set_series([ChartSeries("VRAM", p.accent_hover, vram_series)])
            self.chart_vram.set_empty_message(
                "Waiting for the first GPU reading…" if self._live_mode
                else "No VRAM values were recorded in this session."
            )
        else:
            msg = f"GPU metrics unavailable — {reason}"
            for chart in (self.chart_gpu, self.chart_temp, self.chart_vram):
                chart.set_series([])
                chart.set_empty_message(msg)

        self.chart_tps.set_series([
            ChartSeries("Generating", p.success, [(s.ts, s.gen_tps) for s in visible if s.gen_tps is not None])
        ])
        self.chart_tps.set_empty_message(
            "No active generation recorded in this window. Start a chat or playground run to see tokens per second."
            if self._live_mode else "Generation speed was not recorded in this historical session."
        )
        self.chart_mem.set_series([
            ChartSeries("llama-server", p.info, [
                (s.ts, (s.server_rss / (1024 * 1024)) if s.server_rss is not None else None) for s in visible
            ])
        ])
        self.chart_mem.set_empty_message(
            "llama-server is not running, so no process memory is being measured."
            if self.ctx.server.state != "running" else "Waiting for the first server memory reading…"
        )

    # ================================================================== activity table

    def gen_table_rows(self) -> list[dict[str, Any]]:
        history = self._activity.get("history") if self._live_mode else None
        if not isinstance(history, list):
            return []
        return [h for h in history if isinstance(h, dict)]

    def _refresh_activity_table(self) -> None:
        self._activity = self.ctx.monitor.tracker.snapshot()
        rows = self.gen_table_rows()
        table = self.gen_table
        table.setRowCount(0)
        table.setRowCount(len(rows))
        for r, rec in enumerate(rows):
            tokens = rec.get("completion_tokens")
            tps = rec.get("tps")
            ttft = rec.get("ttft_s")
            duration = rec.get("duration_s")
            if rec.get("cancelled"):
                result = "Cancelled"
            elif rec.get("error"):
                result = "Error"
            else:
                result = "Finished"
            token_text = "—"
            if isinstance(tokens, (int, float)):
                token_text = f"{int(tokens):,}" + (" est." if rec.get("estimated") else "")
            values = [
                fmt_clock(rec.get("ts")),
                _KIND_LABELS.get(str(rec.get("kind", "")), str(rec.get("kind", "—")).title()),
                str(rec.get("model") or "—"),
                token_text,
                fmt_tps(float(tps)) if isinstance(tps, (int, float)) else "—",
                f"{float(ttft):.2f} s" if isinstance(ttft, (int, float)) else "—",
                f"{float(duration):.2f} s" if isinstance(duration, (int, float)) else "—",
                result,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col >= 3 and col != 7:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if col == 2:
                    item.setToolTip(text)
                table.setItem(r, col, item)
        has_rows = bool(rows)
        table.setVisible(has_rows)
        self.gen_empty.setVisible(not has_rows and self._live_mode)
        if not self._live_mode:
            self.gen_empty.setText("Inference request history is kept in memory for the current session only.")
            self.gen_empty.setVisible(not has_rows)
        else:
            self.gen_empty.setText(
                "No inference requests yet. Send a chat message or run a prompt in the Playground to see speed and token counts here."
            )
        self.gen_count_pill.setText(
            f"{len(rows)} request{'s' if len(rows) != 1 else ''}" if rows else "No generations yet"
        )

    # ================================================================== CSV export

    def _export_csv(self) -> None:
        samples = self._current_samples()
        if not samples:
            self.ctx.notify("There are no samples to export yet.", "warning")
            return
        default_name = "locano-ai-studio-performance-" + time.strftime("%Y%m%d-%H%M%S") + ".csv"
        start = str(Path.home() / default_name)
        path, _filter = QFileDialog.getSaveFileName(self, "Export performance samples", start, "CSV files (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(CSV_HEADER)
                for sample in samples:
                    writer.writerow(sample.to_csv_row())
        except OSError as exc:
            self.ctx.notify(f"Could not export CSV: {exc}", "error")
            return
        mode = "live session" if self._live_mode else "historical session"
        self.ctx.notify(f"Exported {len(samples):,} samples ({mode}) to {path}", "success")
        del samples


# Keep linters aware that clear_layout is part of the shared widgets API used by sibling pages.
_ = clear_layout
