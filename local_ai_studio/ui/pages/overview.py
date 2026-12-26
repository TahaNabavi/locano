"""Overview dashboard: real live status for model, server, hardware and activity."""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...data.types import Conversation
from ...services.models import ModelEntry
from ...services.system import GpuInfo, SystemSample
from ..icons import icon
from ..theme import active_palette
from ..widgets import (
    Card, EmptyState, IconBadge, LoadingBar, LoadingState, PageHeader, Pill, StatTile, caption,
    clear_layout, fmt_ago, fmt_clock, fmt_uptime, human_bytes, make_button, muted,
    refresh_icons, set_prop,
)
from .common import STATE_TEXT, STATE_TONE, apply_state_pill, fmt_num, fmt_tps, safe_load_model


class OverviewPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._latest: SystemSample | None = None
        self._gpu_info: GpuInfo = ctx.monitor.gpu_info

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(14)
        scroll.setWidget(content)

        self.header = PageHeader(
            "Overview",
            "Everything running on this computer, at a glance. All readings come from your machine.",
        )
        self.header.add_action(make_button("New chat", variant="subtle", icon_name="plus", tooltip="Start a new chat (Ctrl+N)", small=False))
        self.header.actions.itemAt(0).widget().clicked.connect(ctx.request_new_chat)  # type: ignore[union-attr]
        root.addWidget(self.header)

        # ---- loaded model + backend ------------------------------------------------
        hero = QHBoxLayout()
        hero.setSpacing(16)
        root.addLayout(hero)

        self.model_card = Card("Loaded model", "The model currently served for chat and playground.", "layers", margins=(18, 16, 18, 16), spacing=10)
        self.model_pill = Pill("No model", "neutral")
        self.model_card.add_action(self.model_pill)
        self.model_name = QLabel("No model loaded")
        self.model_name.setObjectName("SectionTitle")
        self.model_name.setWordWrap(True)
        self.model_name.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.model_card.body.addWidget(self.model_name)
        self.model_meta = QLabel("")
        self.model_meta.setObjectName("Muted")
        self.model_meta.setWordWrap(True)
        self.model_card.body.addWidget(self.model_meta)
        self.model_path = QLabel("")
        self.model_path.setObjectName("Mono")
        self.model_path.setWordWrap(True)
        self.model_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.model_card.body.addWidget(self.model_path)
        self.model_banner = QLabel("")
        self.model_banner.setObjectName("Muted")
        self.model_banner.setWordWrap(True)
        self.model_banner.hide()
        self.model_card.body.addWidget(self.model_banner)
        self.model_card.body.addStretch(1)
        model_actions = QHBoxLayout()
        model_actions.setSpacing(8)
        self.open_chat_btn = make_button("Open chat", variant="primary", icon_name="chat")
        self.open_chat_btn.clicked.connect(lambda: ctx.navigate("chat"))
        self.unload_btn = make_button("Unload", variant="secondary", icon_name="stop", tooltip="Stop the server and unload the model")
        self.unload_btn.clicked.connect(self._unload)
        self.choose_btn = make_button("Choose a model", variant="primary", icon_name="layers")
        self.choose_btn.clicked.connect(lambda: ctx.navigate("models"))
        model_actions.addWidget(self.open_chat_btn)
        model_actions.addWidget(self.unload_btn)
        model_actions.addWidget(self.choose_btn)
        model_actions.addStretch(1)
        self.model_card.body.addLayout(model_actions)
        hero.addWidget(self.model_card, 3)

        self.backend_card = Card("Inference backend", "Process, endpoint and API health.", "server", margins=(18, 16, 18, 16), spacing=10)
        self.backend_pill = Pill("Not validated", "neutral")
        self.backend_card.add_action(self.backend_pill)
        self.backend_bar = LoadingBar()
        self.backend_card.body.addWidget(self.backend_bar)
        self.backend_rows = QVBoxLayout()
        self.backend_rows.setContentsMargins(0, 0, 0, 0)
        self.backend_rows.setSpacing(7)
        self.backend_card.body.addLayout(self.backend_rows)
        self._backend_labels: dict[str, QLabel] = {}
        for key, name in (
            ("backend", "Backend"),
            ("state", "Server"),
            ("endpoint", "Endpoint"),
            ("health", "Health"),
            ("uptime", "Uptime"),
        ):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(10)
            key_label = QLabel(name)
            key_label.setObjectName("Muted")
            key_label.setFixedWidth(82)
            value = QLabel("—")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            value.setWordWrap(True)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setStyleSheet("font-weight: 600;")
            row.addWidget(key_label)
            row.addWidget(value, 1)
            self.backend_rows.addLayout(row)
            self._backend_labels[key] = value
        self.backend_card.body.addStretch(1)
        backend_actions = QHBoxLayout()
        backend_actions.setSpacing(8)
        server_btn = make_button("Server details", variant="secondary", icon_name="terminal")
        server_btn.clicked.connect(lambda: ctx.navigate("server"))
        settings_btn = make_button("Inference settings", variant="ghost", icon_name="sliders")
        settings_btn.clicked.connect(lambda: ctx.navigate("settings", "inference"))
        backend_actions.addWidget(server_btn)
        backend_actions.addWidget(settings_btn)
        backend_actions.addStretch(1)
        self.backend_card.body.addLayout(backend_actions)
        hero.addWidget(self.backend_card, 2)

        # ---- live host metrics ------------------------------------------------------
        self.tiles_layout = QGridLayout()
        self.tiles_layout.setHorizontalSpacing(10)
        self.tiles_layout.setVerticalSpacing(10)
        self.cpu_tile = StatTile("cpu", "CPU usage", "accent")
        self.ram_tile = StatTile("memory", "System memory", "info")
        self.gpu_tile = StatTile("gpu", "GPU utilisation", "success")
        self.vram_tile = StatTile("layers", "GPU memory (VRAM)", "warning")
        self._overview_tiles = [self.cpu_tile, self.ram_tile, self.gpu_tile, self.vram_tile]
        self.cpu_tile.set_loading(True, "Waiting for CPU telemetry…")
        self.ram_tile.set_loading(True, "Waiting for memory telemetry…")
        self.gpu_tile.set_loading(True, "Detecting GPU sensor…")
        self.vram_tile.set_loading(True, "Waiting for VRAM telemetry…")
        self._overview_tile_cols = 4
        self._reflow_overview_tiles()
        root.addLayout(self.tiles_layout)

        # ---- lower columns ----------------------------------------------------------
        lower = QHBoxLayout()
        lower.setSpacing(12)
        root.addLayout(lower, 1)

        left_col = QVBoxLayout()
        left_col.setSpacing(12)
        lower.addLayout(left_col, 3)

        right_col = QVBoxLayout()
        right_col.setSpacing(12)
        lower.addLayout(right_col, 2)

        # Inference activity
        self.activity_card = Card("Inference activity", "Live generation speed and the latest completed request.", "activity", margins=(18, 16, 18, 16), spacing=10)
        self.activity_pill = Pill("Idle", "neutral")
        self.activity_card.add_action(self.activity_pill)
        activity_grid = QGridLayout()
        activity_grid.setHorizontalSpacing(18)
        activity_grid.setVerticalSpacing(4)
        self._activity_values: dict[str, QLabel] = {}
        for index, (key, label) in enumerate((
            ("live", "Live speed"),
            ("last_tps", "Last generation"),
            ("ttft", "First token"),
            ("tokens", "Last tokens"),
        )):
            value = QLabel("—")
            value.setObjectName("CardTitle")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            name = muted(label, small=True)
            cell = QVBoxLayout()
            cell.setSpacing(1)
            cell.addWidget(value)
            cell.addWidget(name)
            activity_grid.addLayout(cell, 0, index)
            activity_grid.setColumnStretch(index, 1)
            self._activity_values[key] = value
        self.activity_card.body.addLayout(activity_grid)
        self.activity_last = muted("No generations yet in this session.", wrap=True)
        self.activity_card.body.addWidget(self.activity_last)
        self.activity_recent = QVBoxLayout()
        self.activity_recent.setSpacing(4)
        self.activity_recent.setContentsMargins(0, 2, 0, 0)
        self.activity_card.body.addLayout(self.activity_recent)
        left_col.addWidget(self.activity_card)

        # Recent conversations
        self.conv_card = Card("Recent conversations", "Pick up where you left off.", "chat", margins=(18, 16, 18, 16), spacing=10)
        view_all = make_button("View all", variant="link", small=True)
        view_all.clicked.connect(lambda: ctx.navigate("chat"))
        self.conv_card.add_action(view_all)
        self.conv_rows = QVBoxLayout()
        self.conv_rows.setSpacing(6)
        self.conv_rows.setContentsMargins(0, 0, 0, 0)
        self.conv_card.body.addLayout(self.conv_rows)
        self.conv_empty = muted("No conversations yet. Start a new chat once a model is loaded.", wrap=True)
        self.conv_card.body.addWidget(self.conv_empty)
        left_col.addWidget(self.conv_card)
        left_col.addStretch(1)

        # Quick actions
        quick = Card("Quick actions", "Shortcuts to the things you do most.", "bolt", margins=(18, 16, 18, 16), spacing=10)
        quick_grid = QGridLayout()
        quick_grid.setHorizontalSpacing(8)
        quick_grid.setVerticalSpacing(8)
        self.qa_load = make_button("Load model", variant="secondary", icon_name="layers")
        self.qa_load.clicked.connect(lambda: ctx.navigate("models"))
        self.qa_chat = make_button("New chat", variant="secondary", icon_name="plus")
        self.qa_chat.clicked.connect(ctx.request_new_chat)
        self.qa_library = make_button("Model library", variant="secondary", icon_name="folder")
        self.qa_library.clicked.connect(lambda: ctx.navigate("models"))
        self.qa_server = make_button("Start server", variant="secondary", icon_name="play")
        self.qa_server.clicked.connect(self._toggle_server)
        for index, btn in enumerate((self.qa_load, self.qa_chat, self.qa_library, self.qa_server)):
            quick_grid.addWidget(btn, index // 2, index % 2)
        quick_grid.setColumnStretch(0, 1)
        quick_grid.setColumnStretch(1, 1)
        quick.body.addLayout(quick_grid)
        right_col.addWidget(quick)

        # Recently used models
        self.recent_card = Card("Recently used models", "Models loaded most recently on this PC.", "clock", margins=(18, 16, 18, 16), spacing=8)
        self.recent_rows = QVBoxLayout()
        self.recent_rows.setSpacing(6)
        self.recent_rows.setContentsMargins(0, 0, 0, 0)
        self.recent_card.body.addLayout(self.recent_rows)
        self.recent_empty = muted("No models have been loaded yet. Add a folder in Models to get started.", wrap=True)
        self.recent_card.body.addWidget(self.recent_empty)
        right_col.addWidget(self.recent_card, 1)

        # ---- wiring -----------------------------------------------------------------
        ctx.server.state_changed.connect(self._on_state)
        ctx.server.facts_changed.connect(lambda _f: self._refresh_server())
        ctx.model_loaded.connect(lambda _e: self._refresh_all())
        ctx.model_unloaded.connect(self._refresh_all)
        ctx.conversations_changed.connect(self._refresh_conversations)
        ctx.library_changed.connect(lambda _s: self._refresh_recent_models())
        ctx.settings_changed.connect(lambda _s: self._refresh_server())
        ctx.backend_checking_changed.connect(lambda _b: self._refresh_server())
        ctx.backend_status_changed.connect(lambda _c: self._refresh_server())
        ctx.monitor.sample_ready.connect(self._on_sample)
        ctx.monitor.gpu_info_ready.connect(self._on_gpu_info)
        ctx.monitor.tracker.activity_changed.connect(self._on_activity)

        self._refresh_all()
        self._refresh_server()
        self._refresh_activity(ctx.monitor.tracker.snapshot())
        if ctx.monitor.latest() is not None:
            self._on_sample(ctx.monitor.latest())

    # ------------------------------------------------------------------ refresh

    def on_show(self) -> None:
        self._refresh_all()
        self._refresh_server()
        self._refresh_conversations()
        self._refresh_recent_models()
        self._refresh_activity(self.ctx.monitor.tracker.snapshot())
        latest = self.ctx.monitor.latest()
        if latest is not None:
            self._on_sample(latest)
        self._reflow_overview_tiles()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        self._refresh_server()
        self._refresh_activity(self.ctx.monitor.tracker.snapshot())
        self._style_model_path()

    def _reflow_overview_tiles(self) -> None:
        """Reflow stat tiles into 2 or 4 columns based on available width."""
        width = self.width()
        cols = 2 if width < 1150 else 4
        if cols == self._overview_tile_cols:
            return
        self._overview_tile_cols = cols
        while self.tiles_layout.count():
            item = self.tiles_layout.takeAt(0)
            if item is not None and item.widget() is not None:
                self.tiles_layout.removeWidget(item.widget())
        for index, tile in enumerate(self._overview_tiles):
            self.tiles_layout.addWidget(tile, index // cols, index % cols)
        for col in range(cols):
            self.tiles_layout.setColumnStretch(col, 1)
        for col in range(cols, 4):
            self.tiles_layout.setColumnStretch(col, 0)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._reflow_overview_tiles()

    def _style_model_path(self) -> None:
        p = active_palette()
        self.model_path.setStyleSheet(
            f"color: {p.text3}; font-family: 'Cascadia Mono','Consolas',monospace; font-size: 8.4pt;"
        )

    def _refresh_all(self) -> None:
        self._refresh_model_card()
        self._refresh_server()
        self._refresh_recent_models()
        self._style_model_path()

    # ---- model card -----------------------------------------------------------------

    def _active_entry(self) -> tuple[ModelEntry | None, str]:
        facts = self.ctx.server.facts
        if self.ctx.loaded_entry is not None:
            return self.ctx.loaded_entry, "loaded"
        if facts.state == "starting" or facts.state == "stopping":
            pending = self.ctx.pending_load
            if pending is not None:
                return pending, facts.state
            if self.ctx.last_loaded_entry is not None and facts.state == "starting":
                return self.ctx.last_loaded_entry, "starting"
        return None, facts.state

    def _refresh_model_card(self) -> None:
        entry, state = self._active_entry()
        facts = self.ctx.server.facts
        if entry is None and state == "starting" and facts.model_name:
            self.model_pill.set("Starting…", "warning")
            self.model_name.setText(facts.model_name)
            self.model_meta.setText("Starting llama-server and loading weights into memory…")
            self.model_path.setText(facts.model_path)
            self.model_path.show()
            self.model_banner.hide()
            self.open_chat_btn.setEnabled(False)
            self.unload_btn.setEnabled(True)
            self.choose_btn.hide()
            self.unload_btn.show()
            return
        if entry is None:
            self.model_pill.set("No model", "neutral")
            self.model_name.setText("No model loaded")
            self.model_meta.setText(
                "Choose a GGUF model from your library to start the local server. "
                "Chat and Playground need a loaded model."
            )
            self.model_path.hide()
            err = facts.last_error if facts.state == "error" else ""
            if err:
                self.model_banner.setText(f"Last error: {err[:400]}")
                self.model_banner.show()
            else:
                self.model_banner.hide()
            self.open_chat_btn.setEnabled(False)
            self.unload_btn.setEnabled(False)
            self.choose_btn.show()
            self.unload_btn.hide()
            return

        loaded = state == "loaded"
        if loaded:
            self.model_pill.set("Loaded", "success")
        elif state == "starting":
            self.model_pill.set("Starting…", "warning")
        elif state == "stopping":
            self.model_pill.set("Stopping…", "warning")
        else:
            self.model_pill.set("Pending", "neutral")
        self.model_name.setText(entry.display_name)
        parts = [entry.size_text]
        if entry.arch_label:
            parts.append(entry.arch_label)
        if entry.params_label:
            parts.append(entry.params_label + " params")
        if entry.quant:
            parts.append(entry.quant)
        if entry.context_length:
            parts.append(f"{entry.context_length:,} ctx")
        self.model_meta.setText(" · ".join(parts))
        self.model_path.setText(entry.path)
        self.model_path.show()
        if loaded:
            extras = []
            if facts.server_n_ctx or entry.context_length:
                extras.append(f"running context {facts.server_n_ctx or entry.context_length:,}")
            if facts.server_slots:
                extras.append(f"{facts.server_slots} slot(s)")
            if facts.gpu_layers:
                extras.append(f"GPU layers {facts.gpu_layers}/{facts.gpu_total_layers or '?'}")
            if extras:
                self.model_banner.setText(" · ".join(extras))
                self.model_banner.show()
            else:
                self.model_banner.hide()
        else:
            self.model_banner.setText("Waiting for llama-server to report healthy…" if state == "starting" else "Stopping the current model…")
            self.model_banner.show()
        self.open_chat_btn.setEnabled(loaded)
        self.unload_btn.setEnabled(True)
        self.unload_btn.setVisible(loaded)
        self.choose_btn.setVisible(not loaded and state != "starting")

    def _unload(self) -> None:
        if self.ctx.server.is_active() or self.ctx.server.state == "error":
            self.ctx.unload_model()
            return
        self.ctx.notify("No model is loaded.", "info")

    # ---- server card / quick action -------------------------------------------------

    def _on_state(self, state: str) -> None:
        self._refresh_model_card()
        self._refresh_server()

    def _refresh_server(self) -> None:
        ctx = self.ctx
        facts = ctx.server.facts
        state = facts.state
        caps = ctx.capabilities
        checking = bool(getattr(ctx, "backend_checking", False))
        apply_state_pill(self.backend_pill, state, prefix="Server")
        self.backend_bar.setVisible(checking)
        if checking:
            self.backend_pill.set("Validating…", "warning")

        if caps is None:
            backend_text = "llama.cpp · validating…" if checking else "llama.cpp · not validated"
            self.backend_pill.set("Validating…" if checking else "Not validated", "warning")
        elif not caps.ok:
            backend_text = f"llama.cpp · {caps.error[:60]}" if caps.error else "llama.cpp · unavailable"
            if state not in ("running", "starting", "stopping"):
                self.backend_pill.set("Backend unavailable", "danger")
        else:
            backend_text = f"llama.cpp {caps.version or ''}".strip()
        self._backend_labels["backend"].setText(backend_text)

        self._backend_labels["state"].setText(STATE_TEXT.get(state, state.title()))
        if state in ("running", "starting", "stopping") and facts.runtime is not None:
            self._backend_labels["endpoint"].setText(facts.runtime.public_url)
        else:
            self._backend_labels["endpoint"].setText(ctx.preview_runtime().public_url)
        if state == "running":
            health = "Healthy" if facts.health_ok else (facts.health_detail or "Unknown")
            if facts.health_latency_ms is not None:
                health += f" · {facts.health_latency_ms:.0f} ms"
            self._backend_labels["health"].setText(health)
            self._backend_labels["uptime"].setText(fmt_uptime(facts.uptime_s) if facts.started_at else "—")
        elif state == "starting":
            self._backend_labels["health"].setText("Waiting for server…")
            self._backend_labels["uptime"].setText("—")
        elif state == "error":
            self._backend_labels["health"].setText(facts.last_error[:120] or "Error")
            self._backend_labels["uptime"].setText("—")
        else:
            self._backend_labels["health"].setText("Server not running")
            self._backend_labels["uptime"].setText("—")

        if state in ("running", "starting", "stopping"):
            text, icon_name, tip = "Stop server", "stop", "Stop the server and unload the current model"
        else:
            entry = ctx.last_loaded_entry
            text = "Start server"
            icon_name = "play"
            if entry is not None and entry.is_loadable and ctx.backend_ready():
                tip = f"Start llama-server with {entry.display_name}"
            elif entry is not None and not ctx.backend_ready():
                tip = "Validate llama-server first (Settings → Inference)"
            else:
                tip = "Choose a model in the library first"
        self.qa_server.setText(text)
        self.qa_server.setIcon(icon(icon_name, active_palette().text))
        self.qa_server.setToolTip(tip)

    def _toggle_server(self) -> None:
        ctx = self.ctx
        if ctx.server.is_active():
            ctx.unload_model()
            return
        if ctx.server.state == "error":
            ctx.server.stop()
        entry = ctx.last_loaded_entry or ctx.loaded_entry
        if entry is None:
            ctx.notify("Choose a model in the library first.", "info")
            ctx.navigate("models")
            return
        if not ctx.backend_ready():
            ctx.notify("Validate llama-server first in Settings → Inference.", "warning")
            ctx.navigate("settings", "inference")
            return
        safe_load_model(ctx, entry, self)

    # ---- metrics ---------------------------------------------------------------------

    def _on_gpu_info(self, info: GpuInfo) -> None:
        self._gpu_info = info
        latest = self.ctx.monitor.latest()
        if latest is not None:
            self._apply_gpu(info, latest)
        else:
            if info.available:
                self.gpu_tile.set_value("Waiting…", info.name or "GPU detected", "success")
            else:
                self.gpu_tile.set_value("Unavailable", info.reason or "No NVIDIA GPU detected", "neutral")
                self.gpu_tile.set_icon("gpu", "neutral")
            self.vram_tile.set_value("—", info.reason or "No GPU memory data", "neutral")
            self.vram_tile.set_icon("layers", "neutral")

    def _on_sample(self, sample: SystemSample) -> None:
        self._latest = sample
        logical = self.ctx.monitor.sampler.cpu_count
        self.cpu_tile.set_value(f"{sample.cpu_percent:.0f}%", f"{logical} logical cores", "accent")
        ram_pct = sample.ram_percent
        self.ram_tile.set_value(
            f"{ram_pct:.0f}%",
            f"{human_bytes(sample.ram_used)} of {human_bytes(sample.ram_total)} in use",
            "warning" if ram_pct >= 88 else "info",
        )
        self._apply_gpu(self._gpu_info, sample)

    def _apply_gpu(self, info: GpuInfo, sample: SystemSample) -> None:
        if sample.gpu_available and sample.gpu_util is not None:
            name = info.name or "NVIDIA GPU"
            self.gpu_tile.set_value(f"{sample.gpu_util:.0f}%", name + (f" · {sample.gpu_temp:.0f} °C" if sample.gpu_temp is not None else ""), "success")
            self.gpu_tile.set_icon("gpu", "success")
        elif sample.gpu_available:
            self.gpu_tile.set_value("Unavailable", "GPU utilisation could not be read", "neutral")
            self.gpu_tile.set_icon("gpu", "neutral")
        else:
            reason = sample.gpu_reason or info.reason or "No NVIDIA GPU detected"
            self.gpu_tile.set_value("Unavailable", reason, "neutral")
            self.gpu_tile.set_icon("gpu", "neutral")

        if sample.vram_used is not None and sample.vram_total:
            pct = sample.vram_used / sample.vram_total * 100.0
            free = max(0, sample.vram_total - sample.vram_used)
            self.vram_tile.set_value(
                f"{human_bytes(sample.vram_used)}",
                f"of {human_bytes(sample.vram_total)} · {pct:.0f}% used · {human_bytes(free)} free",
                "warning" if pct >= 90 else "accent",
            )
            self.vram_tile.set_icon("layers", "warning" if pct >= 90 else "accent")
        else:
            reason = sample.gpu_reason or info.reason or "No GPU memory data"
            self.vram_tile.set_value("Unavailable", reason, "neutral")
            self.vram_tile.set_icon("layers", "neutral")

    # ---- activity --------------------------------------------------------------------

    def _on_activity(self, snapshot: dict[str, Any]) -> None:
        self._refresh_activity(snapshot)

    def _refresh_activity(self, snapshot: dict[str, Any]) -> None:
        active = int(snapshot.get("active") or 0)
        live = float(snapshot.get("live_tps") or 0.0)
        if active:
            self.activity_pill.set(f"Generating · {active} active", "accent")
            self._activity_values["live"].setText(fmt_tps(live))
        else:
            self.activity_pill.set("Idle", "neutral")
            self._activity_values["live"].setText("0 tok/s")
        last = snapshot.get("last_result")
        if isinstance(last, dict):
            tps = last.get("tps")
            ttft = last.get("ttft_s")
            tokens = last.get("completion_tokens")
            self._activity_values["last_tps"].setText(fmt_tps(tps))
            self._activity_values["ttft"].setText(f"{ttft:.2f} s" if isinstance(ttft, (int, float)) else "—")
            token_text = f"{int(tokens):,}" if isinstance(tokens, (int, float)) else "—"
            if last.get("estimated") and tokens is not None:
                token_text += " est."
            self._activity_values["tokens"].setText(token_text)
            kind = str(last.get("kind") or "chat").title()
            finished = fmt_clock(last.get("ts"))
            finish_reason = ""
            status = "cancelled" if last.get("cancelled") else ("failed" if last.get("error") else "")
            if status:
                finish_reason = f" · {status}"
            duration = last.get("duration_s")
            dur_text = f" · {duration:.2f} s total" if isinstance(duration, (int, float)) else ""
            self.activity_last.setText(
                f"Last request: {kind} · {finished}{finish_reason}{dur_text}"
                + (f" · {last.get('error')}" if last.get("error") else "")
            )
        else:
            for key in ("last_tps", "ttft", "tokens"):
                self._activity_values[key].setText("—")
            self.activity_last.setText("No generations yet in this session.")

        clear_layout(self.activity_recent)
        history = snapshot.get("history") or []
        for record in history[:3]:
            if not isinstance(record, dict):
                continue
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            when = QLabel(fmt_clock(record.get("ts")))
            when.setObjectName("Mono")
            when.setStyleSheet(f"color: {active_palette().text3}; font-size: 8.4pt;")
            when.setFixedWidth(66)
            kind = str(record.get("kind") or "chat").title()
            desc = QLabel(f"{kind} · {fmt_tps(record.get('tps'))} · {record.get('completion_tokens') if record.get('completion_tokens') is not None else '—'} tokens")
            desc.setObjectName("Muted")
            desc.setWordWrap(False)
            row.addWidget(when)
            row.addWidget(desc, 1)
            self.activity_recent.addLayout(row)

    # ---- conversations ---------------------------------------------------------------

    def _refresh_conversations(self) -> None:
        clear_layout(self.conv_rows)
        try:
            conversations: list[Conversation] = self.ctx.conversations.list()[:4]
        except Exception:
            conversations = []
        self.conv_empty.setVisible(not conversations)
        for conv in conversations:
            row = QFrame()
            row.setObjectName("ListRow")
            row.setCursor(Qt.PointingHandCursor)
            row.setToolTip("Open this conversation")
            layout = QHBoxLayout(row)
            layout.setContentsMargins(11, 9, 11, 9)
            layout.setSpacing(10)
            badge = IconBadge("chat", "neutral", 28, 14)
            layout.addWidget(badge)
            text_col = QVBoxLayout()
            text_col.setSpacing(1)
            title = QLabel(conv.title or "New chat")
            title.setStyleSheet("font-weight: 600;")
            title.setTextInteractionFlags(Qt.TextSelectableByMouse)
            text_col.addWidget(title)
            preview = conv.preview or f"{conv.message_count} message(s)"
            sub = QLabel(f"{fmt_ago(conv.updated_at)} · {conv.message_count} messages"
                         + (f" · {preview[:60]}" if conv.preview and conv.preview != conv.title else ""))
            sub.setObjectName("MutedSmall")
            text_col.addWidget(sub)
            layout.addLayout(text_col, 1)
            chevron = QLabel()
            chevron.setPixmap(icon("chevron-right", active_palette().text3, 16).pixmap(16, 16))
            layout.addWidget(chevron)

            def open_conv(_event: Any = None, conv_id: str = conv.id) -> None:
                self.ctx.navigate("chat", conv_id)

            class _ClickRow(QFrame):
                pass

            row.mouseReleaseEvent = lambda event, cb=open_conv: (cb() if event.button() == Qt.LeftButton else None)  # type: ignore[method-assign]
            self.conv_rows.addWidget(row)

    # ---- recent models ---------------------------------------------------------------

    def _refresh_recent_models(self) -> None:
        clear_layout(self.recent_rows)
        try:
            recent = self.ctx.usage.recent(4)
        except Exception:
            recent = []
        self.recent_empty.setVisible(not recent)
        for item in recent:
            entry = self.ctx.find_entry(item.get("path_key", ""))
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            badge = IconBadge("layers", "accent" if entry is not None and entry.is_loadable else "neutral", 30, 15)
            row.addWidget(badge)
            col = QVBoxLayout()
            col.setSpacing(0)
            name = QLabel(str(item.get("display_name") or (entry.display_name if entry else "Model")))
            name.setStyleSheet("font-weight: 600;")
            name.setTextInteractionFlags(Qt.TextSelectableByMouse)
            col.addWidget(name)
            detail = fmt_ago(item.get("last_loaded_at"))
            if entry is not None and entry.is_loadable:
                detail += f" · {entry.quant or 'GGUF'} · {entry.size_text}"
            elif entry is None:
                detail += " · not in the library now"
            sub = QLabel(detail)
            sub.setObjectName("MutedSmall")
            col.addWidget(sub)
            row.addLayout(col, 1)
            if entry is not None and entry.is_loadable:
                if self.ctx.loaded_entry is not None and self.ctx.loaded_entry.path_key == entry.path_key and self.ctx.server.state == "running":
                    pill = Pill("Loaded", "success")
                    row.addWidget(pill)
                else:
                    btn = make_button("Load", variant="subtle", small=True)
                    btn.clicked.connect(lambda _checked=False, e=entry: self._load_recent(e))
                    row.addWidget(btn)
            else:
                pill = Pill("Missing", "warning")
                row.addWidget(pill)
            self.recent_rows.addLayout(row)

    def _load_recent(self, entry: ModelEntry) -> None:
        safe_load_model(self.ctx, entry, self)
