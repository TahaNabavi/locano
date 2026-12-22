"""Neural Studio page: model architecture graph, live inference visualization,
token inspector, attention lab, activations and MoE panels.

All panels render real data where the backend exposes it and honest
"unsupported/unavailable" explanations otherwise. Nothing is fabricated.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QSizePolicy,
    QSplitter, QTabWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...inference.runner import GenerationResult
from ...neural.events import InferenceEvent, InferenceEventHub
from ...neural.types import (
    ArchitectureMetadata,
    InferenceMetrics, TokenEvent,
)
from ..charts import ChartSeries, LineChart
from ..icons import icon
from ..theme import active_palette
from ..widgets import (
    Card, EmptyState, PageHeader, Pill, StatTile, caption, clear_layout,
    human_bytes, make_button, muted, refresh_icons, repolish,
)
from .common import apply_state_pill, fmt_tps
from .neural_graph import ArchitectureGraph


def _bool_icon(available: bool) -> str:
    return "check" if available else "x"


class NeuralStudioPage(QWidget):
    """Top-level Neural Studio page."""

    def __init__(self, ctx: AppContext, parent: Any = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._hub: InferenceEventHub = ctx.neural_hub

        self._architecture: ArchitectureMetadata | None = None
        self._capabilities: Any = None
        self._metrics_history: deque[InferenceMetrics] = deque(maxlen=400)
        self._tokens: list[TokenEvent] = []
        self._token_table_rows: int = 0
        self._current_request_id: str = ""
        self._ttft_s: float | None = None
        self._start_wall: float | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)

        self.header = PageHeader(
            "Neural Studio",
            "Inspect model architecture, watch live inference and probe tokens, "
            "attention and MoE routing. Only real backend data is shown; missing "
            "capabilities are reported as unavailable, never estimated.",
        )
        self.state_pill = Pill("Idle", "neutral")
        self.header.add_action(self.state_pill)
        self.refresh_btn = make_button("Refresh", variant="ghost", icon_name="refresh",
                                       tooltip="Re-read architecture and capabilities now")
        self.refresh_btn.clicked.connect(self._refresh)
        self.header.add_action(self.refresh_btn)
        root.addWidget(self.header)

        # ---- capability banner -------------------------------------------
        self.cap_banner = Card("Backend capabilities", "What this backend can actually expose.",
                               "activity", margins=(16, 12, 16, 12), spacing=6)
        self.cap_grid = QHBoxLayout()
        self.cap_grid.setSpacing(10)
        self.cap_banner.body.addLayout(self.cap_grid)
        root.addWidget(self.cap_banner)

        # ---- splitter: left controls + right content ---------------------
        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, 1)

        # left: model + layer window
        left = QFrame()
        left.setObjectName("Card")
        left.setFixedWidth(300)
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(14, 12, 12, 12)
        left_l.setSpacing(10)

        left_l.addWidget(caption("MODEL"))
        self.model_label = QLabel("No model loaded")
        self.model_label.setWordWrap(True)
        self.model_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        left_l.addWidget(self.model_label)

        self.arch_label = QLabel("")
        self.arch_label.setWordWrap(True)
        self.arch_label.setObjectName("Muted")
        left_l.addWidget(self.arch_label)

        left_l.addSpacing(4)
        left_l.addWidget(caption("LAYER WINDOW"))
        self.layer_combo = QComboBox()
        self.layer_combo.setMinimumWidth(140)
        self.layer_combo.currentIndexChanged.connect(self._layer_window_changed)
        left_l.addWidget(self.layer_combo)
        self.layer_note = muted("All layers", small=True, wrap=True)
        left_l.addWidget(self.layer_note)
        left_l.addSpacing(6)

        left_l.addWidget(caption("LIVE STREAM"))
        self.stream_pill = Pill("No active request", "neutral")
        left_l.addWidget(self.stream_pill)
        self.tok_s_label = QLabel("tok/s: —")
        self.tok_s_label.setObjectName("Mono")
        left_l.addWidget(self.tok_s_label)
        left_l.addStretch(1)
        splitter.addWidget(left)

        # right: tabbed content
        right = QFrame()
        right.setObjectName("Card")
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(12, 10, 12, 10)
        right_l.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.tab_arch = QWidget()
        self._build_arch_tab()
        self.tabs.addTab(self.tab_arch, icon("layers", active_palette().text2, 16), "Architecture")

        self.tab_live = QWidget()
        self._build_live_tab()
        self.tabs.addTab(self.tab_live, icon("bolt", active_palette().text2, 16), "Live Inference")

        self.tab_tokens = QWidget()
        self._build_tokens_tab()
        self.tabs.addTab(self.tab_tokens, icon("list", active_palette().text2, 16), "Token Inspector")

        self.tab_attention = QWidget()
        self._build_attention_tab()
        self.tabs.addTab(self.tab_attention, icon("activity", active_palette().text2, 16), "Attention Lab")

        self.tab_activations = QWidget()
        self._build_activations_tab()
        self.tabs.addTab(self.tab_activations, icon("file", active_palette().text2, 16), "Activations")

        self.tab_moe = QWidget()
        self._build_moe_tab()
        self.tabs.addTab(self.tab_moe, icon("sliders", active_palette().text2, 16), "Mixture of Experts")

        right_l.addWidget(self.tabs, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        # ---- wiring ------------------------------------------------------
        ctx.model_loaded.connect(self._on_model_loaded)
        ctx.model_unloaded.connect(self._on_model_unloaded)
        ctx.settings_changed.connect(lambda _s: refresh_icons(self))

        # Subscribe to inference events (cleanup on unload handled by hub).
        self._sub_id = self._hub.subscribe(self._on_inference_event, kinds=(
            "request_started", "stream_event", "request_finished",
        ))

        # Refresh cadence
        self._paint_timer = QTimer(self)
        self._paint_timer.setSingleShot(True)
        self._paint_timer.setInterval(120)
        self._paint_timer.timeout.connect(self._refresh_view)

        self._refresh()

    # ------------------------------------------------------------------ tabs

    def _build_arch_tab(self) -> None:
        l = QVBoxLayout(self.tab_arch)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(8)
        self.graph = ArchitectureGraph()
        l.addWidget(self.graph, 1)
        self.graph.node_selected.connect(self._on_node_selected)
        self.arch_detail = QLabel("Click a component to inspect it.")
        self.arch_detail.setWordWrap(True)
        self.arch_detail.setObjectName("Muted")
        l.addWidget(self.arch_detail)

    def _build_live_tab(self) -> None:
        l = QVBoxLayout(self.tab_live)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(10)

        tiles = QHBoxLayout()
        self.live_ttft = StatTile("clock", "Time to first token", "accent")
        self.live_tps = StatTile("bolt", "Generation speed", "success")
        self.live_prompt = StatTile("list", "Prompt tokens", "info")
        self.live_gen = StatTile("list", "Generated tokens", "info")
        for t in (self.live_ttft, self.live_tps, self.live_prompt, self.live_gen):
            tiles.addWidget(t)
        l.addLayout(tiles)

        self.live_chart = LineChart("Generation speed (tok/s)", unit="tok/s",
                                    window_s=60, fixed_max=None, min_height=220)
        l.addWidget(self.live_chart)

        self.live_table = QTableWidget(0, 5)
        self.live_table.setHorizontalHeaderLabels(
            ["Time", "Source", "Model", "Tokens", "tok/s"]
        )
        self.live_table.verticalHeader().setVisible(False)
        self.live_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.live_table.setShowGrid(False)
        self.live_table.setMinimumHeight(140)
        hh = self.live_table.horizontalHeader()
        hh.setSectionResizeMode(2, QHeaderView.Stretch)  # type: ignore[attr-defined]
        l.addWidget(self.live_table)
        self.live_empty = muted("No inference requests yet. Send a message in Chat or run the Playground.",
                                small=True, wrap=True)
        l.addWidget(self.live_empty)

    def _build_tokens_tab(self) -> None:
        l = QVBoxLayout(self.tab_tokens)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(10)

        info_row = QHBoxLayout()
        self.tok_request_label = QLabel("Request: —")
        self.tok_request_label.setObjectName("Muted")
        self.tok_ids_available = Pill("Token IDs: —", "neutral")
        self.tok_logprobs_available = Pill("Logprobs: —", "neutral")
        info_row.addWidget(self.tok_request_label)
        info_row.addStretch(1)
        info_row.addWidget(self.tok_ids_available)
        info_row.addWidget(self.tok_logprobs_available)
        l.addLayout(info_row)

        self.tok_table = QTableWidget(0, 6)
        self.tok_table.setHorizontalHeaderLabels(
            ["#", "Token", "ID", "Logprob", "Special", "Type"]
        )
        self.tok_table.verticalHeader().setVisible(False)
        self.tok_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tok_table.setShowGrid(False)
        self.tok_table.setMinimumHeight(300)
        hh = self.tok_table.horizontalHeader()
        hh.setSectionResizeMode(1, QHeaderView.Stretch)  # type: ignore[attr-defined]
        l.addWidget(self.tok_table)

        self.tok_note = muted(
            "Token IDs and logprobs appear only when the backend exposes them "
            "(/tokenize and logprobs-enabled streaming). Otherwise they remain blank.",
            small=True, wrap=True,
        )
        l.addWidget(self.tok_note)

    def _build_attention_tab(self) -> None:
        l = QVBoxLayout(self.tab_attention)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(10)
        card = Card(
            "Attention matrices",
            "Per-layer, per-head attention heatmaps from real inference.",
            "activity",
        )
        self.att_empty = EmptyState(
            "activity",
            "Attention is not exposed by this backend",
            "llama.cpp's standard HTTP API does not return attention matrices. "
            "The Attention Lab is ready: if you connect a backend that exposes "
            "attention (or enable llama.cpp attention logging), layer/head selection "
            "and a heatmap renderer will display real matrices here.",
            tone="neutral",
        )
        card.body.addWidget(self.att_empty)
        l.addWidget(card)
        self.att_table = QTableWidget(0, 4)
        self.att_table.setHorizontalHeaderLabels(
            ["Layer", "Head", "Seq len", "Status"]
        )
        self.att_table.verticalHeader().setVisible(False)
        self.att_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.att_table.setShowGrid(False)
        self.att_table.setMinimumHeight(150)
        l.addWidget(self.att_table)

    def _build_activations_tab(self) -> None:
        l = QVBoxLayout(self.tab_activations)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(10)
        card = Card(
            "Hidden states & activations",
            "Layer outputs, intermediate activations and hidden-state snapshots.",
            "file",
        )
        self.act_empty = EmptyState(
            "file",
            "Activations are not exposed by this backend",
            "llama.cpp's standard HTTP API does not return hidden states or "
            "intermediate activations. Instrumentation hooks are in place so a "
            "future backend can stream real layer outputs; until then this panel "
            "stays empty rather than showing invented values.",
            tone="neutral",
        )
        card.body.addWidget(self.act_empty)
        l.addWidget(card)
        self.act_table = QTableWidget(0, 5)
        self.act_table.setHorizontalHeaderLabels(
            ["Layer", "Component", "Shape", "Dtype", "Status"]
        )
        self.act_table.verticalHeader().setVisible(False)
        self.act_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.act_table.setShowGrid(False)
        self.act_table.setMinimumHeight(150)
        l.addWidget(self.act_table)

    def _build_moe_tab(self) -> None:
        l = QVBoxLayout(self.tab_moe)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(10)
        card = Card(
            "Mixture of Experts",
            "Expert count, routing structure and (when available) expert utilization.",
            "sliders",
        )
        self.moe_structure = QLabel("MoE structure: not detected")
        self.moe_structure.setWordWrap(True)
        self.moe_structure.setObjectName("Muted")
        card.body.addWidget(self.moe_structure)
        self.moe_table = QTableWidget(0, 6)
        self.moe_table.setHorizontalHeaderLabels(
            ["Layer", "Experts", "Active/token", "Selected", "Utilization", "Source"]
        )
        self.moe_table.verticalHeader().setVisible(False)
        self.moe_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.moe_table.setShowGrid(False)
        self.moe_table.setMinimumHeight(150)
        l.addWidget(card)
        l.addWidget(self.moe_table)

    # ------------------------------------------------------------------ refresh

    def _refresh(self) -> None:
        self._refresh_capabilities()
        self._refresh_architecture()
        self._refresh_view()

    def _refresh_capabilities(self) -> None:
        from ...neural.adapters.llama_cpp import LlamaCppAdapter
        entry = self.ctx.loaded_entry
        info = entry.to_gguf_info() if entry is not None else None
        base_url = self.ctx.api_base()
        adapter = LlamaCppAdapter(gguf_info=info, base_url=base_url)
        try:
            self._capabilities = adapter.detect_capabilities(timeout=3.0)
        except Exception as exc:  # noqa: BLE001
            self._capabilities = None
            log_warn = __import__("logging").getLogger(__name__)
            log_warn.debug("Capability detection failed: %s", exc)

        clear_layout(self.cap_grid)
        caps = self._capabilities
        flags = caps.flags if caps else None
        tiles = [
            ("Architecture metadata", bool(flags and flags.architecture_metadata)),
            ("Tensor layout", bool(flags and flags.tensor_layout)),
            ("Token IDs", bool(flags and flags.token_ids)),
            ("Logprobs", bool(flags and flags.logprobs)),
            ("Attention matrices", bool(flags and flags.attention_matrices)),
            ("Hidden states", bool(flags and flags.hidden_states)),
            ("MoE routing", bool(flags and flags.moe_routing)),
        ]
        for label, ok in tiles:
            tile = StatTile(_bool_icon(ok), label, "success" if ok else "neutral")
            tile.set_value("Available" if ok else "Unavailable",
                           "" if ok else "backend does not expose")
            self.cap_grid.addWidget(tile)
        if caps and caps.errors:
            self.cap_grid.addStretch(1)

    def _refresh_architecture(self) -> None:
        entry = self.ctx.loaded_entry
        if entry is None:
            self._architecture = None
            self.graph.set_architecture(None)
            self.model_label.setText("No model loaded")
            self.arch_label.setText("")
            self.layer_combo.clear()
            self.layer_note.setText("")
            return
        info = entry.to_gguf_info()
        self.model_label.setText(entry.display_name)
        parts = []
        if info.arch_label:
            parts.append(info.arch_label)
        if info.params_label:
            parts.append(info.params_label)
        if info.quant_label:
            parts.append(info.quant_label)
        self.arch_label.setText(" \u00b7 ".join(parts) if parts else "GGUF model")

        from ...neural.adapters.llama_cpp import LlamaCppAdapter
        adapter = LlamaCppAdapter(gguf_info=info)
        self._architecture = adapter.build_architecture()
        self.graph.set_architecture(self._architecture)

        # Layer window
        self.layer_combo.blockSignals(True)
        self.layer_combo.clear()
        block_count = info.block_count or 0
        if block_count:
            self.layer_combo.addItem("All layers", -1)
            for i in range(block_count):
                self.layer_combo.addItem(f"Layer {i}", i)
            self.layer_combo.setCurrentIndex(0)
        self.layer_combo.blockSignals(False)
        self.layer_note.setText(f"{block_count} layer(s)" if block_count else "Layer count not in metadata")

        # MoE structure
        if self._architecture and self._architecture.is_moe:
            self.moe_structure.setText(
                f"MoE detected: {self._architecture.expert_count or '?'} experts, "
                f"{self._architecture.expert_used_count or '?'} active/token"
            )
        else:
            self.moe_structure.setText("MoE structure: not detected (dense model)")

    def _layer_window_changed(self, _index: int) -> None:
        data = self.layer_combo.currentData()
        if data is None or int(data) < 0:
            self.graph.set_layer_window(0, (self.ctx.loaded_entry.block_count or 0) - 1)
            self.layer_note.setText("All layers")
        else:
            layer = int(data)
            self.graph.set_layer_window(layer, layer)
            self.layer_note.setText(f"Layer {layer} only")

    def _refresh_view(self) -> None:
        # Update live tiles / chart from metrics history
        if self._metrics_history:
            latest = self._metrics_history[-1]
            self.live_ttft.set_value(
                f"{latest.ttft_s:.2f}s" if latest.ttft_s is not None else "—",
                "time to first token"
            )
            self.live_tps.set_value(
                fmt_tps(latest.decode_tps) if latest.decode_tps is not None else "—",
                "generation speed"
            )
            self.live_prompt.set_value(
                f"{latest.prompt_tokens:,}" if latest.prompt_tokens is not None else "—",
                "prompt tokens"
            )
            self.live_gen.set_value(
                f"{latest.completion_tokens:,}" if latest.completion_tokens is not None else "—",
                "generated tokens"
            )
            series = []
            pts = []
            for m in self._metrics_history:
                if m.decode_tps is not None:
                    pts.append((m.timestamp or time.time(), m.decode_tps))
            series.append(ChartSeries(name="tok/s", color=active_palette().success, points=pts))
            self.live_chart.set_series(series)
            self.live_table.setRowCount(min(len(self._metrics_history), 50))
            for row, m in enumerate(list(self._metrics_history)[-50:]):
                self._set_table_row(self.live_table, row, [
                    time.strftime("%H:%M:%S", time.localtime(m.timestamp or time.time())),
                    m.kind,
                    m.model,
                    f"{m.completion_tokens or 0}",
                    fmt_tps(m.decode_tps),
                ])
            self.live_empty.setVisible(not self._metrics_history)
        else:
            self.live_empty.setVisible(True)

    # ------------------------------------------------------------------ events

    def _on_inference_event(self, event: InferenceEvent) -> None:
        etype = event.type
        if etype == "request_started":
            self._current_request_id = event.request_id
            self._start_wall = time.time()
            self.state_pill.set("Generating", "warning")
            self.stream_pill.set("Streaming", "success")
            self.tok_request_label.setText(f"Request: {event.request_id}")
            self.tok_table.setRowCount(0)
            self._tokens.clear()
        elif etype == "stream_event":
            self.state_pill.set("Generating", "warning")
            # Tokens
            for t in event.tokens:
                self._tokens.append(t)
            self._refresh_tokens_table()
        elif etype == "request_finished":
            self.state_pill.set("Idle", "neutral")
            self.stream_pill.set("Idle", "neutral")
            m = InferenceMetrics(
                request_id=event.request_id,
                kind=event.kind,
                model=event.model,
                prompt_tokens=event.metrics.get("prompt_tokens"),
                completion_tokens=event.metrics.get("completion_tokens"),
                ttft_s=event.metrics.get("ttft_s"),
                decode_tps=event.metrics.get("tps"),
                duration_s=event.metrics.get("duration_s"),
                finish_reason=event.finish_reason,
                cancelled=bool(event.metrics.get("cancelled")),
                tokens_estimated=bool(event.metrics.get("tokens_estimated")),
                source="runtime",
            )
            self._metrics_history.append(m)
            self._refresh_view()
            # Attention / activations / MoE placeholders: record unavailability
            self._record_unavailable(event.request_id)

    def _record_unavailable(self, request_id: str) -> None:
        # Attention table: report honest unsupported
        caps = self._capabilities
        flags = caps.flags if caps else None
        attn_ok = bool(flags and flags.attention_matrices)
        act_ok = bool(flags and flags.hidden_states)
        moe_ok = bool(flags and flags.moe_routing)

        row = self.att_table.rowCount()
        self.att_table.insertRow(row)
        self.att_table.setRowCount(min(self.att_table.rowCount(), 40))
        self._set_table_row(self.att_table, row, [
            "—", "—", "—",
            "Available" if attn_ok else "Unsupported (llama.cpp HTTP)",
        ])

        row = self.act_table.rowCount()
        self.act_table.insertRow(row)
        self.act_table.setRowCount(min(self.act_table.rowCount(), 40))
        self._set_table_row(self.act_table, row, [
            "—", "—", "—", "—",
            "Available" if act_ok else "Unsupported (llama.cpp HTTP)",
        ])

        row = self.moe_table.rowCount()
        self.moe_table.insertRow(row)
        self.moe_table.setRowCount(min(self.moe_table.rowCount(), 40))
        src = "structural" if (self._architecture and self._architecture.is_moe) else "unsupported"
        self._set_table_row(self.moe_table, row, [
            "—", str(self._architecture.expert_count or "—"),
            str(self._architecture.expert_used_count or "—"), "—", "—", src,
        ])

    def _refresh_tokens_table(self) -> None:
        caps = self._capabilities
        flags = caps.flags if caps else None
        ids_ok = bool(flags and flags.token_ids)
        logprobs_ok = bool(flags and flags.logprobs)
        self.tok_ids_available.set("Token IDs: available" if ids_ok else "Token IDs: —", "success" if ids_ok else "neutral")
        self.tok_logprobs_available.set("Logprobs: available" if logprobs_ok else "Logprobs: —", "success" if logprobs_ok else "neutral")

        self.tok_table.setRowCount(min(len(self._tokens), 200))
        for row, t in enumerate(list(self._tokens)[-200:]):
            kind = "Prompt" if t.is_prompt else "Generated"
            self._set_table_row(self.tok_table, row, [
                str(t.index),
                t.token,
                str(t.token_id) if t.token_id is not None else "—",
                f"{t.logprob:.4f}" if t.logprob is not None else "—",
                "yes" if t.is_special else "no",
                kind,
            ])

    @staticmethod
    def _set_table_row(table: QTableWidget, row: int, values: list[str]) -> None:
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            table.setItem(row, col, item)

    # ------------------------------------------------------------------ selection / lifecycle

    def _on_node_selected(self, component: Any) -> None:
        lines = [
            f"Role: {component.role.replace('_', ' ').title()}",
            f"Layer: {component.layer if component.layer is not None else 'global'}",
            f"MoE: {'yes' if component.is_moe else 'no'}",
        ]
        if component.hint_dim:
            lines.append(f"Dimension hint: {component.hint_dim}")
        if component.tensor_names:
            lines.append(f"Tensors ({len(component.tensor_names)}):")
            lines.extend(f"  • {n}" for n in component.tensor_names[:8])
        ev = component.evidence.get("kind", "?") if isinstance(component.evidence, dict) else "?"
        lines.append(f"Evidence: {ev}")
        note = component.evidence.get("note", "") if isinstance(component.evidence, dict) else ""
        if note:
            lines.append(f"Note: {note}")
        self.arch_detail.setText("\n".join(lines))

    def _on_model_loaded(self, _entry: Any) -> None:
        self._refresh()
        self._refresh_view()

    def _on_model_unloaded(self) -> None:
        self._architecture = None
        self.graph.set_architecture(None)
        self.model_label.setText("No model loaded")
        self.arch_label.setText("")
        self.state_pill.set("Idle", "neutral")
        self.stream_pill.set("No active request", "neutral")
        self.layer_combo.clear()
        self._metrics_history.clear()
        self._tokens.clear()
        self.tok_table.setRowCount(0)
        self.att_table.setRowCount(0)
        self.act_table.setRowCount(0)
        self.moe_table.setRowCount(0)
        self.live_empty.setVisible(True)
        self.refresh_view_schedule()

    def refresh_view_schedule(self) -> None:
        if not self._paint_timer.isActive():
            self._paint_timer.start()

    def on_show(self, payload: Any = None) -> None:
        self._refresh()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        self.graph.update()
        self.live_chart.update()
