"""Neural Studio page: GGUF-derived model overview, architecture explorer,
interactive 3D neural graph, live inference, token inspector, attention lab,
activations, MoE and real tensor events.

Architecture data always comes from the selected library model's GGUF file
(metadata + real tensor descriptors), independent of whether llama-server is
running. Runtime panels only render real backend data; missing capabilities are
reported honestly as unavailable/unsupported and never fabricated.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QTabWidget, QTableWidget,
    QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...inference.runner import GenerationResult
from ...neural.architecture_service import ArchitectureService
from ...neural.events import InferenceEvent, InferenceEventHub
from ...neural.types import (
    ArchitectureMetadata, InferenceMetrics, TensorComponent, TokenEvent,
)
from ...probe.manager import (
    CAPTURE_DISABLED, CAPTURE_ENABLING, CAPTURE_ENABLED, CAPTURING_TENSORS,
    HANDSHAKE_COMPLETED, IPC_CONNECTED, IPC_CONNECTING, PROBE_READY,
    PROBE_INITIALIZING, PROBE_NOT_FOUND, PROXY_LOADED,
)
from ..charts import ChartSeries, LineChart
from ..icons import icon
from ..theme import active_palette
from ..widgets import (
    Banner, Card, EmptyState, LoadingBar, PageHeader, Pill, StatTile, ToggleSwitch, caption,
    clear_layout, human_bytes, make_button, muted, refresh_icons, repolish,
)
from .common import apply_state_pill, fmt_tps
from .neural_graph import ArchitectureGraph

log = logging.getLogger(__name__)


def _bool_icon(available: bool) -> str:
    return "check" if available else "x"


def _fmt_count(value: int | None) -> str:
    if value is None:
        return "—"
    return f"{int(value):,}"


def _prov_text(arch: ArchitectureMetadata, field: str) -> tuple[str, str]:
    """Return (source label, detail) for an overview field."""
    prov = arch.field_provenance(field)
    source = str(prov.get("source") or "unavailable")
    detail = str(prov.get("detail") or "")
    return source, detail


class NeuralStudioPage(QWidget):
    """Top-level Neural Studio page."""

    def __init__(self, ctx: AppContext, parent: Any = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._hub: InferenceEventHub = ctx.neural_hub

        self._architecture: ArchitectureMetadata | None = None
        self._capabilities: Any = None
        self._cap_probing: bool = False
        self._selected_entry: Any | None = None
        self._arch_state: str = "no_model"  # no_model | loading | ready | error
        self._arch_error: str = ""
        self._arch_generation: int = 0
        self._cap_generation: int = 0
        self._probe_state: str = PROBE_NOT_FOUND
        self._scan_inflight = False

        self._arch_service: ArchitectureService = getattr(ctx, "architecture_service", None) or ArchitectureService()
        self._components_by_key: dict[tuple[str, int | None], TensorComponent] = {}
        self._tree_items_by_key: dict[tuple[str, int | None], QTreeWidgetItem] = {}
        self._tree_layer_items: dict[int, QTreeWidgetItem] = {}
        self._selected_component: TensorComponent | None = None
        self._syncing_selection = False

        self._metrics_history: deque[InferenceMetrics] = deque(maxlen=400)
        self._tokens: list[TokenEvent] = []
        self._token_table_rows: int = 0
        self._current_request_id: str = ""
        self._ttft_s: float | None = None
        self._start_wall: float | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        page_scroll = QScrollArea()
        page_scroll.setObjectName("PlainScroll")
        page_scroll.setWidgetResizable(True)
        page_scroll.setFrameShape(QFrame.NoFrame)
        page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page_content = QWidget()
        root = QVBoxLayout(page_content)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)
        page_scroll.setWidget(page_content)
        outer.addWidget(page_scroll)

        self.header = PageHeader(
            "Neural Studio",
            "Inspect any library model's GGUF architecture (independent of llama-server), "
            "explore its components in 3D, watch live inference and probe tokens, "
            "attention and MoE routing. Only real data is shown; missing capabilities "
            "are reported as unavailable, never estimated.",
        )
        self.state_pill = Pill("Idle", "neutral")
        self.header.add_action(self.state_pill)
        self.probe_state_pill = Pill("Probe: not found", "neutral")
        self.header.add_action(self.probe_state_pill)
        self.refresh_btn = make_button("Refresh", variant="ghost", icon_name="refresh",
                                       tooltip="Reload the selected GGUF and re-probe backend capabilities")
        self.refresh_btn.clicked.connect(lambda _checked=False: self._refresh(force=True))
        self.header.add_action(self.refresh_btn)
        root.addWidget(self.header)

        # ---- development-status banner ------------------------------------
        self.warning_banner = Banner(
            "Neural Studio is under development. "
            "Some visualizations and runtime inspection features are experimental, "
            "incomplete or dependent on the model architecture and backend runtime. "
            "Real GGUF architecture, live inference metrics, tokens and captured "
            "tensor events are shown honestly; unavailable capabilities are reported "
            "as such rather than invented.",
            tone="warning",
        )
        root.addWidget(self.warning_banner)

        # ---- probe capture control -----------------------------------------
        self.capture_card = Card(
            "Tensor capture (Locano Probe)",
            "Opt-in: capture real GGML tensor payloads from the native probe "
            "during inference. Disabled by default — nothing is captured unless "
            "you enable it.",
            "activity", margins=(16, 12, 16, 12), spacing=8,
        )
        cap_row = QHBoxLayout()
        cap_row.setSpacing(10)
        self.capture_toggle = ToggleSwitch(False)
        self.capture_toggle.setToolTip("Enable real tensor capture (requires a running proxy-backed llama-server)")
        self.capture_toggle.toggled.connect(self._on_capture_toggled)
        cap_row.addWidget(QLabel("Capture tensors:"))
        cap_row.addWidget(self.capture_toggle)
        self.capture_pill = Pill("Disabled", "neutral")
        cap_row.addWidget(self.capture_pill)
        cap_row.addStretch(1)
        self.capture_card.body.addLayout(cap_row)
        root.addWidget(self.capture_card)

        # ---- capability banner -------------------------------------------
        self.cap_banner = Card("Backend capabilities", "What this model/backend can actually expose.",
                               "activity", margins=(16, 12, 16, 12), spacing=6)
        self.cap_pill = Pill("Probing…", "warning")
        self.cap_banner.add_action(self.cap_pill)
        self.cap_bar = LoadingBar()
        self.cap_banner.body.addWidget(self.cap_bar)
        self.cap_grid = QGridLayout()
        self.cap_grid.setSpacing(8)
        for _col in range(4):
            self.cap_grid.setColumnStretch(_col, 1)
        self.cap_banner.body.addLayout(self.cap_grid)
        root.addWidget(self.cap_banner)

        # ---- splitter: left controls + right content ---------------------
        splitter = QSplitter(Qt.Horizontal)
        splitter.setMinimumHeight(420)
        root.addWidget(splitter, 1)

        # left: model + layer filter + live counters (scrolls on short windows)
        left = QFrame()
        left.setObjectName("Card")
        left.setMinimumWidth(200)
        left.setMaximumWidth(300)
        left_outer = QVBoxLayout(left)
        left_outer.setContentsMargins(0, 0, 0, 0)
        left_outer.setSpacing(0)
        left_scroll = QScrollArea()
        left_scroll.setObjectName("PlainScroll")
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_host = QWidget()
        left_l = QVBoxLayout(left_host)
        left_l.setContentsMargins(12, 10, 8, 10)
        left_l.setSpacing(6)
        left_scroll.setWidget(left_host)
        left_outer.addWidget(left_scroll)

        left_l.addWidget(caption("MODEL (GGUF IN LIBRARY)"))
        combo_row = QHBoxLayout()
        combo_row.setSpacing(4)
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(140)
        self.model_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.model_combo.setToolTip("Choose any GGUF model in the library — architecture is read directly from disk")
        self.model_combo.currentIndexChanged.connect(self._on_model_combo_changed)
        combo_row.addWidget(self.model_combo, 1)
        self.reload_model_btn = make_button(
            "", variant="ghost", icon_name="refresh",
            tooltip="Re-read the selected GGUF from disk (bypass cache)",
        )
        self.reload_model_btn.clicked.connect(lambda _checked=False: self._refresh(force=True))
        combo_row.addWidget(self.reload_model_btn)
        left_l.addLayout(combo_row)

        self.model_label = QLabel("No model selected")
        self.model_label.setWordWrap(True)
        self.model_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        left_l.addWidget(self.model_label)

        self.arch_label = QLabel("")
        self.arch_label.setWordWrap(True)
        self.arch_label.setObjectName("Muted")
        left_l.addWidget(self.arch_label)

        self.arch_status_label = muted("", small=True, wrap=True)
        left_l.addWidget(self.arch_status_label)

        left_l.addSpacing(4)
        left_l.addWidget(caption("LAYER FILTER"))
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

        # ---- probe live counters -------------------------------------------
        left_l.addSpacing(6)
        left_l.addWidget(caption("LIVE TENSOR EVENTS"))
        self.probe_ev_received = StatTile("layers", "Events received", "accent")
        self.probe_ev_cpu = StatTile("cpu", "CPU events", "info")
        self.probe_ev_cuda = StatTile("chip", "CUDA events", "success")
        self.probe_ev_bytes = StatTile("database", "Bytes captured", "muted")
        self.probe_ev_dropped = StatTile("alert-circle", "Events dropped", "neutral")
        for _t in (self.probe_ev_received, self.probe_ev_cpu, self.probe_ev_cuda,
                   self.probe_ev_bytes, self.probe_ev_dropped):
            _t.setMinimumHeight(56)
            left_l.addWidget(_t)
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

        self.tab_overview = QWidget()
        self._build_overview_tab()
        self.tabs.addTab(self.tab_overview, icon("info", active_palette().text2, 16), "Overview")

        self.tab_arch = QWidget()
        self._build_arch_tab()
        self.tabs.addTab(self.tab_arch, icon("layers", active_palette().text2, 16), "Architecture Explorer")

        self.tab_graph = QWidget()
        self._build_graph_tab()
        self.tabs.addTab(self.tab_graph, icon("cube", active_palette().text2, 16), "3D Neural Graph")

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

        self.tab_events = QWidget()
        self._build_events_tab()
        self.tabs.addTab(self.tab_events, icon("layers", active_palette().text2, 16), "Tensor Events")

        right_l.addWidget(self.tabs, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([270, 1100])

        # ---- wiring ------------------------------------------------------
        ctx.model_loaded.connect(self._on_model_loaded)
        ctx.model_unloaded.connect(self._on_model_unloaded)
        ctx.library_changed.connect(self._on_library_changed)
        ctx.library_scan_started.connect(self._on_scan_started)
        ctx.library_scan_finished.connect(self._on_scan_finished)
        ctx.settings_changed.connect(lambda _s: refresh_icons(self))

        # Subscribe to inference events (cleanup on unload handled by hub).
        self._sub_id = self._hub.subscribe(self._on_inference_event, kinds=(
            "request_started", "stream_event", "request_finished",
        ))

        # ---- probe wiring --------------------------------------------------
        self._probe_events: list[dict] = []
        self._probe_max_events = 200
        self._probe_counters: dict[str, int] = {
            "events_received": 0,
            "cpu_events": 0,
            "cuda_events": 0,
            "bytes_received": 0,
            "events_dropped": 0,
            "events_generated": 0,
            "events_sent": 0,
        }
        self._probe_events_dirty = False
        self._probe_events_timer = QTimer(self)
        self._probe_events_timer.setSingleShot(True)
        self._probe_events_timer.setInterval(120)
        self._probe_events_timer.timeout.connect(self._flush_probe_events_table)
        ctx.probe_state_changed.connect(self._on_probe_state_changed)
        ctx.probe_log_message.connect(self._on_probe_log_message)
        ctx.probe_diagnostics_received.connect(self._on_probe_diagnostics)
        ctx.probe_capture_status_received.connect(self._on_probe_capture_status)
        ctx.probe_counters_updated.connect(self._on_probe_counters_updated)
        ctx.probe_capture_finished.connect(self._on_probe_capture_finished)
        ctx.probe_tensor_event_received.connect(self._on_probe_tensor_event)
        ctx.probe_error.connect(self._on_probe_error)
        ctx.probe_disconnected.connect(self._on_probe_disconnected)

        # Refresh cadence (live metrics only).
        self._paint_timer = QTimer(self)
        self._paint_timer.setSingleShot(True)
        self._paint_timer.setInterval(120)
        self._paint_timer.timeout.connect(self._refresh_view)

        try:
            self._apply_probe_status(self.ctx.probe_status())
        except Exception:  # noqa: BLE001 - probe status is best-effort at startup
            pass

        self._refresh(force=False)

    # ================================================================== tabs

    def _build_overview_tab(self) -> None:
        l = QVBoxLayout(self.tab_overview)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(8)

        self.overview_stack = QStackedWidget()
        self.overview_empty = EmptyState(
            "info", "No model selected",
            "Select a GGUF model from the library in the left panel. Architecture "
            "information is read directly from the model file, so no server needs to be running.",
            "Rescan library",
        )
        self.overview_empty.action_clicked.connect(self._rescan_library)
        self.overview_stack.addWidget(self.overview_empty)

        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(10)
        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.ov_param_tile = StatTile("database", "Parameters", "accent")
        self.ov_layer_tile = StatTile("layers", "Layers", "info")
        self.ov_embed_tile = StatTile("cube", "Embedding dim", "success")
        self.ov_quant_tile = StatTile("file", "Quantization", "warning")
        for tile in (self.ov_param_tile, self.ov_layer_tile, self.ov_embed_tile, self.ov_quant_tile):
            tile.setMinimumHeight(84)
            tiles.addWidget(tile)
        cl.addLayout(tiles)

        self.overview_source_label = muted("", small=True, wrap=True)
        cl.addWidget(self.overview_source_label)

        self.overview_table = QTableWidget(0, 4)
        self.overview_table.setHorizontalHeaderLabels(["Field", "Value", "Provenance", "Detail"])
        self.overview_table.verticalHeader().setVisible(False)
        self.overview_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.overview_table.setShowGrid(False)
        self.overview_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.overview_table.setMinimumHeight(260)
        hh = self.overview_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # type: ignore[attr-defined]
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)  # type: ignore[attr-defined]
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)  # type: ignore[attr-defined]
        hh.setSectionResizeMode(3, QHeaderView.Stretch)  # type: ignore[attr-defined]
        cl.addWidget(self.overview_table, 1)

        self.overview_note = muted("", small=True, wrap=True)
        cl.addWidget(self.overview_note)
        self.overview_stack.addWidget(content)
        self.overview_content = content
        l.addWidget(self.overview_stack, 1)

    def _build_arch_tab(self) -> None:
        l = QVBoxLayout(self.tab_arch)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(8)

        self.explorer_stack = QStackedWidget()
        self.explorer_empty = EmptyState(
            "layers", "No architecture loaded",
            "Select a GGUF model in the library to build the component hierarchy "
            "from its real tensor descriptors.",
            "Rescan library",
        )
        self.explorer_empty.action_clicked.connect(self._rescan_library)
        self.explorer_stack.addWidget(self.explorer_empty)

        content = QWidget()
        cl = QHBoxLayout(content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(10)

        # left: searchable hierarchy tree
        tree_col = QVBoxLayout()
        tree_col.setSpacing(6)
        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.tree_search = QLineEdit()
        self.tree_search.setPlaceholderText("Search components, tensors, layers…")
        self.tree_search.setClearButtonEnabled(True)
        self.tree_search.textChanged.connect(self._filter_tree)
        search_row.addWidget(self.tree_search, 1)
        self.tree_expand_btn = make_button("Expand all", variant="ghost", tooltip="Expand every layer")
        self.tree_expand_btn.clicked.connect(lambda _c=False: self._set_tree_expanded(True))
        self.tree_collapse_btn = make_button("Collapse", variant="ghost", tooltip="Collapse all layers")
        self.tree_collapse_btn.clicked.connect(lambda _c=False: self._set_tree_expanded(False))
        search_row.addWidget(self.tree_expand_btn)
        search_row.addWidget(self.tree_collapse_btn)
        tree_col.addLayout(search_row)

        self.arch_tree = QTreeWidget()
        self.arch_tree.setColumnCount(4)
        self.arch_tree.setHeaderLabels(["Component", "Layer", "Params", "Tensors"])
        self.arch_tree.setUniformRowHeights(True)
        self.arch_tree.setRootIsDecorated(True)
        self.arch_tree.setAlternatingRowColors(False)
        self.arch_tree.setMinimumWidth(260)
        self.arch_tree.currentItemChanged.connect(self._on_tree_item_changed)
        th = self.arch_tree.header()
        th.setSectionResizeMode(0, QHeaderView.Stretch)  # type: ignore[attr-defined]
        th.setSectionResizeMode(1, QHeaderView.ResizeToContents)  # type: ignore[attr-defined]
        th.setSectionResizeMode(2, QHeaderView.ResizeToContents)  # type: ignore[attr-defined]
        th.setSectionResizeMode(3, QHeaderView.ResizeToContents)  # type: ignore[attr-defined]
        tree_col.addWidget(self.arch_tree, 1)
        cl.addLayout(tree_col, 3)

        # right: component inspector
        inspector = Card(
            "Component inspector",
            "Selected component derived from real GGUF tensor descriptors.",
            "layers", margins=(14, 12, 14, 12), spacing=8,
        )
        self.inspector_name = QLabel("No component selected")
        self.inspector_name.setObjectName("CardTitle")
        self.inspector_name.setWordWrap(True)
        inspector.body.addWidget(self.inspector_name)
        self.inspector_meta = muted("Click a component in the tree or the 3D graph.", small=False, wrap=True)
        inspector.body.addWidget(self.inspector_meta)
        self.inspector_prov = muted("", small=True, wrap=True)
        inspector.body.addWidget(self.inspector_prov)
        self.arch_detail = QLabel("Click a component to inspect it.")
        self.arch_detail.setWordWrap(True)
        self.arch_detail.setObjectName("Muted")
        inspector.body.addWidget(self.arch_detail)

        self.inspector_table = QTableWidget(0, 5)
        self.inspector_table.setHorizontalHeaderLabels(
            ["Tensor", "Shape", "Dtype", "Quantization", "Elements"]
        )
        self.inspector_table.verticalHeader().setVisible(False)
        self.inspector_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.inspector_table.setShowGrid(False)
        self.inspector_table.setMinimumHeight(140)
        ih = self.inspector_table.horizontalHeader()
        ih.setSectionResizeMode(0, QHeaderView.Stretch)  # type: ignore[attr-defined]
        for col in (1, 2, 3, 4):
            ih.setSectionResizeMode(col, QHeaderView.ResizeToContents)  # type: ignore[attr-defined]
        inspector.body.addWidget(self.inspector_table, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.explorer_reveal_btn = make_button("Reveal in 3D", variant="secondary", icon_name="cube",
                                               tooltip="Select this component and expand its layer in the 3D graph")
        self.explorer_reveal_btn.clicked.connect(lambda _c=False: self._reveal_selected_in_graph(center=True))
        self.explorer_center_btn = make_button("Center layer", variant="ghost", icon_name="activity",
                                               tooltip="Center the camera on this component's layer")
        self.explorer_center_btn.clicked.connect(lambda _c=False: self._center_selected_layer())
        btn_row.addWidget(self.explorer_reveal_btn)
        btn_row.addWidget(self.explorer_center_btn)
        btn_row.addStretch(1)
        inspector.body.addLayout(btn_row)
        cl.addWidget(inspector, 2)

        self.explorer_stack.addWidget(content)
        self.explorer_content = content
        l.addWidget(self.explorer_stack, 1)

    def _build_graph_tab(self) -> None:
        l = QVBoxLayout(self.tab_graph)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(8)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.graph_reset_btn = make_button("Reset", variant="ghost", icon_name="refresh",
                                           tooltip="Restore the default fitted camera")
        self.graph_reset_btn.clicked.connect(lambda _c=False: self.graph.reset_camera())
        self.graph_fit_btn = make_button("Fit", variant="ghost", icon_name="maximize",
                                         tooltip="Fit all visible nodes into view")
        self.graph_fit_btn.clicked.connect(lambda _c=False: self.graph.fit_to_view())
        self.graph_center_btn = make_button("Center layer", variant="ghost", icon_name="activity",
                                            tooltip="Center the camera on the selected component's layer")
        self.graph_center_btn.clicked.connect(lambda _c=False: self._center_selected_layer())
        self.graph_expand_btn = make_button("Expand", variant="ghost", icon_name="layers",
                                            tooltip="Expand or collapse the selected component's layer")
        self.graph_expand_btn.clicked.connect(lambda _c=False: self._toggle_selected_layer())
        toolbar.addWidget(self.graph_reset_btn)
        toolbar.addWidget(self.graph_fit_btn)
        toolbar.addWidget(self.graph_center_btn)
        toolbar.addWidget(self.graph_expand_btn)
        toolbar.addSpacing(8)

        toolbar.addWidget(caption("LAYER"))
        self.graph_layer_combo = QComboBox()
        self.graph_layer_combo.setMinimumWidth(110)
        self.graph_layer_combo.currentIndexChanged.connect(self._graph_layer_changed)
        toolbar.addWidget(self.graph_layer_combo)
        toolbar.addSpacing(6)
        toolbar.addWidget(caption("EDGES"))
        self.graph_edges_toggle = ToggleSwitch(True)
        self.graph_edges_toggle.setToolTip("Show structural connections derived from GGUF tensor roles")
        self.graph_edges_toggle.toggled.connect(self._on_graph_edges_toggled)
        toolbar.addWidget(self.graph_edges_toggle)
        toolbar.addSpacing(6)
        toolbar.addWidget(caption("LINKS"))
        self.graph_highlight_toggle = ToggleSwitch(False)
        self.graph_highlight_toggle.setToolTip(
            "Highlight structural upstream/downstream nodes for the selected component "
            "(derived from tensor roles, not runtime activations)"
        )
        self.graph_highlight_toggle.toggled.connect(self._on_graph_highlight_toggled)
        toolbar.addWidget(self.graph_highlight_toggle)
        toolbar.addStretch(1)
        l.addLayout(toolbar)

        self.graph = ArchitectureGraph()
        self.graph.node_selected.connect(self._on_graph_node_selected)
        self.graph.layer_toggled.connect(self._on_graph_layer_toggled)
        self.graph.camera_changed.connect(self._update_graph_info)
        l.addWidget(self.graph, 1)

        self.graph_info = muted(
            "Drag to orbit · Right/Shift-drag to pan · Wheel to zoom · Click to select · "
            "Double-click a layer block to expand it.",
            small=True, wrap=True,
        )
        l.addWidget(self.graph_info)

    def _build_live_tab(self) -> None:
        l = QVBoxLayout(self.tab_live)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(10)

        info_row = QHBoxLayout()
        self.live_state_pill = Pill("Inference not started", "neutral")
        info_row.addWidget(self.live_state_pill)
        info_row.addStretch(1)
        l.addLayout(info_row)

        tiles = QHBoxLayout()
        self.live_ttft = StatTile("clock", "First token", "accent")
        self.live_tps = StatTile("bolt", "Speed", "success")
        self.live_prompt = StatTile("list", "Prompt", "info")
        self.live_gen = StatTile("list", "Output", "info")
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
        self.live_empty = muted(
            "Inference not started. Send a message in Chat or run the Playground; "
            "real request lifecycle metrics (TTFT, tok/s, token counts) will appear here.",
            small=True, wrap=True,
        )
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
            "No tokens yet — run inference to inspect streamed tokens. Token IDs and "
            "logprobs appear only when the backend exposes them (/tokenize and "
            "logprobs-enabled streaming). Otherwise they remain blank.",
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
            "stays empty rather than showing invented values. Tensor Events shows "
            "real captured weight/tensor payloads from the native probe.",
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
            "Expert count and routing structure from GGUF metadata; live routing and "
            "utilization only when the backend exposes them.",
            "sliders",
        )
        self.moe_structure = QLabel("MoE structure: no model selected")
        self.moe_structure.setWordWrap(True)
        self.moe_structure.setObjectName("Muted")
        card.body.addWidget(self.moe_structure)
        self.moe_status_pill = Pill("No model", "neutral")
        card.body.addWidget(self.moe_status_pill)
        self.moe_table = QTableWidget(0, 6)
        self.moe_table.setHorizontalHeaderLabels(
            ["Layer", "Experts", "Active/token", "Selected", "Utilization", "Source"]
        )
        self.moe_table.verticalHeader().setVisible(False)
        self.moe_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.moe_table.setShowGrid(False)
        self.moe_table.setMinimumHeight(150)
        card.body.addWidget(self.moe_table)
        l.addWidget(card)
        self.moe_note = muted(
            "Dense models have no MoE layers. Static MoE structure comes from GGUF "
            "metadata (provenance: GGUF metadata); live routing is unsupported by "
            "llama.cpp's standard HTTP API.",
            small=True, wrap=True,
        )
        l.addWidget(self.moe_note)

    def _build_events_tab(self) -> None:
        l = QVBoxLayout(self.tab_events)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(10)
        card = Card(
            "Live tensor events",
            "Real GGML tensor payloads captured from the native Locano Probe "
            "during inference. Nothing is simulated — if no events appear, "
            "check the probe state pill above.",
            "activity",
        )
        self.events_empty = EmptyState(
            "activity",
            "No tensor events captured yet",
            "Enable tensor capture and run inference through a proxy-backed "
            "llama-server to see real tensor events here.",
            tone="neutral",
        )
        card.body.addWidget(self.events_empty)
        l.addWidget(card)
        self.events_table = QTableWidget(0, 9)
        self.events_table.setHorizontalHeaderLabels(
            ["Time", "Name", "Op", "Type", "Backend", "Elements",
             "Capture size", "Payload", "Layer"]
        )
        self.events_table.verticalHeader().setVisible(False)
        self.events_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.events_table.setShowGrid(False)
        self.events_table.setMinimumHeight(200)
        hh = self.events_table.horizontalHeader()
        hh.setSectionResizeMode(1, QHeaderView.Stretch)  # type: ignore[attr-defined]
        l.addWidget(self.events_table)
        self.events_note = muted(
            "Events are listed most-recent first and capped at the most recent "
            "200. Capture must be explicitly enabled before events appear.",
            small=True, wrap=True,
        )
        l.addWidget(self.events_note)

    # ================================================================== library / model selection

    def _library_entries(self) -> list[Any]:
        snapshot = getattr(self.ctx, "snapshot", None)
        entries = list(getattr(snapshot, "models", []) or [])
        return [entry for entry in entries if not getattr(entry, "missing", False)]

    def _rescan_library(self) -> None:
        self.ctx.scan_library()

    def _on_scan_started(self) -> None:
        self._scan_inflight = True
        if not self._library_entries():
            self._populate_model_combo()

    def _on_scan_finished(self) -> None:
        self._scan_inflight = False
        self._populate_model_combo()

    def _on_library_changed(self, _snapshot: Any = None) -> None:
        self._populate_model_combo()

    def _ensure_library(self) -> None:
        if not self._library_entries() and not self._scan_inflight:
            try:
                self.ctx.scan_library()
            except Exception:  # noqa: BLE001
                pass

    def _populate_model_combo(self) -> None:
        entries = self._library_entries()
        current_key = getattr(self._selected_entry, "path_key", None)
        desired = None
        if current_key and any(e.path_key == current_key for e in entries):
            desired = next(e for e in entries if e.path_key == current_key)
        if desired is None:
            for candidate in (getattr(self.ctx, "loaded_entry", None),
                              getattr(self.ctx, "last_loaded_entry", None)):
                if candidate is not None and any(e.path_key == candidate.path_key for e in entries):
                    desired = next(e for e in entries if e.path_key == candidate.path_key)
                    break
        if desired is None and entries:
            desired = entries[0]

        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        if not entries:
            scanning = self._scan_inflight and not getattr(self.ctx.snapshot, "scanned_at", None)
            self.model_combo.addItem(
                "Scanning model library…" if scanning else "No GGUF models in library", None
            )
            self.model_combo.setEnabled(False)
        else:
            self.model_combo.setEnabled(True)
            for entry in entries:
                label = entry.display_name or entry.name
                if getattr(entry, "missing", False):
                    label += " (missing)"
                self.model_combo.addItem(label, entry.path_key)
                idx = self.model_combo.count() - 1
                self.model_combo.setItemData(idx, entry.path, Qt.ToolTipRole)
            if desired is not None:
                idx = self.model_combo.findData(desired.path_key)
                if idx >= 0:
                    self.model_combo.setCurrentIndex(idx)
        self.model_combo.blockSignals(False)

        if not entries:
            self._select_entry(None)
        elif desired is not None and (self._selected_entry is None
                                      or self._selected_entry.path_key != desired.path_key):
            self._select_entry(desired)

    def _on_model_combo_changed(self, _index: int) -> None:
        key = self.model_combo.currentData()
        entry = None
        if key is not None:
            try:
                entry = self.ctx.find_entry(str(key))
            except Exception:  # noqa: BLE001
                entry = None
            if entry is None:
                entry = next((e for e in self._library_entries() if e.path_key == key), None)
        self._select_entry(entry)

    def _select_entry(self, entry: Any | None, *, force: bool = False) -> None:
        if entry is None:
            self._selected_entry = None
            self._architecture = None
            self._arch_generation += 1
            self._components_by_key = {}
            self._tree_items_by_key = {}
            self._tree_layer_items = {}
            self._selected_component = None
            self.graph.set_architecture(None)
            self._clear_overview_table()
            self.arch_tree.clear()
            self._populate_layer_combos(None)
            self._show_component(None)
            self.model_label.setText("No model selected")
            self.arch_label.setText("")
            self._set_arch_state("no_model")
            self._update_moe(None)
            self._refresh_capabilities_async(None, None)
            return

        same = (
            self._selected_entry is not None
            and self._selected_entry.path_key == entry.path_key
        )
        if same and not force and self._arch_state == "ready":
            self._sync_combo_to(entry)
            return

        self._selected_entry = entry
        self._sync_combo_to(entry)
        self.model_label.setText(entry.display_name or entry.name)
        summary_parts = [p for p in (entry.arch_label or entry.arch,
                                     entry.params_label, entry.quant) if p]
        self.arch_label.setText(" · ".join(summary_parts) if summary_parts else "Reading GGUF…")

        self._architecture = None
        self._selected_component = None
        self._components_by_key = {}
        self._tree_items_by_key = {}
        self._tree_layer_items = {}
        self.graph.set_architecture(None)
        self._show_component(None)
        self._set_arch_state("loading")
        self._clear_overview_table()
        self.arch_tree.clear()
        self._populate_layer_combos(entry)

        self._arch_generation += 1
        gen = self._arch_generation
        key = entry.path_key
        service = self._arch_service
        runner = getattr(self.ctx, "tasks", None)

        def work() -> Any:
            return service.load(entry, force=force)

        def on_success(result: Any) -> None:
            if gen != self._arch_generation:
                return
            if self._selected_entry is None or self._selected_entry.path_key != key:
                return
            self._on_architecture_loaded(entry, result)

        def on_error(message: str, _detail: str) -> None:
            if gen != self._arch_generation:
                return
            self._on_architecture_error(entry, message)

        if runner is not None:
            runner.run(work, on_success=on_success, on_error=on_error)
        else:  # pragma: no cover - synchronous fallback for unusual contexts
            try:
                on_success(work())
            except Exception as exc:  # noqa: BLE001
                on_error(str(exc), "")

    def _sync_combo_to(self, entry: Any) -> None:
        idx = self.model_combo.findData(entry.path_key)
        if idx >= 0 and idx != self.model_combo.currentIndex():
            self.model_combo.blockSignals(True)
            self.model_combo.setCurrentIndex(idx)
            self.model_combo.blockSignals(False)

    def _on_architecture_loaded(self, entry: Any, result: Any) -> None:
        arch: ArchitectureMetadata = result.architecture
        self._architecture = arch
        self._arch_state = "ready"

        self.model_label.setText(entry.display_name or arch.model_name or entry.name)
        parts = [p for p in (arch.arch_label or arch.architecture,
                             arch.param_label, arch.quant_label) if p]
        self.arch_label.setText(" · ".join(parts) if parts else "GGUF model")

        self._populate_overview(arch, result)
        self._populate_tree(arch)
        self._populate_layer_combos(arch)
        self._update_moe(arch)
        self._show_component(None)

        self.graph.set_architecture(arch)
        self._on_graph_edges_toggled(self.graph_edges_toggle.isChecked())
        self._on_graph_highlight_toggled(self.graph_highlight_toggle.isChecked())
        self._set_arch_state("ready")
        self._update_graph_info()

        source = "cache" if getattr(result, "cache_hit", False) else getattr(result, "source", "gguf")
        timing = f"{getattr(result, 'elapsed_ms', 0.0):.1f} ms"
        status = f"Loaded from {source}"
        if source == "cache":
            status += " (cached parse)"
        else:
            status += f" in {timing}"
        if getattr(result, "error", ""):
            status += f" · fallback: {result.error}"
        self.arch_status_label.setText(status)

        info = getattr(result, "gguf_info", None) or entry.to_gguf_info()
        self._refresh_capabilities_async(entry, info)

    def _on_architecture_error(self, entry: Any, message: str) -> None:
        self._architecture = None
        self._arch_error = message or "unknown error"
        self._arch_state = "error"
        self.graph.set_architecture(None)
        self._clear_overview_table()
        self.arch_tree.clear()
        self.arch_status_label.setText(f"Error: {self._arch_error}")
        self._show_component(None)
        self._set_arch_state("error")
        self._refresh_capabilities_async(entry, None)

    def _refresh_capabilities_async(self, entry: Any | None, info: Any | None) -> None:
        self._cap_generation += 1
        gen = self._cap_generation
        try:
            base_url = self.ctx.api_base()
        except Exception:  # noqa: BLE001
            base_url = None
        runner = getattr(self.ctx, "tasks", None)
        if info is None and entry is not None:
            try:
                info = entry.to_gguf_info()
            except Exception:  # noqa: BLE001
                info = None

        def work() -> Any:
            from ...neural.adapters.llama_cpp import LlamaCppAdapter
            adapter = LlamaCppAdapter(gguf_info=info, base_url=base_url)
            return adapter.detect_capabilities(timeout=2.0)

        def on_success(caps: Any) -> None:
            if gen != self._cap_generation:
                return
            self._cap_probing = False
            self._capabilities = caps
            self.cap_bar.hide()
            ok = bool(getattr(getattr(caps, "flags", None), "architecture_metadata", False))
            self.cap_pill.set("Detected" if ok else "Limited", "success" if ok else "warning")
            self._render_capabilities()
            self._update_capability_dependent_tabs()

        def on_error(message: str, _detail: str) -> None:
            if gen != self._cap_generation:
                return
            log.debug("Capability detection failed: %s", message)
            self._cap_probing = False
            self._capabilities = None
            self.cap_bar.hide()
            self.cap_pill.set("Unavailable", "neutral")
            self._render_capabilities()
            self._update_capability_dependent_tabs()

        if runner is not None:
            # Skeleton tiles keep the panel height stable while the real probe runs.
            self._cap_probing = True
            self._capabilities = None
            self.cap_bar.show()
            self.cap_pill.set("Probing…", "warning")
            self._render_capabilities()
            runner.run(work, on_success=on_success, on_error=on_error)
        else:  # pragma: no cover
            try:
                on_success(work())
            except Exception as exc:  # noqa: BLE001
                on_error(str(exc), "")

    # ================================================================== state presentation

    def _set_arch_state(self, state: str) -> None:
        self._arch_state = state
        ready = state == "ready"
        error = state == "error"

        name = getattr(self._selected_entry, "display_name", "") or "selected model"
        if state == "no_model":
            scanning = self._scan_inflight and not self._library_entries()
            if scanning:
                ov_title = "Scanning model library…"
                ov_text = (
                    "Looking for GGUF models in your configured folders. Architecture "
                    "details load automatically as soon as the library scan finishes."
                )
                ex_title = "Scanning model library…"
                ex_text = "Tensor descriptors will be read from the first model found."
                graph_title = "Waiting for a model"
                graph_text = "The 3D architecture graph is built from real GGUF tensors once the scan finds a model."
                action = ("", None)
            else:
                ov_title = "No model selected"
                ov_text = (
                    "No GGUF models are selected. Add a model folder in Models, then pick "
                    "a model here. Architecture is read directly from the GGUF file and "
                    "works even when llama-server is stopped."
                )
                ex_title = "No architecture loaded"
                ex_text = (
                    "Select a GGUF model in the library to build the component hierarchy "
                    "from its real tensor descriptors (names, shapes, dtypes, quantization)."
                )
                graph_title = "No 3D scene available"
                graph_text = "Select a model in Neural Studio to build the 3D architecture graph from its GGUF tensors."
                action = ("Rescan library", self._rescan_library)
        elif state == "loading":
            ov_title = "Loading architecture…"
            ov_text = f"Parsing GGUF metadata and tensor descriptors for {name}."
            ex_title = "Loading architecture…"
            ex_text = f"Reading real tensor descriptors from {name}."
            graph_title = "Loading 3D scene…"
            graph_text = f"Building the 3D architecture graph from {name}'s GGUF tensors."
            action = ("", None)
        elif error:
            ov_title = "Could not read architecture"
            ov_text = (
                f"{name}: {self._arch_error or 'GGUF parse failed'}. "
                "Check the model file in Models, or retry."
            )
            ex_title = "Could not read architecture"
            ex_text = ov_text
            graph_title = "Architecture unavailable"
            graph_text = "Fix the model file or retry the GGUF read."
            action = ("Retry", lambda: self._refresh(force=True))
        else:
            action = ("", None)

        for stack in (self.overview_stack, self.explorer_stack):
            stack.setCurrentIndex(1 if ready else 0)
        for empty in (self.overview_empty, self.explorer_empty):
            if ready:
                continue
            empty.set_content(
                "layers" if empty is self.explorer_empty else "info",
                ov_title if empty is self.overview_empty else ex_title,
                ov_text if empty is self.overview_empty else ex_text,
                action[0],
            )
            if action[1] is not None:
                empty.set_action(action[0], action[1])
        if not ready:
            self.graph.set_placeholder(graph_title, graph_text)

        for w in (
            self.layer_combo, self.graph_reset_btn, self.graph_fit_btn,
            self.graph_center_btn, self.graph_expand_btn, self.graph_layer_combo,
            self.graph_edges_toggle, self.graph_highlight_toggle,
            self.explorer_reveal_btn, self.explorer_center_btn,
            self.tree_search, self.tree_expand_btn, self.tree_collapse_btn,
        ):
            w.setEnabled(ready)

    # ================================================================== overview

    def _clear_overview_table(self) -> None:
        self.overview_table.setRowCount(0)
        for tile in (self.ov_param_tile, self.ov_layer_tile, self.ov_embed_tile, self.ov_quant_tile):
            tile.set_value("—", "")
        self.overview_source_label.setText("")
        self.overview_note.setText("")

    def _populate_overview(self, arch: ArchitectureMetadata, result: Any) -> None:
        def value_or_dash(value: Any) -> str:
            if value in (None, "", []):
                return "—"
            return str(value)

        params_txt = "—"
        if arch.param_count:
            params_txt = arch.param_label or f"{arch.param_count:,}"
        self.ov_param_tile.set_value(params_txt, f"{arch.param_count:,} elements" if arch.param_count else "unavailable")
        layers = value_or_dash(arch.block_count)
        self.ov_layer_tile.set_value(layers, "transformer blocks" if arch.block_count else "unavailable")
        embed = value_or_dash(arch.embedding_length)
        self.ov_embed_tile.set_value(embed, "embedding dimension" if arch.embedding_length else "unavailable")
        self.ov_quant_tile.set_value(arch.quant_label or "—", f"source: {arch.quant_source}" if arch.quant_label else "unavailable")

        arch_family = arch.arch_label or arch.architecture or "—"
        if arch.arch_label and arch.architecture and arch.arch_label != arch.architecture:
            arch_family = f"{arch.arch_label} ({arch.architecture})"
        kv = ", ".join(str(x) for x in arch.head_count_kv) if arch.head_count_kv else "—"
        rows: list[tuple[str, str, str]] = [
            ("Model name", arch.model_name or value_or_dash(getattr(self._selected_entry, "display_name", "")), "model_name"),
            ("Architecture family", arch_family, "architecture"),
            ("Parameter count", value_or_dash(arch.param_count), "param_count"),
            ("Block / layer count", value_or_dash(arch.block_count), "block_count"),
            ("Embedding dimension", value_or_dash(arch.embedding_length), "embedding_length"),
            ("Attention heads", value_or_dash(arch.head_count), "head_count"),
            ("KV heads", kv, "head_count_kv"),
            ("Vocab size", value_or_dash(arch.vocab_size), "vocab_size"),
            ("Context length", value_or_dash(arch.context_length), "context_length"),
            ("Quantization", arch.quant_label or "—", "quant_label"),
            ("Total tensor count", value_or_dash(arch.tensor_count), "tensor_count"),
            ("Feed-forward length", value_or_dash(arch.feed_forward_length), "feed_forward_length"),
            ("RoPE freq base", value_or_dash(arch.rope_freq_base), "rope_freq_base"),
            ("GGUF file size", human_bytes(arch.file_size) if arch.file_size else "—", "model_path"),
        ]
        self.overview_table.setRowCount(len(rows))
        for row, (label, value, field) in enumerate(rows):
            source, detail = _prov_text(arch, field)
            if field == "model_name" and arch.model_name:
                source, detail = "GGUF metadata", f"name={arch.model_name}"
            self._set_table_row(self.overview_table, row, [label, value, source, detail])

        source = "cache" if getattr(result, "cache_hit", False) else getattr(result, "source", "gguf")
        self.overview_source_label.setText(
            f"Model file: {arch.model_path or '—'} · loading source: {source} "
            f"({getattr(result, 'elapsed_ms', 0.0):.1f} ms)"
        )
        notes = []
        if arch.note:
            notes.append(arch.note)
        notes.append(
            "Provenance: 'GGUF metadata' = header key/value; 'weight tensor' = actual GGUF "
            "tensor descriptors; 'derived calculation' = computed from those; "
            "'runtime observation' = live inference/probe telemetry."
        )
        self.overview_note.setText(" ".join(notes))

    # ================================================================== explorer tree

    def _component_key(self, component: TensorComponent) -> tuple[str, int | None]:
        return (component.role, component.layer)

    def _populate_tree(self, arch: ArchitectureMetadata) -> None:
        self._syncing_selection = True
        self.arch_tree.clear()
        self._tree_items_by_key = {}
        self._tree_layer_items = {}
        self._components_by_key = {}
        self._selected_component = None

        components = list(arch.components or [])
        for comp in components:
            self._components_by_key[self._component_key(comp)] = comp

        global_comps = [c for c in components if c.layer is None]
        layers = sorted({int(c.layer) for c in components if c.layer is not None})

        def comp_item(comp: TensorComponent) -> QTreeWidgetItem:
            key = self._component_key(comp)
            params = _fmt_count(comp.param_count)
            tensors = str(len(comp.tensor_details or comp.tensor_names))
            item = QTreeWidgetItem([
                comp.display_label,
                "global" if comp.layer is None else str(comp.layer),
                params,
                tensors,
            ])
            item.setData(0, Qt.UserRole, {"role": comp.role, "layer": comp.layer})
            item.setToolTip(0, f"role: {comp.role}" + (f" · layer {comp.layer}" if comp.layer is not None else " · global"))
            if comp.tensor_names:
                item.setToolTip(0, item.toolTip(0) + "\n" + "\n".join(comp.tensor_names[:8]))
            self._tree_items_by_key[key] = item
            return item

        if global_comps:
            group = QTreeWidgetItem(["Global components", "", "", ""])
            group.setFirstColumnSpanned(False)
            group.setFlags(group.flags() & ~Qt.ItemIsSelectable)
            for comp in sorted(global_comps, key=lambda c: c.role):
                group.addChild(comp_item(comp))
            self.arch_tree.addTopLevelItem(group)
            group.setExpanded(True)

        for layer in layers:
            layer_comps = sorted(
                [c for c in components if c.layer == layer],
                key=lambda c: c.role,
            )
            layer_params = sum(c.param_count or 0 for c in layer_comps)
            layer_item = QTreeWidgetItem([
                f"Layer {layer}",
                str(layer),
                _fmt_count(layer_params) if any(c.param_count for c in layer_comps) else "—",
                f"{len(layer_comps)} components",
            ])
            layer_item.setData(0, Qt.UserRole, None)
            layer_item.setFlags(layer_item.flags() & ~Qt.ItemIsSelectable)
            for comp in layer_comps:
                layer_item.addChild(comp_item(comp))
            self.arch_tree.addTopLevelItem(layer_item)
            self._tree_layer_items[int(layer)] = layer_item

        if not components:
            placeholder = QTreeWidgetItem(["No tensor descriptors collected from GGUF", "", "", ""])
            placeholder.setFlags(placeholder.flags() & ~Qt.ItemIsSelectable)
            self.arch_tree.addTopLevelItem(placeholder)

        self._syncing_selection = False
        if self.tree_search.text().strip():
            self._filter_tree(self.tree_search.text())
        self._show_component(None)
        self._update_graph_info()

    def _on_tree_item_changed(self, current: QTreeWidgetItem | None, _previous: Any) -> None:
        if self._syncing_selection or current is None:
            return
        data = current.data(0, Qt.UserRole)
        if not isinstance(data, dict):
            return
        key = (data.get("role"), data.get("layer"))
        comp = self._components_by_key.get(key)
        if comp is not None:
            self._select_component(comp, source="tree")

    def _filter_tree(self, text: str) -> None:
        query = (text or "").strip().lower()
        for i in range(self.arch_tree.topLevelItemCount()):
            top = self.arch_tree.topLevelItem(i)
            is_layer = top in self._tree_layer_items.values()
            if not query:
                top.setHidden(False)
                if is_layer:
                    top.setExpanded(False)
                else:
                    top.setExpanded(True)
                for j in range(top.childCount()):
                    top.child(j).setHidden(False)
                continue
            own_match = query in top.text(0).lower()
            child_match = False
            for j in range(top.childCount()):
                child = top.child(j)
                haystack = f"{child.text(0)} {child.text(1)} {child.toolTip(0)}".lower()
                match = query in haystack
                child.setHidden(not match)
                child_match = child_match or match
            top.setHidden(not (own_match or child_match))
            if is_layer and child_match:
                top.setExpanded(True)

    def _set_tree_expanded(self, expanded: bool) -> None:
        for item in self._tree_layer_items.values():
            item.setExpanded(expanded)

    def _select_tree_item(self, comp: TensorComponent) -> None:
        item = self._tree_items_by_key.get(self._component_key(comp))
        if item is None:
            return
        self._syncing_selection = True
        try:
            parent = item.parent()
            if parent is not None:
                parent.setExpanded(True)
            self.arch_tree.setCurrentItem(item)
            self.arch_tree.scrollToItem(item)
        finally:
            self._syncing_selection = False

    # ================================================================== component inspector / selection

    def _select_component(self, comp: TensorComponent, *, source: str) -> None:
        self._selected_component = comp
        self._show_component(comp)
        if source != "tree":
            self._select_tree_item(comp)
        if source != "graph":
            self.graph.reveal_component(comp)
            self._update_graph_info()

    def _clear_component_selection(self) -> None:
        self._selected_component = None
        self._show_component(None)
        self._syncing_selection = True
        try:
            self.arch_tree.setCurrentItem(None)
        finally:
            self._syncing_selection = False
        self.graph.clear_selection()
        self._update_graph_info()

    def _show_component(self, comp: TensorComponent | None) -> None:
        if comp is None:
            self.inspector_name.setText("No component selected")
            self.inspector_meta.setText(
                "Click a component in the tree or in the 3D graph to inspect its real GGUF tensors, dtypes and provenance."
            )
            self.inspector_prov.setText("")
            self.arch_detail.setText("Click a component to inspect it.")
            self.inspector_table.setRowCount(0)
            return

        loc = f"Layer {comp.layer}" if comp.layer is not None else "Global"
        self.inspector_name.setText(f"{comp.display_label} · {loc}")
        meta_parts = [f"role: {comp.role}", f"layer: {comp.layer if comp.layer is not None else 'global'}",
                      f"MoE: {'yes' if comp.is_moe else 'no'}"]
        if comp.param_count is not None:
            meta_parts.append(f"derived param count: {comp.param_count:,}")
        if comp.hint_dim is not None:
            meta_parts.append(f"dim hint: {comp.hint_dim}")
        if comp.hint_heads is not None:
            meta_parts.append(f"heads: {comp.hint_heads}")
        if comp.hint_kv_heads is not None:
            meta_parts.append(f"KV heads: {comp.hint_kv_heads}")
        self.inspector_meta.setText(" · ".join(meta_parts))

        prov = comp.provenance if isinstance(comp.provenance, dict) else {}
        prov_source = str(prov.get("source") or (comp.evidence or {}).get("source") or "weight tensor")
        prov_detail = str(prov.get("detail") or "")
        ev_note = str((comp.evidence or {}).get("note", ""))
        ev_kind = str((comp.evidence or {}).get("kind", ""))
        prov_lines = [f"Provenance: {prov_source}"]
        if prov_detail:
            prov_lines.append(prov_detail)
        if ev_kind:
            prov_lines.append(f"evidence: {ev_kind}" + (f" — {ev_note}" if ev_note else ""))
        metadata = prov.get("metadata")
        if isinstance(metadata, dict):
            for key in ("classification", "gguf_metadata"):
                if metadata.get(key):
                    prov_lines.append(f"{key.replace('_', ' ')}: {metadata[key]}")
        self.inspector_prov.setText(" · ".join(prov_lines))

        details = list(comp.tensor_details or [])
        if not details:
            for name in comp.tensor_names:
                details.append({
                    "name": name,
                    "shape": list(comp.shapes.get(name, ())),
                    "dtype": "unknown",
                    "quantization": "unknown",
                    "elements": None,
                })
        self.inspector_table.setRowCount(len(details))
        for row, detail in enumerate(details):
            shape = detail.get("shape") or []
            shape_txt = " × ".join(str(x) for x in shape) if shape else "—"
            elements = detail.get("elements")
            elem_txt = f"{int(elements):,}" if isinstance(elements, (int, float)) else "—"
            self._set_table_row(self.inspector_table, row, [
                str(detail.get("name", "—")),
                shape_txt,
                str(detail.get("dtype", "unknown")),
                str(detail.get("quantization", "unknown")),
                elem_txt,
            ])

        lines = [
            f"Component: {comp.display_label}",
            f"Role: {comp.role.replace('_', ' ').title()}",
            f"Layer: {comp.layer if comp.layer is not None else 'global'}",
            f"MoE: {'yes' if comp.is_moe else 'no'}",
        ]
        if comp.param_count is not None:
            lines.append(f"Derived parameters: {comp.param_count:,}")
        if comp.hint_dim:
            lines.append(f"Dimension hint: {comp.hint_dim}")
        if comp.tensor_names:
            lines.append(f"Tensors ({len(comp.tensor_names)}):")
            lines.extend(f"  • {n}" for n in comp.tensor_names[:8])
        lines.append(f"Evidence: {ev_kind or '?'} (source: {prov_source})")
        if ev_note:
            lines.append(f"Note: {ev_note}")
        self.arch_detail.setText("\n".join(lines))

    def _on_graph_node_selected(self, comp: Any) -> None:
        if comp is None:
            self._selected_component = None
            self._show_component(None)
            self._syncing_selection = True
            try:
                self.arch_tree.setCurrentItem(None)
            finally:
                self._syncing_selection = False
            self._update_graph_info()
            return
        self._select_component(comp, source="graph")

    def _on_graph_layer_toggled(self, layer: int, expanded: bool) -> None:
        item = self._tree_layer_items.get(int(layer))
        if item is not None:
            item.setExpanded(bool(expanded))
            if expanded:
                self.arch_tree.scrollToItem(item)
        self._update_graph_info()

    def _reveal_selected_in_graph(self, *, center: bool = False) -> None:
        comp = self._selected_component
        if comp is None:
            return
        self.tabs.setCurrentWidget(self.tab_graph)
        self.graph.reveal_component(comp, center=center)
        self._update_graph_info()

    def _center_selected_layer(self) -> None:
        if self._selected_component is None:
            return
        self.graph.center_selected_layer()
        self._update_graph_info()

    def _toggle_selected_layer(self) -> None:
        comp = self._selected_component
        if comp is None or comp.layer is None:
            return
        self.graph.toggle_layer(int(comp.layer))
        self._update_graph_info()

    def _on_graph_edges_toggled(self, checked: bool) -> None:
        self.graph.set_show_edges(bool(checked))

    def _on_graph_highlight_toggled(self, checked: bool) -> None:
        self.graph.set_highlight_direction(bool(checked))
        self._update_graph_info()

    def _update_graph_info(self) -> None:
        if not hasattr(self, "graph_info"):
            return
        arch = self._architecture
        if arch is None:
            self.graph_info.setText(
                "No 3D scene loaded. Select a library model to build the graph from real GGUF tensors."
            )
            return
        cam = self.graph.camera_state()
        self.graph_info.setText(
            f"{self.graph.lod_summary()} · nodes {self.graph.node_count()} · "
            f"edges {self.graph.edge_count()} · camera yaw {cam['yaw']:.2f} "
            f"pitch {cam['pitch']:.2f} dist {cam['distance']:.0f} · "
            "Drag orbit · Right/Shift-drag pan · Wheel zoom · Click select · Double-click layer expands"
        )

    # ================================================================== layers / graph controls

    def _populate_layer_combos(self, arch_or_entry: Any | None) -> None:
        if arch_or_entry is None:
            block_count = 0
        elif isinstance(arch_or_entry, ArchitectureMetadata):
            layers = sorted({int(c.layer) for c in arch_or_entry.components if c.layer is not None})
            block_count = max(layers) + 1 if layers else (arch_or_entry.block_count or 0)
        else:
            block_count = getattr(arch_or_entry, "block_count", 0) or 0
        for combo in (self.layer_combo, self.graph_layer_combo):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("All layers", -1)
            for i in range(int(block_count)):
                combo.addItem(f"Layer {i}", i)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self.layer_note.setText(f"{block_count} layer(s)" if block_count else "Layer count not available")

    def _layer_window_changed(self, _index: int) -> None:
        data = self.layer_combo.currentData()
        self._set_layer_filter(None if data is None or int(data) < 0 else int(data))

    def _graph_layer_changed(self, _index: int) -> None:
        data = self.graph_layer_combo.currentData()
        self._set_layer_filter(None if data is None or int(data) < 0 else int(data))

    def _set_layer_filter(self, layer: int | None) -> None:
        for combo in (self.layer_combo, self.graph_layer_combo):
            idx = combo.findData(-1 if layer is None else int(layer))
            if idx >= 0 and idx != combo.currentIndex():
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        self.graph.set_layer_filter(layer)
        if layer is None:
            all_layers = [self.layer_combo.itemData(i) for i in range(self.layer_combo.count())]
            count = max([int(x) for x in all_layers if x is not None and int(x) >= 0], default=-1) + 1
            self.layer_note.setText(f"All layers ({count})" if count else "All layers")
        else:
            self.layer_note.setText(f"Layer {layer} only (expanded)")
            item = self._tree_layer_items.get(int(layer))
            if item is not None:
                item.setExpanded(True)
        self._update_graph_info()

    # ================================================================== MoE / capability-dependent tabs

    def _update_moe(self, arch: ArchitectureMetadata | None) -> None:
        self.moe_table.setRowCount(0)
        if arch is None:
            self.moe_structure.setText("MoE structure: no model selected")
            self.moe_status_pill.set("No model", "neutral")
            return
        if arch.is_moe:
            experts = arch.expert_count or 0
            active = arch.expert_used_count or 0
            shared = arch.expert_shared_count
            line = f"MoE detected: {experts or '?'} experts, {active or '?'} active/token"
            if shared:
                line += f", {shared} shared expert(s)"
            line += f" · architecture {arch.arch_label or arch.architecture} · source: GGUF metadata"
            self.moe_structure.setText(line)
            self.moe_status_pill.set("MoE architecture (static)", "info")
            moe_layers = sorted({
                int(c.layer) for c in arch.components
                if c.layer is not None and (c.is_moe or "moe" in c.role)
            })
            if not moe_layers:
                moe_layers = list(arch.tensor_layout.get("moe_layers", []) or [])
            self.moe_table.setRowCount(len(moe_layers))
            for row, layer in enumerate(moe_layers):
                self._set_table_row(self.moe_table, row, [
                    str(layer), str(experts or "—"), str(active or "—"),
                    "— (live routing unsupported)", "— (unsupported)",
                    "GGUF metadata (static)",
                ])
        else:
            line = (
                f"MoE structure: not detected (dense model). Architecture "
                f"{arch.arch_label or arch.architecture or 'unknown'} has "
                f"{arch.block_count or '?'} dense block(s); no router/expert tensors in GGUF."
            )
            self.moe_structure.setText(line)
            self.moe_status_pill.set("Dense (not MoE)", "neutral")

    def _render_capabilities(self) -> None:
        clear_layout(self.cap_grid)
        caps = self._capabilities
        flags = caps.flags if caps else None
        tiles = [
            ("Architecture", bool(flags and flags.architecture_metadata), "GGUF metadata"),
            ("Tensors", bool(flags and flags.tensor_layout), "Tensor layout"),
            ("Token IDs", bool(flags and flags.token_ids), "Token mapping"),
            ("Logprobs", bool(flags and flags.logprobs), "Token logprobs"),
            ("Attention", bool(flags and flags.attention_matrices), "Attention matrices"),
            ("Hidden states", bool(flags and flags.hidden_states), "Activations"),
            ("MoE routing", bool(flags and flags.moe_routing), "Expert routing"),
        ]
        probing = caps is None and self._cap_probing
        for index, (label, ok, tooltip) in enumerate(tiles):
            if probing:
                tile = StatTile(_bool_icon(False), label, "neutral")
                tile.set_loading(True, "Probing backend…")
            else:
                tile = StatTile(_bool_icon(ok), label, "success" if ok else "neutral")
                tile.set_value(
                    "Available" if ok else "Unavailable",
                    tooltip if ok else "Backend does not expose this",
                    tone="success" if ok else "neutral",
                )
                tile.setToolTip(tooltip)
            tile.setMinimumHeight(76)
            tile.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            self.cap_grid.addWidget(tile, index // 4, index % 4)
        self._refresh_tokens_table()

    def _update_capability_dependent_tabs(self) -> None:
        caps = self._capabilities
        flags = caps.flags if caps else None
        arch = self._architecture
        if arch is None:
            att_title = "No model selected"
            att_text = "Select a library model to inspect attention availability."
            act_title = "No model selected"
            act_text = "Select a library model to inspect activation availability."
        elif flags and flags.attention_matrices:
            att_title = "Attention capability reported available"
            att_text = "This backend reports attention matrices; run inference to populate real matrices when streamed."
            act_title = "Hidden states capability reported available"
            act_text = "This backend reports hidden states; run inference to populate real snapshots."
        elif flags and flags.hidden_states:
            att_title = "Attention is not exposed by this backend"
            att_text = (
                "llama.cpp's standard HTTP API does not return attention matrices. "
                "The Attention Lab stays ready for a backend that exposes real attention."
            )
            act_title = "Hidden states capability reported available"
            act_text = "This backend reports hidden states; run inference to populate real snapshots."
        else:
            att_title = "Attention is not exposed by this backend"
            att_text = (
                "llama.cpp's standard HTTP API does not return attention matrices. "
                "The Attention Lab is ready: if you connect a backend that exposes "
                "attention (or enable llama.cpp attention logging), layer/head selection "
                "and a heatmap renderer will display real matrices here."
            )
            act_title = "Activations are not exposed by this backend"
            act_text = (
                "llama.cpp's standard HTTP API does not return hidden states or "
                "intermediate activations. Instrumentation hooks are in place so a "
                "future backend can stream real layer outputs; until then this panel "
                "stays empty rather than showing invented values. Tensor Events shows "
                "real captured weight/tensor payloads from the native probe."
            )
        self.att_empty.set_content("activity", att_title, att_text)
        self.act_empty.set_content("file", act_title, act_text)
        if arch is not None and self._arch_state == "ready":
            self._update_moe(arch)

    # ================================================================== refresh

    def _refresh(self, *, force: bool = False) -> None:
        entries = self._library_entries()
        if not entries and not self._scan_inflight:
            self._ensure_library()
        self._populate_model_combo()
        entry = self._selected_entry
        if self._selected_entry is None and entries:
            entry = entries[0]
        if entry is None:
            self._select_entry(None)
        else:
            self._select_entry(entry, force=force)
        self._refresh_view()

    def _refresh_view(self) -> None:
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
            self.live_state_pill.set("Metrics available", "success")
        else:
            self.live_empty.setVisible(True)
            self.live_state_pill.set("Inference not started", "neutral")
        if self._metrics_history:
            latest = self._metrics_history[-1]
            self.tok_s_label.setText(
                f"tok/s: {fmt_tps(latest.decode_tps)}" if latest.decode_tps is not None else "tok/s: —"
            )

    # ================================================================== events

    def _on_inference_event(self, event: InferenceEvent) -> None:
        etype = event.type
        if etype == "request_started":
            self._current_request_id = event.request_id
            self._start_wall = time.time()
            self.state_pill.set("Generating", "warning")
            self.stream_pill.set("Streaming", "success")
            self.live_state_pill.set("Generating", "warning")
            self.tok_request_label.setText(f"Request: {event.request_id}")
            self.tok_table.setRowCount(0)
            self.tok_note.setText("Streaming tokens…")
            self._tokens.clear()
        elif etype == "stream_event":
            self.state_pill.set("Generating", "warning")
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
            self._record_unavailable(event.request_id)

    def _record_unavailable(self, request_id: str) -> None:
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
        src = "runtime" if moe_ok else (
            "GGUF metadata (static)" if (self._architecture and self._architecture.is_moe) else "unsupported"
        )
        self._set_table_row(self.moe_table, row, [
            "—", str(self._architecture.expert_count or "—") if self._architecture else "—",
            str(self._architecture.expert_used_count or "—") if self._architecture else "—",
            "—", "— (runtime routing unavailable)", src,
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
        if self._tokens:
            self.tok_note.setText(
                f"Showing {min(len(self._tokens), 200)} of {len(self._tokens)} token(s) from request "
                f"{self._current_request_id or '—'}. Token IDs and logprobs appear only when the "
                "backend exposes them; otherwise they remain blank."
            )

    @staticmethod
    def _set_table_row(table: QTableWidget, row: int, values: list[str]) -> None:
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            table.setItem(row, col, item)

    # ================================================================== probe handlers

    def _on_capture_toggled(self, checked: bool) -> None:
        """User opt-in/opt-out for tensor capture (non-blocking)."""
        accepted, message = self.ctx.probe_request_capture(bool(checked))
        if not accepted:
            self.capture_toggle.blockSignals(True)
            self.capture_toggle.setChecked(not checked)
            self.capture_toggle.blockSignals(False)
            self.capture_pill.set("Unavailable", "danger")
            self.ctx.notify(
                f"Capture {'enable' if checked else 'disable'} failed: {message}",
                "error",
            )
            return
        self.capture_toggle.setEnabled(False)
        self.capture_pill.set("Enabling…" if checked else "Disabling…", "warning")

    def _on_probe_capture_finished(self, requested: bool, ok: bool, message: str) -> None:
        """Completion of an async capture toggle."""
        self.capture_toggle.setEnabled(True)
        if ok:
            self.capture_toggle.blockSignals(True)
            self.capture_toggle.setChecked(bool(requested))
            self.capture_toggle.blockSignals(False)
            self.capture_pill.set("Enabled" if requested else "Disabled",
                                  "success" if requested else "neutral")
            return
        self.capture_toggle.blockSignals(True)
        self.capture_toggle.setChecked(not requested)
        self.capture_toggle.blockSignals(False)
        self.capture_pill.set("Enable failed" if requested else "Disable failed", "danger")
        self.ctx.notify(
            f"Capture {'enable' if requested else 'disable'} failed: {message}",
            "error",
        )

    # ------------------------------------------------------------------ probe counters / table

    @staticmethod
    def _payload_label(event: dict) -> str:
        status = str(event.get("payload_status", "") or "").lower()
        if status == "complete":
            return "Complete"
        if status == "partial":
            return "Partial (truncated)"
        if status == "metadata_only":
            return "Metadata only"
        if status == "failed":
            return "Mismatch/failed"
        return "—"

    def _update_probe_tiles(self) -> None:
        c = self._probe_counters
        received = int(c.get("events_received", 0) or 0)
        dropped = int(c.get("events_dropped", 0) or 0)
        self.probe_ev_received.set_value(str(received), "live tensor events")
        self.probe_ev_cpu.set_value(str(int(c.get("cpu_events", 0) or 0)), "CPU backend")
        self.probe_ev_cuda.set_value(str(int(c.get("cuda_events", 0) or 0)), "CUDA backend")
        self.probe_ev_bytes.set_value(
            f"{int(c.get('bytes_received', 0) or 0):,}", "captured payload bytes"
        )
        self.probe_ev_dropped.set_value(
            str(dropped), "dropped / rate-limited (native)"
        )

    def _reset_probe_ui(self) -> None:
        """Clear per-session UI buffers when a new probe session starts."""
        self._probe_events.clear()
        self._probe_counters = {
            "events_received": 0,
            "cpu_events": 0,
            "cuda_events": 0,
            "bytes_received": 0,
            "events_dropped": 0,
            "events_generated": 0,
            "events_sent": 0,
        }
        self._probe_events_dirty = False
        self._probe_events_timer.stop()
        self.events_table.setRowCount(0)
        self.events_empty.setVisible(True)
        self._update_probe_tiles()

    def _on_probe_counters_updated(self, counters: dict) -> None:
        if not isinstance(counters, dict):
            return
        c = self._probe_counters
        for key in ("events_received", "cpu_events", "cuda_events",
                    "bytes_received", "events_dropped", "events_generated",
                    "events_sent"):
            if key in counters:
                try:
                    value = int(counters.get(key) or 0)
                except (TypeError, ValueError):
                    continue
                c[key] = max(int(c.get(key, 0) or 0), value)
        self._update_probe_tiles()

    def _flush_probe_events_table(self) -> None:
        """Coalesced table repaint (at most once per timer interval)."""
        if not self._probe_events_dirty:
            return
        self._probe_events_dirty = False
        events = self._probe_events
        shown = events[:100]
        self.events_table.setRowCount(len(shown))
        for row, e in enumerate(shown):
            ts = e.get("timestamp_s")
            time_str = time.strftime("%H:%M:%S", time.localtime(ts)) if ts else "—"
            total_bytes = e.get("total_bytes")
            size_text = f"{int(e.get('capture_size', 0) or 0):,}"
            payload = self._payload_label(e)
            self._set_table_row(self.events_table, row, [
                time_str,
                str(e.get("name", "—")),
                str(e.get("op", "—")),
                str(e.get("type_name", "—")),
                str(e.get("backend", "—")),
                f"{int(e.get('nelements', 0) or 0):,}",
                size_text,
                payload,
                str(e.get("layer_index", "—")),
            ])
            payload_item = self.events_table.item(row, 7)
            if payload_item is not None:
                tip = f"captured {int(e.get('payload_bytes', 0) or 0):,} bytes"
                if total_bytes:
                    tip += f" of ~{int(total_bytes):,} expected"
                tip += f" (status: {e.get('payload_status', 'unknown')})"
                payload_item.setToolTip(tip)
        self.events_empty.setVisible(len(events) == 0)
        counts: dict[str, int] = {}
        for e in events:
            key = str(e.get("payload_status", "unknown") or "unknown")
            counts[key] = counts.get(key, 0) + 1
        summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"
        self.events_note.setText(
            f"Showing most recent {len(shown)} of up to {len(events)} buffered events "
            f"(cap {self._probe_max_events}, newest first). Payload status in buffer: "
            f"{summary}. Capture must be explicitly enabled before events appear."
        )

    def _update_events_empty(self) -> None:
        state = self._probe_state
        if self._probe_events:
            return
        if state in (CAPTURE_ENABLED, CAPTURING_TENSORS):
            self.events_empty.set_content(
                "activity", "Capture enabled — no tensor events yet",
                "Run inference through the proxy-backed llama-server; real GGML tensor "
                "payloads matching your capture settings will appear here.",
            )
        elif state == CAPTURE_DISABLED:
            self.events_empty.set_content(
                "activity", "Tensor capture is off",
                "The probe is connected with capture disabled (0 events by design). "
                "Enable 'Capture tensors' above, then run inference.",
            )
        elif state in (PROBE_NOT_FOUND, PROBE_INITIALIZING, PROXY_LOADED,
                       PROBE_READY, IPC_CONNECTING, IPC_CONNECTED, HANDSHAKE_COMPLETED,
                       CAPTURE_ENABLING):
            self.events_empty.set_content(
                "activity", "Probe not ready for capture yet",
                "The native Locano Probe is not connected/capturing yet. Start a "
                "proxy-backed llama-server from Server Manager, then enable capture.",
            )
        else:
            self.events_empty.set_content(
                "activity", "No tensor events captured yet",
                "Enable tensor capture and run inference through a proxy-backed "
                "llama-server to see real tensor events here.",
            )

    def _apply_probe_status(self, status: Any) -> None:
        if not isinstance(status, dict):
            return
        state = status.get("state_name") or status.get("state")
        if isinstance(state, str) and state:
            self._on_probe_state_changed(state)

    def _on_probe_state_changed(self, state: str) -> None:
        self._probe_state = state
        if state == PROXY_LOADED:
            self._reset_probe_ui()
        tone = "neutral"
        label = f"Probe: {state.title().replace('_', ' ')}"
        if state == PROBE_NOT_FOUND:
            tone, label = "neutral", "Probe: not found"
        elif state in (PROXY_LOADED, PROBE_INITIALIZING):
            tone, label = "warning", f"Probe: {state.title().replace('_', ' ')}"
        elif state == PROBE_READY:
            tone, label = "warning", "Probe: native ready (no IPC yet)"
        elif state in (IPC_CONNECTING, IPC_CONNECTED):
            tone, label = "warning", f"Probe: {state.title().replace('_', ' ')}"
        elif state == HANDSHAKE_COMPLETED:
            tone, label = "success", "Probe: handshake complete"
        elif state == CAPTURE_DISABLED:
            tone, label = "success", "Probe: connected (capture off)"
        elif state == CAPTURE_ENABLING:
            tone, label = "warning", "Probe: enabling capture"
        elif state == CAPTURE_ENABLED:
            tone, label = "success", "Probe: capture enabled"
        elif state == CAPTURING_TENSORS:
            tone, label = "success", "Probe: capturing tensors"
        self.probe_state_pill.set(label, tone)

        if state == CAPTURE_DISABLED:
            self.capture_toggle.blockSignals(True)
            self.capture_toggle.setChecked(False)
            self.capture_toggle.blockSignals(False)
            self.capture_pill.set("Disabled", "neutral")
        elif state in (CAPTURE_ENABLED, CAPTURING_TENSORS):
            self.capture_toggle.blockSignals(True)
            self.capture_toggle.setChecked(True)
            self.capture_toggle.blockSignals(False)
            self.capture_pill.set("Enabled", "success")
        elif state == CAPTURE_ENABLING:
            self.capture_pill.set("Enabling…", "warning")
        elif state in (PROBE_NOT_FOUND, PROXY_LOADED, PROBE_INITIALIZING,
                       PROBE_READY, IPC_CONNECTING, IPC_CONNECTED):
            self.capture_toggle.blockSignals(True)
            self.capture_toggle.setChecked(False)
            self.capture_toggle.blockSignals(False)
            self.capture_pill.set("Unavailable", "neutral")
        self._update_events_empty()

    def _on_probe_log_message(self, message: dict) -> None:
        comp = message.get("component", "probe")
        detail = message.get("detail", "")
        if comp == "tensor_event" and "failure" in message.get("message", "").lower():
            log.warning("Probe tensor event: %s", detail)
        else:
            log.debug("Probe [%s] %s: %s", comp, message.get("operation", ""), detail)

    def _on_probe_diagnostics(self, diagnostics: dict) -> None:
        self.capture_pill.set("Diagnostics received", "info")
        log.info("Probe diagnostics: state=%s pid=%s",
                 diagnostics.get("state_name"), diagnostics.get("pid"))

    def _on_probe_capture_status(self, status: dict) -> None:
        enabled = bool(status.get("capture_enabled"))
        self.capture_pill.set("Enabled" if enabled else "Disabled",
                              "success" if enabled else "neutral")
        self.capture_toggle.blockSignals(True)
        self.capture_toggle.setChecked(enabled)
        self.capture_toggle.blockSignals(False)
        c = self._probe_counters
        for key in ("events_generated", "events_sent", "events_dropped"):
            if key in status:
                try:
                    c[key] = max(int(c.get(key, 0) or 0), int(status.get(key) or 0))
                except (TypeError, ValueError):
                    pass
        self._update_probe_tiles()
        log.info("Probe capture status: enabled=%s generated=%d sent=%d dropped=%d",
                 enabled, status.get("events_generated"), status.get("events_sent"),
                 status.get("events_dropped"))

    def _on_probe_tensor_event(self, event: dict) -> None:
        self._probe_events.insert(0, event)
        if len(self._probe_events) > self._probe_max_events:
            self._probe_events = self._probe_events[:self._probe_max_events]

        c = self._probe_counters
        c["events_received"] = int(c.get("events_received", 0) or 0) + 1
        backend = str(event.get("backend", "") or "").upper()
        if backend == "CPU":
            c["cpu_events"] = int(c.get("cpu_events", 0) or 0) + 1
        elif backend.startswith("CUDA"):
            c["cuda_events"] = int(c.get("cuda_events", 0) or 0) + 1
        c["bytes_received"] = int(c.get("bytes_received", 0) or 0) + int(
            event.get("capture_size", 0) or 0
        )
        self._update_probe_tiles()
        self.events_empty.setVisible(False)

        self._probe_events_dirty = True
        if not self._probe_events_timer.isActive():
            self._probe_events_timer.start()

    def _on_probe_error(self, component: str, message: str) -> None:
        log.error("Probe error [%s]: %s", component, message)
        self.ctx.notify(f"Probe error ({component}): {message}", "error")

    def _on_probe_disconnected(self, reason: str) -> None:
        log.warning("Probe disconnected: %s", reason)
        self.probe_state_pill.set("Probe: disconnected", "neutral")
        self.capture_toggle.setEnabled(True)
        self.capture_toggle.blockSignals(True)
        self.capture_toggle.setChecked(False)
        self.capture_toggle.blockSignals(False)
        self.capture_pill.set("Disabled", "neutral")
        self.ctx.notify(f"Probe disconnected: {reason}", "warning")

    # ================================================================== lifecycle

    def _on_model_loaded(self, entry: Any) -> None:
        self._populate_model_combo()
        if entry is not None:
            try:
                found = self.ctx.find_entry(entry.path_key) or entry
            except Exception:  # noqa: BLE001
                found = entry
            self._select_entry(found, force=False)
        self._refresh_view()

    def _on_model_unloaded(self) -> None:
        # Architecture inspection is independent of llama-server: keep the
        # selected library model (and its GGUF-derived graph) visible.
        self.state_pill.set("Idle", "neutral")
        self.stream_pill.set("No active request", "neutral")
        self.live_state_pill.set("Inference not started", "neutral")
        self._metrics_history.clear()
        self._tokens.clear()
        self.tok_table.setRowCount(0)
        self.tok_request_label.setText("Request: —")
        self.tok_note.setText(
            "No tokens yet — run inference to inspect streamed tokens. Token IDs and "
            "logprobs appear only when the backend exposes them (/tokenize and "
            "logprobs-enabled streaming). Otherwise they remain blank."
        )
        self.att_table.setRowCount(0)
        self.act_table.setRowCount(0)
        if self._architecture is not None and self._architecture.is_moe:
            self._update_moe(self._architecture)
        else:
            self.moe_table.setRowCount(0)
        self.live_empty.setVisible(True)
        self.tok_s_label.setText("tok/s: —")
        if self._selected_entry is not None:
            try:
                info = self._selected_entry.to_gguf_info()
            except Exception:  # noqa: BLE001
                info = None
            self._refresh_capabilities_async(self._selected_entry, info)
        self.refresh_view_schedule()

    def refresh_view_schedule(self) -> None:
        if not self._paint_timer.isActive():
            self._paint_timer.start()

    def on_show(self, payload: Any = None) -> None:
        # Non-blocking: library scan / architecture load / capability probe all
        # run off the UI thread; cached architecture is shown immediately.
        if self._selected_entry is None:
            self._refresh(force=False)
        else:
            self._populate_model_combo()
            if self._arch_state == "ready":
                try:
                    info = self._selected_entry.to_gguf_info()
                except Exception:  # noqa: BLE001
                    info = None
                self._refresh_capabilities_async(self._selected_entry, info)
        self._refresh_view()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        self.graph.update()
        self.live_chart.update()
