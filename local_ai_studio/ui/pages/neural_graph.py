"""Neural Studio 3D Neural Graph: real, interactive software-rendered 3D graph.

The scene is built from the model's real GGUF-derived
:class:`~neural.types.ArchitectureMetadata`:

* Overview LOD: global components (embedding / final norm / LM head) plus one
  3D block per transformer layer (layers are placed on a vertical helix so depth
  and order are meaningful, and 28+ layers stay readable).
* Expanded layer LOD: clicking a layer (or selecting it in Architecture Explorer)
  swaps its block for its real tensor components arranged around the layer.
* Tensor LOD: selecting a component reveals its actual GGUF tensors (name,
  shape, dtype/quantization) as small satellite nodes.

Rendering is a custom perspective projection with depth sorting, face lighting,
back-face culling and depth cueing via ``QPainter`` (no GPU/OpenGL dependency).
Interaction: drag to orbit, right/middle drag (or Shift+drag) to pan, wheel to
zoom, click to select, double-click a layer to expand/collapse, hover tooltip.
BFS over the structural edges highlights upstream/downstream nodes. No fake
particles, firing animations or invented telemetry are drawn.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..theme import active_palette
from ...neural.types import ArchitectureMetadata, TensorComponent

Vec3 = tuple[float, float, float]

_NODE_KIND_SIZE = {
    "layer": 30.0,
    "component": 24.0,
    "tensor": 13.0,
    "global": 28.0,
}

# Canonical component order within a layer (matches ArchitectureBuilder roles).
_ROLE_ORDER = [
    "embedding", "output_norm", "output", "position",
    "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
    "attn_q_norm", "attn_k_norm", "post_attn_norm",
    "ffn_norm", "ffn_gate", "ffn_up", "ffn_down",
    "moe_router", "moe_expert_ffn", "ssm", "other",
]
_ROLE_RANK = {role: index for index, role in enumerate(_ROLE_ORDER)}

_ROLE_COLORS = {
    "layer": "accent",
    "global": "accent",
    "embedding": "accent",
    "output": "accent",
    "output_norm": "success",
    "position": "text3",
    "attn_q": "info", "attn_k": "info", "attn_v": "info",
    "attn_output": "info", "attn_norm": "warning",
    "attn_q_norm": "warning", "attn_k_norm": "warning",
    "post_attn_norm": "warning",
    "ffn_norm": "warning", "ffn_gate": "warning", "ffn_up": "warning",
    "ffn_down": "warning",
    "moe_router": "danger", "moe_expert_ffn": "danger",
    "ssm": "text3", "other": "text3",
    "tensor": "success",
}

_SHORT_LABELS = {
    "embedding": "Embed", "output": "LM Head", "output_norm": "Final Norm",
    "position": "Pos Emb", "attn_norm": "Attn Norm", "attn_q": "Q",
    "attn_k": "K", "attn_v": "V", "attn_output": "Attn Out",
    "attn_q_norm": "Q Norm", "attn_k_norm": "K Norm",
    "post_attn_norm": "Post Norm", "ffn_norm": "FFN Norm",
    "ffn_gate": "Gate", "ffn_up": "Up", "ffn_down": "Down",
    "moe_router": "Router", "moe_expert_ffn": "Experts",
    "ssm": "SSM", "other": "Other", "layer": "Layer",
}

_CUBE_VERTS = [
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
]
# (indices, outward normal)
_CUBE_FACES = [
    ((0, 3, 2, 1), (0, 0, -1)),
    ((4, 5, 6, 7), (0, 0, 1)),
    ((0, 1, 5, 4), (0, -1, 0)),
    ((3, 7, 6, 2), (0, 1, 0)),
    ((0, 4, 7, 3), (-1, 0, 0)),
    ((1, 2, 6, 5), (1, 0, 0)),
]


def _norm(v: Vec3) -> Vec3:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length <= 1e-9:
        return (0.0, 0.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _add(a: Vec3, b: Vec3, s: float = 1.0) -> Vec3:
    return (a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s)


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _format_count(value: int | None) -> str:
    if value is None:
        return "—"
    if value >= 1_000_000_000:
        return f"{value / 1e9:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1e6:.1f}M"
    if value >= 1_000:
        return f"{value / 1e3:.1f}K"
    return str(value)


@dataclass
class _SceneNode:
    key: tuple[Any, ...]
    kind: str  # "layer" | "component" | "tensor"
    label: str
    sublabel: str
    position: Vec3
    size: float
    role: str
    layer: int | None = None
    component: TensorComponent | None = None
    tensor: dict[str, Any] | None = None
    provenance: str = ""
    element_count: int | None = None

    def short_label(self) -> str:
        if self.kind == "layer":
            return f"L{self.layer}"
        if self.kind == "tensor":
            return str(self.tensor.get("name", "tensor")).split(".")[0] if self.tensor else "T"
        return _SHORT_LABELS.get(self.role, self.label)


@dataclass
class _Projected:
    node: _SceneNode
    screen: tuple[float, float, float]  # sx, sy, view depth
    corners: list[tuple[float, float, float]]
    bbox: tuple[float, float, float, float]  # left, top, right, bottom
    scale: float


@dataclass
class _Options:
    layer_filter: int | None = None
    expanded_layers: set[int] = field(default_factory=set)
    show_edges: bool = True
    highlight_direction: bool = False


class ArchitectureGraph(QWidget):
    """Interactive perspective 3D architecture graph (software rendered)."""

    node_selected = Signal(object)  # TensorComponent | None
    layer_toggled = Signal(int, bool)  # layer, expanded
    camera_changed = Signal()

    FOV_DEG = 42.0
    NEAR_PLANE = 8.0
    MIN_DISTANCE = 70.0
    MAX_DISTANCE = 6000.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(260)
        self.setMinimumWidth(260)

        self._architecture: ArchitectureMetadata | None = None
        self._nodes: list[_SceneNode] = []
        self._nodes_by_key: dict[tuple[Any, ...], _SceneNode] = {}
        self._edges: list[tuple[tuple[Any, ...], tuple[Any, ...]]] = []
        self._selected: TensorComponent | None = None
        self._selected_key: tuple[Any, ...] | None = None
        self._hover_key: tuple[Any, ...] | None = None
        self._hover_pos: QPointF | None = None

        self._options = _Options()
        self._placeholder_title = "No 3D scene available"
        self._placeholder_text = (
            "Select a model in Neural Studio to build the 3D architecture graph from its GGUF tensors."
        )

        # Camera state (orbit around target).
        self._yaw = 0.62
        self._pitch = 0.28
        self._distance = 900.0
        self._target: Vec3 = (0.0, 0.0, 0.0)
        self._default_yaw = 0.62
        self._default_pitch = 0.28

        # Interaction state.
        self._press_pos: QPointF | None = None
        self._last_pos: QPointF | None = None
        self._press_hit_key: tuple[Any, ...] | None = None
        self._drag_mode: str = ""  # "" | "orbit" | "pan"
        self._drag_moved = False

        # Cached frame for hit-testing / hover.
        self._frame: list[_Projected] = []
        self._frame_basis: tuple[Any, ...] | None = None
        self._frame_size: tuple[int, int] = (0, 0)
        self._frame_dirty = True

        # Perf / diagnostics.
        self.rebuild_ms = 0.0
        self.paint_ms = 0.0
        self.last_face_count = 0
        self.last_edge_count = 0

    # ================================================================== public API

    def set_placeholder(self, title: str, text: str) -> None:
        """Set the message shown when no architecture scene is loaded."""
        self._placeholder_title = title
        self._placeholder_text = text
        self.update()

    def architecture(self) -> ArchitectureMetadata | None:
        return self._architecture

    def set_architecture(self, arch: ArchitectureMetadata | None) -> None:
        """Replace the scene source and auto-fit the camera on a new model."""
        changed = arch is not self._architecture
        self._architecture = arch
        self._selected = None
        self._selected_key = None
        self._hover_key = None
        self._options.expanded_layers.clear()
        self._options.layer_filter = None
        self._rebuild()
        if changed:
            self.fit_to_view(reset_angles=True)
        self.update()

    def set_layer_window(self, layer_min: int, layer_max: int) -> None:
        """Backward-compatible layer window helper (single layer isolates it)."""
        layers = self.available_layers()
        if not layers:
            self.set_layer_filter(None)
            return
        if layer_min <= 0 and layer_max >= layers[-1]:
            self.set_layer_filter(None)
        elif layer_min == layer_max and layer_min in layers:
            self.set_layer_filter(layer_min)
        else:
            wanted = set(range(layer_min, layer_max + 1))
            self.set_layer_filter(layers[0] if len(wanted) == 1 else None)

    # ---- selection / LOD control -----------------------------------------

    def select_component(self, component: TensorComponent | None, *, emit: bool = False) -> None:
        self._selected = component
        self._selected_key = self._component_key(component) if component is not None else None
        if component is not None and component.layer is not None:
            self._options.expanded_layers.add(int(component.layer))
        self._rebuild()
        self.update()
        if emit:
            self.node_selected.emit(component)

    def clear_selection(self) -> None:
        if self._selected is None:
            return
        self._selected = None
        self._selected_key = None
        self._rebuild()
        self.node_selected.emit(None)
        self.update()

    def reveal_component(self, component: TensorComponent | None, *, center: bool = False) -> None:
        """Select a component from outside the graph, expanding its layer."""
        if component is None:
            return
        if component.layer is not None:
            if self._options.layer_filter is not None and self._options.layer_filter != component.layer:
                self._options.layer_filter = None
            if component.layer in self.available_layers():
                self._options.expanded_layers.add(int(component.layer))
        self._selected = component
        self._selected_key = self._component_key(component)
        self._rebuild()
        if center:
            self.center_selected_layer()
        self.update()

    def selected_component(self) -> TensorComponent | None:
        return self._selected

    def selected_key(self) -> tuple[Any, ...] | None:
        return self._selected_key

    def expand_layer(self, layer: int) -> None:
        if layer not in self.available_layers():
            return
        if layer not in self._options.expanded_layers:
            self._options.expanded_layers.add(int(layer))
            self._rebuild()
            self.update()
            self.layer_toggled.emit(int(layer), True)

    def collapse_layer(self, layer: int) -> None:
        if layer in self._options.expanded_layers:
            self._options.expanded_layers.discard(int(layer))
            if self._selected is not None and self._selected.layer == layer:
                self._selected = None
                self._selected_key = None
            self._rebuild()
            self.update()
            self.layer_toggled.emit(int(layer), False)

    def toggle_layer(self, layer: int) -> None:
        if layer in self._options.expanded_layers:
            self.collapse_layer(layer)
        else:
            self.expand_layer(layer)

    def is_layer_expanded(self, layer: int) -> bool:
        return int(layer) in self._options.expanded_layers

    def set_layer_expanded(self, layer: int, expanded: bool) -> None:
        if expanded:
            self.expand_layer(layer)
        else:
            self.collapse_layer(layer)

    def set_expanded_layers(self, layers: Any) -> None:
        wanted = {int(x) for x in layers} & set(self.available_layers())
        if wanted != self._options.expanded_layers:
            self._options.expanded_layers = wanted
            self._rebuild()
            self.update()

    def expanded_layers(self) -> set[int]:
        return set(self._options.expanded_layers)

    def set_layer_filter(self, layer: int | None) -> None:
        """Isolate a single layer (expanded) or show all layers (``None``)."""
        if layer is not None and layer not in self.available_layers():
            layer = None
        if layer == self._options.layer_filter:
            return
        self._options.layer_filter = layer
        if layer is not None and self._selected is not None and self._selected.layer != layer:
            self._selected = None
            self._selected_key = None
        self._rebuild()
        self.update()

    def layer_filter(self) -> int | None:
        return self._options.layer_filter

    def set_show_edges(self, show: bool) -> None:
        show = bool(show)
        if show != self._options.show_edges:
            self._options.show_edges = show
            self.update()

    def show_edges(self) -> bool:
        return self._options.show_edges

    def set_highlight_direction(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled != self._options.highlight_direction:
            self._options.highlight_direction = enabled
            self.update()

    def highlight_direction(self) -> bool:
        return self._options.highlight_direction

    # ---- camera ------------------------------------------------------------

    def camera_state(self) -> dict[str, Any]:
        return {
            "yaw": self._yaw, "pitch": self._pitch, "distance": self._distance,
            "target": self._target,
        }

    def set_camera(
        self,
        *,
        yaw: float | None = None,
        pitch: float | None = None,
        distance: float | None = None,
        target: Vec3 | None = None,
    ) -> None:
        if yaw is not None:
            self._yaw = float(yaw)
        if pitch is not None:
            self._pitch = _clamp(float(pitch), -1.45, 1.45)
        if distance is not None:
            self._distance = _clamp(float(distance), self.MIN_DISTANCE, self.MAX_DISTANCE)
        if target is not None:
            self._target = (float(target[0]), float(target[1]), float(target[2]))
        self._mark_camera_changed()

    def reset_camera(self) -> None:
        """Return to the fitted default framing (fit + default orbit angles)."""
        self._yaw = self._default_yaw
        self._pitch = self._default_pitch
        self.fit_to_view(reset_angles=False)
        self._mark_camera_changed()

    def fit_to_view(self, *, reset_angles: bool = False) -> None:
        if reset_angles:
            self._yaw = self._default_yaw
            self._pitch = self._default_pitch
        if not self._nodes:
            self._target = (0.0, 0.0, 0.0)
            self._distance = 900.0
            self._mark_camera_changed()
            return
        xs = [n.position[0] for n in self._nodes]
        ys = [n.position[1] for n in self._nodes]
        zs = [n.position[2] for n in self._nodes]
        center = (
            (min(xs) + max(xs)) / 2.0,
            (min(ys) + max(ys)) / 2.0,
            (min(zs) + max(zs)) / 2.0,
        )
        radius = 0.0
        for n in self._nodes:
            dx = n.position[0] - center[0]
            dy = n.position[1] - center[1]
            dz = n.position[2] - center[2]
            radius = max(radius, math.sqrt(dx * dx + dy * dy + dz * dz) + n.size * 0.8)
        radius = max(radius, 40.0)
        w = max(240, self.width())
        h = max(200, self.height())
        aspect = w / float(h)
        half_v = math.radians(self.FOV_DEG) * 0.5
        tan_v = math.tan(half_v)
        tan_h = tan_v * aspect
        distance = radius / min(tan_v, tan_h) * 1.12
        self._target = center
        self._distance = _clamp(distance, self.MIN_DISTANCE, self.MAX_DISTANCE)
        self._mark_camera_changed()

    def center_selected_layer(self) -> None:
        layer = None
        if self._selected is not None:
            layer = self._selected.layer
        elif self._hover_key and self._nodes_by_key.get(self._hover_key) is not None:
            node = self._nodes_by_key[self._hover_key]
            layer = node.layer
        if layer is None:
            return
        node = self._nodes_by_key.get(("layer", int(layer)))
        if node is not None:
            self._target = node.position
            self._distance = _clamp(min(self._distance, 460.0), self.MIN_DISTANCE, 900.0)
        else:
            # Expanded layer: center the cluster (mean of component positions).
            pts = [n.position for n in self._nodes if n.layer == layer and n.kind == "component"]
            if not pts:
                return
            self._target = (
                sum(p[0] for p in pts) / len(pts),
                sum(p[1] for p in pts) / len(pts),
                sum(p[2] for p in pts) / len(pts),
            )
            self._distance = _clamp(min(self._distance, 300.0), self.MIN_DISTANCE, 700.0)
        self._mark_camera_changed()

    def center_layer(self, layer: int) -> None:
        """Center the camera target on a layer block or its expanded cluster."""
        layer = int(layer)
        node = self._nodes_by_key.get(("layer", layer))
        if node is not None:
            self._target = node.position
        else:
            pts = [n.position for n in self._nodes if n.layer == layer and n.kind == "component"]
            if not pts:
                center = self._helix_position(layer)
                self._target = center
            else:
                self._target = (
                    sum(p[0] for p in pts) / len(pts),
                    sum(p[1] for p in pts) / len(pts),
                    sum(p[2] for p in pts) / len(pts),
                )
        self._distance = _clamp(min(self._distance, 420.0), self.MIN_DISTANCE, 420.0)
        self._mark_camera_changed()

    def center_on_component(self, component: TensorComponent) -> None:
        if component.layer is None:
            return
        self._selected = component
        self._selected_key = self._component_key(component)
        self._rebuild()
        self.center_selected_layer()
        self.update()

    def _mark_camera_changed(self) -> None:
        self._frame_dirty = True
        self.update()
        self.camera_changed.emit()

    # ---- scene queries -----------------------------------------------------

    def available_layers(self) -> list[int]:
        arch = self._architecture
        if arch is None:
            return []
        return sorted({int(c.layer) for c in arch.components if c.layer is not None})

    def node_count(self) -> int:
        return len(self._nodes)

    def edge_count(self) -> int:
        return len(self._edges)

    def layer_center(self, layer: int) -> Vec3 | None:
        node = self._nodes_by_key.get(("layer", int(layer)))
        if node is not None:
            return node.position
        return self._helix_position(layer)

    def lod(self) -> str:
        if self._selected is not None and any(n.kind == "tensor" for n in self._nodes):
            return "tensor details"
        if any(n.kind == "component" for n in self._nodes):
            return "expanded layer components"
        return "overview (model + layer blocks)"

    def lod_summary(self) -> str:
        layers = self.available_layers()
        expanded = sorted(self._options.expanded_layers & set(layers))
        parts = [f"LOD: {self.lod()}"]
        if self._options.layer_filter is not None:
            parts.append(f"filter: layer {self._options.layer_filter}")
        if expanded:
            shown = ", ".join(str(x) for x in expanded[:6]) + ("…" if len(expanded) > 6 else "")
            parts.append(f"expanded: {shown}")
        if self._selected is not None:
            loc = f"L{self._selected.layer}" if self._selected.layer is not None else "global"
            parts.append(f"selected: {self._selected.display_label} ({loc})")
        return " · ".join(parts)

    def node_at(self, pos: QPointF | QPoint) -> TensorComponent | None:
        node = self._node_entry_at(pos)
        if node is None:
            return None
        if node.kind == "component":
            return node.component
        if node.kind == "tensor" and node.layer is not None:
            # Resolve parent component by tensor membership.
            for comp in (self._architecture.components if self._architecture else []):
                if comp.layer == node.layer and any(
                    d.get("name") == (node.tensor or {}).get("name") for d in comp.tensor_details
                ):
                    return comp
        return None

    def node_info_at(self, pos: QPointF | QPoint) -> dict[str, Any] | None:
        node = self._node_entry_at(pos)
        if node is None:
            return None
        return self._node_info(node)

    def hovered_key(self) -> tuple[Any, ...] | None:
        return self._hover_key

    def project_point(self, point: Vec3) -> tuple[float, float, float] | None:
        """Project a world-space point to widget coordinates + view depth."""
        basis = self._basis()
        result = self._project(point, basis)
        if result is None:
            return None
        sx = result[0]
        sy = result[1]
        depth = result[2]
        return (sx, sy, depth)

    def screen_rect_for_key(self, key: tuple[Any, ...]) -> tuple[float, float, float, float] | None:
        self._ensure_frame()
        for item in self._frame:
            if item.node.key == key:
                return item.bbox
        return None

    # ================================================================== scene building

    @staticmethod
    def _component_key(component: TensorComponent) -> tuple[Any, ...]:
        return ("node", component.role, component.layer)

    def _helix_position(self, layer: int) -> Vec3:
        layers = self.available_layers()
        if not layers:
            return (0.0, 0.0, 0.0)
        n = len(layers)
        index = layers.index(layer) if layer in layers else 0
        spacing_y = 46.0 if n > 10 else (54.0 if n > 4 else 60.0)
        radius = 108.0 if n > 4 else 72.0
        theta = index * 1.02 + 0.4
        y = (index - (n - 1) / 2.0) * spacing_y
        return (math.cos(theta) * radius, y, math.sin(theta) * radius)

    def _layer_theta(self, layer: int) -> float:
        layers = self.available_layers()
        if layer not in layers:
            return 0.0
        return layers.index(layer) * 1.02 + 0.4

    def _rebuild(self) -> None:
        started = time.perf_counter()
        self._nodes = []
        self._nodes_by_key = {}
        self._edges = []
        arch = self._architecture
        self._frame_dirty = True
        if arch is None:
            self.rebuild_ms = (time.perf_counter() - started) * 1000.0
            return

        comps = list(arch.components or [])
        layers = self.available_layers()
        self._options.expanded_layers &= set(layers)
        if self._options.layer_filter is not None and self._options.layer_filter not in layers:
            self._options.layer_filter = None

        # ---- global components ------------------------------------------------
        global_comps = [c for c in comps if c.layer is None]
        top_y = ((len(layers) - 1) / 2.0) * (46.0 if len(layers) > 10 else 54.0) if layers else 0.0
        bottom_y = -top_y if layers else 0.0
        global_positions: dict[str, Vec3] = {
            "embedding": (0.0, bottom_y - 78.0, 0.0),
            "position": (0.0, bottom_y - 128.0, 0.0),
            "output_norm": (0.0, top_y + 78.0, 0.0),
            "output": (0.0, top_y + 132.0, 0.0),
        }
        for c in global_comps:
            pos = global_positions.get(c.role, (0.0, 0.0, 0.0))
            self._add_node(self._make_component_node(c, pos, size=28.0, kind="global"))

        # ---- layer clusters / blocks -----------------------------------------
        filter_layer = self._options.layer_filter
        for layer in layers:
            if filter_layer is not None and layer != filter_layer:
                continue
            center = self._helix_position(layer)
            expanded = layer in self._options.expanded_layers or filter_layer == layer
            layer_comps = sorted(
                [c for c in comps if c.layer == layer],
                key=lambda c: (_ROLE_RANK.get(c.role, 99), c.role),
            )
            if expanded:
                theta = self._layer_theta(layer)
                radial = (math.cos(theta), 0.0, math.sin(theta))
                vertical = (0.0, 1.0, 0.0)
                count = max(1, len(layer_comps))
                cols = 3 if count > 4 else (2 if count > 1 else 1)
                rows = int(math.ceil(count / float(cols)))
                spacing_u = 50.0
                spacing_v = 36.0
                for index, comp in enumerate(layer_comps):
                    col = index % cols
                    row = index // cols
                    offset_u = (col - (cols - 1) / 2.0) * spacing_u
                    offset_v = ((rows - 1) / 2.0 - row) * spacing_v
                    pos = _add(_add(center, radial, offset_u), vertical, offset_v)
                    self._add_node(self._make_component_node(comp, pos, size=23.0, kind="component"))
            else:
                params = sum(c.param_count or 0 for c in layer_comps)
                block = _SceneNode(
                    key=("layer", layer),
                    kind="layer",
                    label=f"Layer {layer}",
                    sublabel=f"{len(layer_comps)} components · {_format_count(params)} params",
                    position=center,
                    size=_NODE_KIND_SIZE["layer"],
                    role="layer",
                    layer=layer,
                    provenance="GGUF tensor descriptors grouped by blk.<layer>.*",
                    element_count=params or None,
                )
                self._add_node(block)

        # ---- tensor satellites for the selected component only ---------------
        if self._selected is not None:
            comp_node = self._nodes_by_key.get(self._selected_key or self._component_key(self._selected))
            if comp_node is not None and comp_node.kind == "component":
                details = self._selected.tensor_details or [
                    {"name": name, "shape": list(self._selected.shapes.get(name, ()))}
                    for name in self._selected.tensor_names
                ]
                layer = self._selected.layer
                theta = self._layer_theta(layer) if layer is not None else 0.0
                radial = (math.cos(theta), 0.0, math.sin(theta))
                tangent = (-math.sin(theta), 0.0, math.cos(theta))
                count = max(1, len(details))
                for index, detail in enumerate(details[:12]):
                    angle = (2.0 * math.pi * index / count) + 0.6
                    pos = _add(
                        _add(comp_node.position, radial, math.cos(angle) * 40.0),
                        tangent, math.sin(angle) * 40.0,
                    )
                    tensor = dict(detail)
                    tensor["_component_role"] = self._selected.role
                    tensor["_layer"] = layer
                    node = _SceneNode(
                        key=("tensor", str(tensor.get("name", index))),
                        kind="tensor",
                        label=str(tensor.get("name", "tensor")),
                        sublabel=f"shape {tuple(tensor.get('shape', ()))} · {tensor.get('dtype', 'unknown')}",
                        position=pos,
                        size=_NODE_KIND_SIZE["tensor"],
                        role="tensor",
                        layer=layer,
                        component=self._selected,
                        tensor=tensor,
                        provenance="GGUF tensor descriptor (name, dims, ggml_type)",
                        element_count=tensor.get("elements"),
                    )
                    self._add_node(node)

        self._build_edges()
        self.rebuild_ms = (time.perf_counter() - started) * 1000.0

    def _make_component_node(
        self, comp: TensorComponent, pos: Vec3, *, size: float, kind: str
    ) -> _SceneNode:
        prov = comp.provenance if isinstance(comp.provenance, dict) else {}
        source = str(prov.get("source") or (
            comp.evidence.get("source") if isinstance(comp.evidence, dict) else ""
        ) or "weight tensor")
        return _SceneNode(
            key=self._component_key(comp),
            kind=kind,
            label=comp.display_label,
            sublabel=(
                f"{len(comp.tensor_details or comp.tensor_names)} tensor(s) · "
                f"{_format_count(comp.param_count)} params"
            ),
            position=pos,
            size=size,
            role=comp.role,
            layer=comp.layer,
            component=comp,
            provenance=source,
            element_count=comp.param_count,
        )

    def _add_node(self, node: _SceneNode) -> None:
        if node.key in self._nodes_by_key:
            return
        self._nodes.append(node)
        self._nodes_by_key[node.key] = node

    def _layer_internal_edges(self, layer: int) -> tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]:
        """Build structural edges for an expanded layer; return (entry, exit)."""
        comps = sorted(
            [c for c in (self._architecture.components if self._architecture else []) if c.layer == layer],
            key=lambda c: (_ROLE_RANK.get(c.role, 99), c.role),
        )
        keys = {c.role: self._component_key(c) for c in comps}
        present = [self._component_key(c) for c in comps]
        if not present:
            return None, None

        def key(role: str) -> tuple[Any, ...] | None:
            return keys.get(role)

        layer_edges: list[tuple[tuple[Any, ...], tuple[Any, ...]]] = []

        def link(a: tuple[Any, ...] | None, b: tuple[Any, ...] | None) -> None:
            if a is not None and b is not None and a != b and (a, b) not in layer_edges:
                layer_edges.append((a, b))

        attn_norm = key("attn_norm")
        q, k, v = key("attn_q"), key("attn_k"), key("attn_v")
        attn_out = key("attn_output")
        post_norm = key("post_attn_norm")
        ffn_norm = key("ffn_norm")
        gate, up, down = key("ffn_gate"), key("ffn_up"), key("ffn_down")
        router, experts = key("moe_router"), key("moe_expert_ffn")

        attn_input = attn_norm
        heads = [x for x in (q, k, v) if x is not None]
        for head in heads:
            link(attn_input, head)
        attn_sink: tuple[Any, ...] | None = None
        if attn_out is not None:
            if heads:
                for head in heads:
                    link(head, attn_out)
            else:
                link(attn_input, attn_out)
            attn_sink = attn_out
        elif heads:
            attn_sink = heads[-1]
        elif attn_norm is not None:
            attn_sink = attn_norm

        if post_norm is not None:
            link(attn_sink, post_norm)
            attn_sink = post_norm

        if router is not None:
            link(attn_sink or attn_norm, router)
            if experts is not None:
                link(router, experts)
                attn_sink = experts
            else:
                attn_sink = router
        else:
            ffn_input = attn_sink or attn_norm
            if ffn_norm is not None:
                link(ffn_input, ffn_norm)
                ffn_input = ffn_norm
            branches = [x for x in (gate, up) if x is not None]
            for branch in branches:
                link(ffn_input, branch)
            if down is not None:
                if branches:
                    for branch in branches:
                        link(branch, down)
                else:
                    link(ffn_input, down)
                attn_sink = down
            elif branches:
                attn_sink = branches[-1]
            elif ffn_norm is not None:
                attn_sink = ffn_norm

        # Attach any other present components (SSM etc.) after the attention/FFN chain.
        chained_roles = {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                         "post_attn_norm", "ffn_norm", "ffn_gate", "ffn_up",
                         "ffn_down", "moe_router", "moe_expert_ffn"}
        for c in comps:
            if c.role in chained_roles:
                continue
            ck = self._component_key(c)
            link(attn_sink or present[0], ck)
            attn_sink = ck

        entry = attn_norm or present[0]
        exit_key = attn_sink or present[-1]
        for a, b in layer_edges:
            if a in self._nodes_by_key and b in self._nodes_by_key:
                self._edges.append((a, b))
        return entry, exit_key

    def _build_edges(self) -> None:
        self._edges = []
        arch = self._architecture
        if arch is None:
            return
        layers = self.available_layers()
        filter_layer = self._options.layer_filter

        embedding = ("node", "embedding", None)
        output_norm = ("node", "output_norm", None)
        output = ("node", "output", None)

        def visible(k: tuple[Any, ...] | None) -> bool:
            return k is not None and k in self._nodes_by_key

        def link(a: tuple[Any, ...] | None, b: tuple[Any, ...] | None) -> None:
            if visible(a) and visible(b) and a != b and (a, b) not in self._edges:
                self._edges.append((a, b))  # type: ignore[arg-type]

        prev: tuple[Any, ...] | None = embedding if visible(embedding) else None
        for layer in layers:
            expanded = layer in self._options.expanded_layers or filter_layer == layer
            if filter_layer is not None and layer != filter_layer:
                continue
            if expanded:
                entry, exit_key = self._layer_internal_edges(layer)
            else:
                entry = exit_key = ("layer", layer)
            if entry is not None and visible(entry):
                link(prev, entry)
            if exit_key is not None and visible(exit_key):
                prev = exit_key
        if prev is not None:
            if visible(output_norm):
                link(prev, output_norm)
                prev = output_norm
            if visible(output):
                link(prev, output)

    # ================================================================== camera / math

    def _basis(self) -> dict[str, Any]:
        w = max(1, self.width())
        h = max(1, self.height())
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        offset = (self._distance * cp * sy, self._distance * sp, self._distance * cp * cy)
        cam = _add(self._target, offset)
        fwd = _norm(_sub(self._target, cam))
        right = _norm(_cross(fwd, (0.0, 1.0, 0.0)))
        if right == (0.0, 0.0, 0.0):
            right = (1.0, 0.0, 0.0)
        up = _cross(right, fwd)
        focal = (h * 0.5) / math.tan(math.radians(self.FOV_DEG) * 0.5)
        return {
            "cam": cam, "fwd": fwd, "right": right, "up": up,
            "focal": focal, "cx": w * 0.5, "cy": h * 0.5,
            "yaw": self._yaw, "pitch": self._pitch,
            "distance": self._distance, "target": self._target,
            "width": w, "height": h,
        }

    def _project(self, point: Vec3, basis: dict[str, Any]) -> tuple[float, float, float] | None:
        rel = _sub(point, basis["cam"])
        x = _dot(rel, basis["right"])
        y = _dot(rel, basis["up"])
        z = _dot(rel, basis["fwd"])
        if z <= self.NEAR_PLANE:
            return None
        scale = basis["focal"] / z
        sx = basis["cx"] + x * scale
        sy = basis["cy"] - y * scale
        return (sx, sy, z)

    def _ensure_frame(self) -> None:
        basis = self._basis()
        size = (max(1, self.width()), max(1, self.height()))
        if (
            not self._frame_dirty
            and self._frame_basis is not None
            and self._frame_size == size
            and self._frame_basis.get("yaw") == basis["yaw"]
            and self._frame_basis.get("pitch") == basis["pitch"]
            and self._frame_basis.get("distance") == basis["distance"]
            and self._frame_basis.get("target") == basis["target"]
        ):
            return
        frame: list[_Projected] = []
        for node in self._nodes:
            half = node.size * 0.5
            corners3d = [
                (node.position[0] + vx * half, node.position[1] + vy * half, node.position[2] + vz * half)
                for vx, vy, vz in _CUBE_VERTS
            ]
            projected_corners: list[tuple[float, float, float]] = []
            valid = True
            for corner in corners3d:
                projected = self._project(corner, basis)
                if projected is None:
                    valid = False
                    break
                projected_corners.append(projected)
            center_proj = self._project(node.position, basis)
            if not valid or center_proj is None:
                continue
            xs = [c[0] for c in projected_corners]
            ys = [c[1] for c in projected_corners]
            half_px = max(2.5, (max(xs) - min(xs)) * 0.5)
            scale = basis["focal"] / max(1e-6, center_proj[2])
            frame.append(_Projected(
                node=node,
                screen=center_proj,
                corners=projected_corners,
                bbox=(min(xs), min(ys), max(xs), max(ys)),
                scale=scale,
            ))
        self._frame = frame
        self._frame_basis = basis
        self._frame_size = size
        self._frame_dirty = False

    def _node_entry_at(self, pos: QPointF | QPoint) -> _SceneNode | None:
        self._ensure_frame()
        px, py = float(pos.x()), float(pos.y())
        candidates = sorted(self._frame, key=lambda item: item.screen[2])
        for item in candidates:
            left, top, right, bottom = item.bbox
            if left - 4 <= px <= right + 4 and top - 4 <= py <= bottom + 4:
                return item.node
        return None

    @staticmethod
    def _node_info(node: _SceneNode) -> dict[str, Any]:
        info: dict[str, Any] = {
            "kind": node.kind,
            "key": node.key,
            "title": node.label,
            "subtitle": node.sublabel,
            "layer": node.layer,
            "role": node.role,
            "provenance": node.provenance,
            "params": node.element_count,
        }
        if node.component is not None:
            comp = node.component
            info["tensors"] = [
                {
                    "name": d.get("name", ""),
                    "shape": tuple(d.get("shape", ())),
                    "dtype": d.get("dtype", "unknown"),
                    "quantization": d.get("quantization", "unknown"),
                }
                for d in (comp.tensor_details or [])
            ]
        if node.tensor is not None:
            t = node.tensor
            info["tensor"] = {
                "name": t.get("name", ""),
                "shape": tuple(t.get("shape", ())),
                "dtype": t.get("dtype", "unknown"),
                "quantization": t.get("quantization", "unknown"),
            }
        return info

    def _highlight_sets(self) -> tuple[set[tuple[Any, ...]], set[tuple[Any, ...]]]:
        """Return (upstream, downstream) node keys for the current selection."""
        if not self._options.highlight_direction or self._selected_key is None:
            return set(), set()
        forward: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        reverse: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        for a, b in self._edges:
            forward.setdefault(a, []).append(b)
            reverse.setdefault(b, []).append(a)

        def walk(start: tuple[Any, ...], graph: dict[tuple[Any, ...], list[tuple[Any, ...]]]) -> set[tuple[Any, ...]]:
            seen: set[tuple[Any, ...]] = set()
            stack = list(graph.get(start, []))
            while stack:
                key = stack.pop()
                if key in seen or key == start:
                    continue
                seen.add(key)
                stack.extend(graph.get(key, []))
            return seen

        return walk(self._selected_key, reverse), walk(self._selected_key, forward)

    # ================================================================== interaction

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._frame_dirty = True
        self.update()

    def wheelEvent(self, event: Any) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = math.exp(-delta * 0.0012)
        new_distance = _clamp(self._distance * factor, self.MIN_DISTANCE, self.MAX_DISTANCE)
        if new_distance != self._distance:
            self._distance = new_distance
            self._mark_camera_changed()
        event.accept()

    def mousePressEvent(self, event: Any) -> None:
        pos = event.position()
        self._press_pos = QPointF(pos)
        self._last_pos = QPointF(pos)
        self._drag_moved = False
        self._press_hit_key = None
        if event.button() == Qt.LeftButton:
            hit = self._node_entry_at(pos)
            self._press_hit_key = hit.key if hit is not None else None
            if event.modifiers() & Qt.ShiftModifier:
                self._drag_mode = "pan"
            else:
                self._drag_mode = "orbit"
        elif event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._drag_mode = "pan"
        else:
            self._drag_mode = ""
        self.setCursor(Qt.ClosedHandCursor if self._drag_mode else Qt.ArrowCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        pos = event.position()
        self._hover_pos = QPointF(pos)
        if self._drag_mode and self._press_pos is not None and self._last_pos is not None and event.buttons():
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            if self._press_pos is not None and (abs(pos.x() - self._press_pos.x()) > 3 or abs(pos.y() - self._press_pos.y()) > 3):
                self._drag_moved = True
            if self._drag_moved:
                if self._drag_mode == "orbit":
                    self._yaw -= dx * 0.0085
                    self._pitch = _clamp(self._pitch + dy * 0.0085, -1.45, 1.45)
                else:
                    basis = self._basis()
                    factor = self._distance / max(1.0, basis["focal"])
                    right = basis["right"]
                    up = basis["up"]
                    self._target = _add(
                        _add(self._target, right, -dx * factor),
                        up, dy * factor,
                    )
                self._last_pos = QPointF(pos)
                self._hover_key = None
                self._mark_camera_changed()
                return
        # Hover over nodes when not dragging.
        if not self._drag_mode:
            node = self._node_entry_at(pos)
            key = node.key if node is not None else None
            self.setCursor(Qt.PointingHandCursor if node is not None else Qt.ArrowCursor)
            if key != self._hover_key:
                self._hover_key = key
                self.update()
            elif node is not None:
                self.update()  # move tooltip with pointer
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        pos = event.position()
        was_click = (
            self._drag_mode in ("orbit", "pan")
            and not self._drag_moved
            and self._press_pos is not None
            and abs(pos.x() - self._press_pos.x()) <= 3
            and abs(pos.y() - self._press_pos.y()) <= 3
        )
        self._drag_mode = ""
        self._press_pos = None
        self._last_pos = None
        self.setCursor(Qt.ArrowCursor)
        if was_click and event.button() == Qt.LeftButton:
            self._handle_click(pos)
        self._press_hit_key = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            node = self._node_entry_at(event.position())
            if node is not None and node.kind == "layer" and node.layer is not None:
                self.toggle_layer(node.layer)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def _handle_click(self, pos: QPointF) -> None:
        node = self._node_entry_at(pos)
        if node is None:
            if self._selected is not None:
                self.clear_selection()
            return
        if node.kind == "layer" and node.layer is not None:
            self.toggle_layer(node.layer)
            return
        component = node.component
        if node.kind == "tensor" and component is None:
            component = self.node_at(pos)
        if component is not None:
            if self._selected is component:
                self.clear_selection()
            else:
                self._selected = component
                self._selected_key = self._component_key(component)
                self._rebuild()
                self.node_selected.emit(component)
                self.update()

    def leaveEvent(self, event: Any) -> None:
        if self._hover_key is not None:
            self._hover_key = None
            self.update()
        self._hover_pos = None
        super().leaveEvent(event)

    # ================================================================== painting

    def paintEvent(self, event: Any) -> None:
        started = time.perf_counter()
        p = active_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)
        painter.fillRect(self.rect(), QColor(p.bg))

        arch = self._architecture
        if arch is None or not self._nodes:
            self._draw_empty(painter, p)
            painter.end()
            self.paint_ms = (time.perf_counter() - started) * 1000.0
            self.last_face_count = 0
            self.last_edge_count = 0
            return

        self._ensure_frame()
        basis = self._frame_basis or self._basis()
        frame = self._frame
        self._frame_dirty = True  # re-project next paint; scene may be resized/repainted
        by_key = {item.node.key: item for item in frame}
        selected_key = self._selected_key
        upstream, downstream = self._highlight_sets()
        dimmed = bool(selected_key and self._options.highlight_direction)

        # Depth range for cueing (far nodes fade slightly toward the background).
        depths = [item.screen[2] for item in frame] or [1.0]
        min_depth, max_depth = min(depths), max(depths)
        span = max(1e-6, max_depth - min_depth)

        def depth_mix(depth: float) -> float:
            # 0 near, 1 far
            return _clamp((depth - min_depth) / span, 0.0, 1.0)

        bg = QColor(p.bg)

        # ---- edges (behind nodes) --------------------------------------------
        self.last_edge_count = 0
        if self._options.show_edges and self._edges:
            for a, b in self._edges:
                ia = by_key.get(a)
                ib = by_key.get(b)
                if ia is None or ib is None:
                    continue
                self.last_edge_count += 1
                highlighted = False
                tone = p.border_strong
                width = 1.15
                if selected_key:
                    if a == selected_key and b in downstream:
                        tone, width, highlighted = p.success, 2.0, True
                    elif b == selected_key and a in upstream:
                        tone, width, highlighted = p.info, 2.0, True
                    elif a in upstream and b in downstream:
                        tone, width, highlighted = p.accent, 1.7, True
                    elif a in upstream or b in upstream:
                        tone, width, highlighted = p.info, 1.6, True
                    elif a in downstream or b in downstream:
                        tone, width, highlighted = p.success, 1.6, True
                if not highlighted:
                    if dimmed:
                        color = QColor(tone)
                        color.setAlpha(45)
                    else:
                        color = QColor(tone)
                        color.setAlpha(int(150 - 60 * depth_mix((ia.screen[2] + ib.screen[2]) * 0.5)))
                else:
                    color = QColor(tone)
                    color.setAlpha(230)
                pen = QPen(color, width)
                pen.setCapStyle(Qt.RoundCap)
                painter.setPen(pen)
                painter.drawLine(QPointF(ia.screen[0], ia.screen[1]),
                                 QPointF(ib.screen[0], ib.screen[1]))

        # ---- cube faces (depth sorted, lit, back-face culled) ----------------
        light = _norm((0.45, 0.85, 0.55))
        face_drawables: list[tuple[float, QPolygonF, QColor, QColor]] = []
        for item in frame:
            node = item.node
            half = node.size * 0.5
            base = self._base_color(node, p)
            alpha = 255
            if dimmed and node.key not in upstream and node.key not in downstream and node.key != selected_key:
                alpha = 70
            corners3d = [
                (node.position[0] + vx * half, node.position[1] + vy * half, node.position[2] + vz * half)
                for vx, vy, vz in _CUBE_VERTS
            ]
            for indices, normal in _CUBE_FACES:
                face_center = (
                    node.position[0] + normal[0] * half,
                    node.position[1] + normal[1] * half,
                    node.position[2] + normal[2] * half,
                )
                view_dir = _sub(basis["cam"], face_center)
                if _dot(normal, view_dir) <= 0.0:
                    continue  # back-face culling
                pts: list[QPointF] = []
                depth_sum = 0.0
                ok = True
                for idx in indices:
                    projected = self._project(corners3d[idx], basis)
                    if projected is None:
                        ok = False
                        break
                    pts.append(QPointF(projected[0], projected[1]))
                    depth_sum += projected[2]
                if not ok or len(pts) != 4:
                    continue
                depth = depth_sum / 4.0
                diffuse = max(0.0, _dot(normal, light))
                # camera-facing fill so silhouettes remain readable from any angle
                shade = 0.42 + 0.58 * diffuse
                mix = depth_mix(depth)
                fill = self._shade(base, shade, mix, bg, alpha)
                edge = QColor(fill).darker(135)
                face_drawables.append((depth, QPolygonF(pts), fill, edge))

        face_drawables.sort(key=lambda entry: entry[0], reverse=True)
        self.last_face_count = len(face_drawables)
        for _depth, poly, fill, edge in face_drawables:
            painter.setBrush(fill)
            painter.setPen(QPen(edge, 0.9))
            painter.drawPolygon(poly)

        # ---- selection / hover / highlight outlines + labels -----------------
        label_font = QFont(self.font())
        label_font.setPointSizeF(max(7.0, min(9.5, self.font().pointSizeF() - 1.0)))
        compact_font = QFont(label_font)
        compact_font.setPointSizeF(max(6.5, label_font.pointSizeF() - 1.0))

        label_items: list[tuple[float, _Projected]] = []
        for item in frame:
            node = item.node
            left, top, right, bottom = item.bbox
            rect = QRectF(left, top, max(2.0, right - left), max(2.0, bottom - top))
            is_selected = node.key == selected_key
            is_hover = node.key == self._hover_key
            in_up = node.key in upstream
            in_down = node.key in downstream
            if is_selected:
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(p.accent), 2.4))
                painter.drawRoundedRect(rect.adjusted(-4, -4, 4, 4), 5, 5)
            elif is_hover:
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(p.text2), 1.4))
                painter.drawRoundedRect(rect.adjusted(-2, -2, 2, 2), 4, 4)
            if dimmed and (in_up or in_down) and not is_selected:
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(p.info if in_up else p.success), 1.8))
                painter.drawRoundedRect(rect.adjusted(-2, -2, 2, 2), 4, 4)
            if not (dimmed and not is_selected and not in_up and not in_down):
                label_items.append((item.screen[2], item))

        # Far labels first; nearest last.
        label_items.sort(key=lambda pair: pair[0], reverse=True)
        for depth, item in label_items:
            node = item.node
            if node.kind == "tensor" and node.key != self._hover_key:
                # Only label tensor satellites when selected component or hovered.
                if selected_key is None or node.component is None or self._component_key(node.component) != selected_key:
                    continue
            text = node.short_label() if node.kind != "tensor" else str((node.tensor or {}).get("name", "")).split(".")[0]
            if node.kind == "global" or node.kind == "component":
                text = node.short_label()
            painter.setFont(label_font if node.kind in ("layer", "global") else compact_font)
            metrics = painter.fontMetrics()
            width = metrics.horizontalAdvance(text) + 8
            height = metrics.height() + 2
            cx, cy = item.screen[0], item.screen[1]
            rect = QRectF(cx - width / 2.0, item.bbox[3] + 3.0, width, height)
            if rect.right() < 0 or rect.left() > self.width() or rect.top() < 0 or rect.top() > self.height():
                continue
            background = QColor(p.bg)
            background.setAlpha(175 if node.kind != "layer" else 200)
            painter.setPen(Qt.NoPen)
            painter.setBrush(background)
            painter.drawRoundedRect(rect, 4, 4)
            text_color = QColor(p.text if node.kind in ("layer", "global") else p.text2)
            if node.key == selected_key:
                text_color = QColor(p.accent_hover if hasattr(p, "accent_hover") else p.accent)
            painter.setPen(text_color)
            painter.drawText(rect, Qt.AlignCenter, text)

        # ---- overlays ---------------------------------------------------------
        self._draw_overlay(painter, p, upstream, downstream)
        self._draw_legend(painter, p)
        self._draw_tooltip(painter, p, by_key)
        painter.end()
        self.paint_ms = (time.perf_counter() - started) * 1000.0

    @staticmethod
    def _base_color(node: _SceneNode, p: Any) -> QColor:
        name = _ROLE_COLORS.get(node.role, "text3")
        return QColor(getattr(p, name, p.text3))

    @staticmethod
    def _shade(base: QColor, shade: float, mix: float, bg: QColor, alpha: int = 255) -> QColor:
        r = base.red() * shade
        g = base.green() * shade
        b = base.blue() * shade
        # Depth cue: blend far faces gently toward background.
        fade = mix * 0.42
        r = r * (1.0 - fade) + bg.red() * fade
        g = g * (1.0 - fade) + bg.green() * fade
        b = b * (1.0 - fade) + bg.blue() * fade
        color = QColor(int(_clamp(r, 0, 255)), int(_clamp(g, 0, 255)), int(_clamp(b, 0, 255)))
        color.setAlpha(alpha)
        return color

    def _draw_empty(self, painter: QPainter, p: Any) -> None:
        title_font = QFont(self.font())
        title_font.setPointSizeF(max(10.0, self.font().pointSizeF() + 1.0))
        title_font.setWeight(QFont.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(p.text2))
        rect = self.rect()
        painter.drawText(
            QRectF(rect.left() + 24, rect.top() + rect.height() / 2 - 34, rect.width() - 48, 28),
            Qt.AlignHCenter | Qt.AlignVCenter, self._placeholder_title,
        )
        body_font = QFont(self.font())
        painter.setFont(body_font)
        painter.setPen(QColor(p.text3))
        painter.drawText(
            QRectF(rect.left() + 40, rect.top() + rect.height() / 2, rect.width() - 80, 48),
            Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
            self._placeholder_text,
        )

    def _draw_overlay(
        self, painter: QPainter, p: Any,
        upstream: set[tuple[Any, ...]], downstream: set[tuple[Any, ...]],
    ) -> None:
        font = QFont(self.font())
        font.setPointSizeF(max(7.5, self.font().pointSizeF() - 1.0))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        lines = [
            f"3D · {len(self._nodes)} nodes · {len(self._edges)} edges",
            self.lod_summary(),
        ]
        if self._options.highlight_direction and self._selected_key is not None:
            lines.append(
                f"upstream {len(upstream)} · downstream {len(downstream)} "
                f"(structural edges, derived from GGUF tensors)"
            )
        width = max(metrics.horizontalAdvance(line) for line in lines) + 20
        height = len(lines) * (metrics.height() + 2) + 12
        rect = QRectF(10, 10, min(width, max(160.0, self.width() - 20.0)), height)
        background = QColor(p.elevated)
        background.setAlpha(225)
        painter.setBrush(background)
        painter.setPen(QPen(QColor(p.border_strong), 1.0))
        painter.drawRoundedRect(rect, 7, 7)
        painter.setPen(QColor(p.text2))
        y = rect.top() + 7
        for index, line in enumerate(lines):
            painter.setPen(QColor(p.text if index == 0 else p.text2))
            painter.drawText(
                QRectF(rect.left() + 10, y, rect.width() - 20, metrics.height() + 1),
                Qt.AlignLeft | Qt.AlignVCenter, line,
            )
            y += metrics.height() + 2

    def _draw_legend(self, painter: QPainter, p: Any) -> None:
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, self.font().pointSizeF() - 1.5))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        items = [
            ("Attention", p.info), ("FFN / Norm", p.warning),
            ("MoE", p.danger), ("Embedding / Layer", p.accent),
            ("Tensor", p.success),
        ]
        hint = "Drag orbit · Right/Shift-drag pan · Wheel zoom · Click select · Double-click layer expands"
        total_w = sum(metrics.horizontalAdvance(label) + 24 for label, _ in items)
        y = self.height() - 34
        x = 12.0
        # legend swatches
        for label, color in items:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(x, y + 2, 10, 9), 2, 2)
            painter.setPen(QColor(p.text3))
            text_w = metrics.horizontalAdvance(label)
            painter.drawText(QRectF(x + 14, y - 1, text_w + 6, metrics.height() + 3),
                             Qt.AlignLeft | Qt.AlignVCenter, label)
            x += text_w + 24
        hint_rect = QRectF(12, self.height() - 20, self.width() - 24, 16)
        painter.setPen(QColor(p.text3))
        painter.drawText(hint_rect, Qt.AlignLeft | Qt.AlignVCenter, hint)

    def _draw_tooltip(
        self, painter: QPainter, p: Any, by_key: dict[tuple[Any, ...], _Projected]
    ) -> None:
        if self._hover_key is None or self._hover_pos is None:
            return
        node = self._nodes_by_key.get(self._hover_key)
        if node is None:
            return
        info = self._node_info(node)
        lines: list[str] = [str(info["title"]), str(info["subtitle"])]
        if info["kind"] == "layer":
            lines.append("Double-click to expand · click to toggle")
        elif info["kind"] == "component":
            layer = node.layer if node.layer is not None else "global"
            lines.append(f"role: {node.role} · layer: {layer}")
            lines.append(f"source: {info['provenance']}")
            tensors = info.get("tensors") or []
            for tensor in tensors[:3]:
                lines.append(f"• {tensor['name']} {tensor['shape']} · {tensor['dtype']}")
            if len(tensors) > 3:
                lines.append(f"… +{len(tensors) - 3} more tensor(s)")
        elif info["kind"] == "tensor":
            tensor = info.get("tensor") or {}
            lines.append(f"shape {tensor.get('shape')} · dtype {tensor.get('dtype')}")
            lines.append(f"quantization {tensor.get('quantization')}")
        else:
            lines.append(f"role: {node.role} · source: {node.provenance}")

        painter.setFont(QFont(self.font()))
        metrics = painter.fontMetrics()
        width = min(max(metrics.horizontalAdvance(line) for line in lines) + 22, 420.0)
        line_h = metrics.height() + 2
        height = len(lines) * line_h + 14
        px = self._hover_pos.x() + 16
        py = self._hover_pos.y() + 14
        px = max(6.0, min(px, self.width() - width - 6.0))
        py = max(6.0, min(py, self.height() - height - 6.0))
        rect = QRectF(px, py, width, height)
        background = QColor(p.elevated)
        background.setAlpha(242)
        painter.setBrush(background)
        painter.setPen(QPen(QColor(p.accent), 1.2))
        painter.drawRoundedRect(rect, 7, 7)
        y = rect.top() + 7
        for index, line in enumerate(lines):
            painter.setPen(QColor(p.text if index == 0 else p.text2))
            painter.drawText(
                QRectF(rect.left() + 11, y, rect.width() - 22, line_h),
                Qt.AlignLeft | Qt.AlignVCenter, line,
            )
            y += line_h
