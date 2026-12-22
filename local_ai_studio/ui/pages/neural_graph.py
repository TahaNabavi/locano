"""Neural Studio architecture graph: custom-painted, zoomable, layer-aware canvas.

Draws the model structure from real :class:`~neural.types.ArchitectureMetadata`
(embedding, per-layer attention/FFN/norms, MoE, output). Structural components
(solid fill) are distinct from runtime telemetry (pulsing border) and inferred
hints (dashed outline). Supports zoom/pan/select/inspect and layer windowing for
large models. Nothing is fabricated: components without real tensor evidence are
marked ``unsupported``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..theme import active_palette
from ...neural.types import (
    ArchitectureMetadata,
    TensorComponent,
    EvidenceKind,
)

NODE_RADIUS = 16.0
NODE_HEIGHT = 34.0
LAYER_COLUMN_X_SPACING = 220.0
NODE_Y_SPACING = 14.0
GLOBAL_COLUMN_X = 120.0


def _role_color(role: str, p) -> QColor:
    base = {
        "embedding": p.accent,
        "output": p.accent,
        "output_norm": p.success,
        "attn_q": p.info,
        "attn_k": p.info,
        "attn_v": p.info,
        "attn_output": p.info,
        "attn_norm": p.warning,
        "ffn_gate": p.warning,
        "ffn_up": p.warning,
        "ffn_down": p.warning,
        "ffn_norm": p.warning,
        "moe_router": p.danger,
        "moe_expert_ffn": p.danger,
        "position": p.text3,
        "ssm": p.text3,
        "other": p.text3,
    }.get(role, p.text3)
    return QColor(base)


@dataclass
class _Node:
    component: TensorComponent
    rect: QRectF
    center: QPointF
    column: int
    layer: int | None


class ArchitectureGraph(QWidget):
    """Interactive architecture graph.

    Signals:
        node_selected(TensorComponent)  -- emitted when a node is clicked
    """

    node_selected = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._architecture: ArchitectureMetadata | None = None
        self._nodes: list[_Node] = []
        self._edges: list[tuple[QPointF, QPointF]] = []
        self._selected: TensorComponent | None = None

        # View transform
        self._scale = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._drag_start: QPointF | None = None
        self._drag_offset_start: QPointF | None = None

        # Animation for runtime pulse
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(40)
        self._pulse_timer.timeout.connect(self._tick)
        self._pulse_timer.start()

        # Layer windowing
        self._layer_min = 0
        self._layer_max = 0

    # ---- public API -------------------------------------------------------

    def set_architecture(self, arch: ArchitectureMetadata | None) -> None:
        self._architecture = arch
        self._rebuild()
        self.update()

    def set_layer_window(self, layer_min: int, layer_max: int) -> None:
        self._layer_min = layer_min
        self._layer_max = layer_max
        self._rebuild()
        self.update()

    def zoom_to_fit(self) -> None:
        if not self._nodes:
            return
        xs = [n.center.x() for n in self._nodes]
        ys = [n.center.y() for n in self._nodes]
        pad = 40.0
        content_w = max(xs) - min(xs) + 2 * pad
        content_h = max(ys) - min(ys) + 2 * pad
        if content_w <= 0 or content_h <= 0:
            return
        sx = (self.width() - 80) / content_w
        sy = (self.height() - 80) / content_h
        self._scale = max(0.25, min(3.0, min(sx, sy)))
        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2
        self._offset = QPointF(
            self.width() / 2 - cx * self._scale,
            self.height() / 2 - cy * self._scale,
        )
        self.update()

    # ---- interaction ------------------------------------------------------

    def wheelEvent(self, event: Any) -> None:
        delta = event.angleDelta().y()
        factor = 1.0015 ** delta
        old_scale = self._scale
        self._scale = max(0.25, min(4.0, self._scale * factor))
        # Zoom toward cursor
        pos = event.position()
        self._offset = QPointF(
            pos.x() - (pos.x() - self._offset.x()) * (self._scale / old_scale),
            pos.y() - (pos.y() - self._offset.y()) * (self._scale / old_scale),
        )
        self.update()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            node = self._node_at(event.position())
            if node is not None:
                self._selected = node.component
                self.node_selected.emit(node.component)
                self.update()
                return
            self._drag_start = event.position()
            self._drag_offset_start = QPointF(self._offset)
        elif event.button() == Qt.RightButton:
            self.zoom_to_fit()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        if self._drag_start is not None:
            d = event.position() - self._drag_start
            self._offset = QPointF(
                self._drag_offset_start.x() + d.x(),
                self._drag_offset_start.y() + d.y(),
            )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_start = None
            self._drag_offset_start = None
        super().mouseReleaseEvent(event)

    # ---- painting ---------------------------------------------------------

    def _tick(self) -> None:
        self.update()  # pulse animation

    def paintEvent(self, event: Any) -> None:
        p = active_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(p.bg))

        if self._architecture is None or not self._nodes:
            painter.setPen(QColor(p.text3))
            painter.setFont(QFont(self.font().family(), 10))
            painter.drawText(
                self.rect(), Qt.AlignCenter | Qt.TextWordWrap,
                "No architecture available.\nLoad a GGUF model to view its structure.",
            )
            return

        # Apply transform
        painter.save()
        painter.translate(self._offset.x(), self._offset.y())
        painter.scale(self._scale, self._scale)

        self._draw_edges(painter, p)
        self._draw_nodes(painter, p)
        self._draw_layer_labels(painter, p)

        painter.restore()

        self._draw_overlay(painter, p)
        self._draw_legend(painter, p)

    def _screen(self, point: QPointF) -> QPointF:
        return QPointF(point.x() * self._scale + self._offset.x(),
                       point.y() * self._scale + self._offset.y())

    def _node_at(self, pos: QPointF) -> _Node | None:
        # Inverse transform
        inv_x = (pos.x() - self._offset.x()) / self._scale
        inv_y = (pos.y() - self._offset.y()) / self._scale
        for node in self._nodes:
            r = node.rect
            if r.contains(QPointF(inv_x, inv_y)):
                return node
        return None

    # ---- layout -----------------------------------------------------------

    def _rebuild(self) -> None:
        self._nodes = []
        self._edges = []
        arch = self._architecture
        if arch is None:
            return

        comps = arch.components or []
        # Filter by layer window
        if arch.block_count:
            lo = max(0, self._layer_min)
            hi = min(arch.block_count - 1, self._layer_max)
            if lo > hi:
                lo, hi = 0, arch.block_count - 1
        else:
            lo, hi = 0, -1

        def in_window(layer: int | None) -> bool:
            if layer is None:
                return True
            return lo <= layer <= hi

        filtered = [c for c in comps if in_window(c.layer)]

        # Order: embedding first, then per-layer in canonical order, then output.
        order = [
            "embedding",
            "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
            "attn_q_norm", "attn_k_norm", "post_attn_norm",
            "ffn_norm", "ffn_gate", "ffn_up", "ffn_down",
            "moe_router", "moe_expert_ffn",
            "ssm", "position", "other",
            "output_norm", "output",
        ]
        role_rank = {r: i for i, r in enumerate(order)}

        def sort_key(c: TensorComponent) -> tuple[int, int, str]:
            layer = c.layer if c.layer is not None else 10**9
            return (layer, role_rank.get(c.role, 999), c.role)

        filtered.sort(key=sort_key)

        # Assign columns: embedding=0, each layer its own column, output last.
        columns: dict[int | None, int] = {}
        col = 0
        for c in filtered:
            key = c.layer
            if key not in columns:
                columns[key] = col
                col += 1

        # Layout nodes in columns
        x_by_col: dict[int, float] = {}
        y_by_col: dict[int, float] = {}
        max_col = max(columns.values()) if columns else 0
        for index in range(max_col + 1):
            x_by_col[index] = GLOBAL_COLUMN_X + index * LAYER_COLUMN_X_SPACING
            y_by_col[index] = 40.0

        nodes: list[_Node] = []
        for c in filtered:
            col_index = columns[c.layer]
            x = x_by_col[col_index]
            y = y_by_col[col_index]
            y_by_col[col_index] = y + NODE_HEIGHT + NODE_Y_SPACING
            rect = QRectF(x - NODE_RADIUS, y, NODE_RADIUS * 2, NODE_HEIGHT)
            center = QPointF(x, y + NODE_HEIGHT / 2)
            nodes.append(_Node(component=c, rect=rect, center=center, column=col_index, layer=c.layer))

        self._nodes = nodes
        self._layer_max = max(lo, (arch.block_count or 0) - 1)
        self._build_edges()

    def _build_edges(self) -> None:
        self._edges = []
        # Connect embedding -> first layer attn_norm; layer -> layer; last layer -> output.
        by_layer: dict[int | None, list[_Node]] = {}
        for n in self._nodes:
            by_layer.setdefault(n.layer, []).append(n)

        ordered_layers = sorted([k for k in by_layer if k is not None])
        globals_nodes = by_layer.get(None, [])

        prev_out: QPointF | None = None
        # embedding -> first layer
        embedding = [n for n in globals_nodes if n.component.role == "embedding"]
        if embedding and ordered_layers:
            first_layer_nodes = by_layer[ordered_layers[0]]
            attn_norm = [n for n in first_layer_nodes if n.component.role == "attn_norm"]
            target = attn_norm[0] if attn_norm else first_layer_nodes[0]
            self._edges.append((embedding[0].center, target.center))

        # layer to layer
        for i in range(len(ordered_layers) - 1):
            cur = by_layer[ordered_layers[i]]
            nxt = by_layer[ordered_layers[i + 1]]
            cur_out = [n for n in cur if n.component.role in ("ffn_down", "ffn_output", "attn_output")]
            nxt_in = [n for n in nxt if n.component.role == "attn_norm"]
            src = cur_out[-1] if cur_out else cur[-1]
            dst = nxt_in[0] if nxt_in else nxt[0]
            self._edges.append((src.center, dst.center))

        # last layer -> output
        if ordered_layers:
            last = by_layer[ordered_layers[-1]]
            out_nodes = [n for n in globals_nodes if n.component.role in ("output_norm", "output")]
            src = [n for n in last if n.component.role in ("ffn_down", "attn_output")]
            src = src[-1] if src else last[-1]
            if out_nodes:
                self._edges.append((src.center, out_nodes[0].center))

    # ---- drawing helpers --------------------------------------------------

    def _draw_edges(self, painter: QPainter, p) -> None:
        pen = QPen(QColor(p.border_strong))
        pen.setWidth(1.5)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        for a, b in self._edges:
            sa = self._screen(a)
            sb = self._screen(b)
            painter.drawLine(sa, sb)

    def _draw_nodes(self, painter: QPainter, p) -> None:
        now = time.time()
        for node in self._nodes:
            c = node.component
            r = node.rect
            center = self._screen(node.center)
            sr = QRectF(
                center.x() - r.width() / 2, center.y() - r.height() / 2,
                r.width(), r.height(),
            )

            # Evidence -> style
            ev = c.evidence.get("kind") if isinstance(c.evidence, dict) else None
            is_selected = self._selected is c
            is_moe = c.is_moe

            # Fill colour
            fill = _role_color(c.role, p)
            if ev == "unsupported":
                fill = QColor(p.elevated2)
            painter.setBrush(fill)
            painter.setOpacity(0.9)

            # Border style by evidence kind
            if ev == "runtime":
                # pulsing border
                pulse = 0.6 + 0.4 * abs(math.sin(now * 4.0))
                pen = QPen(QColor(p.accent), 2.5)
                pen.setStyle(Qt.PenStyle.SolidLine)
            elif ev == "inferred":
                pen = QPen(QColor(p.warning), 1.5)
                pen.setStyle(Qt.PenStyle.DashLine)
            elif ev == "unsupported":
                pen = QPen(QColor(p.text3), 1.0)
                pen.setStyle(Qt.PenStyle.DotLine)
            else:  # structural
                pen = QPen(QColor(p.border_strong), 1.5)
                pen.setStyle(Qt.PenStyle.SolidLine)

            if is_selected:
                pen = QPen(QColor(p.accent), 2.5)
                pen.setStyle(Qt.PenStyle.SolidLine)

            if is_moe:
                pen = QPen(QColor(p.danger), 2.0 if not is_selected else 2.5)
                pen.setStyle(Qt.PenStyle.SolidLine)

            painter.setPen(pen)
            painter.drawRoundedRect(sr, 6.0, 6.0)
            painter.setOpacity(1.0)

            # Label
            painter.setPen(QColor(p.text))
            label_font = QFont(self.font())
            label_font.setPointSizeF(max(7.0, self.font().pointSizeF() - 1.0))
            painter.setFont(label_font)
            label = self._node_label(c)
            painter.drawText(
                sr.adjusted(4, 2, -4, -2),
                Qt.AlignCenter | Qt.TextWordWrap,
                label,
            )

            # Moe badge
            if is_moe:
                badge = QRectF(sr.right() - 10, sr.top() + 2, 8, 8)
                painter.setBrush(QColor(p.danger))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(badge)

    def _node_label(self, c: TensorComponent) -> str:
        name = c.role
        if c.layer is not None:
            name = f"L{c.layer} " + name
        return name.replace("_", " ").title()

    def _draw_layer_labels(self, painter: QPainter, p) -> None:
        # Column headers for layers
        by_col: dict[int, list[_Node]] = {}
        for n in self._nodes:
            by_col.setdefault(n.column, []).append(n)
        for col_index, nodes in by_col.items():
            layer = nodes[0].layer
            label = "Embedding" if layer is None else (f"Layer {layer}" if layer is not None else "Output")
            center_x = nodes[0].center.x()
            sx = center_x * self._scale + self._offset.x()
            painter.setPen(QColor(p.text2))
            hf = QFont(self.font())
            hf.setPointSizeF(max(7.0, self.font().pointSizeF() - 1.5))
            hf.setWeight(QFont.DemiBold)
            painter.setFont(hf)
            painter.drawText(
                QRectF(sx - 60, -26, 120, 18),
                Qt.AlignHCenter, label,
            )

    def _draw_overlay(self, painter: QPainter, p) -> None:
        # Selection detail badge
        if self._selected is not None:
            c = self._selected
            lines = [
                f"Component: {c.role.replace('_', ' ').title()}",
                f"Layer: {c.layer if c.layer is not None else 'global'}",
                f"MoE: {'yes' if c.is_moe else 'no'}",
                f"Evidence: {c.evidence.get('kind', '?') if isinstance(c.evidence, dict) else '?'}",
            ]
            if c.hint_dim:
                lines.append(f"Dim hint: {c.hint_dim}")
            if c.tensor_names:
                lines.append(f"Tensors: {len(c.tensor_names)}")
            text = "\n".join(lines)
            painter.setPen(QColor(p.text))
            f = QFont(self.font())
            f.setPointSizeF(max(8.0, self.font().pointSizeF() - 0.5))
            painter.setFont(f)
            rect = QRectF(10, 10, 260, 14 * len(lines) + 10)
            painter.fillRect(rect, QColor(p.elevated))
            painter.setPen(QColor(p.border_strong))
            painter.drawRoundedRect(rect, 6, 6)
            painter.setPen(QColor(p.text))
            painter.drawText(rect.adjusted(8, 4, -8, -4), Qt.TextWordWrap, text)

    def _draw_legend(self, painter: QPainter, p) -> None:
        # Bottom-right legend explaining evidence kinds
        items = [
            ("Structural (real tensor)", p.border_strong, Qt.SolidLine),
            ("Inferred (derived)", p.warning, Qt.DashLine),
            ("Runtime telemetry", p.accent, Qt.SolidLine),
            ("Unsupported", p.text3, Qt.DotLine),
        ]
        y = self.height() - 40
        painter.setPen(QColor(p.text2))
        f = QFont(self.font())
        f.setPointSizeF(max(7.0, self.font().pointSizeF() - 1.0))
        painter.setFont(f)
        for label, color, style in items:
            pen = QPen(QColor(color), 2)
            pen.setStyle(style)
            painter.setPen(pen)
            painter.drawLine(10, y, 30, y)
            painter.setPen(QColor(p.text2))
            painter.drawText(QRectF(34, y - 10, 200, 16), Qt.AlignVCenter, label)
            y -= 20
