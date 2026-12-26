"""Lightweight custom-painted line chart (no QtCharts dependency).

Features: multiple series, adaptive or fixed y-range, a sliding time window,
hover crosshair with per-series readouts, gap handling for missing samples and
an explicit empty/unavailable message instead of invented values.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .theme import active_palette


@dataclass
class ChartSeries:
    name: str
    color: str
    points: list[tuple[float, float | None]] = field(default_factory=list)


class LineChart(QWidget):
    def __init__(
        self,
        title: str = "",
        *,
        unit: str = "",
        window_s: float = 300.0,
        fixed_max: float | None = None,
        min_height: int = 188,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.unit = unit
        self.window_s = max(10.0, float(window_s))
        self.fixed_max = fixed_max
        self.series: list[ChartSeries] = []
        self.empty_message = "Waiting for data…"
        self.setMinimumHeight(min_height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self._hover_x: float | None = None
        self._plot = QRectF()
        self._y_max = 1.0
        self._x_min = 0.0
        self._x_max = 1.0
        self._visible: list[ChartSeries] = []

    # ---- API ---------------------------------------------------------------------

    def set_series(self, series: list[ChartSeries]) -> None:
        self.series = series
        self.update()

    def set_window(self, window_s: float) -> None:
        self.window_s = max(10.0, float(window_s))
        self.update()

    def set_unit(self, unit: str) -> None:
        self.unit = unit
        self.update()

    def set_empty_message(self, message: str) -> None:
        self.empty_message = message
        self.update()

    # ---- interaction -------------------------------------------------------------

    def mouseMoveEvent(self, event: Any) -> None:
        pos = event.position()
        if self._plot.contains(pos) and self._has_data():
            self._hover_x = pos.x()
        else:
            self._hover_x = None
        self.update()

    def leaveEvent(self, event: Any) -> None:
        self._hover_x = None
        self.update()
        super().leaveEvent(event)

    # ---- painting ----------------------------------------------------------------

    def _has_data(self) -> bool:
        return any(any(v is not None for _, v in s.points) for s in self.series)

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        p = active_palette()
        w, h = float(self.width()), float(self.height())
        title_font = QFont(self.font())
        title_font.setPointSizeF(max(8.5, title_font.pointSizeF()))
        title_font.setWeight(QFont.DemiBold)
        small_font = QFont(self.font())
        small_font.setPointSizeF(max(7.5, self.font().pointSizeF() - 1.3))
        tiny_font = QFont(self.font())
        tiny_font.setPointSizeF(max(7.0, self.font().pointSizeF() - 2.0))

        # title
        painter.setFont(title_font)
        painter.setPen(QColor(p.text))
        painter.drawText(QRectF(2, 0, w - 4, 18), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        if not self._has_data():
            painter.setPen(QColor(p.text3))
            painter.setFont(small_font)
            painter.drawText(QRectF(4, 26, w - 8, h - 30), Qt.AlignCenter | Qt.TextWordWrap, self.empty_message)
            painter.end()
            return

        # plot rectangle
        left, right, top, bottom = 46.0, 14.0, 30.0, 22.0
        self._plot = QRectF(left, top, max(10.0, w - left - right), max(10.0, h - top - bottom))
        plot = self._plot

        all_x = [x for s in self.series for x, _ in s.points]
        x_max = max(all_x)
        x_min = x_max - self.window_s
        finite_y: list[float] = []
        self._visible = []
        for s in self.series:
            pts = [(x, y) for x, y in s.points if x >= x_min and y is not None]
            finite_y.extend(float(y) for _, y in pts if y is not None)
            self._visible.append(ChartSeries(s.name, s.color, pts))
        if not finite_y:
            self._plot = QRectF()
            painter.setPen(QColor(p.text3))
            painter.setFont(small_font)
            painter.drawText(QRectF(4, 26, w - 8, h - 30), Qt.AlignCenter | Qt.TextWordWrap, self.empty_message)
            painter.end()
            return

        raw_max = max(finite_y)
        y_max = self.fixed_max if self.fixed_max is not None else _nice_ceiling(max(raw_max * 1.15, 1e-9))
        y_max = max(float(y_max), 1e-9)
        self._y_max, self._x_min, self._x_max = y_max, x_min, x_max

        def map_x(x: float) -> float:
            return plot.left() + (x - x_min) / max(1e-9, self.window_s) * plot.width()

        def map_y(y: float) -> float:
            return plot.bottom() - max(0.0, min(y_max, y)) / y_max * plot.height()

        # grid + y labels
        painter.setFont(tiny_font)
        for i in range(5):
            frac = i / 4.0
            y = plot.bottom() - frac * plot.height()
            painter.setPen(QPen(QColor(p.border_soft), 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            label = _format_tick(y_max * frac, y_max)
            painter.setPen(QColor(p.text3))
            painter.drawText(QRectF(0, y - 8, left - 8, 16), Qt.AlignRight | Qt.AlignVCenter, label)

        # x labels (clock times)
        for i in range(5):
            frac = i / 4.0
            x = plot.left() + frac * plot.width()
            ts = x_min + frac * self.window_s
            painter.setPen(QPen(QColor(p.border_soft), 1))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            painter.setPen(QColor(p.text3))
            fmt = "%H:%M:%S" if self.window_s <= 180 else "%H:%M"
            label = time.strftime(fmt, time.localtime(ts))
            # Keep the first/last labels inside the widget instead of clipping at the plot edge.
            lx = x - 2.0 if i == 0 else (x - 66.0 if i == 4 else x - 34.0)
            align = Qt.AlignLeft if i == 0 else (Qt.AlignRight if i == 4 else Qt.AlignHCenter)
            painter.drawText(QRectF(lx, plot.bottom() + 4, 68, 14), align | Qt.AlignVCenter, label)

        # clip to plot for series
        painter.save()
        painter.setClipRect(plot.adjusted(-1, -2, 1, 2))
        for s in self._visible:
            pts = [(map_x(x), map_y(float(y))) for x, y in s.points if y is not None]
            if not pts:
                continue
            color = QColor(s.color)
            if len(pts) >= 2:
                # area fill
                area = QPainterPath()
                area.moveTo(pts[0][0], plot.bottom())
                for px, py in pts:
                    area.lineTo(px, py)
                area.lineTo(pts[-1][0], plot.bottom())
                area.closeSubpath()
                fill = QColor(color)
                fill.setAlpha(26)
                painter.fillPath(area, fill)
                path = QPainterPath()
                path.moveTo(*pts[0])
                for px, py in pts[1:]:
                    path.lineTo(px, py)
                pen = QPen(color, 2.0)
                pen.setJoinStyle(Qt.RoundJoin)
                pen.setCapStyle(Qt.RoundCap)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(path)
            # last point
            lx, ly = pts[-1]
            painter.setPen(QPen(QColor(p.surface), 2))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(lx, ly), 3.6, 3.6)
        painter.restore()

        # legend (top-right) with latest values
        painter.setFont(small_font)
        legend_widths: list[tuple[ChartSeries, str, float]] = []
        metrics = painter.fontMetrics()
        for s in self.series:
            vals = [y for _, y in s.points if y is not None]
            suffix = f" {self.unit}" if self.unit else ""
            text = f"{s.name}  {_format_tick(vals[-1], y_max)}{suffix}" if vals else f"{s.name}  —"
            legend_widths.append((s, text, metrics.horizontalAdvance(text) + 22.0))
        lx = w - 12.0
        for s, text, width in reversed(legend_widths):
            lx -= width
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(s.color))
            painter.drawEllipse(QPointF(lx + 4, 10), 3.2, 3.2)
            painter.setPen(QColor(p.text2))
            painter.drawText(QRectF(lx + 13, 1, width - 10, 18), Qt.AlignLeft | Qt.AlignVCenter, text)

        # hover crosshair + tooltip
        if self._hover_x is not None and plot.contains(QPointF(self._hover_x, plot.center().y())):
            target_ts = x_min + (self._hover_x - plot.left()) / plot.width() * self.window_s
            rows: list[tuple[str, str, str]] = []
            sample_ts: float | None = None
            for s in self._visible:
                nearest = min(s.points, key=lambda item: abs(item[0] - target_ts), default=None)
                if nearest is None:
                    continue
                # Only consider points reasonably close to the cursor.
                tolerance = self.window_s * (12.0 / max(1.0, plot.width()))
                if abs(nearest[0] - target_ts) > tolerance:
                    continue
                sample_ts = nearest[0] if sample_ts is None else sample_ts
                rows.append((s.name, s.color, f"{_format_tick(float(nearest[1]), y_max)}{(' ' + self.unit) if self.unit else ''}"))
                hx, hy = map_x(nearest[0]), map_y(float(nearest[1]))
                painter.setPen(QPen(QColor(s.color), 1.5))
                painter.setBrush(QColor(p.surface))
                painter.drawEllipse(QPointF(hx, hy), 3.5, 3.5)
            if rows and sample_ts is not None:
                cx = map_x(sample_ts)
                pen = QPen(QColor(p.border_strong), 1)
                pen.setStyle(Qt.DashLine)
                painter.setPen(pen)
                painter.drawLine(QPointF(cx, plot.top()), QPointF(cx, plot.bottom()))
                tip_w = 150.0
                tip_h = 22.0 + 16.0 * len(rows)
                tx = cx + 12
                if tx + tip_w > w - 4:
                    tx = cx - tip_w - 12
                ty = plot.top() + 6
                card = QRectF(tx, ty, tip_w, tip_h)
                painter.setPen(QPen(QColor(p.border), 1))
                painter.setBrush(QColor(p.elevated))
                painter.drawRoundedRect(card, 7, 7)
                painter.setPen(QColor(p.text2))
                painter.setFont(tiny_font)
                painter.drawText(QRectF(tx + 9, ty + 4, tip_w - 18, 16), Qt.AlignLeft | Qt.AlignVCenter,
                                 time.strftime("%H:%M:%S", time.localtime(sample_ts)))
                painter.setFont(small_font)
                for idx, (name, color, value) in enumerate(rows):
                    ry = ty + 21 + idx * 16
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor(color))
                    painter.drawEllipse(QPointF(tx + 12, ry + 8), 3.0, 3.0)
                    painter.setPen(QColor(p.text2))
                    painter.drawText(QRectF(tx + 20, ry, 80, 16), Qt.AlignLeft | Qt.AlignVCenter, name)
                    painter.setPen(QColor(p.text))
                    painter.drawText(QRectF(tx + 70, ry, tip_w - 78, 16), Qt.AlignRight | Qt.AlignVCenter, value)
        painter.end()


def _nice_ceiling(value: float) -> float:
    if value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    fraction = value / (10 ** exponent)
    for nice in (1.0, 2.0, 2.5, 5.0, 10.0):
        if fraction <= nice:
            return nice * (10 ** exponent)
    return 10 * (10 ** exponent)


def _format_tick(value: float, y_max: float) -> str:
    if y_max <= 4:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    if y_max <= 30:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if y_max >= 1000:
        return f"{value:,.0f}"
    return f"{value:.0f}"
