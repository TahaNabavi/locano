"""Reusable Qt widgets: cards, banners, stat tiles, form controls and parameter editors."""

from __future__ import annotations

import time
from typing import Any, Callable

import math
import re

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox,
    QStackedWidget, QVBoxLayout, QWidget,
)

from ..data.types import GenerationParams, Preset
from .icons import icon, icon_label_color, pixmap
from .theme import active_palette, blend

# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def set_prop(widget: QWidget, name: str, value: Any) -> None:
    """Set a dynamic property and re-evaluate the stylesheet for that widget."""
    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    repolish(widget)


def refresh_icons(root: QWidget) -> None:
    """Re-tint every IconBadge under ``root`` after a theme switch."""
    for badge in root.findChildren(IconBadge):
        try:
            badge.set_tone(badge._tone)
        except Exception:
            pass


def repolish(widget: QWidget) -> None:
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def icon_button(
    icon_name: str,
    tooltip: str = "",
    *,
    variant: str = "ghost",
    tone: str | None = None,
    size: int = 17,
    button_size: int = 30,
    text: str = "",
) -> QPushButton:
    btn = QPushButton()
    if text:
        btn.setText(text)
    btn.setIcon(icon(icon_name, tone or (active_palette().text2 if variant == "ghost" else None), size))
    btn.setIconSize(QSize(size, size))
    btn.setProperty("variant", variant)
    if not text:
        btn.setProperty("size", "icon")
        btn.setFixedSize(button_size, button_size)
    btn.setCursor(Qt.PointingHandCursor)
    if tooltip:
        btn.setToolTip(tooltip)
    btn.setAccessibleName(tooltip or icon_name)
    btn.setFocusPolicy(Qt.StrongFocus)
    return btn


def make_button(
    text: str,
    *,
    variant: str = "secondary",
    icon_name: str | None = None,
    icon_color: str | None = None,
    tooltip: str = "",
    small: bool = False,
    parent: QWidget | None = None,
) -> QPushButton:
    btn = QPushButton(text, parent)
    btn.setProperty("variant", variant)
    if small:
        btn.setProperty("size", "sm")
    if icon_name:
        if icon_color is None:
            p = active_palette()
            icon_color = p.on_accent if variant == "primary" else (
                p.accent_hover if variant == "link" else (p.danger if variant == "danger" else p.text2)
            )
            if variant == "primary":
                icon_color = p.on_accent
            elif variant in ("secondary",):
                icon_color = p.text
        btn.setIcon(icon(icon_name, icon_color, 16 if small else 17))
        btn.setIconSize(QSize(16 if small else 17, 16 if small else 17))
    if tooltip:
        btn.setToolTip(tooltip)
    btn.setCursor(Qt.PointingHandCursor)
    return btn


def link_button(text: str, icon_name: str | None = None) -> QPushButton:
    return make_button(text, variant="link", icon_name=icon_name, small=True)


def caption(text: str, parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setObjectName("Caption")
    return label


def muted(text: str = "", *, small: bool = False, wrap: bool = False, parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setObjectName("MutedSmall" if small else "Muted")
    label.setWordWrap(wrap)
    return label


def body_label(text: str = "", *, wrap: bool = True, parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setWordWrap(wrap)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


def hline() -> QFrame:
    line = QFrame()
    line.setObjectName("HLine")
    line.setFixedHeight(1)
    return line


def vline() -> QFrame:
    line = QFrame()
    line.setObjectName("VLine")
    line.setFixedWidth(1)
    return line


def clear_layout(layout: Any) -> None:
    """Remove and delete every item in a layout (including nested layouts)."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        child = item.layout()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
        elif child is not None:
            clear_layout(child)
            child.deleteLater()


def elide(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: max(1, limit - 1)].rstrip() + "…"


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def fmt_uptime(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "—"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def fmt_ago(ts: float | None) -> str:
    if not ts:
        return "never"
    delta = max(0, time.time() - ts)
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta // 60)} min ago"
    if delta < 86400:
        return f"{int(delta // 3600)} h ago"
    if delta < 86400 * 7:
        return f"{int(delta // 86400)} d ago"
    return time.strftime("%b %d, %Y", time.localtime(ts))


def fmt_clock(ts: float | None) -> str:
    if not ts:
        return "—"
    return time.strftime("%H:%M:%S", time.localtime(ts))


def fmt_datetime(ts: float | None) -> str:
    if not ts:
        return "—"
    return time.strftime("%b %d, %Y · %H:%M", time.localtime(ts))


def fmt_speed(bytes_per_s: float | None) -> str:
    if not bytes_per_s or bytes_per_s <= 0:
        return "0 B/s"
    value = float(bytes_per_s)
    for unit in ("B/s", "KB/s", "MB/s", "GB/s"):
        if value < 1024 or unit == "GB/s":
            return f"{value:.0f} {unit}" if unit == "B/s" else f"{value:.1f} {unit}"
        value /= 1024
    return "0 B/s"


def fmt_eta(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    seconds = int(max(0, seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"


def human_bytes(size: float | int | None) -> str:
    if size is None:
        return "—"
    value = float(size)
    if value < 0:
        return "—"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def set_combo_data(combo: QComboBox, value: Any) -> bool:
    for index in range(combo.count()):
        if combo.itemData(index) == value:
            combo.setCurrentIndex(index)
            return True
    return False


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class IconBadge(QLabel):
    """A softly tinted rounded square holding an icon."""

    def __init__(self, icon_name: str, tone: str = "accent", size: int = 34, icon_size: int = 18,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("IconBadge")
        self.setAlignment(Qt.AlignCenter)
        self.setFixedSize(size, size)
        self._icon_size = icon_size
        self._tone = tone
        self._icon_name = icon_name
        self.set_tone(tone)

    def set_tone(self, tone: str) -> None:
        self._tone = tone
        self.setProperty("tone", tone)
        self.setPixmap(pixmap(self._icon_name, icon_label_color(tone), self._icon_size))
        repolish(self)

    def set_icon(self, name: str, tone: str | None = None) -> None:
        self._icon_name = name
        if tone is not None:
            self._tone = tone
        self.setProperty("tone", self._tone)
        self.setPixmap(pixmap(name, icon_label_color(self._tone), self._icon_size))
        repolish(self)


class Card(QFrame):
    """HUD panel: hairline border, optional header and painted corner registration ticks."""

    def __init__(
        self,
        title: str = "",
        subtitle: str = "",
        icon_name: str | None = None,
        tone: str = "",
        *,
        margins: tuple[int, int, int, int] = (16, 13, 16, 14),
        spacing: int = 9,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._tone = tone
        if tone:
            self.setProperty("tone", tone)
        root = QVBoxLayout(self)
        root.setContentsMargins(*margins)
        root.setSpacing(spacing)
        self._header: QWidget | None = None
        self.header_actions: QHBoxLayout | None = None
        self.title_label: QLabel | None = None
        self.subtitle_label: QLabel | None = None
        if title or icon_name:
            self._header = QWidget()
            header_layout = QHBoxLayout(self._header)
            header_layout.setContentsMargins(0, 0, 0, 0)
            header_layout.setSpacing(9)
            if icon_name:
                badge = IconBadge(icon_name, "accent", 26, 14)
                header_layout.addWidget(badge, 0, Qt.AlignTop)
            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(1)
            self.title_label = QLabel(title)
            self.title_label.setObjectName("CardTitle")
            text_col.addWidget(self.title_label)
            self.subtitle_label = QLabel(subtitle)
            self.subtitle_label.setObjectName("CardSubtitle")
            self.subtitle_label.setWordWrap(True)
            self.subtitle_label.setVisible(bool(subtitle))
            text_col.addWidget(self.subtitle_label)
            header_layout.addLayout(text_col, 1)
            self.header_actions = QHBoxLayout()
            self.header_actions.setSpacing(4)
            header_layout.addLayout(self.header_actions)
            root.addWidget(self._header)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(spacing)
        root.addLayout(self.body, 1)

    def paintEvent(self, event: Any) -> None:
        super().paintEvent(event)
        p = active_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        tone = self._tone or ""
        tick = {
            "accent": p.accent, "info": p.info, "warning": p.warning,
            "error": p.danger, "danger": p.danger, "success": p.success,
        }.get(tone, p.accent)
        # top-left accent tick
        pen = QPen(QColor(tick), 1)
        painter.setPen(pen)
        painter.drawLine(10, 0, 30, 0)
        # corner registration marks (top-right & bottom-left)
        painter.setPen(QPen(QColor(p.border), 1))
        w, h = self.width(), self.height()
        painter.drawLine(w - 5, 1, w - 1, 1)
        painter.drawLine(w - 1, 1, w - 1, 5)
        painter.drawLine(1, h - 5, 1, h - 1)
        painter.drawLine(1, h - 1, 5, h - 1)
        painter.end()

    def add_action(self, widget: QWidget) -> None:
        if self.header_actions is not None:
            self.header_actions.addWidget(widget)

    def set_subtitle(self, text: str) -> None:
        if self.subtitle_label is not None:
            self.subtitle_label.setText(text)
            self.subtitle_label.setVisible(bool(text))

    def set_title(self, text: str) -> None:
        if self.title_label is not None:
            self.title_label.setText(text)


class StatTile(Card):
    """Compact telemetry tile: micro-label, live value with skeleton loading state, sub-line."""

    def __init__(self, icon_name: str, label: str, tone: str = "accent", parent: QWidget | None = None) -> None:
        super().__init__(margins=(14, 10, 14, 12), spacing=4, parent=parent)
        self._tone = tone
        self.setProperty("tone", "")
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        self._label = QLabel(label.upper())
        self._label.setObjectName("StatLabel")
        top.addWidget(self._label, 1)
        self.badge = IconBadge(icon_name, tone, 22, 13)
        top.addWidget(self.badge, 0, Qt.AlignRight)
        self.body.addLayout(top)
        self._value_stack = QStackedWidget()
        self._value_stack.setFixedHeight(30)
        self._value_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.value_label = QLabel("—")
        self.value_label.setObjectName("StatValue")
        self.value_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._value_stack.addWidget(self.value_label)
        self._skeleton = ShimmerBlock(height=20)
        sk_wrap = QWidget()
        sk_lay = QHBoxLayout(sk_wrap)
        sk_lay.setContentsMargins(0, 3, 0, 3)
        sk_lay.addWidget(self._skeleton, 1)
        self._value_stack.addWidget(sk_wrap)
        self.body.addWidget(self._value_stack)
        self.sub_label = QLabel("")
        self.sub_label.setObjectName("StatSub")
        self.sub_label.setWordWrap(True)
        self.body.addWidget(self.sub_label)
        self.setMinimumHeight(96)
        self._loading = False

    def set_loading(self, loading: bool = True, sub: str = "Waiting for first sample…") -> None:
        self._loading = loading
        self._value_stack.setCurrentIndex(1 if loading else 0)
        if loading:
            self.sub_label.setText(sub)
            self.sub_label.show()

    def set_value(self, value: str, sub: str = "", tone: str | None = None, tooltip: str = "") -> None:
        if self._loading:
            self._loading = False
            self._value_stack.setCurrentIndex(0)
        self.value_label.setText(value)
        self.sub_label.setText(sub)
        self.sub_label.setVisible(bool(sub))
        if tooltip:
            self.setToolTip(tooltip)
        if tone is not None and tone != self._tone:
            self._tone = tone
            self.badge.set_tone(tone)

    def set_icon(self, icon_name: str, tone: str | None = None) -> None:
        if tone:
            self._tone = tone
        self.badge.set_icon(icon_name, self._tone)


class ListRow(QFrame):
    """Clickable rounded row used for conversation and model lists."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ListRow")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)

    def mouseReleaseEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class PageHeader(QWidget):
    """HUD page header: eyebrow, display title, subtitle, actions and an accent rule."""

    def __init__(
        self, title: str, subtitle: str = "", parent: QWidget | None = None, *, eyebrow: str | None = None,
    ) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        eyebrow_row = QHBoxLayout()
        eyebrow_row.setContentsMargins(0, 0, 0, 0)
        eyebrow_row.setSpacing(8)
        tick = QFrame()
        tick.setObjectName("AccentRule")
        tick.setFixedSize(22, 2)
        eyebrow_row.addWidget(tick, 0, Qt.AlignVCenter)
        self.eyebrow_label = QLabel(eyebrow or f"LOCANO // {title.upper()}")
        self.eyebrow_label.setObjectName("PageOverline")
        eyebrow_row.addWidget(self.eyebrow_label, 1)
        col.addLayout(eyebrow_row)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("PageTitle")
        col.addWidget(self.title_label)
        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("PageSubtitle")
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setVisible(bool(subtitle))
        col.addWidget(self.subtitle_label)
        row.addLayout(col, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        row.addLayout(self.actions)
        outer.addLayout(row)
        rule = QHBoxLayout()
        rule.setContentsMargins(0, 0, 0, 0)
        rule.setSpacing(0)
        head = QFrame()
        head.setObjectName("HeaderRuleAccent")
        head.setFixedSize(54, 1)
        rule.addWidget(head)
        tail = QFrame()
        tail.setObjectName("HeaderRule")
        tail.setFixedHeight(1)
        rule.addWidget(tail, 1)
        outer.addLayout(rule)

    def add_action(self, widget: QWidget) -> None:
        self.actions.addWidget(widget, 0, Qt.AlignVCenter)

    def set_subtitle(self, text: str) -> None:
        self.subtitle_label.setText(text)
        self.subtitle_label.setVisible(bool(text))

    def set_eyebrow(self, text: str) -> None:
        self.eyebrow_label.setText(text)


class Pill(QLabel):
    def __init__(self, text: str = "", tone: str = "neutral", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("Pill")
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._tone = tone
        self.setProperty("tone", tone)

    def set(self, text: str, tone: str = "neutral") -> None:
        self.setText(text)
        self._tone = tone
        self.setProperty("tone", tone)
        repolish(self)

    def set_tone(self, tone: str) -> None:
        self._tone = tone
        self.setProperty("tone", tone)
        repolish(self)


class Banner(QFrame):
    """Inline status / error message with optional action button."""

    action_clicked = Signal()

    def __init__(self, text: str = "", tone: str = "info", *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Banner")
        self._tone = tone
        self.setProperty("tone", tone)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 9, 12, 9)
        row.setSpacing(9)
        self._icon = QLabel()
        self._icon.setFixedSize(18, 18)
        row.addWidget(self._icon, 0, Qt.AlignTop)
        self._label = QLabel(text)
        self._label.setObjectName("BannerText")
        self._label.setWordWrap(True)
        self._label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self._label, 1)
        self._action = QPushButton()
        self._action.setProperty("variant", "subtle")
        self._action.setProperty("size", "sm")
        self._action.setCursor(Qt.PointingHandCursor)
        self._action.clicked.connect(self.action_clicked.emit)
        self._action.hide()
        row.addWidget(self._action, 0, Qt.AlignVCenter)
        self._paint_icon()
        if not text:
            self.hide()

    def _paint_icon(self) -> None:
        name = {"info": "info", "warning": "warning", "error": "warning", "success": "check"}.get(self._tone, "info")
        self._icon.setPixmap(pixmap(name, icon_label_color(self._tone if self._tone != "error" else "danger"), 18))

    def set_message(self, text: str, tone: str = "info") -> None:
        self._tone = tone
        self.setProperty("tone", tone)
        self._paint_icon()
        repolish(self)
        self._label.setText(text)
        self.setVisible(bool(text.strip()))

    def set_action(self, text: str, callback: Callable[[], None] | None = None) -> None:
        try:
            self._action.clicked.disconnect()
        except (RuntimeError, TypeError):
            pass
        if text and callback is not None:
            self._action.setText(text)
            self._action.clicked.connect(callback)
            self._action.show()
        else:
            self._action.hide()

    def clear(self) -> None:
        self._label.setText("")
        self.hide()


class EmptyState(QWidget):
    action_clicked = Signal()

    def __init__(
        self,
        icon_name: str,
        title: str,
        text: str = "",
        action_text: str = "",
        *,
        tone: str = "neutral",
        compact: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        if compact:
            outer.setContentsMargins(16, 10, 16, 10)
            outer.setSpacing(5)
        else:
            outer.setContentsMargins(24, 28, 24, 28)
            outer.setSpacing(10)
        outer.addStretch(1)
        badge = IconBadge(icon_name, tone, 32 if compact else 56, 16 if compact else 28)
        outer.addWidget(badge, 0, Qt.AlignHCenter)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("EmptyTitle")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setWordWrap(True)
        outer.addWidget(self.title_label)
        self.text_label = QLabel(text)
        self.text_label.setObjectName("EmptyText")
        self.text_label.setAlignment(Qt.AlignCenter)
        self.text_label.setWordWrap(True)
        self.text_label.setMaximumWidth(460)
        outer.addWidget(self.text_label, 0, Qt.AlignHCenter)
        self._button = make_button(action_text, variant="secondary", icon_name="plus")
        self._button.clicked.connect(self.action_clicked.emit)
        self._button.setVisible(bool(action_text))
        outer.addWidget(self._button, 0, Qt.AlignHCenter)
        outer.addStretch(1)

    def set_content(self, icon_name: str, title: str, text: str, action_text: str = "") -> None:
        title_label = self.title_label
        self.title_label.setText(title)
        self.text_label.setText(text)
        self._button.setText(action_text)
        self._button.setVisible(bool(action_text))
        del title_label

    def set_action(self, text: str, callback: Callable[[], None]) -> None:
        try:
            self._button.clicked.disconnect()
        except (RuntimeError, TypeError):
            pass
        self._button.setText(text)
        self._button.setVisible(bool(text))
        self._button.clicked.connect(callback)


class ToggleSwitch(QAbstractButton):
    """Compact painted on/off switch (keyboard toggleable via Space)."""

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFixedSize(44, 24)
        self.setAccessibleName("Toggle")
        self.toggled.connect(lambda _: self.update())

    def sizeHint(self) -> QSize:
        return QSize(44, 24)

    def paintEvent(self, event: Any) -> None:
        p = active_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = self.rect().adjusted(2, 2, -2, -2)
        radius = rect.height() / 2
        if not self.isEnabled():
            track = QColor(p.elevated)
            knob = QColor(p.text3)
        elif self.isChecked():
            track = QColor(p.accent)
            knob = QColor(p.on_accent)
        else:
            track = QColor(p.elevated2)
            knob = QColor(p.text2)
        painter.setPen(Qt.NoPen)
        painter.setBrush(track)
        painter.drawRoundedRect(rect, radius, radius)
        diameter = rect.height() - 6
        x = rect.right() - diameter - 3 if self.isChecked() else rect.left() + 3
        painter.setBrush(knob)
        painter.drawEllipse(x, rect.top() + 3, diameter, diameter)
        if self.hasFocus():
            pen = painter.pen()
            pen.setColor(QColor(p.accent_border))
            pen.setWidth(1)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect.adjusted(-1, -1, 1, 1), radius + 1, radius + 1)
        painter.end()


class SearchField(QLineEdit):
    def __init__(self, placeholder: str = "Search…", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SearchField")
        self.setPlaceholderText(placeholder)
        self.setClearButtonEnabled(True)
        self.addAction(icon("search", active_palette().text3, 16), QLineEdit.LeadingPosition)
        self.setMinimumHeight(34)


class Toast(QLabel):
    """Transient notification pinned to the bottom-centre of its parent window."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("Toast")
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, text: str, tone: str = "info", duration_ms: int = 3600) -> None:
        self.setProperty("tone", tone)
        repolish(self)
        self.setText(text)
        self.setMaximumWidth(max(320, self.parentWidget().width() - 80) if self.parentWidget() else 520)
        self.adjustSize()
        parent = self.parentWidget()
        if parent is not None:
            x = (parent.width() - self.width()) // 2
            y = parent.height() - self.height() - 28
            self.move(max(12, x), max(12, y))
        self.raise_()
        self.show()
        self._timer.start(duration_ms)


class SliderControl(QWidget):
    """Labelled slider with a synchronised numeric spin box."""

    valueChanged = Signal(float)
    editingFinished = Signal()

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        step: float,
        decimals: int = 0,
        suffix: str = "",
        tooltip: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._step = float(step)
        self._decimals = int(decimals)
        self._loading = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        self.name_label = QLabel(label)
        self.name_label.setObjectName("Muted")
        if tooltip:
            self.name_label.setToolTip(tooltip)
            self.setToolTip(tooltip)
        top.addWidget(self.name_label, 1)
        if self._decimals > 0:
            self.spin: QDoubleSpinBox | QSpinBox = QDoubleSpinBox()
            self.spin.setDecimals(self._decimals)
            self.spin.setSingleStep(self._step)
            self.spin.setRange(self._min, self._max)
        else:
            self.spin = QSpinBox()
            self.spin.setSingleStep(max(1, int(self._step)))
            self.spin.setRange(int(self._min), int(self._max))
        self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(104)
        self.spin.setAlignment(Qt.AlignRight)
        self.spin.setKeyboardTracking(False)
        top.addWidget(self.spin)
        root.addLayout(top)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, max(1, round((self._max - self._min) / self._step)))
        self.slider.setSingleStep(1)
        self.slider.setPageStep(max(1, self.slider.maximum() // 10))
        self.slider.setFocusPolicy(Qt.StrongFocus)
        root.addWidget(self.slider)
        self.slider.valueChanged.connect(self._from_slider)
        if isinstance(self.spin, QDoubleSpinBox):
            self.spin.valueChanged.connect(self._from_spin_float)
        else:
            self.spin.valueChanged.connect(self._from_spin_int)
        self.spin.editingFinished.connect(self.editingFinished.emit)

    def _from_slider(self, index: int) -> None:
        value = self._min + index * self._step
        value = round(value, self._decimals) if self._decimals else int(round(value))
        self._set_spin(value, emit=True, source="slider")

    def _from_spin_float(self, value: float) -> None:
        self._set_spin(value, emit=True, source="spin")

    def _from_spin_int(self, value: int) -> None:
        self._set_spin(value, emit=True, source="spin")

    def _set_spin(self, value: float, *, emit: bool, source: str) -> None:
        if self._loading:
            return
        self._loading = True
        try:
            if self._decimals > 0:
                assert isinstance(self.spin, QDoubleSpinBox)
                self.spin.setValue(float(value))
            else:
                assert isinstance(self.spin, QSpinBox)
                self.spin.setValue(int(round(value)))
            index = round((float(value) - self._min) / self._step)
            index = max(0, min(self.slider.maximum(), index))
            if self.slider.value() != index:
                self.slider.setValue(index)
        finally:
            self._loading = False
        if emit:
            del source
            self.valueChanged.emit(self.value())

    def value(self) -> float:
        if self._decimals > 0:
            assert isinstance(self.spin, QDoubleSpinBox)
            return float(self.spin.value())
        assert isinstance(self.spin, QSpinBox)
        return float(self.spin.value())

    def set_value(self, value: float) -> None:
        self._set_spin(float(value), emit=False, source="api")

    def set_enabled(self, enabled: bool) -> None:
        self.slider.setEnabled(enabled)
        self.spin.setEnabled(enabled)


def parse_stop_text(text: str) -> list[str]:
    parts: list[str] = []
    current = ""
    escaped = False
    for ch in text:
        if escaped:
            if ch == "n":
                current += "\n"
            elif ch == "t":
                current += "\t"
            elif ch == "\\":
                current += "\\"
            else:
                current += ch
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == ",":
            if current:
                parts.append(current)
            current = ""
        else:
            current += ch
    if escaped:
        current += "\\"
    if current:
        parts.append(current)
    return parts


def format_stop_text(stops: list[str]) -> str:
    out = []
    for item in stops:
        out.append(item.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace(",", "\\,"))
    return ", ".join(out)


def parse_stop_text_safe(text: str) -> list[str]:
    """Like parse_stop_text but supports escaped commas."""
    parts: list[str] = []
    current = ""
    escaped = False
    for ch in text:
        if escaped:
            if ch == "n":
                current += "\n"
            elif ch == "t":
                current += "\t"
            elif ch == ",":
                current += ","
            elif ch == "\\":
                current += "\\"
            else:
                current += ch
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == ",":
            if current:
                parts.append(current)
            current = ""
        else:
            current += ch
    if escaped:
        current += "\\"
    if current:
        parts.append(current)
    return parts


class ParamsPanel(QWidget):
    """Sampling-parameter editor used by Chat, Playground and the preset editor.

    Emits ``params_changed(GenerationParams)`` whenever any control changes and
    ``preset_applied(Preset)`` when the user picks a preset from the combo.
    """

    params_changed = Signal(object)
    preset_applied = Signal(object)

    def __init__(self, *, show_presets: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._presets: dict[str, Preset] = {}
        self._loading = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(11)

        self.preset_row = QWidget()
        preset_layout = QVBoxLayout(self.preset_row)
        preset_layout.setContentsMargins(0, 0, 0, 0)
        preset_layout.setSpacing(5)
        preset_layout.addWidget(caption("PRESET"))
        self.preset_combo = QComboBox()
        self.preset_combo.setToolTip("Apply a saved sampling preset")
        self.preset_combo.activated.connect(self._preset_activated)
        preset_layout.addWidget(self.preset_combo)
        self.preset_row.setVisible(show_presets)
        root.addWidget(self.preset_row)

        self.temperature = SliderControl("Temperature", 0.0, 2.0, 0.05, 2, tooltip="Higher values make output more varied; 0 is greedy.")
        self.top_p = SliderControl("Top-p", 0.0, 1.0, 0.01, 2, tooltip="Nucleus sampling: only tokens within this cumulative probability are considered.")
        self.top_k = SliderControl("Top-k", 0.0, 1000.0, 1.0, 0, tooltip="Limit sampling to the k most likely tokens. 0 disables the limit.")
        self.min_p = SliderControl("Min-p", 0.0, 1.0, 0.01, 2, tooltip="Drop tokens whose probability is below this fraction of the best token.")
        self.repeat_penalty = SliderControl("Repeat penalty", 0.5, 2.0, 0.01, 2, tooltip="Penalise tokens that already appeared. 1.0 disables the penalty.")
        self.max_tokens = SliderControl("Max tokens", -1.0, 8192.0, 1.0, 0, tooltip="Maximum tokens to generate. -1 means no limit (bounded by context).")
        for control in (self.temperature, self.top_p, self.top_k, self.min_p, self.repeat_penalty, self.max_tokens):
            root.addWidget(control)
            control.valueChanged.connect(self._on_control_changed)

        seed_row = QHBoxLayout()
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_label = QLabel("Seed")
        seed_label.setObjectName("Muted")
        seed_label.setToolTip("-1 picks a random seed for each request; any other value makes sampling reproducible.")
        seed_row.addWidget(seed_label, 1)
        self.seed = QSpinBox()
        self.seed.setRange(-1, 2147483647)
        self.seed.setSpecialValueText("Random")
        self.seed.setFixedWidth(104)
        self.seed.setAlignment(Qt.AlignRight)
        self.seed.setKeyboardTracking(False)
        self.seed.setToolTip(seed_label.toolTip())
        self.seed.valueChanged.connect(self._on_seed_changed)
        seed_row.addWidget(self.seed)
        root.addLayout(seed_row)

        stop_label = caption("STOP SEQUENCES")
        root.addWidget(stop_label)
        self.stop_edit = QLineEdit()
        self.stop_edit.setPlaceholderText("Optional, comma-separated — e.g. ###, </answer>")
        self.stop_edit.setToolTip("Generation stops when one of these strings appears. Use \\n for a newline or \\, for a literal comma.")
        self.stop_edit.editingFinished.connect(self._on_stop_changed)
        root.addWidget(self.stop_edit)
        hint = muted("Separate multiple sequences with commas.", small=True)
        root.addWidget(hint)
        self.context_label = muted("", small=True, wrap=True)
        self.context_label.hide()
        root.addWidget(self.context_label)
        self.set_params(GenerationParams())

    # ---- presets ---------------------------------------------------------------

    def set_presets(self, presets: list[Preset], selected_id: str = "") -> None:
        self._presets = {p.id: p for p in presets}
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for preset in presets:
            self.preset_combo.addItem(preset.name, preset.id)
            self.preset_combo.setItemData(self.preset_combo.count() - 1, preset.description, Qt.ToolTipRole)
        self.preset_combo.addItem("Custom", "")
        self.select_preset(selected_id)
        self.preset_combo.blockSignals(False)

    def select_preset(self, preset_id: str) -> None:
        self.preset_combo.blockSignals(True)
        if not set_combo_data(self.preset_combo, preset_id or ""):
            set_combo_data(self.preset_combo, "")
        self.preset_combo.blockSignals(False)

    def current_preset_id(self) -> str:
        return str(self.preset_combo.currentData() or "")

    def _preset_activated(self, index: int) -> None:
        preset_id = str(self.preset_combo.itemData(index) or "")
        preset = self._presets.get(preset_id)
        if preset is None:
            return
        self.set_params(preset.params, preset_id=preset.id, emit=False)
        self.preset_applied.emit(preset)
        self.params_changed.emit(self.params())

    # ---- values ----------------------------------------------------------------

    def set_params(self, params: GenerationParams, preset_id: str | None = None) -> None:
        self._loading = True
        try:
            self.temperature.set_value(params.temperature)
            self.top_p.set_value(params.top_p)
            self.top_k.set_value(params.top_k)
            self.min_p.set_value(params.min_p)
            self.repeat_penalty.set_value(params.repeat_penalty)
            self.max_tokens.set_value(params.max_tokens)
            self.seed.blockSignals(True)
            self.seed.setValue(int(params.seed))
            self.seed.blockSignals(False)
            self.stop_edit.blockSignals(True)
            self.stop_edit.setText(format_stop_text(params.stop))
            self.stop_edit.blockSignals(False)
            if preset_id is not None:
                self.select_preset(preset_id)
        finally:
            self._loading = False

    def params(self) -> GenerationParams:
        return GenerationParams(
            temperature=round(float(self.temperature.value()), 4),
            top_p=round(float(self.top_p.value()), 4),
            top_k=int(self.top_k.value()),
            min_p=round(float(self.min_p.value()), 4),
            repeat_penalty=round(float(self.repeat_penalty.value()), 4),
            max_tokens=int(self.max_tokens.value()),
            seed=int(self.seed.value()),
            stop=parse_stop_text_safe(self.stop_edit.text()),
        )

    def set_enabled(self, enabled: bool) -> None:
        for control in (self.temperature, self.top_p, self.top_k, self.min_p, self.repeat_penalty, self.max_tokens):
            control.set_enabled(enabled)
        self.seed.setEnabled(enabled)
        self.stop_edit.setEnabled(enabled)
        self.preset_combo.setEnabled(enabled)

    def set_context_note(self, text: str) -> None:
        self.context_label.setText(text)
        self.context_label.setVisible(bool(text))

    def _mark_custom(self) -> None:
        current = self.current_preset_id()
        preset = self._presets.get(current)
        if preset is not None:
            current_params = self.params()
            if current_params.model_dump() != preset.params.model_dump():
                self.select_preset("")
        elif current:
            self.select_preset("")

    def _on_control_changed(self, _value: float) -> None:
        if self._loading:
            return
        self._mark_custom()
        self.params_changed.emit(self.params())

    def _on_seed_changed(self, _value: int) -> None:
        if self._loading:
            return
        self._mark_custom()
        self.params_changed.emit(self.params())

    def _on_stop_changed(self) -> None:
        if self._loading:
            return
        self._mark_custom()
        self.params_changed.emit(self.params())


class ShimmerBlock(QWidget):
    """Skeleton placeholder with a soft travelling highlight (for unknown-length waits)."""

    def __init__(self, height: int = 12, width: int | None = None, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._radius = 2.0
        self._phase = 0.0
        self.setFixedHeight(height)
        if width is not None:
            self.setFixedWidth(width)
            self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        else:
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._timer = QTimer(self)
        self._timer.setInterval(45)
        self._timer.timeout.connect(self._tick)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def _tick(self) -> None:
        self._phase = (self._phase + 0.04) % 1.0
        self.update()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def paintEvent(self, event: Any) -> None:
        p = active_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect())
        base = QColor(p.elevated)
        hi = QColor(blend(p.elevated, p.accent, 0.28))
        grad = QLinearGradient(rect.left(), 0, rect.right() + 1, 0)
        span = 0.36
        center = -span + self._phase * (1.0 + 2 * span)
        stops = [(0.0, base), (center - span, base), (center, hi), (center + span, base), (1.0, base)]
        for pos, color in stops:
            grad.setColorAt(max(0.0, min(1.0, pos)), color)
        painter.setPen(Qt.NoPen)
        painter.setBrush(grad)
        painter.drawRoundedRect(rect, self._radius, self._radius)
        painter.end()


class Spinner(QWidget):
    """Small rotating arc used for inline actions and headers."""

    def __init__(self, size: int = 16, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._size = size
        self._angle = 0
        self.setFixedSize(size, size)
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)

    def _tick(self) -> None:
        self._angle = (self._angle + 24) % 360
        self.update()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def paintEvent(self, event: Any) -> None:
        p = active_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(QColor(blend(p.elevated2, p.accent, 0.25)), max(1.5, self._size / 12))
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        m = pen.widthF() + 1.0
        rect = QRectF(m, m, self._size - 2 * m, self._size - 2 * m)
        painter.drawArc(rect, -self._angle * 16, 250 * 16)
        accent_pen = QPen(QColor(p.accent), pen.widthF())
        accent_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(accent_pen)
        painter.drawArc(rect, (-self._angle + 250) * 16, 60 * 16)
        painter.end()


class LoadingBar(QWidget):
    """Thin indeterminate progress sweep shown while real background work runs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._phase = 0.0
        self.setFixedHeight(2)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self.hide()

    # Compatibility with the previous QProgressBar-based API (always indeterminate).
    def setRange(self, _minimum: int, _maximum: int) -> None:  # noqa: N802
        pass

    def setTextVisible(self, _visible: bool) -> None:  # noqa: N802
        pass

    def _tick(self) -> None:
        self._phase = (self._phase + 0.028) % 1.0
        self.update()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def paintEvent(self, event: Any) -> None:
        p = active_palette()
        painter = QPainter(self)
        w = max(1, self.width())
        painter.fillRect(self.rect(), QColor(p.border_soft))
        seg = max(48.0, w * 0.24)
        x = -seg + self._phase * (w + seg)
        grad = QLinearGradient(x, 0, x + seg, 0)
        grad.setColorAt(0.0, QColor(0, 0, 0, 0))
        grad.setColorAt(0.5, QColor(p.accent))
        grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.fillRect(QRectF(x, 0, seg, self.height()), grad)
        painter.end()


class LoadingState(QWidget):
    """Inline loading block for a section that is still acquiring real data.

    ``mode="skeleton"`` shows placeholder rows matching the content layout;
    ``mode="bar"`` shows a spinner, status text and an indeterminate sweep.
    """

    def __init__(
        self,
        title: str = "Loading…",
        detail: str = "",
        *,
        mode: str = "skeleton",
        rows: int = 3,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("LoadingPanel")
        self._mode = mode
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 13)
        root.setSpacing(8)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        self.spinner = Spinner(15)
        head.addWidget(self.spinner)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("LoadingTitle")
        head.addWidget(self.title_label)
        self.detail_label = QLabel(detail)
        self.detail_label.setObjectName("LoadingDetail")
        self.detail_label.setWordWrap(True)
        head.addWidget(self.detail_label, 1)
        root.addLayout(head)
        self.bar = LoadingBar()
        if mode == "bar":
            self.bar.show()
            root.addWidget(self.bar)
        else:
            widths = (0.92, 0.74, 0.58, 0.66)
            for index in range(max(1, rows)):
                holder = QWidget()
                hl = QHBoxLayout(holder)
                hl.setContentsMargins(0, 0, 0, 0)
                hl.setSpacing(8)
                lead = ShimmerBlock(height=16, width=16)
                hl.addWidget(lead)
                fill = ShimmerBlock(height=12)
                stretch = int(max(4, widths[(index + 1) % len(widths)] * 10))
                hl.addWidget(fill, stretch)
                hl.addStretch(10 - stretch)
                root.addWidget(holder)

    def set_title(self, text: str) -> None:
        self.title_label.setText(text)

    def set_detail(self, text: str) -> None:
        self.detail_label.setText(text)


class ComposerEdit(QPlainTextEdit):
    """Multi-line composer that submits on Enter and inserts newlines on Shift+Enter."""

    submitted = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ComposerEdit")
        self.setPlaceholderText("Write a message…")
        self.setTabChangesFocus(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumHeight(52)
        self.setMaximumHeight(168)
        self._min_h = 52
        self.textChanged.connect(self._autosize)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
            self.submitted.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def _autosize(self) -> None:
        doc = self.document()
        doc.setTextWidth(max(120, self.viewport().width()))
        height = int(doc.size().height()) + 18
        self.setFixedHeight(max(self._min_h, min(self.maximumHeight(), height)))

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self._autosize)

    def set_plain(self, text: str) -> None:
        self.setPlainText(text)
        cursor = self.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.setTextCursor(cursor)
