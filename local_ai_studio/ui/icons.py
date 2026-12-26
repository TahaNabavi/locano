"""Hand-drawn SVG icon set and application logo rendering.

Icons are 24×24 stroke glyphs rendered with QSvgRenderer at 2× density, so they
stay crisp on high-DPI displays. No emoji or bitmap assets are used anywhere in
the interface.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer

from ..paths import resource_path
from .theme import active_palette

_ICONS: dict[str, str] = {
    "overview": '<rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="7" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/><path d="M3 17.5l9 5 9-5"/>',
    "chat": '<path d="M21 12a8 8 0 0 1-8 8H4l2.2-3.2A8 8 0 1 1 21 12z"/><path d="M8.5 11.5h.01M12 11.5h.01M15.5 11.5h.01"/>',
    "flask": '<path d="M9 3h6"/><path d="M10 3v6l-5.2 9.2A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.8L14 9V3"/><path d="M7.5 15h9"/>',
    "server": '<rect x="3" y="4" width="18" height="7" rx="2"/><rect x="3" y="13" width="18" height="7" rx="2"/><path d="M7 7.5h.01M7 16.5h.01M11 7.5h6M11 16.5h6"/>',
    "activity": '<path d="M3 12h4l2.5-7 5 14 2.5-7h4"/>',
    "gear": '<circle cx="12" cy="12" r="3.2"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M18.7 5.3l-2.1 2.1M7.4 16.6l-2.1 2.1"/>',
    "sliders": '<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/><circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "minus": '<path d="M5 12h14"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.6-3.6"/>',
    "refresh": '<path d="M20 11a8 8 0 0 0-14.6-3.8L4 9"/><path d="M4 4v5h5"/><path d="M4 13a8 8 0 0 0 14.6 3.8L20 15"/><path d="M20 20v-5h-5"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "folder-open": '<path d="M3 8V6a2 2 0 0 1 2-2h4l2 2.5h7a2 2 0 0 1 2 2V10"/><path d="M3 10h18l-2 8a2 2 0 0 1-2 1.6H5A2 2 0 0 1 3 18z"/>',
    "download": '<path d="M12 3v12"/><path d="M7 11l5 5 5-5"/><path d="M4 19h16"/>',
    "upload": '<path d="M12 16V4"/><path d="M7 8l5-5 5 5"/><path d="M4 20h16"/>',
    "play": '<path d="M7 4.5l12 7.5-12 7.5z"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    "restart": '<path d="M4 12a8 8 0 1 0 2.4-5.7L4 8.5"/><path d="M4 4v4.5h4.5"/>',
    "send": '<path d="M4 12l16-8-5.5 16-3.3-6.2z"/><path d="M11.2 13.8L20 4"/>',
    "copy": '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>',
    "check": '<path d="M4.5 12.5l5 5 10-11"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "trash": '<path d="M4 7h16"/><path d="M9 7V4.5h6V7"/><path d="M6 7l1 13h10l1-13"/><path d="M10 11v5.5M14 11v5.5"/>',
    "edit": '<path d="M4 20h4L19.5 8.5a2.1 2.1 0 0 0-3-3L5 17v3z"/><path d="M14.5 7.5l2.5 2.5"/>',
    "warning": '<path d="M12 3.5l9.5 16.5h-19z"/><path d="M12 10v4.5M12 17.6h.01"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.5h.01"/>',
    "chevron-down": '<path d="M6 9l6 6 6-6"/>',
    "chevron-up": '<path d="M6 15l6-6 6 6"/>',
    "chevron-right": '<path d="M9 6l6 6-6 6"/>',
    "chevron-left": '<path d="M15 6l-6 6 6 6"/>',
    "pause": '<path d="M8 5v14M16 5v14"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "gpu": '<rect x="2.5" y="6" width="19" height="12" rx="2"/><circle cx="8.5" cy="12" r="2.5"/><path d="M14 10h4M14 14h4M6 18v2.5M18 18v2.5"/>',
    "memory": '<rect x="3" y="7" width="18" height="10" rx="2"/><path d="M7 10v4M11 10v4M15 10v4M19 10v4"/><path d="M6 17v3M10 17v3M14 17v3M18 17v3"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
    "external": '<path d="M14 4h6v6"/><path d="M20 4l-9 9"/><path d="M19 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h4"/>',
    "sparkles": '<path d="M11 3l1.9 5.3L18 10l-5.1 1.7L11 17l-1.9-5.3L4 10l5.1-1.7z"/><path d="M18.5 14.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z"/>',
    "bolt": '<path d="M13 2.5L4.5 13.5H11l-1 8 8.5-11H12z"/>',
    "shield": '<path d="M12 3l8 3v5.5c0 4.6-3.2 8.4-8 9.5-4.8-1.1-8-4.9-8-9.5V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/><path d="M12 3c2.8 2.6 4.2 5.6 4.2 9s-1.4 6.4-4.2 9c-2.8-2.6-4.2-5.6-4.2-9S9.2 5.6 12 3z"/>',
    "terminal": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9l3.5 3L7 15M13 15h4"/>',
    "file": '<path d="M6 2.5h8l4.5 4.5v14.5H6z"/><path d="M14 2.5V7h4.5"/><path d="M9 12h6M9 16h6"/>',
    "thumbs-up": '<path d="M7 11v9H3.5v-9z"/><path d="M7 11l4-7.5c1.4 0 2.3 1 2.3 2.5V9h5.2a2 2 0 0 1 2 2.4l-1.4 7a2 2 0 0 1-2 1.6H7"/>',
    "maximize": '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
    "hash": '<path d="M9 3L7 21M17 3l-2 18M4 9h16M3 15h16"/>',
    "list": '<path d="M8 6h13M8 12h13M8 18h13"/><path d="M3.5 6h.01M3.5 12h.01M3.5 18h.01"/>',
    "alert-circle": '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.6h.01"/>',
    "chip": '<rect x="5" y="5" width="14" height="14" rx="1.5"/><rect x="9" y="9" width="6" height="6" rx="0.8"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "cube": '<path d="M12 2.8l8 4.6v9.2l-8 4.6-8-4.6V7.4z"/><path d="M4 7.4l8 4.6 8-4.6M12 12v9.2"/>',
    "database": '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v6c0 1.66 3.58 3 8 3s8-1.34 8-3V6"/><path d="M4 12v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6"/>',
    "radar": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><path d="M12 12l6.4-6.4"/><circle cx="12" cy="12" r="1"/>',
    "scan": '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M4 12h16"/>',
    "power": '<path d="M12 3v9"/><path d="M6.6 6.6a8 8 0 1 0 10.8 0"/>',
    "logs": '<path d="M5 4h14v16H5z"/><path d="M8 8h8M8 12h8M8 16h5"/>',
    "gauge": '<path d="M4 18a9 9 0 1 1 16 0"/><path d="M12 13l4.5-4.5"/><circle cx="12" cy="14" r="1.6"/>',
    "cpu2": '<rect x="4" y="4" width="16" height="16" rx="1.5"/><path d="M9 9h6v6H9z"/>',
}


def svg_markup(name: str, color: str, size: int = 18, stroke: float = 1.7) -> str:
    body = _ICONS.get(name, _ICONS["info"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg>'
    )


@lru_cache(maxsize=512)
def pixmap(name: str, color: str, size: int = 18) -> QPixmap:
    scale = 2
    image = QImage(size * scale, size * scale, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    renderer = QSvgRenderer(QByteArray(svg_markup(name, color, size).encode("utf-8")))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing, True)
    renderer.render(painter)
    painter.end()
    pix = QPixmap.fromImage(image)
    pix.setDevicePixelRatio(float(scale))
    return pix


def icon(name: str, color: str | None = None, size: int = 18) -> QIcon:
    if color is None:
        color = active_palette().text2
    return QIcon(pixmap(name, color, size))


def icon_label_color(tone: str = "accent") -> str:
    p = active_palette()
    return {
        "accent": p.accent, "success": p.success, "warning": p.warning,
        "danger": p.danger, "info": p.info, "neutral": p.text2, "text": p.text,
    }.get(tone, p.text2)


def draw_logo(size: int = 64) -> QPixmap:
    """The Locano mark: a precision-cut "L" rune with a signal node on a dark tile.

    Flat, geometric and monochrome-accent — no gradient glow. The mark reads as a
    control-panel glyph rather than a generic sparkle.
    """
    scale = 2
    image = QImage(size * scale, size * scale, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    p = active_palette()
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.scale(scale, scale)
    r = size * 0.20
    # dark graphite tile with a crisp accent frame
    painter.setPen(QPen(QColor(p.accent), max(1.0, size * 0.035)))
    painter.setBrush(QColor(p.input_bg if hasattr(p, "input_bg") else "#07090C"))
    painter.drawRoundedRect(QRectF(1.5, 1.5, size - 3, size - 3), r, r)
    # corner registration ticks
    pen = QPen(QColor(p.accent_border), max(1.0, size * 0.028))
    painter.setPen(pen)
    tick = size * 0.16
    inset = size * 0.16
    inset_x, inset_y = inset, inset
    painter.drawLine(QPointF(inset_x, inset_y), QPointF(inset_x + tick, inset_y))
    painter.drawLine(QPointF(inset_x, inset_y), QPointF(inset_x, inset_y + tick))
    painter.drawLine(QPointF(size - inset_x - tick, size - inset_y), QPointF(size - inset_x, size - inset_y))
    painter.drawLine(QPointF(size - inset_x, size - inset_y - tick), QPointF(size - inset_x, size - inset_y))
    # the "L" rune: vertical stem + angular foot, drawn as precise polygons
    unit = size / 24.0
    stem_w = 3.4 * unit
    x0 = 6.6 * unit
    top = 5.4 * unit
    bottom = 18.6 * unit
    foot_end = 17.4 * unit
    accent = QColor(p.accent)
    painter.setPen(Qt.NoPen)
    painter.setBrush(accent)
    # stem
    painter.drawRect(QRectF(x0, top, stem_w, bottom - top))
    # foot (angled notch cut)
    foot = QPolygonF([
        QPointF(x0, bottom - stem_w),
        QPointF(x0 + stem_w, bottom - stem_w),
        QPointF(foot_end, bottom - stem_w),
        QPointF(foot_end - 1.6 * unit, bottom),
        QPointF(x0, bottom),
    ])
    painter.drawPolygon(foot)
    # signal nodes along the trailing edge
    painter.setBrush(QColor(p.text))
    node = 1.25 * unit
    painter.drawEllipse(QPointF(foot_end - 3.4 * unit, bottom - stem_w - 3.2 * unit), node, node)
    painter.setBrush(accent)
    painter.drawEllipse(QPointF(foot_end - 6.6 * unit, bottom - stem_w - 3.2 * unit), node * 0.8, node * 0.8)
    # vertical telemetry ticks to the right of the stem
    painter.setPen(QPen(QColor(p.accent_border), max(1.0, size * 0.03)))
    for i, h in enumerate((3.6, 6.4, 2.4)):
        y = top + i * 3.6 * unit
        painter.drawLine(QPointF(13.0 * unit, y), QPointF(13.0 * unit + h * unit, y))
    painter.end()
    result = QPixmap.fromImage(image)
    result.setDevicePixelRatio(float(scale))
    return result


def app_icon() -> QIcon:
    ico = resource_path("assets", "icon.ico")
    if ico.exists():
        loaded = QIcon(str(ico))
        if not loaded.isNull():
            return loaded
    result = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        result.addPixmap(draw_logo(size))
    return result


def clear_icon_cache() -> None:
    pixmap.cache_clear()
