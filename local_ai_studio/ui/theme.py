"""Design tokens and the application stylesheet (Qt Style Sheets).

The visual language is a calm, spacious dark workspace: deep navy backgrounds,
soft elevated cards, one accent hue per workspace and generous spacing. All
colours are derived from a small token set so the theme can switch at runtime.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..config.models import ACCENTS, THEMES
from ..paths import cache_dir

log = logging.getLogger(__name__)


def _rgb(hex_color: str) -> tuple[int, int, int]:
    text = hex_color.lstrip("#")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _hex(rgb: tuple[float, float, float]) -> str:
    return "#%02X%02X%02X" % tuple(max(0, min(255, round(v))) for v in rgb)


def blend(base: str, overlay: str, amount: float) -> str:
    """Mix ``amount`` of ``overlay`` into ``base`` (both hex colours)."""
    a, b = _rgb(base), _rgb(overlay)
    return _hex(tuple(a[i] + (b[i] - a[i]) * amount for i in range(3)))


def lighten(color: str, amount: float) -> str:
    return blend(color, "#FFFFFF", amount)


def darken(color: str, amount: float) -> str:
    return blend(color, "#000000", amount)


@dataclass(frozen=True)
class Palette:
    name: str
    bg: str
    sidebar: str
    surface: str
    elevated: str
    elevated2: str
    input_bg: str
    border: str
    border_soft: str
    border_strong: str
    text: str
    text2: str
    text3: str
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_soft: str
    accent_soft2: str
    accent_border: str
    on_accent: str
    success: str
    success_soft: str
    success_border: str
    warning: str
    warning_soft: str
    warning_border: str
    danger: str
    danger_soft: str
    danger_border: str
    info: str
    info_soft: str
    info_border: str


_BASES = {
    "dark": {
        "bg": "#0B0D12", "sidebar": "#10131B", "surface": "#141923", "elevated": "#1B2230",
        "elevated2": "#232C3D", "input_bg": "#0E131C", "border": "#263044", "border_soft": "#1C2432",
        "border_strong": "#35425B", "text": "#F2F5FA", "text2": "#929DB0", "text3": "#6C7A90",
        "success": "#39C98A", "warning": "#F2B65A", "danger": "#F2707C", "info": "#5B9BFF",
        "on_accent": "#0B0D12",
    },
    "midnight": {
        "bg": "#060A13", "sidebar": "#0A101C", "surface": "#0E1625", "elevated": "#152034",
        "elevated2": "#1D2C46", "input_bg": "#09101C", "border": "#233654", "border_soft": "#17253C",
        "border_strong": "#35507A", "text": "#F1F5FC", "text2": "#93A4C2", "text3": "#6B7F9F",
        "success": "#3ED6A0", "warning": "#F5BC63", "danger": "#F47286", "info": "#6AA8FF",
        "on_accent": "#060A13",
    },
}


def get_palette(theme: str = "dark", accent: str = "violet") -> Palette:
    base = _BASES.get(theme, _BASES["dark"])
    accent_hex = ACCENTS.get(accent, ACCENTS["violet"])
    surface = base["surface"]
    return Palette(
        name=theme,
        bg=base["bg"], sidebar=base["sidebar"], surface=surface, elevated=base["elevated"],
        elevated2=base["elevated2"], input_bg=base["input_bg"], border=base["border"],
        border_soft=base["border_soft"], border_strong=base["border_strong"],
        text=base["text"], text2=base["text2"], text3=base["text3"],
        accent=accent_hex,
        accent_hover=lighten(accent_hex, 0.14),
        accent_pressed=darken(accent_hex, 0.12),
        accent_soft=blend(surface, accent_hex, 0.13),
        accent_soft2=blend(surface, accent_hex, 0.24),
        accent_border=blend(surface, accent_hex, 0.45),
        on_accent=base["on_accent"],
        success=base["success"],
        success_soft=blend(surface, base["success"], 0.12),
        success_border=blend(surface, base["success"], 0.42),
        warning=base["warning"],
        warning_soft=blend(surface, base["warning"], 0.11),
        warning_border=blend(surface, base["warning"], 0.42),
        danger=base["danger"],
        danger_soft=blend(surface, base["danger"], 0.12),
        danger_border=blend(surface, base["danger"], 0.42),
        info=base["info"],
        info_soft=blend(surface, base["info"], 0.12),
        info_border=blend(surface, base["info"], 0.42),
    )


# The most recently applied palette, used by custom-painted widgets.
_ACTIVE = get_palette("dark", "violet")


def active_palette() -> Palette:
    return _ACTIVE


def set_active_theme(theme: str, accent: str) -> Palette:
    global _ACTIVE
    _ACTIVE = get_palette(theme, accent)
    return _ACTIVE


def _ui_asset(name: str, svg_body: str, color: str, size: int = 20) -> str:
    """Render a small SVG icon into the cache dir and return a QSS-safe path."""
    try:
        from PySide6.QtCore import QByteArray, Qt
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer

        folder: Path = cache_dir() / "ui_assets"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{name}_{color.lstrip('#').lower()}.png"
        if not target.exists():
            svg = (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
                f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.2" '
                f'stroke-linecap="round" stroke-linejoin="round">{svg_body}</svg>'
            ).encode("utf-8")
            renderer = QSvgRenderer(QByteArray(svg))
            image = QImage(size * 2, size * 2, QImage.Format_ARGB32)
            image.fill(Qt.transparent)
            painter = QPainter(image)
            renderer.render(painter)
            painter.end()
            image.save(str(target), "PNG")
        return target.as_posix().replace("'", "\\'")
    except Exception as exc:  # pragma: no cover - only when no GUI stack exists
        log.debug("Could not create QSS asset %s: %s", name, exc)
        return ""


def make_stylesheet(theme: str = "dark", accent: str = "violet", ui_scale: float = 1.0) -> str:
    """Build the full application stylesheet for a theme/accent/scale."""
    p = get_palette(theme, accent)
    s = max(0.8, min(1.5, float(ui_scale or 1.0)))

    # ---- spacing scale ----------------------------------------------------
    # Base 4px grid, scaled by ui_scale. All component padding/gaps derive from this.
    sp = {
        "xs": round(4 * s),   # 4px at 100%
        "sm": round(8 * s),   # 8px
        "md": round(12 * s),  # 12px
        "lg": round(16 * s),  # 16px
        "xl": round(20 * s),  # 20px
        "xxl": round(24 * s), # 24px
        "page": round(28 * s),# page margin
    }

    def spx(key: str) -> str:
        return f"{sp[key]}px"

    def pt(size: float) -> str:
        return f"{size * s:.1f}pt"

    # ---- typography scale -------------------------------------------------
    # Consistent sizes so headings/labels/body never clash across screens.
    type_ = {
        "display": pt(20),   # page titles
        "heading": pt(13),   # section headings
        "card": pt(11),      # card titles
        "label": pt(9.3),    # form labels / secondary
        "caption": pt(8),    # section captions (uppercase)
        "muted": pt(9.3),    # body secondary
        "muted_small": pt(8.5),
        "tiny": pt(7.8),     # tiny metadata
        "stat_value": pt(17),
        "stat_label": pt(8.8),
        "stat_sub": pt(8.2),
        "mono": "Cascadia Mono, Consolas, 'Courier New', monospace",
    }

    chevron = 'M6 9l6 6 6-6'
    up = 'M6 15l6-6 6 6'
    combo_img = _ui_asset("chevron-down", chevron, p.text2)
    up_img = _ui_asset("chevron-up", up, p.text2)
    down_img = _ui_asset("chevron-down-small", chevron, p.text2)
    arrow_rule = f'image: url("{combo_img}"); width: 14px; height: 14px;' if combo_img else ""
    up_rule = f'image: url("{up_img}");' if up_img else ""
    down_rule = f'image: url("{down_img}");' if down_img else ""

    return f"""
/* ---------- base ------------------------------------------------------- */
QWidget {{ color: {p.text}; }}
QMainWindow, QDialog {{ background: {p.bg}; }}
QToolTip {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border};
    padding: 6px 8px; border-radius: 6px;
}}
QStackedWidget {{ background: transparent; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollArea#PlainScroll > QWidget > QWidget {{ background: transparent; }}
QLabel {{ background: transparent; }}
QFrame#HLine {{ background: {p.border_soft}; max-height: 1px; min-height: 1px; border: none; }}
QFrame#VLine {{ background: {p.border_soft}; max-width: 1px; min-width: 1px; border: none; }}

#PageTitle {{ font-size: {type_["display"]}; font-weight: 700; color: {p.text}; }}
#PageSubtitle {{ font-size: {type_["muted"]}; color: {p.text2}; }}
#SectionTitle {{ font-size: {type_["card"]}; font-weight: 600; color: {p.text}; }}
#CardTitle {{ font-size: {type_["card"]}; font-weight: 600; color: {p.text}; }}
#CardSubtitle {{ font-size: {type_["muted_small"]}; color: {p.text2}; }}
#Muted {{ color: {p.text2}; font-size: {type_["muted"]}; }}
#MutedSmall {{ color: {p.text3}; font-size: {type_["muted_small"]}; }}
#Caption {{ color: {p.text3}; font-size: {type_["caption"]}; font-weight: 700; letter-spacing: 1px; }}
#StatValue {{ font-size: {type_["stat_value"]}; font-weight: 700; color: {p.text}; }}
#StatLabel {{ color: {p.text2}; font-size: {type_["stat_label"]}; }}
#StatSub {{ color: {p.text3}; font-size: {type_["stat_sub"]}; }}
#Mono {{ font-family: {type_["mono"]}; }}

/* ---------- cards ------------------------------------------------------ */
#Card {{
    background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: 12px;
}}
#Card[tone="accent"] {{ border-color: {p.accent_border}; }}
#Card[tone="warning"] {{ border-color: {p.warning_border}; }}
#CardInner {{
    background: {p.bg}; border: 1px solid {p.border_soft}; border-radius: 10px;
}}
#CardInner[tone="accent"] {{ background: {p.accent_soft}; border-color: {p.accent_border}; }}
#CardInner[tone="warning"] {{ background: {p.warning_soft}; border-color: {p.warning_border}; }}
#CardInner[tone="error"] {{ background: {p.danger_soft}; border-color: {p.danger_border}; }}
#IconBadge {{
    background: {p.accent_soft}; border: 1px solid {p.accent_soft2}; border-radius: 10px;
}}
#IconBadge[tone="neutral"] {{ background: {p.elevated}; border-color: {p.border_soft}; }}
#IconBadge[tone="success"] {{ background: {p.success_soft}; border-color: {p.success_border}; }}
#IconBadge[tone="warning"] {{ background: {p.warning_soft}; border-color: {p.warning_border}; }}
#IconBadge[tone="danger"] {{ background: {p.danger_soft}; border-color: {p.danger_border}; }}
#ListRow {{
    background: {p.bg}; border: 1px solid {p.border_soft}; border-radius: 10px;
}}
#ListRow:hover {{ background: {p.elevated}; border-color: {p.border}; }}
#CardInner[clickable="true"] {{ }}
#CardInner[clickable="true"]:hover {{ background: {p.elevated}; border-color: {p.border}; }}

/* ---------- buttons ---------------------------------------------------- */
QPushButton {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border};
    border-radius: 8px; padding: 7px 13px; font-weight: 500;
    font-size: {type_["label"]};
}}
QPushButton:hover {{ background: {p.elevated2}; border-color: {p.border_strong}; }}
QPushButton:pressed {{ background: {p.surface}; }}
QPushButton:focus {{ border-color: {p.accent_border}; }}
QPushButton:disabled {{ background: {p.surface}; color: {p.text3}; border-color: {p.border_soft}; }}
QPushButton[variant="primary"] {{
    background: {p.accent}; color: {p.on_accent}; border: 1px solid {p.accent}; font-weight: 600;
}}
QPushButton[variant="primary"]:hover {{ background: {p.accent_hover}; border-color: {p.accent_hover}; }}
QPushButton[variant="primary"]:pressed {{ background: {p.accent_pressed}; border-color: {p.accent_pressed}; }}
QPushButton[variant="primary"]:disabled {{
    background: {p.elevated}; color: {p.text3}; border-color: {p.border_soft};
}}
QPushButton[variant="secondary"] {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border}; font-weight: 600;
}}
QPushButton[variant="secondary"]:hover {{ background: {p.elevated2}; border-color: {p.border_strong}; }}
QPushButton[variant="secondary"]:pressed {{ background: {p.surface}; }}
QPushButton[variant="secondary"]:disabled {{
    background: {p.surface}; color: {p.text3}; border-color: {p.border_soft};
}}
QPushButton[variant="subtle"] {{
    background: {p.accent_soft}; color: {p.accent_hover}; border: 1px solid transparent; font-weight: 600;
}}
QPushButton[variant="subtle"]:hover {{ background: {p.accent_soft2}; border-color: {p.accent_border}; }}
QPushButton[variant="subtle"]:disabled {{ background: {p.surface}; color: {p.text3}; }}
QPushButton[variant="ghost"] {{
    background: transparent; border: 1px solid transparent; color: {p.text2}; padding: 6px 9px;
}}
QPushButton[variant="ghost"]:hover {{ background: {p.elevated}; color: {p.text}; border-color: {p.border_soft}; }}
QPushButton[variant="ghost"]:pressed {{ background: {p.elevated2}; }}
QPushButton[variant="ghost"]:disabled {{ background: transparent; color: {p.text3}; }}
QPushButton[variant="ghost"][active="true"] {{ background: {p.accent_soft}; color: {p.accent_hover}; }}
QPushButton[variant="danger"] {{
    background: {p.danger_soft}; color: {p.danger}; border: 1px solid {p.danger_border}; font-weight: 600;
}}
QPushButton[variant="danger"]:hover {{ background: {p.danger}; color: {p.on_accent}; border-color: {p.danger}; }}
QPushButton[variant="danger"]:disabled {{ background: {p.surface}; color: {p.text3}; border-color: {p.border_soft}; }}
QPushButton[variant="link"] {{
    background: transparent; border: none; color: {p.accent_hover}; padding: 2px 2px; font-weight: 600;
}}
QPushButton[variant="link"]:hover {{ color: {p.accent}; }}
QPushButton[variant="link"]:disabled {{ color: {p.text3}; }}
QPushButton[size="sm"] {{ padding: 4px 10px; border-radius: 7px; font-size: {type_["caption"]}; }}
QPushButton[size="icon"] {{ padding: 5px; min-width: 22px; }}
QPushButton[segment="true"] {{
    background: transparent; border: 1px solid transparent; color: {p.text2};
    border-radius: 7px; padding: 5px 14px; font-weight: 600; font-size: {type_["label"]};
}}
QPushButton[segment="true"]:hover {{ color: {p.text}; background: {p.elevated}; }}
QPushButton[segment="true"]:checked {{ background: {p.elevated2}; color: {p.text}; border-color: {p.border}; }}
#Segmented {{
    background: {p.bg}; border: 1px solid {p.border_soft}; border-radius: 10px; padding: 3px;
}}
#SidebarButton {{
    background: transparent; border: 1px solid transparent; border-radius: 9px;
    padding: 9px 11px; text-align: left; color: {p.text2}; font-weight: 500;
    font-size: {type_["label"]};
}}
#SidebarButton:hover {{ background: {p.elevated}; color: {p.text}; border-color: transparent; }}
QPushButton[nav="true"] {{
    background: transparent; border: 1px solid transparent; border-radius: 9px;
    padding: 9px 11px; text-align: left; color: {p.text2}; font-weight: 500;
    font-size: {type_["label"]};
}}
QPushButton[nav="true"]:hover {{ background: {p.elevated}; color: {p.text}; }}
#SidebarButton[active="true"], QPushButton[nav="true"][active="true"] {{
    background: {p.accent_soft}; color: {p.text}; border-color: {p.accent_soft2}; font-weight: 600;
}}
#ConversationRow {{
    background: transparent; border: 1px solid transparent; border-radius: 10px;
}}
#ConversationRow:hover {{ background: {p.elevated}; }}
#ConversationRow[active="true"] {{ background: {p.accent_soft}; border-color: {p.accent_soft2}; }}
QPushButton[rowAction="true"] {{
    background: transparent; border: none; border-radius: 6px; padding: 3px;
}}
QPushButton[rowAction="true"]:hover {{ background: {p.elevated2}; }}
#ApplyBar {{
    background: {p.surface}; border-top: 1px solid {p.border_soft};
}}

/* ---------- inputs ----------------------------------------------------- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {p.input_bg}; color: {p.text}; border: 1px solid {p.border};
    border-radius: 8px; padding: 7px 9px; selection-background-color: {p.accent};
    selection-color: {p.on_accent}; font-size: {type_["label"]};
}}
QLineEdit:hover, QPlainTextEdit:hover, QTextEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: {p.border_strong};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {p.accent};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {p.text3}; background: {p.surface}; border-color: {p.border_soft};
}}
QLineEdit[invalid="true"], QSpinBox[invalid="true"], QDoubleSpinBox[invalid="true"] {{
    border: 1px solid {p.danger};
}}
QComboBox {{ padding-right: 28px; }}
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: top right; width: 28px; border: none;
    background: transparent;
}}
QComboBox::down-arrow {{ {arrow_rule} }}
QComboBox QAbstractItemView {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border};
    border-radius: 8px; padding: 4px; outline: 0;
    selection-background-color: {p.accent_soft2}; selection-color: {p.text};
}}
QComboBox QAbstractItemView::item {{ padding: 6px 8px; border-radius: 5px; min-height: 22px; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 22px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right; width: 20px;
    border: none; background: transparent; margin-top: 3px; margin-right: 3px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right; width: 20px;
    border: none; background: transparent; margin-bottom: 3px; margin-right: 3px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {p.elevated2}; border-radius: 4px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ {up_rule} width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ {down_rule} width: 10px; height: 10px; }}
QLineEdit#SearchField {{ padding-left: 30px; }}
#PlainEditor {{
    background: {p.input_bg}; border: 1px solid {p.border}; border-radius: 8px; padding: 6px;
}}
#Composer {{
    background: {p.surface}; border: 1px solid {p.border}; border-radius: 14px;
}}
#ComposerEdit {{
    background: transparent; border: none; padding: 0px; font-size: {type_["label"]};
}}
#ComposerEdit:focus {{ border: none; }}
#ComposerHint {{ color: {p.text3}; font-size: {type_["muted_small"]}; }}

/* ---------- pills / banners ------------------------------------------- */
#Pill {{
    background: {p.elevated}; color: {p.text2}; border: 1px solid {p.border_soft};
    border-radius: 10px; padding: 3px 9px; font-size: {type_["caption"]}; font-weight: 600;
}}
#Pill[tone="accent"] {{ background: {p.accent_soft}; color: {p.accent_hover}; border-color: {p.accent_border}; }}
#Pill[tone="success"] {{ background: {p.success_soft}; color: {p.success}; border-color: {p.success_border}; }}
#Pill[tone="warning"] {{ background: {p.warning_soft}; color: {p.warning}; border-color: {p.warning_border}; }}
#Pill[tone="danger"] {{ background: {p.danger_soft}; color: {p.danger}; border-color: {p.danger_border}; }}
#Pill[tone="info"] {{ background: {p.info_soft}; color: {p.info}; border-color: {p.info_border}; }}
#Banner {{ border-radius: 10px; border: 1px solid {p.border}; background: {p.elevated}; }}
#Banner[tone="info"] {{ background: {p.info_soft}; border-color: {p.info_border}; }}
#Banner[tone="warning"] {{ background: {p.warning_soft}; border-color: {p.warning_border}; }}
#Banner[tone="error"] {{ background: {p.danger_soft}; border-color: {p.danger_border}; }}
#Banner[tone="success"] {{ background: {p.success_soft}; border-color: {p.success_border}; }}
#BannerText {{ color: {p.text}; font-size: {type_["muted"]}; }}
#InlineError {{ color: {p.danger}; font-size: {type_["muted_small"]}; }}
#InlineOk {{ color: {p.success}; font-size: {type_["muted_small"]}; }}
#Toast {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border_strong};
    border-radius: 11px; padding: 10px 16px; font-size: {type_["label"]}; font-weight: 500;
}}
#Toast[tone="success"] {{ border-color: {p.success_border}; }}
#Toast[tone="error"] {{ border-color: {p.danger_border}; }}
#Toast[tone="warning"] {{ border-color: {p.warning_border}; }}

/* ---------- tables / lists / tabs ------------------------------------ */
QTableWidget, QTableView {{
    background: transparent; border: none; gridline-color: transparent; outline: 0;
    selection-background-color: {p.accent_soft2}; selection-color: {p.text};
    alternate-background-color: transparent;
}}
QTableWidget::item, QTableView::item {{
    padding: 6px 10px; border: none; border-bottom: 1px solid {p.border_soft};
}}
QTableWidget::item:selected, QTableView::item:selected {{
    background: {p.accent_soft2}; color: {p.text};
}}
QTableWidget::item:hover, QTableView::item:hover {{ background: {p.elevated}; }}
QHeaderView {{ background: transparent; border: none; }}
QHeaderView::section {{
    background: transparent; color: {p.text3}; border: none; border-bottom: 1px solid {p.border_soft};
    padding: 6px 10px; font-size: {type_["caption"]}; font-weight: 700; text-align: left;
}}
QTableCornerButton::section {{ background: transparent; border: none; }}
QListWidget {{
    background: transparent; border: none; outline: 0; color: {p.text};
    selection-background-color: {p.accent_soft2};
}}
QListWidget::item {{ padding: 7px 9px; border-radius: 7px; margin: 1px 0px; }}
QListWidget::item:hover {{ background: {p.elevated}; }}
QListWidget::item:selected {{ background: {p.accent_soft2}; color: {p.text}; }}
QTabWidget::pane {{ border: none; background: transparent; top: -1px; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{
    background: transparent; color: {p.text2}; border: none; border-bottom: 2px solid transparent;
    padding: 7px 14px; margin-right: 4px; font-weight: 600; font-size: {type_["label"]}; min-width: 60px;
}}
QTabBar::tab:hover {{ color: {p.text}; }}
QTabBar::tab:selected {{ color: {p.text}; border-bottom: 2px solid {p.accent}; }}
QTabBar::tab:disabled {{ color: {p.text3}; }}

/* ---------- sliders / progress / separators -------------------------- */
QSlider::groove:horizontal {{ height: 4px; background: {p.elevated2}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {p.accent}; border-radius: 2px; }}
QSlider::add-page:horizontal {{ background: {p.elevated2}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {p.text}; width: 14px; height: 14px; margin: -6px 0; border-radius: 7px;
    border: 2px solid {p.accent};
}}
QSlider::handle:horizontal:hover {{ background: {p.accent_hover}; }}
QSlider::handle:horizontal:disabled {{ background: {p.text3}; border-color: {p.text3}; }}
QSlider::sub-page:horizontal:disabled {{ background: {p.text3}; }}
QProgressBar {{
    background: {p.elevated2}; border: none; border-radius: 4px; height: 8px; max-height: 8px;
    text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background: {p.accent}; border-radius: 4px; }}
QProgressBar[tone="success"]::chunk {{ background: {p.success}; }}
QProgressBar[tone="danger"]::chunk {{ background: {p.danger}; }}
QProgressBar[tone="warning"]::chunk {{ background: {p.warning}; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QMenu {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border};
    border-radius: 9px; padding: 6px;
}}
QMenu::item {{ padding: 6px 14px 6px 10px; border-radius: 6px; font-size: {type_["muted"]}; }}
QMenu::item:selected {{ background: {p.accent_soft2}; }}
QMenu::separator {{ height: 1px; background: {p.border_soft}; margin: 5px 6px; }}
QMessageBox, QInputDialog, QFileDialog {{ background: {p.bg}; }}
QMessageBox QLabel {{ color: {p.text}; }}

/* ---------- scrollbars ------------------------------------------------- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p.border}; border-radius: 4px; min-height: 32px; }}
QScrollBar::handle:vertical:hover {{ background: {p.border_strong}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; background: transparent; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p.border}; border-radius: 4px; min-width: 32px; }}
QScrollBar::handle:horizontal:hover {{ background: {p.border_strong}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; background: transparent; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}
QScrollArea#ChatScroll > QWidget > QWidget {{ background: transparent; }}

/* ---------- sidebar ---------------------------------------------------- */
#Sidebar {{ background: {p.sidebar}; border-right: 1px solid {p.border_soft}; }}
#BrandTitle {{ font-size: {type_["card"]}; font-weight: 700; color: {p.text}; }}
#BrandSub {{ font-size: {type_["caption"]}; color: {p.text3}; }}
#SidebarSection {{ color: {p.text3}; font-size: {type_["caption"]}; font-weight: 700; letter-spacing: 1.2px; }}
#LoadedCard {{
    background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: 12px;
}}
#LoadedCard:hover {{ border-color: {p.border}; background: {p.elevated}; }}
#SidebarFooter {{ color: {p.text3}; font-size: {type_["caption"]}; }}

/* ---------- chat ------------------------------------------------------- */
#UserBubble {{ background: {p.accent_soft}; border: 1px solid {p.accent_soft2}; border-radius: 14px; }}
#AssistantBubble {{ background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: 14px; }}
#ChatMessageBody {{
    background: transparent; border: none; padding: 0px; selection-background-color: {p.accent};
    selection-color: {p.on_accent}; color: {p.text};
}}
#ChatMessageBody:focus {{ border: none; }}
#ChatMessageBody QScrollBar:vertical {{ width: 0px; }}
#ChatSidebar {{ background: {p.sidebar}; border: 1px solid {p.border_soft}; border-radius: 14px; }}
#ChatRightPanel {{ background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: 14px; }}
#ChatTopBar {{ background: transparent; }}
#ComposerBar {{ background: transparent; }}
#UserLabel {{ color: {p.text2}; font-size: {type_["muted_small"]}; font-weight: 600; }}
#StatsLine {{ color: {p.text3}; font-size: {type_["muted_small"]}; }}
#EditBar {{ background: {p.warning_soft}; border: 1px solid {p.warning_border}; border-radius: 8px; }}
#WelcomeTitle {{ font-size: {type_["heading"]}; font-weight: 700; }}
#WelcomeText {{ color: {p.text2}; font-size: {type_["muted"]}; }}
#Suggestion {{
    background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: 10px;
    padding: 10px 12px; text-align: left; color: {p.text}; font-weight: 500;
}}
#Suggestion:hover {{ border-color: {p.accent_border}; background: {p.elevated}; }}
#LogView {{
    background: {p.bg}; border: 1px solid {p.border_soft}; border-radius: 10px; padding: 8px;
    font-family: {type_["mono"]}; font-size: {type_["muted_small"]};
}}
#CodeBlockView {{
    background: {p.bg}; border: 1px solid {p.border_soft}; border-radius: 10px; padding: 10px;
    font-family: {type_["mono"]}; font-size: {type_["muted_small"]};
}}
#EmptyTitle {{ font-size: {type_["card"]}; font-weight: 600; color: {p.text}; }}
#EmptyText {{ font-size: {type_["muted"]}; color: {p.text2}; }}
#StepNumber {{
    background: {p.accent_soft}; color: {p.accent_hover}; border-radius: 12px;
    font-weight: 700; font-size: {type_["caption"]}; min-width: 24px; max-width: 24px; min-height: 24px;
    max-height: 24px;
}}
#WizardTitle {{ font-size: {type_["display"]}; font-weight: 700; color: {p.text}; }}
#WizardText {{ color: {p.text2}; font-size: {type_["muted"]}; }}
#WizardPanel {{ background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: 14px; }}
"""
