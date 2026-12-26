"""Design tokens and the application stylesheet (Qt Style Sheets).

Visual language: Dark Cyber-Minimalism / Modern HUD Utility.

* Near-black and graphite surfaces with hairline borders and controlled radii.
* One purposeful accent (electric cyan by default) reserved for active state,
  focus, primary actions and live telemetry — never floods the interface.
* Compact, dense information layouts: uppercase micro-labels, tabular values,
  precise separators and HUD corner ticks instead of soft, rounded cards.

All colours are derived from a small token set so the theme can switch at
runtime. Every component stylesheet below references the same tokens.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..config.models import ACCENTS
from ..paths import cache_dir

log = logging.getLogger(__name__)

DEFAULT_ACCENT = "cyan"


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


def with_alpha(color: str, alpha: float) -> str:
    """Return ``rgba(r, g, b, a)`` for QSS and QColor usage."""
    r, g, b = _rgb(color)
    return f"rgba({r}, {g}, {b}, {max(0, min(255, round(alpha * 255)))})"


@dataclass(frozen=True)
class Palette:
    name: str
    bg: str
    sidebar: str
    topbar: str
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
    radius: int
    radius_sm: int


# Graphite: neutral, near-black technical workspace.
# Obsidian: deeper, cooler black for OLED / low-light environments.
_BASES = {
    "dark": {
        "bg": "#07090C", "sidebar": "#080B0F", "topbar": "#090C11",
        "surface": "#0C1015", "elevated": "#11171E", "elevated2": "#18212A",
        "input_bg": "#05080B", "border": "#1E2A33", "border_soft": "#141D25",
        "border_strong": "#2D3D4A", "text": "#E7F1F5", "text2": "#8FA3B0",
        "text3": "#5B6E7C", "success": "#34D399", "warning": "#F2B65A",
        "danger": "#F87171", "info": "#60A5FA", "on_accent": "#031014",
    },
    "midnight": {
        "bg": "#04060A", "sidebar": "#05080C", "topbar": "#06090E",
        "surface": "#090D13", "elevated": "#0D141C", "elevated2": "#131D27",
        "input_bg": "#030509", "border": "#192731", "border_soft": "#0F1922",
        "border_strong": "#273A47", "text": "#E9F4F8", "text2": "#8CA2B0",
        "text3": "#586C7A", "success": "#3DDBA5", "warning": "#F5BE6A",
        "danger": "#FB7B7B", "info": "#6AAEFF", "on_accent": "#021014",
    },
}


def get_palette(theme: str = "dark", accent: str = DEFAULT_ACCENT) -> Palette:
    base = _BASES.get(theme, _BASES["dark"])
    accent_hex = ACCENTS.get(accent, ACCENTS[DEFAULT_ACCENT])
    surface = base["surface"]
    return Palette(
        name=theme,
        bg=base["bg"], sidebar=base["sidebar"], topbar=base["topbar"],
        surface=surface, elevated=base["elevated"],
        elevated2=base["elevated2"], input_bg=base["input_bg"], border=base["border"],
        border_soft=base["border_soft"], border_strong=base["border_strong"],
        text=base["text"], text2=base["text2"], text3=base["text3"],
        accent=accent_hex,
        accent_hover=lighten(accent_hex, 0.16),
        accent_pressed=darken(accent_hex, 0.16),
        accent_soft=blend(surface, accent_hex, 0.10),
        accent_soft2=blend(surface, accent_hex, 0.20),
        accent_border=blend(surface, accent_hex, 0.48),
        on_accent=base["on_accent"],
        success=base["success"],
        success_soft=blend(surface, base["success"], 0.11),
        success_border=blend(surface, base["success"], 0.42),
        warning=base["warning"],
        warning_soft=blend(surface, base["warning"], 0.10),
        warning_border=blend(surface, base["warning"], 0.42),
        danger=base["danger"],
        danger_soft=blend(surface, base["danger"], 0.11),
        danger_border=blend(surface, base["danger"], 0.44),
        info=base["info"],
        info_soft=blend(surface, base["info"], 0.11),
        info_border=blend(surface, base["info"], 0.42),
        radius=5,
        radius_sm=3,
    )


# The most recently applied palette, used by custom-painted widgets.
_ACTIVE = get_palette("dark", DEFAULT_ACCENT)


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
                f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.0" '
                f'stroke-linecap="square" stroke-linejoin="miter">{svg_body}</svg>'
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


def make_stylesheet(theme: str = "dark", accent: str = DEFAULT_ACCENT, ui_scale: float = 1.0) -> str:
    """Build the full application stylesheet for a theme/accent/scale."""
    p = get_palette(theme, accent)
    s = max(0.8, min(1.5, float(ui_scale or 1.0)))

    # ---- spacing / radius tokens ----------------------------------------------
    sp = {
        "xs": round(4 * s), "sm": round(8 * s), "md": round(12 * s), "lg": round(16 * s),
        "xl": round(20 * s), "xxl": round(24 * s), "page": round(22 * s),
    }
    r_panel = max(2, round(p.radius * s))
    r_ctl = max(2, round(p.radius_sm * s))
    r_pill = max(2, round(2 * s))

    def pt(size: float) -> str:
        return f"{size * s:.1f}pt"

    # ---- typography scale ------------------------------------------------------
    type_ = {
        "display": pt(20), "heading": pt(12), "card": pt(10.5), "label": pt(9),
        "caption": pt(7.8), "muted": pt(9), "muted_small": pt(8.2), "tiny": pt(7.4),
        "stat_value": pt(19), "stat_label": pt(8), "stat_sub": pt(8),
        "mono": "Cascadia Mono, JetBrains Mono, Consolas, 'Courier New', monospace",
        "sans": "Segoe UI, Inter, 'Noto Sans', sans-serif",
    }

    chevron = 'M6 9l6 6 6-6'
    up = 'M6 15l6-6 6 6'
    combo_img = _ui_asset("chevron-down", chevron, p.text2)
    up_img = _ui_asset("chevron-up", up, p.text2)
    down_img = _ui_asset("chevron-down-small", chevron, p.text2)
    arrow_rule = f'image: url("{combo_img}"); width: 12px; height: 12px;' if combo_img else ""
    up_rule = f'image: url("{up_img}");' if up_img else ""
    down_rule = f'image: url("{down_img}");' if down_img else ""

    accent_line = with_alpha(p.accent, 0.55)
    grid_line = with_alpha(p.border, 0.55)

    return f"""
/* ======================================================================
   LOCANO HUD DESIGN SYSTEM — generated stylesheet
   ====================================================================== */
* {{ outline: 0; }}
QWidget {{ color: {p.text}; font-family: {type_["sans"]}; }}
QMainWindow, QDialog {{ background: {p.bg}; }}
QToolTip {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border_strong};
    padding: 5px 8px; border-radius: 2px; font-size: {type_["muted_small"]};
}}
QStackedWidget {{ background: transparent; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollArea#PlainScroll > QWidget > QWidget {{ background: transparent; }}
QLabel {{ background: transparent; }}
QFrame#HLine {{ background: {p.border_soft}; max-height: 1px; min-height: 1px; border: none; }}
QFrame#VLine {{ background: {p.border_soft}; max-width: 1px; min-width: 1px; border: none; }}

/* ---------- typography --------------------------------------------------- */
#PageTitle {{ font-size: {type_["display"]}; font-weight: 700; color: {p.text}; letter-spacing: 0.2px; }}
#PageSubtitle {{ font-size: {type_["muted"]}; color: {p.text2}; }}
#PageOverline {{ font-size: {type_["caption"]}; font-weight: 700; color: {p.accent}; letter-spacing: 2.0px; }}
#SectionTitle {{ font-size: {type_["card"]}; font-weight: 700; color: {p.text}; letter-spacing: 0.3px; }}
#CardTitle {{ font-size: {type_["card"]}; font-weight: 600; color: {p.text}; letter-spacing: 0.2px; }}
#CardSubtitle {{ font-size: {type_["muted_small"]}; color: {p.text3}; }}
#Muted {{ color: {p.text2}; font-size: {type_["muted"]}; }}
#MutedSmall {{ color: {p.text3}; font-size: {type_["muted_small"]}; }}
#Caption {{ color: {p.text3}; font-size: {type_["caption"]}; font-weight: 700; letter-spacing: 1.6px; }}
#StatValue {{ font-size: {type_["stat_value"]}; font-weight: 600; color: {p.text}; letter-spacing: 0.2px; }}
#StatLabel {{ color: {p.text3}; font-size: {type_["stat_label"]}; font-weight: 700; letter-spacing: 1.4px; }}
#StatSub {{ color: {p.text3}; font-size: {type_["stat_sub"]}; }}
#Mono {{ font-family: {type_["mono"]}; }}

/* ---------- panels (HUD cards) ------------------------------------------- */
#Card {{
    background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: {r_panel}px;
}}
#Card:hover {{ border-color: {p.border}; }}
#Card[tone="accent"] {{ border-color: {p.accent_border}; }}
#Card[tone="warning"] {{ border-color: {p.warning_border}; }}
#Card[tone="info"] {{ border-color: {p.border}; }}
#CardInner {{
    background: {p.input_bg}; border: 1px solid {p.border_soft}; border-radius: {r_ctl}px;
}}
#CardInner[tone="accent"] {{ background: {p.accent_soft}; border-color: {p.accent_border}; }}
#CardInner[tone="warning"] {{ background: {p.warning_soft}; border-color: {p.warning_border}; }}
#CardInner[tone="error"] {{ background: {p.danger_soft}; border-color: {p.danger_border}; }}
#IconBadge {{
    background: {p.accent_soft}; border: 1px solid {p.accent_border}; border-radius: {r_ctl}px;
}}
#IconBadge[tone="neutral"] {{ background: {p.elevated}; border-color: {p.border}; }}
#IconBadge[tone="success"] {{ background: {p.success_soft}; border-color: {p.success_border}; }}
#IconBadge[tone="warning"] {{ background: {p.warning_soft}; border-color: {p.warning_border}; }}
#IconBadge[tone="danger"] {{ background: {p.danger_soft}; border-color: {p.danger_border}; }}
#IconBadge[tone="info"] {{ background: {p.info_soft}; border-color: {p.info_border}; }}
#ListRow {{
    background: {p.elevated}; border: 1px solid {p.border_soft}; border-radius: {r_ctl}px;
}}
#ListRow:hover {{ background: {p.elevated2}; border-color: {p.accent_border}; }}
#CardInner[clickable="true"]:hover {{ background: {p.elevated}; border-color: {p.border}; }}
#TelemetryStrip {{
    background: {p.input_bg}; border: 1px solid {p.border_soft}; border-radius: {r_ctl}px;
}}
#DataRow {{ border-bottom: 1px solid {p.border_soft}; }}

/* ---------- buttons -------------------------------------------------------- */
QPushButton {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border};
    border-radius: {r_ctl}px; padding: 7px 13px; font-weight: 600;
    font-size: {type_["label"]}; letter-spacing: 0.3px;
}}
QPushButton:hover {{ background: {p.elevated2}; border-color: {p.border_strong}; }}
QPushButton:pressed {{ background: {p.surface}; }}
QPushButton:focus {{ border-color: {p.accent_border}; }}
QPushButton:disabled {{ background: {p.surface}; color: {p.text3}; border-color: {p.border_soft}; }}
QPushButton[variant="primary"] {{
    background: {p.accent}; color: {p.on_accent}; border: 1px solid {p.accent}; font-weight: 700;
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
    background: {p.accent_soft}; color: {p.accent_hover}; border: 1px solid {p.accent_border}; font-weight: 600;
}}
QPushButton[variant="subtle"]:hover {{ background: {p.accent_soft2}; border-color: {p.accent}; }}
QPushButton[variant="subtle"]:disabled {{ background: {p.surface}; color: {p.text3}; border-color: {p.border_soft}; }}
QPushButton[variant="ghost"] {{
    background: transparent; border: 1px solid transparent; color: {p.text2}; padding: 6px 9px;
}}
QPushButton[variant="ghost"]:hover {{ background: {p.elevated}; color: {p.text}; border-color: {p.border_soft}; }}
QPushButton[variant="ghost"]:pressed {{ background: {p.elevated2}; }}
QPushButton[variant="ghost"]:disabled {{ background: transparent; color: {p.text3}; }}
QPushButton[variant="ghost"][active="true"] {{ background: {p.accent_soft}; color: {p.accent_hover}; border-color: {p.accent_border}; }}
QPushButton[variant="danger"] {{
    background: {p.danger_soft}; color: {p.danger}; border: 1px solid {p.danger_border}; font-weight: 600;
}}
QPushButton[variant="danger"]:hover {{ background: {p.danger}; color: {p.on_accent}; border-color: {p.danger}; }}
QPushButton[variant="danger"]:disabled {{ background: {p.surface}; color: {p.text3}; border-color: {p.border_soft}; }}
QPushButton[variant="link"] {{
    background: transparent; border: none; color: {p.accent}; padding: 2px 2px; font-weight: 600;
}}
QPushButton[variant="link"]:hover {{ color: {p.accent_hover}; }}
QPushButton[variant="link"]:disabled {{ color: {p.text3}; }}
QPushButton[size="sm"] {{ padding: 4px 10px; border-radius: {r_ctl}px; font-size: {type_["muted_small"]}; }}
QPushButton[size="icon"] {{ padding: 5px; min-width: 22px; }}
QPushButton[segment="true"] {{
    background: transparent; border: 1px solid transparent; color: {p.text2};
    border-radius: {r_ctl}px; padding: 5px 14px; font-weight: 600; font-size: {type_["label"]};
}}
QPushButton[segment="true"]:hover {{ color: {p.text}; background: {p.elevated}; }}
QPushButton[segment="true"]:checked {{ background: {p.accent_soft}; color: {p.accent_hover}; border-color: {p.accent_border}; }}
#Segmented {{
    background: {p.input_bg}; border: 1px solid {p.border_soft}; border-radius: {r_panel}px; padding: 3px;
}}

/* ---------- navigation (sidebar) ----------------------------------------- */
#Sidebar {{
    background: {p.sidebar}; border-right: 1px solid {p.border_soft};
}}
#SidebarButton, QPushButton[nav="true"] {{
    background: transparent; border: 1px solid transparent; border-left: 2px solid transparent;
    border-radius: {r_ctl}px; padding: 8px 10px; text-align: left; color: {p.text2};
    font-weight: 600; font-size: {type_["label"]}; letter-spacing: 0.3px;
}}
#SidebarButton:hover, QPushButton[nav="true"]:hover {{
    background: {p.elevated}; color: {p.text}; border-color: transparent; border-left: 2px solid {p.border_strong};
}}
#SidebarButton[active="true"], QPushButton[nav="true"][active="true"], #SidebarButton:checked {{
    background: {p.accent_soft}; color: {p.text}; border-color: transparent;
    border-left: 2px solid {p.accent}; font-weight: 700;
}}
#SidebarButton[active="true"]:hover, QPushButton[nav="true"][active="true"]:hover {{
    background: {p.accent_soft2}; border-left: 2px solid {p.accent};
}}
#SidebarRail {{
    background: {p.accent}; border-radius: 1px;
}}
#BrandTitle {{ font-size: 12px; font-weight: 800; color: {p.text}; letter-spacing: 1.1px; }}
#BrandSub {{ font-size: {type_["tiny"]}; color: {p.text3}; font-weight: 600; letter-spacing: 1.2px; }}
#SidebarSection {{ color: {p.text3}; font-size: {type_["tiny"]}; font-weight: 700; letter-spacing: 1.8px; }}
#SidebarRule {{ background: {p.border_soft}; max-height: 1px; min-height: 1px; border: none; }}
#NavIndex {{ color: {p.text3}; font-family: {type_["mono"]}; font-size: {type_["tiny"]}; font-weight: 600; }}
#LoadedCard {{
    background: {p.input_bg}; border: 1px solid {p.border_soft}; border-radius: {r_panel}px;
}}
#LoadedCard:hover {{ border-color: {p.accent_border}; background: {p.surface}; }}
#LoadedName {{ font-weight: 700; font-size: {type_["muted"]}; color: {p.text}; }}
#SidebarFooter {{ color: {p.text3}; font-size: {type_["tiny"]}; letter-spacing: 1.0px; }}
#StatusRowText {{ color: {p.text2}; font-size: {type_["muted_small"]}; }}
#CollapseToggle {{
    background: transparent; border: 1px solid transparent; border-radius: {r_ctl}px;
}}
#CollapseToggle:hover {{ background: {p.elevated}; border-color: {p.border_soft}; }}

/* ---------- top system bar ---------------------------------------------- */
#TopBar {{
    background: {p.topbar}; border-bottom: 1px solid {p.border_soft};
}}
#TopBarBreadcrumb {{ color: {p.text3}; font-size: {type_["caption"]}; font-weight: 700; letter-spacing: 1.8px; }}
#TopBarBreadcrumbActive {{ color: {p.accent}; font-size: {type_["caption"]}; font-weight: 700; letter-spacing: 1.8px; }}
#TopBarChipLabel {{ color: {p.text3}; font-size: {type_["tiny"]}; font-weight: 700; letter-spacing: 1.4px; }}
#TopBarChipValue {{ color: {p.text}; font-family: {type_["mono"]}; font-size: {type_["muted_small"]}; font-weight: 600; }}
#TopBarChipValue[tone="success"] {{ color: {p.success}; }}
#TopBarChipValue[tone="warning"] {{ color: {p.warning}; }}
#TopBarChipValue[tone="danger"] {{ color: {p.danger}; }}
#TopBarChipValue[tone="accent"] {{ color: {p.accent}; }}
#TopBarDivider {{ background: {p.border_soft}; max-width: 1px; min-width: 1px; }}

/* ---------- conversation rows ------------------------------------------- */
#ConversationRow {{
    background: transparent; border: 1px solid transparent; border-left: 2px solid transparent;
    border-radius: {r_ctl}px;
}}
#ConversationRow:hover {{ background: {p.elevated}; }}
#ConversationRow[active="true"] {{ background: {p.accent_soft}; border-color: transparent; border-left: 2px solid {p.accent}; }}
QPushButton[rowAction="true"] {{
    background: transparent; border: none; border-radius: 3px; padding: 3px;
}}
QPushButton[rowAction="true"]:hover {{ background: {p.elevated2}; }}
#ApplyBar {{
    background: {p.surface}; border-top: 1px solid {p.border_soft};
}}

/* ---------- inputs ------------------------------------------------------- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {p.input_bg}; color: {p.text}; border: 1px solid {p.border};
    border-radius: {r_ctl}px; padding: 6px 9px; selection-background-color: {p.accent};
    selection-color: {p.on_accent}; font-size: {type_["label"]};
}}
QLineEdit:hover, QPlainTextEdit:hover, QTextEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: {p.border_strong};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {p.accent};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {p.text3}; background: {p.surface}; border-color: {p.border_soft};
}}
QLineEdit[invalid="true"], QSpinBox[invalid="true"], QDoubleSpinBox[invalid="true"] {{
    border: 1px solid {p.danger};
}}
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: top right; width: 26px; border: none;
    background: transparent;
}}
QComboBox::down-arrow {{ {arrow_rule} }}
QComboBox QAbstractItemView {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border_strong};
    border-radius: {r_ctl}px; padding: 4px; outline: 0;
    selection-background-color: {p.accent_soft2}; selection-color: {p.text};
}}
QComboBox QAbstractItemView::item {{ padding: 6px 8px; border-radius: 2px; min-height: 22px; }}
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
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {p.elevated2}; border-radius: 2px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ {up_rule} width: 9px; height: 9px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ {down_rule} width: 9px; height: 9px; }}
QLineEdit#SearchField {{ padding-left: 30px; }}
#PlainEditor {{
    background: {p.input_bg}; border: 1px solid {p.border}; border-radius: {r_ctl}px; padding: 6px;
}}
#Composer {{
    background: {p.surface}; border: 1px solid {p.border}; border-radius: {r_panel}px;
}}
#Composer:focus-within {{ border-color: {p.accent_border}; }}
#ComposerEdit {{
    background: transparent; border: none; padding: 0px; font-size: {type_["label"]};
}}
#ComposerEdit:focus {{ border: none; }}
#ComposerHint {{ color: {p.text3}; font-size: {type_["muted_small"]}; }}

/* ---------- pills / tags / banners -------------------------------------- */
#Pill {{
    background: {p.elevated}; color: {p.text2}; border: 1px solid {p.border_soft};
    border-radius: {r_pill}px; padding: 2px 8px; font-size: {type_["tiny"]}; font-weight: 700;
    letter-spacing: 0.9px;
}}
#Pill[tone="accent"] {{ background: {p.accent_soft}; color: {p.accent_hover}; border-color: {p.accent_border}; }}
#Pill[tone="success"] {{ background: {p.success_soft}; color: {p.success}; border-color: {p.success_border}; }}
#Pill[tone="warning"] {{ background: {p.warning_soft}; color: {p.warning}; border-color: {p.warning_border}; }}
#Pill[tone="danger"] {{ background: {p.danger_soft}; color: {p.danger}; border-color: {p.danger_border}; }}
#Pill[tone="info"] {{ background: {p.info_soft}; color: {p.info}; border-color: {p.info_border}; }}
#Banner {{ border-radius: {r_ctl}px; border: 1px solid {p.border}; background: {p.elevated}; }}
#Banner[tone="info"] {{ background: {p.info_soft}; border-color: {p.info_border}; }}
#Banner[tone="warning"] {{ background: {p.warning_soft}; border-color: {p.warning_border}; }}
#Banner[tone="error"] {{ background: {p.danger_soft}; border-color: {p.danger_border}; }}
#Banner[tone="success"] {{ background: {p.success_soft}; border-color: {p.success_border}; }}
#BannerText {{ color: {p.text}; font-size: {type_["muted"]}; }}
#InlineError {{ color: {p.danger}; font-size: {type_["muted_small"]}; }}
#InlineOk {{ color: {p.success}; font-size: {type_["muted_small"]}; }}
#Toast {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border_strong};
    border-radius: {r_panel}px; padding: 10px 16px; font-size: {type_["label"]}; font-weight: 600;
}}
#Toast[tone="success"] {{ border-color: {p.success_border}; }}
#Toast[tone="error"] {{ border-color: {p.danger_border}; }}
#Toast[tone="warning"] {{ border-color: {p.warning_border}; }}

/* ---------- tables / lists / tabs --------------------------------------- */
QTableWidget, QTableView {{
    background: transparent; border: none; gridline-color: transparent; outline: 0;
    selection-background-color: {p.accent_soft2}; selection-color: {p.text};
    alternate-background-color: transparent; font-size: {type_["label"]};
}}
QTableWidget::item, QTableView::item {{
    padding: 5px 10px; border: none; border-bottom: 1px solid {p.border_soft};
}}
QTableWidget::item:selected, QTableView::item:selected {{
    background: {p.accent_soft2}; color: {p.text};
}}
QTableWidget::item:hover, QTableView::item:hover {{ background: {p.elevated}; }}
QHeaderView {{ background: transparent; border: none; }}
QHeaderView::section {{
    background: transparent; color: {p.text3}; border: none; border-bottom: 1px solid {p.border};
    padding: 6px 10px; font-size: {type_["caption"]}; font-weight: 700; text-align: left;
    letter-spacing: 1.2px;
}}
QTableCornerButton::section {{ background: transparent; border: none; }}
QListWidget {{
    background: transparent; border: none; outline: 0; color: {p.text};
    selection-background-color: {p.accent_soft2};
}}
QListWidget::item {{ padding: 6px 9px; border-radius: 2px; margin: 1px 0px; border-left: 2px solid transparent; }}
QListWidget::item:hover {{ background: {p.elevated}; }}
QListWidget::item:selected {{ background: {p.accent_soft2}; color: {p.text}; border-left: 2px solid {p.accent}; }}
QTabWidget::pane {{ border: none; background: transparent; top: -1px; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{
    background: transparent; color: {p.text2}; border: none; border-bottom: 2px solid transparent;
    padding: 7px 14px; margin-right: 2px; font-weight: 600; font-size: {type_["label"]};
    min-width: 56px; letter-spacing: 0.3px;
}}
QTabBar::tab:hover {{ color: {p.text}; background: {p.elevated}; }}
QTabBar::tab:selected {{ color: {p.accent}; border-bottom: 2px solid {p.accent}; }}
QTabBar::tab:disabled {{ color: {p.text3}; }}

/* ---------- sliders / progress / separators ----------------------------- */
QSlider::groove:horizontal {{ height: 3px; background: {p.elevated2}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: {p.accent}; border-radius: 1px; }}
QSlider::add-page:horizontal {{ background: {p.elevated2}; border-radius: 1px; }}
QSlider::handle:horizontal {{
    background: {p.bg}; width: 11px; height: 11px; margin: -4px 0; border-radius: 2px;
    border: 2px solid {p.accent};
}}
QSlider::handle:horizontal:hover {{ background: {p.accent}; }}
QSlider::handle:horizontal:disabled {{ background: {p.text3}; border-color: {p.text3}; }}
QSlider::sub-page:horizontal:disabled {{ background: {p.text3}; }}
QProgressBar {{
    background: {p.elevated2}; border: none; border-radius: 1px; height: 4px; max-height: 4px;
    text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background: {p.accent}; border-radius: 1px; }}
QProgressBar[tone="success"]::chunk {{ background: {p.success}; }}
QProgressBar[tone="danger"]::chunk {{ background: {p.danger}; }}
QProgressBar[tone="warning"]::chunk {{ background: {p.warning}; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QMenu {{
    background: {p.elevated}; color: {p.text}; border: 1px solid {p.border_strong};
    border-radius: {r_ctl}px; padding: 5px;
}}
QMenu::item {{ padding: 6px 14px 6px 10px; border-radius: 2px; font-size: {type_["muted"]}; }}
QMenu::item:selected {{ background: {p.accent_soft2}; }}
QMenu::separator {{ height: 1px; background: {p.border_soft}; margin: 5px 6px; }}
QMessageBox, QInputDialog, QFileDialog {{ background: {p.bg}; }}
QMessageBox QLabel {{ color: {p.text}; }}

/* ---------- scrollbars --------------------------------------------------- */
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p.border}; border-radius: 2px; min-height: 32px; }}
QScrollBar::handle:vertical:hover {{ background: {p.accent_border}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; background: transparent; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p.border}; border-radius: 2px; min-width: 32px; }}
QScrollBar::handle:horizontal:hover {{ background: {p.accent_border}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; background: transparent; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}
QScrollArea#ChatScroll > QWidget > QWidget {{ background: transparent; }}

/* ---------- chat --------------------------------------------------------- */
#UserBubble {{ background: {p.accent_soft}; border: 1px solid {p.accent_border}; border-radius: {r_panel}px; }}
#AssistantBubble {{ background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: {r_panel}px; }}
#ChatMessageBody {{
    background: transparent; border: none; padding: 0px; selection-background-color: {p.accent};
    selection-color: {p.on_accent}; color: {p.text};
}}
#ChatMessageBody:focus {{ border: none; }}
#ChatMessageBody QScrollBar:vertical {{ width: 0px; }}
#ChatSidebar {{ background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: {r_panel}px; }}
#ChatRightPanel {{ background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: {r_panel}px; }}
#ChatTopBar {{ background: transparent; }}
#ComposerBar {{ background: transparent; }}
#UserLabel {{ color: {p.accent}; font-size: {type_["tiny"]}; font-weight: 700; letter-spacing: 1.2px; }}
#StatsLine {{ color: {p.text3}; font-size: {type_["muted_small"]}; }}
#EditBar {{ background: {p.warning_soft}; border: 1px solid {p.warning_border}; border-radius: {r_ctl}px; }}
#WelcomeTitle {{ font-size: {type_["display"]}; font-weight: 700; letter-spacing: 0.4px; }}
#WelcomeText {{ color: {p.text2}; font-size: {type_["muted"]}; }}
#Suggestion {{
    background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: {r_ctl}px;
    padding: 9px 12px; text-align: left; color: {p.text}; font-weight: 500; letter-spacing: 0px;
}}
#Suggestion:hover {{ border-color: {p.accent_border}; background: {p.accent_soft}; color: {p.text}; }}
#LogView {{
    background: {p.input_bg}; border: 1px solid {p.border_soft}; border-radius: {r_ctl}px; padding: 8px;
    font-family: {type_["mono"]}; font-size: {type_["muted_small"]}; color: {p.text2};
    selection-background-color: {p.accent}; selection-color: {p.on_accent};
}}
#CodeBlockView {{
    background: {p.input_bg}; border: 1px solid {p.border_soft}; border-left: 2px solid {p.accent_border};
    border-radius: {r_ctl}px; padding: 10px;
    font-family: {type_["mono"]}; font-size: {type_["muted_small"]};
}}
#EmptyTitle {{ font-size: {type_["card"]}; font-weight: 700; color: {p.text}; letter-spacing: 0.3px; }}
#EmptyText {{ font-size: {type_["muted"]}; color: {p.text2}; }}
#StepNumber {{
    background: {p.accent_soft}; color: {p.accent}; border: 1px solid {p.accent_border}; border-radius: 3px;
    font-weight: 700; font-size: {type_["caption"]}; min-width: 24px; max-width: 24px; min-height: 24px;
    max-height: 24px;
}}
#WizardTitle {{ font-size: {type_["display"]}; font-weight: 700; color: {p.text}; letter-spacing: 0.4px; }}
#WizardText {{ color: {p.text2}; font-size: {type_["muted"]}; }}
#WizardPanel {{ background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: {r_panel}px; }}

/* ---------- loading / skeleton language --------------------------------- */
#LoadingTitle {{ color: {p.text}; font-size: {type_["muted"]}; font-weight: 600; letter-spacing: 0.3px; }}
#LoadingDetail {{ color: {p.text3}; font-size: {type_["muted_small"]}; }}
#LoadingPanel {{
    background: {p.input_bg}; border: 1px dashed {p.border}; border-radius: {r_panel}px;
}}
#SectionLoadingBar {{ background: {p.border_soft}; max-height: 2px; min-height: 2px; }}
#TelemetryValue {{ font-family: {type_["mono"]}; }}
#AccentRule {{ background: {p.accent}; max-height: 2px; min-height: 2px; max-width: 22px; min-width: 22px; }}
#ScanLine {{ background: {accent_line}; max-height: 1px; min-height: 1px; }}
#SplashRoot {{ background: {p.bg}; }}
#HeaderRule {{ background: {p.border_soft}; max-height: 1px; min-height: 1px; }}
#HeaderRuleAccent {{ background: {p.accent}; max-height: 1px; min-height: 1px; }}
#SidebarTag {{
    color: {p.text3}; font-size: {type_["tiny"]}; font-weight: 700; letter-spacing: 1.4px;
    padding-left: 30px;
}}
#LoadingPanel {{
    background: {p.input_bg}; border: 1px dashed {p.border}; border-radius: {r_panel}px;
}}
#TopBarChip {{ background: transparent; }}
#SidebarTelemetry {{
    background: {p.input_bg}; border: 1px solid {p.border_soft}; border-radius: {r_ctl}px;
}}
#WizardHero {{ background: {p.surface}; border: 1px solid {p.border_soft}; border-radius: {r_panel}px; }}
"""


def grid_line_color() -> str:
    p = active_palette()
    return with_alpha(p.border, 0.38)
