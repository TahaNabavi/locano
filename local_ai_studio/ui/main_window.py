"""Main window: persistent sidebar, page stack, system tray and theme handling."""

from __future__ import annotations

import logging
import time
from typing import Any

from PySide6.QtCore import QEvent, QPoint, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu, QPushButton, QSizePolicy,
    QStackedWidget, QSystemTrayIcon, QVBoxLayout, QWidget,
)

from .. import APP_NAME, ORG_NAME, VERSION
from ..controller import AppContext
from ..services.system import GpuInfo
from .icons import app_icon, draw_logo, icon, pixmap
from .pages.chat import ChatPage
from .pages.common import STATE_TEXT, STATE_TONE
from .pages.models import ModelsPage
from .pages.neural import NeuralStudioPage
from .pages.overview import OverviewPage
from .pages.performance import PerformancePage
from .pages.playground import PlaygroundPage
from .pages.runtime import RuntimePage
from .pages.server import ServerPage
from .pages.settings import SettingsPage
from .theme import active_palette, make_stylesheet, set_active_theme
from .widgets import Pill, Toast, elide, icon_button, make_button, muted, refresh_icons, repolish, set_prop

log = logging.getLogger(__name__)

_NAV_MAIN: list[tuple[str, str, str, str]] = [
    ("overview", "Overview", "overview", "Ctrl+1"),
    ("models", "Models", "layers", "Ctrl+2"),
    ("chat", "Chat", "chat", "Ctrl+3"),
    ("playground", "Playground", "flask", "Ctrl+4"),
    ("server", "Server", "server", "Ctrl+5"),
    ("runtime", "Runtime", "server", "Ctrl+6"),
    ("performance", "Performance", "activity", "Ctrl+7"),
    ("neural", "Neural Studio", "cpu", "Ctrl+8"),
]
_NAV_SETTINGS = ("settings", "Settings", "gear", "Ctrl+,")
_PAGE_ORDER = [k for k, _l, _i, _s in _NAV_MAIN] + ["settings"]

_NAV_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("WORKSPACE", ("overview", "models", "chat", "playground")),
    ("SYSTEM", ("server", "runtime", "performance", "neural")),
]
_NAV_INDEX = {key: f"{idx + 1:02d}" for idx, (key, _l, _i, _s) in enumerate(_NAV_MAIN)}

_SIDEBAR_W = 240
_SIDEBAR_COLLAPSED_W = 60
_SIDEBAR_MARGIN = 12
_NAV_H = 34
_FULL_NAV_W = _SIDEBAR_W - 2 * _SIDEBAR_MARGIN
_COLLAPSED_NAV_W = _SIDEBAR_COLLAPSED_W - 2 * 12


class ClickableCard(QFrame):
    clicked = Signal()

    def mouseReleaseEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext, *, start_minimized: bool = False) -> None:
        super().__init__()
        self.ctx = ctx
        self._quitting = False
        self._quit_started = False
        self._tray_notice_shown = False
        self._current_page = "overview"
        self._settings = QSettings()
        self._tray_ok = QSystemTrayIcon.isSystemTrayAvailable()
        self._tray: QSystemTrayIcon | None = None
        self._tray_menu: QMenu | None = None
        self._tray_server_action: QAction | None = None

        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.setMinimumSize(QSize(960, 640))
        self.resize(1400, 900)

        central = QWidget(self)
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._build_sidebar(root)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        root.addLayout(right, 1)
        self._build_topbar(right)

        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right.addWidget(self.stack, 1)

        # ---- pages ------------------------------------------------------------------
        try:
            self.pages: dict[str, QWidget] = {
                "overview": OverviewPage(ctx),
                "models": ModelsPage(ctx),
                "chat": ChatPage(ctx),
                "playground": PlaygroundPage(ctx),
                "server": ServerPage(ctx),
                "runtime": RuntimePage(ctx),
                "performance": PerformancePage(ctx),
                "neural": NeuralStudioPage(ctx),
                "settings": SettingsPage(ctx),
            }
        except Exception:
            log.exception("Failed to build application pages")
            raise
        self._page_index: dict[str, int] = {}
        for key in _PAGE_ORDER:
            page = self.pages[key]
            self._page_index[key] = self.stack.addWidget(page)
        self.chat_page: ChatPage = self.pages["chat"]  # type: ignore[assignment]

        self.toast = Toast(central)

        # ---- tray, shortcuts and wiring ------------------------------------------------
        self._setup_tray()
        self._setup_shortcuts()

        ctx.navigate_requested.connect(self.navigate)
        ctx.new_chat_requested.connect(lambda: self.navigate("chat"))
        ctx.open_conversation_requested.connect(self._on_open_conversation)
        ctx.toast_requested.connect(self._show_toast)
        ctx.theme_changed.connect(self._apply_theme)
        ctx.settings_changed.connect(self._on_settings_changed)
        ctx.backend_status_changed.connect(lambda _c: self._refresh_chrome())
        ctx.backend_checking_changed.connect(lambda _b: self._refresh_chrome())
        ctx.model_loaded.connect(lambda _e: self._refresh_chrome())
        ctx.model_unloaded.connect(lambda: self._refresh_chrome())
        ctx.server_state_changed.connect(self._on_server_state)
        ctx.server.facts_changed.connect(lambda _f: self._refresh_chrome())
        ctx.monitor.gpu_info_ready.connect(self._on_gpu_info)
        ctx.monitor.sample_ready.connect(lambda _s: self._refresh_topbar())

        self._restore_geometry()
        self._apply_theme()
        default_page = ctx.settings.general.startup.default_page
        if default_page not in self.pages:
            default_page = "overview"
        self._current_page = default_page
        self._switch_page(default_page, None)
        self._refresh_chrome()

        if start_minimized and self._tray_ok and self._tray is not None:
            self._tray.show()
            self.hide()
        else:
            self.show()
            if self._tray is not None and self._tray_ok:
                self._tray.show()

    # ================================================================== sidebar

    def _build_sidebar(self, root: QHBoxLayout) -> None:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(_SIDEBAR_W)
        sidebar.setProperty("collapsed", "false")
        root.addWidget(sidebar)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(_SIDEBAR_MARGIN, 12, _SIDEBAR_MARGIN, 10)
        layout.setSpacing(5)

        # ---- brand lockup -----------------------------------------------------------
        brand_row = QHBoxLayout()
        brand_row.setSpacing(9)
        self.logo_label = QLabel()
        self.logo_label.setFixedSize(36, 36)
        brand_row.addWidget(self.logo_label, 0, Qt.AlignVCenter)
        brand_col = QVBoxLayout()
        brand_col.setSpacing(0)
        title = QLabel(APP_NAME.upper())
        title.setObjectName("BrandTitle")
        title.setMinimumWidth(0)
        title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        brand_col.addWidget(title)
        sub = QLabel("AI STUDIO // LOCAL")
        sub.setObjectName("BrandSub")
        sub.setMinimumWidth(0)
        sub.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        brand_col.addWidget(sub)
        brand_row.addLayout(brand_col, 1)
        self._brand_row = brand_row
        layout.addLayout(brand_row)
        layout.addSpacing(4)

        self.new_chat_btn = make_button("New chat", variant="primary", icon_name="plus",
                                        tooltip="Start a new chat (Ctrl+N)")
        self.new_chat_btn.setFixedHeight(_NAV_H)
        self.new_chat_btn.clicked.connect(self._new_chat)
        layout.addWidget(self.new_chat_btn)
        layout.addSpacing(6)

        self.nav_buttons: dict[str, QPushButton] = {}
        self.nav_icons: dict[str, tuple[str, str]] = {}
        self._sidebar_hide_on_collapse: list[QWidget] = [title, sub]
        self._nav_group: list[QPushButton] = []

        def add_section(text: str) -> None:
            rule = QFrame()
            rule.setObjectName("SidebarRule")
            rule.setFixedHeight(1)
            layout.addSpacing(2)
            layout.addWidget(rule)
            label = QLabel(text)
            label.setObjectName("SidebarSection")
            layout.addSpacing(3)
            layout.addWidget(label)
            self._sidebar_hide_on_collapse.append(label)

        for group_name, keys in _NAV_GROUPS:
            add_section(group_name)
            for key in keys:
                _k, label, icon_name, shortcut = next(e for e in _NAV_MAIN if e[0] == key)
                btn = self._make_nav_button(key, label, icon_name, shortcut)
                self.nav_buttons[key] = btn
                layout.addWidget(btn)
                if key == "neural":
                    tag = QLabel("EXPERIMENTAL BUILD")
                    tag.setObjectName("SidebarTag")
                    layout.addWidget(tag)
                    self._sidebar_hide_on_collapse.append(tag)

        layout.addStretch(1)

        self.loaded_card = ClickableCard()
        self.loaded_card.setObjectName("LoadedCard")
        self.loaded_card.setCursor(Qt.PointingHandCursor)
        self.loaded_card.clicked.connect(self._on_loaded_card_clicked)
        lc = QVBoxLayout(self.loaded_card)
        lc.setContentsMargins(10, 8, 10, 9)
        lc.setSpacing(3)
        lc_top = QHBoxLayout()
        lc_top.setSpacing(6)
        lc_caption = QLabel("LOADED MODEL")
        lc_caption.setObjectName("SidebarSection")
        lc_top.addWidget(lc_caption, 1)
        self.loaded_pill = Pill("Stopped", "neutral")
        lc_top.addWidget(self.loaded_pill)
        lc.addLayout(lc_top)
        self.loaded_name = QLabel("No model loaded")
        self.loaded_name.setObjectName("LoadedName")
        self.loaded_name.setWordWrap(True)
        lc.addWidget(self.loaded_name)
        self.loaded_sub = QLabel("Choose a GGUF model to begin.")
        self.loaded_sub.setObjectName("MutedSmall")
        self.loaded_sub.setWordWrap(True)
        lc.addWidget(self.loaded_sub)
        layout.addWidget(self.loaded_card)

        telemetry = QWidget()
        telemetry.setObjectName("SidebarTelemetry")
        tl = QVBoxLayout(telemetry)
        tl.setContentsMargins(7, 6, 7, 6)
        tl.setSpacing(3)
        self.gpu_row = self._status_row("gpu")
        tl.addWidget(self.gpu_row)
        self.server_row = self._status_row("server")
        tl.addWidget(self.server_row)
        self.engine_row = self._status_row("cpu")
        tl.addWidget(self.engine_row)
        self.telemetry_box = telemetry
        layout.addWidget(telemetry)
        layout.addSpacing(4)

        rule = QFrame()
        rule.setObjectName("SidebarRule")
        rule.setFixedHeight(1)
        layout.addWidget(rule)
        key, label, icon_name, shortcut = _NAV_SETTINGS
        settings_btn = self._make_nav_button(key, label, icon_name, shortcut)
        self.nav_buttons[key] = settings_btn
        layout.addWidget(settings_btn)

        footer = QLabel(f"v{VERSION} // LOCAL-FIRST · NO TELEMETRY")
        footer.setObjectName("SidebarFooter")
        footer.setAlignment(Qt.AlignCenter)
        layout.addSpacing(2)
        layout.addWidget(footer)
        self._sidebar_hide_on_collapse.append(footer)

        # Collapse toggle button (pinned to the outer edge of the sidebar)
        self.sidebar_toggle = QPushButton()
        self.sidebar_toggle.setFixedSize(26, 26)
        self.sidebar_toggle.setCursor(Qt.PointingHandCursor)
        self.sidebar_toggle.setToolTip("Collapse sidebar")
        self.sidebar_toggle.setProperty("variant", "ghost")
        self.sidebar_toggle.clicked.connect(self._toggle_sidebar)

        self.sidebar = sidebar
        self.sidebar_layout = layout

    def _build_topbar(self, right: QVBoxLayout) -> None:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(40)
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 0, 14, 0)
        h.setSpacing(8)
        h.addWidget(self.sidebar_toggle, 0, Qt.AlignVCenter)
        self.crumb_root = QLabel("LOCANO")
        self.crumb_root.setObjectName("TopBarBreadcrumb")
        h.addWidget(self.crumb_root)
        sep = QLabel("/")
        sep.setObjectName("TopBarBreadcrumb")
        h.addWidget(sep)
        self.crumb_page = QLabel("OVERVIEW")
        self.crumb_page.setObjectName("TopBarBreadcrumbActive")
        h.addWidget(self.crumb_page)
        h.addStretch(1)

        self._topbar_chips: dict[str, tuple[QWidget, QLabel]] = {}
        self._topbar_chip_widgets: dict[str, QWidget] = {}
        self._topbar_dividers: list[QFrame] = []
        for key, label in (("server", "SERVER"), ("backend", "BACKEND"), ("gpu", "GPU"), ("vram", "VRAM")):
            if self._topbar_chips:
                div = QFrame()
                div.setObjectName("TopBarDivider")
                div.setFixedSize(1, 14)
                h.addWidget(div)
                self._topbar_dividers.append(div)
            chip = QWidget()
            chip.setObjectName("TopBarChip")
            cl = QHBoxLayout(chip)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(6)
            cap = QLabel(label)
            cap.setObjectName("TopBarChipLabel")
            cl.addWidget(cap)
            val = QLabel("—")
            val.setObjectName("TopBarChipValue")
            cl.addWidget(val)
            h.addWidget(chip)
            self._topbar_chips[key] = (chip, val)
            self._topbar_chip_widgets[key] = chip
        self.topbar = bar
        right.addWidget(bar)

    def _make_nav_button(self, key: str, label: str, icon_name: str, shortcut: str) -> QPushButton:
        btn = QPushButton(f"  {label}")
        btn.setObjectName("SidebarButton")
        btn.setProperty("nav", "true")
        btn.setProperty("active", "false")
        btn.setCheckable(True)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(f"{label} ({shortcut})")
        btn.setIconSize(QSize(16, 16))
        btn.setFixedHeight(_NAV_H)
        btn.clicked.connect(lambda _checked=False, k=key: self.navigate(k))
        self.nav_icons[key] = (icon_name, label)
        return btn

    def _toggle_sidebar(self) -> None:
        collapsed = self.sidebar.property("collapsed") == "true"
        self._set_sidebar_collapsed(not collapsed)

    def _set_sidebar_collapsed(self, collapsed: bool) -> None:
        self.sidebar.setProperty("collapsed", "true" if collapsed else "false")
        self.sidebar.setFixedWidth(_SIDEBAR_COLLAPSED_W if collapsed else _SIDEBAR_W)
        p = active_palette()
        full_w = _FULL_NAV_W
        collapsed_w = _COLLAPSED_NAV_W
        for key, btn in self.nav_buttons.items():
            icon_name, label = self.nav_icons[key]
            active = key == self._current_page
            btn.setText("" if collapsed else f"  {label}")
            btn.setIcon(icon(icon_name, p.accent_hover if active else p.text2, 16))
            btn.setIconSize(QSize(16, 16))
            btn.setFixedSize(collapsed_w if collapsed else full_w, _NAV_H)
            btn.setProperty("tooltipSide", "right" if collapsed else "bottom")
        self.new_chat_btn.setText("" if collapsed else "New chat")
        self.new_chat_btn.setFixedSize(collapsed_w if collapsed else full_w, _NAV_H)
        self.sidebar_toggle.setToolTip("Expand sidebar" if collapsed else "Collapse sidebar")
        self.sidebar_toggle.setIcon(icon("chevron-right" if collapsed else "chevron-left", p.text2, 14))
        self.sidebar_toggle.show()
        self.loaded_card.setVisible(not collapsed)
        self.telemetry_box.setVisible(not collapsed)
        for widget in self._sidebar_hide_on_collapse:
            widget.setVisible(not collapsed)
        repolish(self.sidebar)
        repolish(self.new_chat_btn)
        for btn in self.nav_buttons.values():
            repolish(btn)

    def _status_row(self, icon_name: str) -> QWidget:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(2, 1, 2, 1)
        h.setSpacing(6)
        icon_label = QLabel()
        icon_label.setFixedSize(14, 14)
        h.addWidget(icon_label)
        text = QLabel("")
        text.setObjectName("StatusRowText")
        text.setWordWrap(False)
        text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        h.addWidget(text, 1)
        row._icon_label = icon_label  # type: ignore[attr-defined]
        row._text_label = text  # type: ignore[attr-defined]
        row._icon_name = icon_name  # type: ignore[attr-defined]
        return row

    # ================================================================== shortcuts & tray

    def _setup_shortcuts(self) -> None:
        shortcuts = [(key, QKeySequence(shortcut)) for key, _l, _i, shortcut in _NAV_MAIN]
        shortcuts.append(("settings", QKeySequence("Ctrl+,")))
        for key, sequence in shortcuts:
            sc = QShortcut(sequence, self)
            sc.setContext(Qt.ApplicationShortcut)
            sc.activated.connect(lambda k=key: self.navigate(k))
        new_sc = QShortcut(QKeySequence("Ctrl+N"), self)
        new_sc.setContext(Qt.ApplicationShortcut)
        new_sc.activated.connect(self._new_chat)

    def _setup_tray(self) -> None:
        if not self._tray_ok:
            return
        tray = QSystemTrayIcon(app_icon(), self)
        tray.setToolTip(APP_NAME)
        menu = QMenu(self)
        open_action = menu.addAction(icon("overview", active_palette().text2, 16), f"Open {APP_NAME}")
        open_action.triggered.connect(lambda: self.show_window())
        new_action = menu.addAction(icon("plus", active_palette().text2, 16), "New chat")
        new_action.triggered.connect(self._tray_new_chat)
        menu.addSeparator()
        self._tray_server_action = menu.addAction(icon("play", active_palette().text2, 16), "Start server")
        self._tray_server_action.triggered.connect(self._tray_toggle_server)
        self._tray_server_action.setEnabled(False)
        self._tray_server_action.setVisible(False)
        menu.addSeparator()
        quit_action = menu.addAction(icon("x", active_palette().text2, 16), f"Exit {APP_NAME}")
        quit_action.triggered.connect(self.quit_app)
        menu.aboutToShow.connect(self._refresh_tray_menu)
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        self._tray = tray
        self._tray_menu = menu
        self._tray.setVisible(False)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            if self.isVisible() and not self.isMinimized():
                self.hide()
            else:
                self.show_window()

    def _refresh_tray_menu(self) -> None:
        action = self._tray_server_action
        if action is None:
            return
        ctx = self.ctx
        state = ctx.server.state
        if state in ("starting", "running"):
            action.setVisible(True)
            action.setEnabled(True)
            action.setText("Stop server" if state == "running" else "Starting server… (click to cancel)")
            action.setIcon(icon("stop", active_palette().text2, 16))
        elif state in ("stopped", "error") and ctx.last_loaded_entry is not None:
            action.setVisible(True)
            action.setEnabled(True)
            name = ctx.last_loaded_entry.display_name
            action.setText(f"Start server · {name[:34]}")
            action.setIcon(icon("play", active_palette().text2, 16))
        else:
            action.setVisible(False)
            action.setEnabled(False)

    def _refresh_tray_icon(self) -> None:
        if self._tray is None:
            return
        p = active_palette()
        state = self.ctx.server.state
        label = STATE_TEXT.get(state, state.title())
        model = self.ctx.loaded_entry.display_name if self.ctx.loaded_entry is not None else ""
        if state == "running":
            tip = f"{APP_NAME}\nServer running · {model or 'model loaded'}"
        elif state == "error":
            tip = f"{APP_NAME}\nServer error"
        else:
            tip = f"{APP_NAME}\nServer {label.lower()}"
        self._tray.setToolTip(tip)
        if state == "running":
            self._tray.setIcon(self._badged_icon(p.success))
        elif state in ("starting", "stopping"):
            self._tray.setIcon(self._badged_icon(p.warning))
        elif state == "error":
            self._tray.setIcon(self._badged_icon(p.danger))
        else:
            self._tray.setIcon(app_icon())

    @staticmethod
    def _badged_icon(color: str):
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QPainter, QPixmap

        base = app_icon()
        pix = base.pixmap(64, 64)
        if pix.isNull():
            return base
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QColor(active_palette().bg))
        painter.setBrush(QColor(color))
        painter.drawEllipse(QRectF(42, 42, 22, 22))
        painter.end()
        badged = app_icon()
        badged.addPixmap(pix)
        return badged

    def _tray_new_chat(self) -> None:
        self.show_window()
        self.ctx.request_new_chat()

    def _tray_toggle_server(self) -> None:
        ctx = self.ctx
        state = ctx.server.state
        if state in ("starting", "running"):
            ctx.unload_model()
            ctx.notify("Stopping the server…", "info")
            return
        last = ctx.last_loaded_entry
        if last is None:
            self.show_window()
            self.navigate("models")
            ctx.notify("Choose a model first.", "info")
            return
        try:
            ctx.load_model(last)
            ctx.notify(f"Starting {last.display_name}…", "info")
        except Exception as exc:
            ctx.notify(str(exc), "error")

    def _hide_to_tray(self) -> None:
        if self._tray is None or not self._tray_ok:
            return
        self.hide()
        if not self._tray_notice_shown:
            self._tray_notice_shown = True
            try:
                self._tray.showMessage(
                    APP_NAME,
                    f"{APP_NAME} is still running in the notification area. "
                    "Click the tray icon to reopen it.",
                    QSystemTrayIcon.Information,
                    4000,
                )
            except Exception:
                pass

    def show_window(self) -> None:
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()
        self._refresh_chrome()

    # ================================================================== navigation

    def _switch_page(self, page_id: str, payload: Any) -> None:
        if page_id not in self.pages:
            page_id = "overview"
        self._current_page = page_id
        page = self.pages[page_id]
        self.stack.setCurrentIndex(self._page_index[page_id])
        self._refresh_nav_state()
        title = next((lbl for k, lbl, _i, _s in _NAV_MAIN if k == page_id), "Settings")
        self.setWindowTitle(f"{title} · {APP_NAME}")
        handler = getattr(page, "on_show", None)
        if callable(handler):
            try:
                handler(payload)
            except TypeError:
                handler()
            except Exception:
                log.exception("on_show failed for page %s", page_id)

    def navigate(self, page_id: str, payload: Any = None) -> None:
        self.show_window()
        self._switch_page(page_id, payload)

    def _on_open_conversation(self, conv_id: Any) -> None:
        # ChatPage opens the conversation through its own signal connection; here we
        # only make sure the Chat page is visible.
        self.navigate("chat")

    def _new_chat(self) -> None:
        self.show_window()
        self.ctx.request_new_chat()

    def _on_loaded_card_clicked(self) -> None:
        state = self.ctx.server.state
        if state in ("running", "starting", "stopping", "error"):
            self.navigate("server")
        else:
            self.navigate("models")

    # ================================================================== theme & chrome

    def _apply_theme(self) -> None:
        s = self.ctx.settings
        appearance = s.general.appearance
        try:
            palette = set_active_theme(appearance.theme, appearance.accent)
            qss = make_stylesheet(appearance.theme, appearance.accent, appearance.ui_scale)
            app = QApplication.instance()
            if app is not None:
                app.setStyleSheet(qss)
        except Exception:
            log.exception("Could not apply theme")
            palette = active_palette()
        self.logo_label.setPixmap(draw_logo(36))
        p = palette
        self.new_chat_btn.setIcon(icon("plus", p.on_accent, 16))
        self.new_chat_btn.setFixedHeight(_NAV_H)
        collapsed = self.sidebar.property("collapsed") == "true" if hasattr(self, "sidebar") else False
        full_w = _FULL_NAV_W
        collapsed_w = _COLLAPSED_NAV_W
        for key, btn in self.nav_buttons.items():
            icon_name, _label = self.nav_icons[key]
            active = key == self._current_page
            set_prop(btn, "active", "true" if active else "false")
            btn.setIcon(icon(icon_name, p.accent_hover if active else p.text2, 16))
            btn.setIconSize(QSize(16, 16))
            btn.setText("" if collapsed else f"  {_label}")
            btn.setFixedSize(collapsed_w if collapsed else full_w, _NAV_H)
        if hasattr(self, "new_chat_btn"):
            self.new_chat_btn.setText("" if collapsed else "New chat")
            self.new_chat_btn.setFixedSize(collapsed_w if collapsed else full_w, _NAV_H)
        self.sidebar_toggle.setIcon(icon("chevron-right" if collapsed else "chevron-left", p.text2, 14))
        self._refresh_status_rows()
        self._refresh_topbar()
        self._refresh_tray_icon()
        refresh_icons(self)
        for key, page in self.pages.items():
            handler = getattr(page, "on_theme_changed", None)
            if callable(handler):
                try:
                    handler()
                except Exception:
                    log.exception("on_theme_changed failed for page %s", key)
        self.update()

    def _refresh_nav_state(self) -> None:
        p = active_palette()
        collapsed = self.sidebar.property("collapsed") == "true" if hasattr(self, "sidebar") else False
        full_w = _FULL_NAV_W
        collapsed_w = _COLLAPSED_NAV_W
        for key, btn in self.nav_buttons.items():
            active = key == self._current_page
            btn.setChecked(active)
            set_prop(btn, "active", "true" if active else "false")
            icon_name, _label = self.nav_icons[key]
            btn.setIcon(icon(icon_name, p.accent_hover if active else p.text2, 16))
            btn.setIconSize(QSize(16, 16))
            btn.setText("" if collapsed else f"  {_label}")
            btn.setFixedSize(collapsed_w if collapsed else full_w, _NAV_H)
        if hasattr(self, "new_chat_btn"):
            self.new_chat_btn.setText("" if collapsed else "New chat")
            self.new_chat_btn.setFixedSize(collapsed_w if collapsed else full_w, _NAV_H)
        if hasattr(self, "crumb_page"):
            title = next((lbl for k, lbl, _i, _s in _NAV_MAIN if k == self._current_page), "Settings")
            self.crumb_page.setText(title.upper())

    def _on_settings_changed(self, _settings: Any) -> None:
        self._refresh_chrome()

    def _on_server_state(self, _state: str) -> None:
        self._refresh_chrome()
        self._refresh_tray_menu()

    def _on_gpu_info(self, _info: Any) -> None:
        self._refresh_chrome()

    def _refresh_chrome(self) -> None:
        if not hasattr(self, "loaded_name"):
            return
        self._refresh_loaded_card()
        self._refresh_status_rows()
        self._refresh_topbar()
        self._refresh_tray_icon()

    def _set_chip(self, key: str, text: str, tone: str = "", tooltip: str = "") -> None:
        pair = getattr(self, "_topbar_chips", {}).get(key)
        if not pair:
            return
        _widget, value = pair
        value.setText(text)
        set_prop(value, "tone", tone)
        value.setToolTip(tooltip)
        pair[0].setToolTip(tooltip)

    def _refresh_topbar(self) -> None:
        if not hasattr(self, "_topbar_chips"):
            return
        ctx = self.ctx
        p = active_palette()
        facts = ctx.server.facts
        state = facts.state
        port = facts.runtime.port if facts.runtime is not None else None
        state_tone = {
            "running": "success", "starting": "warning", "stopping": "warning",
            "error": "danger",
        }.get(state, "")
        state_text = {
            "running": f"RUNNING :{port}" if port else "RUNNING",
            "starting": "STARTING", "stopping": "STOPPING", "error": "ERROR",
        }.get(state, "STOPPED")
        self._set_chip("server", state_text, state_tone,
                       f"{facts.api_base}\n{facts.health_detail or STATE_TEXT.get(state, state)}")

        caps = ctx.capabilities
        if getattr(ctx, "backend_checking", False):
            self._set_chip("backend", "CHECKING", "warning", "Validating llama-server in the background.")
        elif caps is None:
            self._set_chip("backend", "NOT VALIDATED", "")
        elif caps.ok:
            version = (caps.version or "").split(" ")[0]
            self._set_chip("backend", f"LLAMA.CPP {version}".strip(), "success",
                           f"llama-server {caps.version or ''}\n{len(caps.flags)} capability flags")
        else:
            self._set_chip("backend", "UNAVAILABLE", "danger", caps.error or "Backend not available")

        info = getattr(ctx.monitor, "gpu_info", None)
        if not ctx.settings.performance.monitor_gpu:
            self._set_chip("gpu", "OFF", "")
        elif isinstance(info, GpuInfo) and info.available:
            name = info.name or "NVIDIA GPU"
            display = name.upper()
            if self.width() < 1400:
                display = elide(display, 22)
            self._set_chip("gpu", display, "success",
                           f"{name}\nVRAM: {info.total_vram / (1024 ** 3):.1f} GB" if info.total_vram else name)
        elif isinstance(info, GpuInfo) and info.reason and info.reason not in ("Not initialised", "GPU monitoring initialising…"):
            self._set_chip("gpu", "N/A", "warning", info.reason)
        else:
            self._set_chip("gpu", "PROBING", "accent", "Reading GPU availability from the driver.")

        latest = ctx.monitor.latest()
        if latest is not None and latest.vram_used is not None and latest.vram_total:
            pct = latest.vram_used / latest.vram_total * 100.0
            self._set_chip(
                "vram",
                f"{latest.vram_used / (1024 ** 3):.1f}/{latest.vram_total / (1024 ** 3):.1f} GB",
                "warning" if pct >= 90 else "accent",
                f"VRAM in use: {pct:.0f}%",
            )
        else:
            self._set_chip("vram", "—")
        self._layout_topbar_chips()
        del p

    def _layout_topbar_chips(self) -> None:
        if not hasattr(self, "_topbar_chip_widgets"):
            return
        width = self.width()
        if width >= 1280:
            visible = ["server", "backend", "gpu", "vram"]
        elif width >= 1040:
            visible = ["server", "gpu"]
        else:
            visible = ["server"]
        order = ["server", "backend", "gpu", "vram"]
        for key, chip in self._topbar_chip_widgets.items():
            chip.setVisible(key in visible)
        for index, divider in enumerate(self._topbar_dividers):
            a, b = order[index], order[index + 1]
            divider.setVisible(a in visible and b in visible)

    def _refresh_loaded_card(self) -> None:
        ctx = self.ctx
        facts = ctx.server.facts
        state = facts.state
        entry = ctx.loaded_entry or self.ctx.last_loaded_entry
        if state == "running":
            name = (ctx.loaded_entry.display_name if ctx.loaded_entry is not None else "") or facts.model_name or "Model"
            n_ctx = facts.server_n_ctx or (facts.runtime.context_size if facts.runtime else None)
            sub = "Click to open server details."
            if n_ctx:
                sub = f"{n_ctx:,} token context · click for server."
            self.loaded_name.setText(name)
            self.loaded_sub.setText(sub)
            self.loaded_pill.set("Running", "success")
        elif state == "starting":
            pending = ctx.pending_load or entry
            name = pending.display_name if pending is not None else (facts.model_name or "Loading model…")
            self.loaded_name.setText(name)
            self.loaded_sub.setText("Starting llama-server and loading weights…")
            self.loaded_pill.set("Starting", "warning")
        elif state == "stopping":
            name = (entry.display_name if entry is not None else "") or facts.model_name or "Model"
            self.loaded_name.setText(name)
            self.loaded_sub.setText("Stopping the server…")
            self.loaded_pill.set("Stopping", "warning")
        elif state == "error":
            name = entry.display_name if entry is not None else "No model loaded"
            self.loaded_name.setText(name)
            self.loaded_sub.setText("The last start failed. Click to inspect the server logs.")
            self.loaded_pill.set("Error", "danger")
        else:
            if entry is not None:
                self.loaded_name.setText(entry.display_name)
                self.loaded_sub.setText("Not loaded · click to choose a model.")
            else:
                self.loaded_name.setText("No model loaded")
                self.loaded_sub.setText("Choose a GGUF model to begin.")
            self.loaded_pill.set("Stopped", "neutral")
        self.loaded_name.setToolTip(ctx.loaded_entry.path if ctx.loaded_entry is not None else (entry.path if entry is not None else ""))

    def _refresh_status_rows(self) -> None:
        ctx = self.ctx
        p = active_palette()
        # GPU row
        info = getattr(ctx.monitor, "gpu_info", None)
        gpu_icon: QLabel = self.gpu_row._icon_label  # type: ignore[attr-defined]
        gpu_text: QLabel = self.gpu_row._text_label  # type: ignore[attr-defined]
        if not ctx.settings.performance.monitor_gpu:
            gpu_icon.setPixmap(pixmap("gpu", p.text3, 14))
            gpu_text.setText("GPU monitoring off")
            gpu_text.setToolTip("Enable GPU monitoring in Settings → Performance.")
        elif isinstance(info, GpuInfo) and info.available:
            name = info.name or "NVIDIA GPU"
            gpu_icon.setPixmap(pixmap("gpu", p.success, 14))
            gpu_text.setText(
                gpu_text.fontMetrics().elidedText(f"GPU · {name}", Qt.ElideRight, 184)
            )
            tip = name
            if info.total_vram:
                tip += f"\nVRAM: {info.total_vram / (1024 ** 3):.1f} GB"
            if info.driver:
                tip += f"\nDriver: {info.driver}"
            gpu_text.setToolTip(tip)
        elif isinstance(info, GpuInfo) and info.reason and info.reason not in ("Not initialised", "GPU monitoring initialising…"):
            gpu_icon.setPixmap(pixmap("gpu", p.warning, 14))
            gpu_text.setText("GPU · unavailable")
            gpu_text.setToolTip(info.reason)
        else:
            gpu_icon.setPixmap(pixmap("gpu", p.text3, 14))
            gpu_text.setText("GPU · checking…")
            gpu_text.setToolTip("Reading GPU availability from the NVIDIA driver.")

        # server row
        facts = ctx.server.facts
        state = facts.state
        srv_icon: QLabel = self.server_row._icon_label  # type: ignore[attr-defined]
        srv_text: QLabel = self.server_row._text_label  # type: ignore[attr-defined]
        tone = {"running": p.success, "starting": p.warning, "stopping": p.warning, "error": p.danger}.get(state, p.text3)
        srv_icon.setPixmap(pixmap("server", tone, 14))
        if state == "running" and facts.runtime is not None:
            srv_text.setText(f"Server · running on :{facts.runtime.port}")
            srv_text.setToolTip(f"{facts.api_base}\n{facts.health_detail or 'Healthy'}")
        elif state in ("starting", "stopping"):
            srv_text.setText(f"Server · {STATE_TEXT.get(state, state).lower()}")
            srv_text.setToolTip("llama-server is transitioning.")
        elif state == "error":
            srv_text.setText("Server · error")
            srv_text.setToolTip(facts.last_error or "The server reported an error.")
        else:
            runtime = ctx.preview_runtime()
            srv_text.setText("Server · stopped")
            srv_text.setToolTip(f"Will listen on {runtime.host}:{runtime.port} when started.")

        # backend row
        eng_icon: QLabel = self.engine_row._icon_label  # type: ignore[attr-defined]
        eng_text: QLabel = self.engine_row._text_label  # type: ignore[attr-defined]
        caps = ctx.capabilities
        if getattr(ctx, "backend_checking", False):
            eng_icon.setPixmap(pixmap("cpu", p.accent, 14))
            eng_text.setText("Engine · validating…")
            eng_text.setToolTip("Checking llama-server in the background.")
        elif caps is not None and caps.ok:
            eng_icon.setPixmap(pixmap("cpu", p.success, 14))
            eng_text.setText("Engine · ready")
            eng_text.setToolTip(f"llama.cpp {caps.version or ''} · {caps.backend_id or 'llama-server'}")
        elif caps is not None:
            eng_icon.setPixmap(pixmap("cpu", p.warning, 14))
            eng_text.setText("Engine · unavailable")
            eng_text.setToolTip(caps.error or "llama-server could not be validated.")
        else:
            eng_icon.setPixmap(pixmap("cpu", p.text3, 14))
            eng_text.setText("Engine · not validated")
            eng_text.setToolTip("Validate the backend in Settings → Inference.")

    def _show_toast(self, text: str, tone: str = "info") -> None:
        if not text:
            return
        mapped = tone if tone in ("info", "success", "warning", "error") else "info"
        try:
            self.toast.show_message(text, mapped)
        except Exception:
            log.exception("Could not show toast")

    # ================================================================== geometry / closing

    def _restore_geometry(self) -> None:
        try:
            geom = self._settings.value("window/geometry")
            if geom is not None:
                self.restoreGeometry(geom)
        except Exception:
            pass

    def _save_geometry(self) -> None:
        try:
            self._settings.setValue("window/geometry", self.saveGeometry())
            self._settings.sync()
        except Exception:
            pass

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if hasattr(self, "toast") and self.toast.isVisible():
            parent = self.toast.parentWidget()
            if parent is not None:
                self.toast.move(
                    max(12, (parent.width() - self.toast.width()) // 2),
                    max(12, parent.height() - self.toast.height() - 28),
                )
        # Auto-collapse sidebar on narrow windows
        if hasattr(self, "_topbar_chips"):
            self._refresh_topbar()
        else:
            self._layout_topbar_chips()
        if hasattr(self, "sidebar"):
            narrow = self.width() < 1280
            currently = self.sidebar.property("collapsed") == "true"
            if narrow and not currently:
                self._set_sidebar_collapsed(True)
            elif not narrow and currently:
                self._set_sidebar_collapsed(False)

    def changeEvent(self, event: Any) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange and self.isMinimized():
            if self.ctx.settings.general.startup.minimize_to_tray and self._tray is not None and self._tray_ok:
                QTimer.singleShot(0, self._hide_to_tray)

    def closeEvent(self, event: Any) -> None:
        if self._quitting or self._quit_started:
            event.accept()
            return
        startup = self.ctx.settings.general.startup
        if startup.close_to_tray and self._tray is not None and self._tray_ok:
            event.ignore()
            self._hide_to_tray()
            return
        self._quitting = True
        self._save_geometry()
        event.accept()
        QTimer.singleShot(0, self.quit_app)

    def quit_app(self) -> None:
        if self._quit_started:
            return
        self._quit_started = True
        self._quitting = True
        self._save_geometry()
        try:
            if self._tray is not None:
                self._tray.hide()
        except Exception:
            pass
        try:
            self.ctx.shutdown()
        except Exception:
            log.exception("Error during shutdown")
        app = QApplication.instance()
        if self._tray is not None:
            try:
                self._tray.deleteLater()
            except Exception:
                pass
        self.close()
        if app is not None:
            app.quit()
