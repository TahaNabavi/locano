"""Settings page: appearance, startup, model folders, inference, chat, performance, downloads and reset."""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

from ... import APP_NAME, VERSION
from ... import paths
from ...config.models import ACCENTS, DEFAULT_SYSTEM_PROMPT, LOG_LEVELS, THEMES, AppSettings
from ...controller import AppContext
from ...services import autostart
from ..dialogs import confirm
from ..icons import icon
from ..theme import active_palette
from ..widgets import (
    Card, PageHeader, Pill, ToggleSwitch, caption, fmt_ago, muted, refresh_icons, repolish,
    set_prop,
)
from .common import open_path, pick_directory

_CATEGORIES: list[tuple[str, str, str]] = [
    ("general", "General", "gear"),
    ("folders", "Model folders", "folder"),
    ("inference", "Inference", "cpu"),
    ("chat", "Chat", "chat"),
    ("performance", "Performance", "activity"),
    ("advanced", "Advanced", "terminal"),
]

_DEFAULT_PAGES = [
    ("overview", "Overview"),
    ("models", "Models"),
    ("chat", "Chat"),
    ("playground", "Playground"),
    ("server", "Server"),
    ("runtime", "Runtime"),
    ("performance", "Performance"),
    ("neural", "Neural Studio"),
]

_ACCENT_LABELS = {
    "cyan": "Cyan (HUD default)",
    "teal": "Teal",
    "blue": "Blue",
    "amber": "Amber",
    "rose": "Rose",
}

_FLASH_WORDS = {"auto", "on", "off"}


class SettingsPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._loading = False
        self.error_labels: dict[str, QLabel] = {}
        self.nav_buttons: dict[str, QPushButton] = {}
        self._saved_timer = QTimer(self)
        self._saved_timer.setSingleShot(True)
        self._saved_timer.setInterval(2000)
        self._saved_timer.timeout.connect(self._reset_saved_pill)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        self.header = PageHeader(
            "Settings",
            "Changes are saved automatically to settings.json in your user data folder.",
        )
        self.saved_pill = Pill("Saved locally", "neutral")
        self.header.add_action(self.saved_pill)
        root.addWidget(self.header)

        body = QHBoxLayout()
        body.setSpacing(16)
        root.addLayout(body, 1)

        # ---- left category navigation ------------------------------------------------
        nav_host = QWidget()
        nav_host.setMinimumWidth(180)
        nav_host.setMaximumWidth(260)
        nav = QVBoxLayout(nav_host)
        nav.setContentsMargins(0, 0, 0, 0)
        nav.setSpacing(4)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        for index, (key, label, icon_name) in enumerate(_CATEGORIES):
            btn = QPushButton(f"  {label}")
            btn.setObjectName("SidebarButton")
            btn.setProperty("nav", "true")
            btn.setProperty("active", "false")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setIcon(icon(icon_name, active_palette().text2, 17))
            btn.setIconSize(self._icon_size())
            btn.clicked.connect(lambda _checked=False, k=key: self.show_category(k))
            self.nav_group.addButton(btn, index)
            self.nav_buttons[key] = btn
            nav.addWidget(btn)
        nav.addSpacing(10)
        note = muted(
            "Local-first: conversations, settings and presets stay on this computer. "
            "The internet is used only when you search or download models.",
            small=True, wrap=True,
        )
        nav.addWidget(note)
        nav.addStretch(1)
        self.edit_file_label = QLabel(str(paths.settings_file()))
        self.edit_file_label.setObjectName("MutedSmall")
        self.edit_file_label.setWordWrap(True)
        self.edit_file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.open_data_btn = QPushButton("Open data folder")
        self.open_data_btn.setProperty("variant", "ghost")
        self.open_data_btn.setProperty("size", "sm")
        self.open_data_btn.setCursor(Qt.PointingHandCursor)
        self.open_data_btn.clicked.connect(lambda: open_path(str(paths.data_dir())))
        nav.addWidget(self.edit_file_label)
        nav.addWidget(self.open_data_btn, 0, Qt.AlignLeft)
        body.addWidget(nav_host)

        # ---- stacked panels ------------------------------------------------------------
        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)
        self._build_general(self._panel("general"))
        self._build_folders(self._panel("folders"))
        self._build_inference(self._panel("inference"))
        self._build_chat(self._panel("chat"))
        self._build_performance(self._panel("performance"))
        self._build_advanced(self._panel("advanced"))

        # ---- wiring ----------------------------------------------------------------------
        ctx.settings_changed.connect(self._on_settings_changed)
        ctx.presets_changed.connect(self._on_presets_changed)
        ctx.backend_status_changed.connect(lambda _caps: self._refresh_backend_status())
        ctx.backend_checking_changed.connect(lambda _checking: self._refresh_backend_status())
        ctx.library_scan_started.connect(self._refresh_scan_summary)
        ctx.library_scan_finished.connect(self._refresh_scan_summary)
        ctx.library_scan_failed.connect(lambda _msg: self._refresh_scan_summary())
        ctx.library_changed.connect(lambda _snap: self._refresh_scan_summary())
        ctx.model_loaded.connect(lambda _e: self._refresh_inference_note())
        ctx.model_unloaded.connect(lambda: self._refresh_inference_note())
        ctx.server.state_changed.connect(lambda _s: self._refresh_inference_note())

        self._reload_preset_combo()
        self._sync_controls()
        self._refresh_backend_status()
        self._refresh_scan_summary()
        self._refresh_token_state()
        self._refresh_inference_note()
        self.show_category("general")

    # ================================================================== scaffolding

    @staticmethod
    def _icon_size():
        from PySide6.QtCore import QSize

        return QSize(17, 17)

    def _panel(self, key: str) -> QVBoxLayout:
        scroll = QScrollArea()
        scroll.setObjectName("PlainScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 12, 16)
        layout.setSpacing(12)
        err = QLabel("")
        err.setObjectName("InlineError")
        err.setWordWrap(True)
        err.hide()
        layout.addWidget(err)
        self.error_labels[key] = err
        scroll.setWidget(host)
        self.stack.addWidget(scroll)
        return layout

    def _flash_saved(self) -> None:
        self.saved_pill.set("Saved", "success")
        self._saved_timer.start()

    def _reset_saved_pill(self) -> None:
        self.saved_pill.set("Saved locally", "neutral")

    def _show_error(self, category: str, message: str) -> None:
        label = self.error_labels.get(category)
        if label is not None:
            label.setText(message)
            label.show()

    def _clear_error(self, category: str) -> None:
        label = self.error_labels.get(category)
        if label is not None:
            label.clear()
            label.hide()

    def _apply(self, category: str, mutate: Callable[[AppSettings], Any]) -> bool:
        self._clear_error(category)
        self._loading = True
        try:
            ok, error = self.ctx.update_settings(mutate)
        finally:
            self._loading = False
        if ok:
            self._flash_saved()
            self._sync_controls()
            return True
        self._show_error(category, error or "That change could not be saved.")
        self._sync_controls()
        return False

    def _field(self, label: str, hint: str, widget: QWidget) -> QWidget:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(2)
        title = QLabel(label)
        title.setStyleSheet("font-weight: 600;")
        title.setWordWrap(True)
        left.addWidget(title)
        if hint:
            left.addWidget(muted(hint, small=True, wrap=True))
        h.addLayout(left, 1)
        h.addWidget(widget, 0, Qt.AlignVCenter)
        return row

    def _toggle_row(self, label: str, hint: str, slot: Callable[[bool], None]) -> tuple[QWidget, ToggleSwitch]:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(2)
        title = QLabel(label)
        title.setStyleSheet("font-weight: 600;")
        title.setWordWrap(True)
        left.addWidget(title)
        if hint:
            left.addWidget(muted(hint, small=True, wrap=True))
        h.addLayout(left, 1)
        toggle = ToggleSwitch(False)
        toggle.toggled.connect(slot)
        h.addWidget(toggle, 0, Qt.AlignVCenter)
        return row, toggle

    @staticmethod
    def _fixed_width(widget: QWidget, width: int) -> QWidget:
        widget.setFixedWidth(width)
        return widget

    # ================================================================== General

    def _build_general(self, layout: QVBoxLayout) -> None:
        appearance = Card(
            "Appearance",
            "Theme, accent colour and interface scale. Changes apply immediately.",
            "sparkles", margins=(18, 14, 18, 16), spacing=10,
        )
        self.theme_combo = QComboBox()
        for key, name in THEMES.items():
            self.theme_combo.addItem(name, key)
        self._fixed_width(self.theme_combo, 190)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        appearance.body.addWidget(self._field("Theme", "Dark is a neutral charcoal; Midnight uses deeper blue-black surfaces.", self.theme_combo))

        self.accent_combo = QComboBox()
        for key in ACCENTS:
            self.accent_combo.addItem(_ACCENT_LABELS.get(key, key.title()), key)
        self._fixed_width(self.accent_combo, 190)
        self.accent_combo.currentIndexChanged.connect(self._on_accent_changed)
        appearance.body.addWidget(self._field("Accent colour", "Used for highlights, buttons, links and charts.", self.accent_combo))

        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.80, 1.50)
        self.scale_spin.setSingleStep(0.05)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setSuffix(" ×")
        self.scale_spin.setKeyboardTracking(False)
        self._fixed_width(self.scale_spin, 120)
        self.scale_spin.valueChanged.connect(self._on_scale_changed)
        appearance.body.addWidget(self._field("Interface scale", "Scales font and control sizes from 80% to 150%.", self.scale_spin))
        layout.addWidget(appearance)

        startup = Card(
            "Startup & window",
            f"How {APP_NAME} launches and behaves when you close the window.",
            "maximize", margins=(18, 14, 18, 16), spacing=10,
        )
        row, self.launch_toggle = self._toggle_row(
            "Launch when I sign in to Windows",
            "Registers this app in your user account's startup entries (current user only, no admin rights needed).",
            self._on_launch_toggled,
        )
        startup.body.addWidget(row)
        row, self.minimized_toggle = self._toggle_row(
            "Start minimized to the notification area",
            "Used when launched at sign-in or with --minimized. You can also start manually from the tray menu.",
            self._on_start_minimized_toggled,
        )
        startup.body.addWidget(row)
        row, self.minimize_tray_toggle = self._toggle_row(
            "Minimize to tray instead of the taskbar",
            f"When on, minimizing hides the window and keeps {APP_NAME} running in the notification area.",
            self._on_minimize_tray_toggled,
        )
        startup.body.addWidget(row)
        row, self.close_tray_toggle = self._toggle_row(
            "Closing the window keeps the app in the tray",
            "When on, the close button only hides the window. Use the tray menu → Exit to quit completely.",
            self._on_close_tray_toggled,
        )
        startup.body.addWidget(row)
        row, self.keep_server_toggle = self._toggle_row(
            "Keep llama-server running after quitting",
            "Off by default: quitting stops the local server. When on, the server process is left running on this computer after exit.",
            self._on_keep_server_toggled,
        )
        startup.body.addWidget(row)
        self.default_page_combo = QComboBox()
        for key, label in _DEFAULT_PAGES:
            self.default_page_combo.addItem(label, key)
        self._fixed_width(self.default_page_combo, 190)
        self.default_page_combo.currentIndexChanged.connect(self._on_default_page_changed)
        startup.body.addWidget(self._field("Page shown at launch", "Which page opens first when the app starts.", self.default_page_combo))
        layout.addWidget(startup)

        token_card = Card(
            "Hugging Face access token (optional)",
            "Only needed to search or download gated and private repositories. Public models work without a token.",
            "shield", margins=(18, 14, 18, 16), spacing=10,
        )
        self.token_pill = Pill("No token saved", "neutral")
        token_card.add_action(self.token_pill)
        token_note = muted(
            "The token is encrypted with Windows DPAPI for your user account and stored in secrets.dat — "
            "never in settings.json, logs or conversations. It is sent only to Hugging Face during downloads "
            "and is never displayed again after saving.",
            small=True, wrap=True,
        )
        token_card.body.addWidget(token_note)
        token_row = QHBoxLayout()
        token_row.setSpacing(8)
        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.Password)
        self.token_edit.setPlaceholderText("Paste a Hugging Face read token (hf_…)")
        self.token_edit.setClearButtonEnabled(False)
        self.token_edit.setMaxLength(512)
        self.token_edit.textChanged.connect(lambda _t: self._refresh_token_state())
        token_row.addWidget(self.token_edit, 1)
        self.token_save_btn = QPushButton("Save token")
        self.token_save_btn.setProperty("variant", "primary")
        self.token_save_btn.setCursor(Qt.PointingHandCursor)
        self.token_save_btn.clicked.connect(self._save_token)
        token_row.addWidget(self.token_save_btn)
        token_card.body.addLayout(token_row)
        token_actions = QHBoxLayout()
        token_actions.setSpacing(8)
        self.token_clear_btn = QPushButton("Remove saved token")
        self.token_clear_btn.setProperty("variant", "ghost")
        self.token_clear_btn.setProperty("size", "sm")
        self.token_clear_btn.setCursor(Qt.PointingHandCursor)
        self.token_clear_btn.clicked.connect(self._clear_token)
        token_actions.addWidget(self.token_clear_btn)
        token_actions.addStretch(1)
        token_card.body.addLayout(token_actions)
        hf_note = muted(
            "Internet use: Hugging Face search and downloads send requests to huggingface.co. "
            "Local inference never leaves this computer.",
            small=True, wrap=True,
        )
        token_card.body.addWidget(hf_note)
        layout.addWidget(token_card)
        layout.addStretch(1)

    def _on_theme_changed(self, _index: int) -> None:
        if self._loading:
            return
        key = self.theme_combo.currentData() or "dark"
        self._apply("general", lambda s: setattr(s.general.appearance, "theme", key))

    def _on_accent_changed(self, _index: int) -> None:
        if self._loading:
            return
        key = self.accent_combo.currentData() or "cyan"
        self._apply("general", lambda s: setattr(s.general.appearance, "accent", key))

    def _on_scale_changed(self, value: float) -> None:
        if self._loading:
            return
        self._apply("general", lambda s: setattr(s.general.appearance, "ui_scale", round(float(value), 2)))

    def _on_launch_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._clear_error("general")
        start_min = bool(self.ctx.settings.general.startup.start_minimized)
        ok, message = autostart.apply(bool(checked), start_min)
        if not ok:
            self._show_error("general", message)
            self._sync_controls()
            return
        saved = self._apply("general", lambda s: setattr(s.general.startup, "launch_on_startup", bool(checked)))
        if not saved:
            autostart.apply(not bool(checked), start_min)
        else:
            self.ctx.notify(message, "info")

    def _on_start_minimized_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        if not self._apply("general", lambda s: setattr(s.general.startup, "start_minimized", bool(checked))):
            return
        if self.ctx.settings.general.startup.launch_on_startup:
            ok, message = autostart.apply(True, bool(checked))
            if not ok:
                self._show_error("general", message)

    def _on_minimize_tray_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("general", lambda s: setattr(s.general.startup, "minimize_to_tray", bool(checked)))

    def _on_close_tray_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("general", lambda s: setattr(s.general.startup, "close_to_tray", bool(checked)))

    def _on_keep_server_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("general", lambda s: setattr(s.general.startup, "keep_server_on_exit", bool(checked)))

    def _on_default_page_changed(self, _index: int) -> None:
        if self._loading:
            return
        key = self.default_page_combo.currentData() or "overview"
        self._apply("general", lambda s: setattr(s.general.startup, "default_page", key))

    # ---- Hugging Face token -------------------------------------------------------------

    def _refresh_token_state(self) -> None:
        if not hasattr(self, "token_pill"):
            return
        has = self.ctx.has_hf_token()
        self.token_pill.set("Token saved" if has else "No token saved", "success" if has else "neutral")
        self.token_clear_btn.setEnabled(has)
        self.token_save_btn.setEnabled(bool(self.token_edit.text().strip()))

    def _save_token(self) -> None:
        token = self.token_edit.text().strip()
        if not token:
            self._show_error("general", "Paste a Hugging Face token first.")
            return
        self._clear_error("general")
        try:
            self.ctx.set_hf_token(token)
        except Exception as exc:
            self._show_error("general", f"Could not save the token: {exc}")
            return
        self.token_edit.clear()
        self._refresh_token_state()
        self.ctx.notify("Hugging Face token saved (encrypted with Windows DPAPI).", "success")

    def _clear_token(self) -> None:
        if not self.ctx.has_hf_token():
            self._refresh_token_state()
            return
        if not confirm(
            self, "Remove saved token",
            "Remove the saved Hugging Face token from this computer?\n\n"
            "Public downloads keep working; gated and private repositories will require a token again.",
            "Remove token", danger=True,
        ):
            return
        try:
            self.ctx.clear_hf_token()
        except Exception as exc:
            self._show_error("general", f"Could not remove the token: {exc}")
            return
        self._refresh_token_state()
        self.ctx.notify("Saved Hugging Face token removed.", "info")

    # ================================================================== Model folders

    def _build_folders(self, layout: QVBoxLayout) -> None:
        folders = Card(
            "Model folders",
            "Folders scanned recursively for .gguf files. Removing a folder never deletes anything on disk.",
            "folder", margins=(18, 14, 18, 16), spacing=10,
        )
        self.folders_list = QListWidget()
        self.folders_list.setFixedHeight(136)
        self.folders_list.setSelectionMode(QListWidget.SingleSelection)
        self.folders_list.itemSelectionChanged.connect(self._refresh_folder_buttons)
        folders.body.addWidget(self.folders_list)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.add_folder_btn = self._btn("Add folder…", "secondary", "plus", self._add_folder)
        self.remove_folder_btn = self._btn("Remove selected", "ghost", "trash", self._remove_folder)
        self.open_folder_btn = self._btn("Open in Explorer", "ghost", "folder-open", self._open_folder)
        row.addWidget(self.add_folder_btn)
        row.addWidget(self.remove_folder_btn)
        row.addWidget(self.open_folder_btn)
        row.addStretch(1)
        folders.body.addLayout(row)
        self.scan_summary = muted("", small=True, wrap=True)
        folders.body.addWidget(self.scan_summary)
        self.rescan_btn = self._btn("Rescan library now", "secondary", "refresh", self._rescan, parent=folders)
        folders.body.addWidget(self.rescan_btn, 0, Qt.AlignLeft)
        layout.addWidget(folders)

        downloads = Card(
            "Downloads",
            "Where new models from Hugging Face are saved. Each file is verified (size and SHA-256 when the repository publishes it) before it appears in your library.",
            "download", margins=(18, 14, 18, 16), spacing=10,
        )
        dir_row = QWidget()
        dh = QHBoxLayout(dir_row)
        dh.setContentsMargins(0, 0, 0, 0)
        dh.setSpacing(8)
        self.download_dir_edit = QLineEdit()
        self.download_dir_edit.setReadOnly(True)
        self.download_dir_edit.setPlaceholderText("Choose a folder for downloaded models")
        dh.addWidget(self.download_dir_edit, 1)
        self.browse_download_btn = self._btn("Change…", "secondary", None, self._browse_download_dir)
        dh.addWidget(self.browse_download_btn)
        self.open_download_btn = self._btn("Open", "ghost", "folder-open", self._open_download_dir)
        dh.addWidget(self.open_download_btn)
        downloads.body.addWidget(self._field(
            "Download folder",
            "Requires free disk space for the full model file plus temporary space while it downloads.",
            dir_row,
        ))
        row, self.auto_scan_toggle = self._toggle_row(
            "Scan model folders when the app starts",
            "Turn off to skip the automatic library scan at launch; you can always rescan from Models.",
            self._on_auto_scan_toggled,
        )
        downloads.body.addWidget(row)
        layout.addWidget(downloads)
        layout.addStretch(1)

    def _btn(self, text: str, variant: str, icon_name: str | None, slot: Callable[[], None], parent: QWidget | None = None) -> QPushButton:
        btn = QPushButton(text, parent)
        btn.setProperty("variant", variant)
        btn.setCursor(Qt.PointingHandCursor)
        if icon_name:
            btn.setIcon(icon(icon_name, active_palette().text2 if variant == "ghost" else active_palette().text, 15))
        btn.clicked.connect(lambda _checked=False: slot())
        return btn

    def _refresh_folder_buttons(self) -> None:
        has_selection = self.folders_list.currentItem() is not None
        self.remove_folder_btn.setEnabled(has_selection)
        self.open_folder_btn.setEnabled(has_selection)

    def _refresh_scan_summary(self, *_args: Any) -> None:
        if not hasattr(self, "scan_summary"):
            return
        ctx = self.ctx
        snap = ctx.snapshot
        parts = [
            f"{len(snap.models)} model file{'s' if len(snap.models) != 1 else ''}",
            f"{snap.loadable_count} loadable",
            f"{len(ctx.settings.models.directories)} folder{'s' if len(ctx.settings.models.directories) != 1 else ''} configured",
        ]
        if snap.scanned_at:
            parts.append(f"last scanned {fmt_ago(snap.scanned_at)} ({snap.duration_s:.1f} s)")
        else:
            parts.append("not scanned yet")
        if snap.missing:
            parts.append(f"{len(snap.missing)} missing")
        if snap.missing_dirs:
            parts.append(f"{len(snap.missing_dirs)} folder(s) not found")
        text = " · ".join(parts) + "."
        if getattr(ctx, "_scanning", False):
            text = "Scanning model folders… " + text
        self.scan_summary.setText(text)

    def _add_folder(self) -> None:
        directory = pick_directory(self, "Add a folder to scan for GGUF models")
        if not directory:
            return
        ok, message = self.ctx.add_model_directory(directory)
        if not ok:
            self._show_error("folders", message)
            return
        self._clear_error("folders")
        self._flash_saved()
        self._sync_controls()
        self.ctx.notify(message, "success")
        self.ctx.scan_library()

    def _remove_folder(self) -> None:
        item = self.folders_list.currentItem()
        if item is None:
            return
        directory = item.text()
        if not confirm(
            self, "Remove model folder",
            f"Stop scanning “{directory}”?\n\nFiles on disk are not deleted. Models that exist only in this "
            "folder will be marked as missing in the library.",
            "Remove folder",
        ):
            return
        self.ctx.remove_model_directory(directory)
        self._clear_error("folders")
        self._flash_saved()
        self._sync_controls()
        self.ctx.scan_library()

    def _open_folder(self) -> None:
        item = self.folders_list.currentItem()
        if item is not None:
            open_path(item.text())

    def _rescan(self) -> None:
        self.ctx.scan_library()
        self._refresh_scan_summary()
        self.ctx.notify("Scanning model folders…", "info")

    def _browse_download_dir(self) -> None:
        start = self.ctx.settings.models.download_directory
        directory = pick_directory(self, "Choose a folder for downloaded models", start if Path(start).is_dir() else "")
        if not directory:
            return
        self._apply("folders", lambda s: setattr(s.models, "download_directory", directory))

    def _open_download_dir(self) -> None:
        directory = Path(self.ctx.settings.models.download_directory)
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._show_error("folders", f"Could not create the download folder: {exc}")
            return
        open_path(str(directory))

    def _on_auto_scan_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("folders", lambda s: setattr(s.models, "auto_scan_on_startup", bool(checked)))

    # ================================================================== Inference

    def _build_inference(self, layout: QVBoxLayout) -> None:
        backend = Card(
            "Inference backend",
            "llama.cpp (llama-server) is the implemented runtime. Its supported flags are probed from the executable so unsupported options are never passed.",
            "server", margins=(18, 14, 18, 16), spacing=10,
        )
        self.backend_pill = Pill("Not validated", "neutral")
        backend.add_action(self.backend_pill)
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("llama.cpp (llama-server)", "llama_cpp")
        self._fixed_width(self.backend_combo, 230)
        self.backend_combo.setToolTip("llama.cpp is the only backend implemented in this version")
        backend.body.addWidget(self._field(
            "Backend", "Other runtimes can be added later through the backend adapter interface; none ship today.",
            self.backend_combo,
        ))
        exe_row = QWidget()
        eh = QHBoxLayout(exe_row)
        eh.setContentsMargins(0, 0, 0, 0)
        eh.setSpacing(6)
        self.exe_edit = QLineEdit()
        self.exe_edit.setPlaceholderText("Auto-detect (e.g. C:\\AI\\llama.cpp\\llama-server.exe)")
        self.exe_edit.setMinimumWidth(260)
        self.exe_edit.editingFinished.connect(self._on_exe_edited)
        eh.addWidget(self.exe_edit, 1)
        self.exe_browse_btn = self._btn("Browse…", "secondary", None, self._browse_exe)
        eh.addWidget(self.exe_browse_btn)
        self.exe_validate_btn = self._btn("Validate backend", "secondary", "shield", self._validate_backend)
        eh.addWidget(self.exe_validate_btn)
        backend.body.addWidget(self._field(
            "llama-server executable",
            "Leave empty to search common install locations and PATH. Validation runs the executable with --version/--help and caches the supported flags.",
            exe_row,
        ))
        self.backend_details = muted("", small=True, wrap=True)
        self.backend_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        backend.body.addWidget(self.backend_details)
        layout.addWidget(backend)

        connection = Card(
            "Server connection",
            "Where llama-server listens. The default 127.0.0.1 keeps the API reachable only from this computer.",
            "globe", margins=(18, 14, 18, 16), spacing=10,
        )
        self.host_edit = QLineEdit()
        self.host_edit.setMaxLength(64)
        self.host_edit.setPlaceholderText("127.0.0.1")
        self._fixed_width(self.host_edit, 190)
        self.host_edit.editingFinished.connect(self._on_host_edited)
        connection.body.addWidget(self._field(
            "Host / bind address",
            "Use 127.0.0.1 for local-only access. Any non-loopback address is reachable from your network and asks for confirmation.",
            self.host_edit,
        ))
        self.host_warning = muted("", small=True, wrap=True)
        connection.body.addWidget(self.host_warning)
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setKeyboardTracking(False)
        self._fixed_width(self.port_spin, 130)
        self.port_spin.valueChanged.connect(self._on_port_changed)
        connection.body.addWidget(self._field("Port", "Must be free when the server starts; a conflict is reported with a clear error.", self.port_spin))
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(10, 1800)
        self.timeout_spin.setSingleStep(10)
        self.timeout_spin.setSuffix(" s")
        self.timeout_spin.setKeyboardTracking(False)
        self._fixed_width(self.timeout_spin, 130)
        self.timeout_spin.valueChanged.connect(self._on_timeout_changed)
        connection.body.addWidget(self._field(
            "Startup timeout", "How long to wait for llama-server to report healthy before giving up (10–1800 seconds).",
            self.timeout_spin,
        ))
        self.inference_running_note = muted("", small=True, wrap=True)
        connection.body.addWidget(self.inference_running_note)
        layout.addWidget(connection)

        loading = Card(
            "Model loading & performance",
            "Defaults used when a model is loaded. A running server picks up changes the next time it starts.",
            "layers", margins=(18, 14, 18, 16), spacing=10,
        )
        self.context_spin = self._spin(512, 262144, 512, suffix=" tokens")
        self.context_spin.valueChanged.connect(self._on_context_changed)
        loading.body.addWidget(self._field(
            "Context size", "Maximum prompt + reply length in tokens. Larger contexts use more memory. Capped by each model's trained context.",
            self.context_spin,
        ))
        self.gpu_layers_spin = self._spin(0, 512, 1, suffix=" layers")
        self.gpu_layers_spin.setSpecialValueText("0 (CPU only)")
        self.gpu_layers_spin.valueChanged.connect(self._on_gpu_layers_changed)
        loading.body.addWidget(self._field(
            "GPU layers", "Layers offloaded to the GPU. 0 runs on CPU only; 99 asks llama.cpp to offload every layer it can.",
            self.gpu_layers_spin,
        ))
        self.threads_spin = self._spin(0, 256, 1, suffix=" threads")
        self.threads_spin.setSpecialValueText("Auto")
        self.threads_spin.valueChanged.connect(self._on_threads_changed)
        loading.body.addWidget(self._field(
            "CPU threads", "0 lets llama.cpp choose. Useful when you want to leave cores free for other apps.",
            self.threads_spin,
        ))
        self.slots_spin = self._spin(1, 16, 1, suffix=" slot(s)")
        self.slots_spin.valueChanged.connect(self._on_slots_changed)
        loading.body.addWidget(self._field(
            "Parallel slots", "Number of requests the server can process at once. Each slot shares the context window.",
            self.slots_spin,
        ))
        self.batch_spin = self._spin(32, 65536, 32, suffix=" tokens")
        self.batch_spin.valueChanged.connect(self._on_batch_changed)
        loading.body.addWidget(self._field(
            "Batch size", "Logical batch size used during prompt processing.", self.batch_spin,
        ))
        self.ubatch_spin = self._spin(16, 32768, 16, suffix=" tokens")
        self.ubatch_spin.valueChanged.connect(self._on_ubatch_changed)
        loading.body.addWidget(self._field(
            "Micro-batch size (ubatch)", "Must not exceed the batch size. Smaller values use less memory per step.",
            self.ubatch_spin,
        ))
        self.flash_combo = QComboBox()
        for key, label in (("auto", "Auto (backend default)"), ("on", "On"), ("off", "Off")):
            self.flash_combo.addItem(label, key)
        self._fixed_width(self.flash_combo, 190)
        self.flash_combo.currentIndexChanged.connect(self._on_flash_changed)
        loading.body.addWidget(self._field(
            "Flash attention", "Only passed to llama-server when the executable's probed flags confirm support.",
            self.flash_combo,
        ))
        args_row = QWidget()
        ah = QHBoxLayout(args_row)
        ah.setContentsMargins(0, 0, 0, 0)
        ah.setSpacing(6)
        self.extra_args_edit = QLineEdit()
        self.extra_args_edit.setPlaceholderText("Additional llama-server flags, e.g. --no-mmap")
        self.extra_args_edit.editingFinished.connect(self._on_extra_args_edited)
        ah.addWidget(self.extra_args_edit, 1)
        loading.body.addWidget(self._field(
            "Extra arguments (optional)",
            "Passed verbatim as separate arguments, never through a shell. Flags your llama-server build does not support are rejected with an error before launch.",
            args_row,
        ))
        layout.addWidget(loading)

        # ---- probe tensor capture configuration -----------------------------
        probe = Card(
            "Locano Probe · tensor capture",
            "Configure real GGML tensor capture from the native probe. Capture is "
            "opt-in and is enabled from the Neural Studio page; these values are "
            "applied when you turn capture on.",
            "activity", margins=(18, 14, 18, 16), spacing=10,
        )
        row, self.probe_cpu_toggle = self._toggle_row(
            "Capture CPU tensors",
            "Capture tensors computed on the CPU backend.",
            self._on_probe_cpu_toggled,
        )
        self.probe_cpu_toggle.blockSignals(True)
        self.probe_cpu_toggle.setChecked(bool(self.ctx.settings.probe.capture_cpu))
        self.probe_cpu_toggle.blockSignals(False)
        probe.body.addWidget(row)
        row, self.probe_cuda_toggle = self._toggle_row(
            "Capture CUDA tensors",
            "Capture tensors computed on the CUDA backend.",
            self._on_probe_cuda_toggled,
        )
        self.probe_cuda_toggle.blockSignals(True)
        self.probe_cuda_toggle.setChecked(bool(self.ctx.settings.probe.capture_cuda))
        self.probe_cuda_toggle.blockSignals(False)
        probe.body.addWidget(row)
        self.probe_max_bytes_spin = self._spin(0, 4096, 256, suffix=" bytes")
        self.probe_max_bytes_spin.setValue(int(self.ctx.settings.probe.max_tensor_bytes))
        self.probe_max_bytes_spin.valueChanged.connect(self._on_probe_max_bytes_changed)
        probe.body.addWidget(self._field(
            "Maximum tensor payload size",
            "Captured payload is truncated to this many bytes per tensor "
            "(maximum 4096). 0 captures tensor metadata only (no payload bytes).",
            self.probe_max_bytes_spin,
        ))
        self.probe_max_pending_spin = self._spin(1, 10000, 100, suffix=" events")
        self.probe_max_pending_spin.setValue(int(self.ctx.settings.probe.max_pending_events))
        self.probe_max_pending_spin.valueChanged.connect(self._on_probe_max_pending_changed)
        probe.body.addWidget(self._field(
            "Maximum pending events",
            "Bounded in-memory event queue; older events are dropped when full.",
            self.probe_max_pending_spin,
        ))
        self.probe_max_tps_spin = self._spin(0, 1000000, 100, suffix=" tensors/s")
        self.probe_max_tps_spin.setValue(int(self.ctx.settings.probe.max_tensors_per_second))
        self.probe_max_tps_spin.valueChanged.connect(self._on_probe_max_tps_changed)
        probe.body.addWidget(self._field(
            "Maximum tensors per second",
            "Rate limit for capture. 0 means no application-level rate limit.",
            self.probe_max_tps_spin,
        ))
        layout.addWidget(probe)
        layout.addStretch(1)

    def _spin(self, minimum: int, maximum: int, step: int, *, suffix: str = "") -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setKeyboardTracking(False)
        if suffix:
            spin.setSuffix(suffix)
        spin.setFixedWidth(160)
        return spin

    def _refresh_backend_status(self) -> None:
        if not hasattr(self, "backend_pill"):
            return
        ctx = self.ctx
        caps = ctx.capabilities
        if ctx.backend_checking:
            self.backend_pill.set("Validating…", "warning")
            self.backend_details.setText("Running llama-server --version / --help to read the supported flags…")
        elif caps is None:
            self.backend_pill.set("Not validated", "neutral")
            self.backend_details.setText(f"Resolved path: {ctx.resolve_backend_path() or 'not found'}")
        elif caps.ok:
            self.backend_pill.set("Validated", "success")
            gpu = ""
            self.backend_details.setText(
                f"Executable: {caps.executable}\n"
                f"Version: {caps.version or 'unknown (reported by --version)'} · "
                f"{len(caps.flags)} command-line flags detected"
            )
            del gpu
        else:
            self.backend_pill.set("Validation failed", "danger")
            self.backend_details.setText(caps.error or "llama-server could not be validated.")
        self.exe_validate_btn.setEnabled(not ctx.backend_checking)

    def _refresh_inference_note(self, *_args: Any) -> None:
        if not hasattr(self, "inference_running_note"):
            return
        state = self.ctx.server.state
        if state == "running":
            self.inference_running_note.setText(
                "The server is running. Connection and model-loading changes are saved now and apply after Restart or the next Start."
            )
        else:
            self.inference_running_note.setText("The server is stopped. New settings apply the next time you start a model.")

    def _on_exe_edited(self) -> None:
        if self._loading:
            return
        raw = self.exe_edit.text().strip().strip('"')
        if raw == (self.ctx.settings.inference.server_executable or ""):
            self._sync_controls()
            return
        if not self._apply("inference", lambda s: setattr(s.inference, "server_executable", raw)):
            return
        self.ctx.probe_backend(None)
        self._refresh_backend_status()

    def _browse_exe(self) -> None:
        current = self.exe_edit.text().strip() or self.ctx.resolve_backend_path()
        start = str(Path(current).parent) if current and Path(current).parent.is_dir() else ""
        path, _filter = QFileDialog.getOpenFileName(
            self, "Locate llama-server", start, "llama-server (llama-server*.exe);;Executables (*.exe);;All files (*)"
        )
        if not path:
            return
        self.exe_edit.setText(path)
        if self._apply("inference", lambda s: setattr(s.inference, "server_executable", path)):
            self.ctx.probe_backend(path, force=True)
            self._refresh_backend_status()

    def _validate_backend(self) -> None:
        raw = self.exe_edit.text().strip().strip('"')
        if raw != (self.ctx.settings.inference.server_executable or ""):
            if not self._apply("inference", lambda s: setattr(s.inference, "server_executable", raw)):
                return
        self.ctx.probe_backend(raw or None, force=True)
        self._refresh_backend_status()

    def _on_host_edited(self) -> None:
        if self._loading:
            return
        raw = self.host_edit.text().strip()
        if not raw:
            self._show_error("inference", "Host cannot be empty. Use 127.0.0.1 to listen on this computer only.")
            self._sync_controls()
            return
        candidate = raw.lower()
        try:
            parsed = ipaddress.ip_address("127.0.0.1" if candidate == "localhost" else raw)
        except ValueError:
            self._show_error("inference", "Host must be an IP address such as 127.0.0.1, or localhost.")
            self._sync_controls()
            return
        current = self.ctx.settings.inference.host
        if str(parsed) != current and not parsed.is_loopback:
            if not confirm(
                self, "Bind server beyond this computer?",
                f"Binding llama-server to {parsed} lets other devices that can reach this address use the API — "
                "including sending prompts to your loaded model.\n\n"
                "Only continue if you understand the risk. You can return to 127.0.0.1 at any time.",
                "Use this address",
            ):
                self._sync_controls()
                return
        self._apply("inference", lambda s: setattr(s.inference, "host", raw))

    def _on_port_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.inference, "port", int(value)))

    def _on_timeout_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.inference, "startup_timeout_s", int(value)))

    def _on_context_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.inference, "context_size", int(value)))

    def _on_gpu_layers_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.inference, "gpu_layers", int(value)))

    def _on_threads_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.inference, "cpu_threads", int(value)))

    def _on_slots_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.inference, "parallel_slots", int(value)))

    def _on_batch_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.inference, "batch_size", int(value)))

    def _on_ubatch_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.inference, "ubatch_size", int(value)))

    def _on_flash_changed(self, _index: int) -> None:
        if self._loading:
            return
        key = self.flash_combo.currentData() or "auto"
        self._apply("inference", lambda s: setattr(s.inference, "flash_attn", key))

    def _on_extra_args_edited(self) -> None:
        if self._loading:
            return
        raw = self.extra_args_edit.text()
        if raw == self.ctx.settings.inference.extra_args:
            return
        self._apply("inference", lambda s: setattr(s.inference, "extra_args", raw))

    # ---- probe capture configuration handlers ------------------------------

    def _on_probe_cpu_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.probe, "capture_cpu", bool(checked)))

    def _on_probe_cuda_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.probe, "capture_cuda", bool(checked)))

    def _on_probe_max_bytes_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.probe, "max_tensor_bytes", int(value)))

    def _on_probe_max_pending_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.probe, "max_pending_events", int(value)))

    def _on_probe_max_tps_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("inference", lambda s: setattr(s.probe, "max_tensors_per_second", int(value)))

    # ================================================================== Chat

    def _build_chat(self, layout: QVBoxLayout) -> None:
        defaults = Card(
            "Defaults for new chats",
            "These defaults apply when you start a new conversation. Individual conversations remember their own settings.",
            "chat", margins=(18, 14, 18, 16), spacing=10,
        )
        prompt_label = QLabel("Default system prompt")
        prompt_label.setStyleSheet("font-weight: 600;")
        defaults.body.addWidget(prompt_label)
        defaults.body.addWidget(muted(
            "Sent as the first (system) message of every new conversation unless you change it there.",
            small=True, wrap=True,
        ))
        self.default_prompt_edit = QPlainTextEdit()
        self.default_prompt_edit.setPlaceholderText("Optional instructions for the assistant…")
        self.default_prompt_edit.setFixedHeight(104)
        self.default_prompt_edit.setTabChangesFocus(True)
        self.default_prompt_edit.textChanged.connect(self._prompt_dirty_changed)
        defaults.body.addWidget(self.default_prompt_edit)
        prompt_row = QHBoxLayout()
        prompt_row.setSpacing(8)
        self.prompt_dirty = muted("", small=True)
        prompt_row.addWidget(self.prompt_dirty, 1)
        self.prompt_reset_btn = self._btn("Restore built-in default", "ghost", None, self._reset_default_prompt)
        prompt_row.addWidget(self.prompt_reset_btn)
        self.prompt_save_btn = self._btn("Save prompt", "primary", "check", self._save_default_prompt)
        prompt_row.addWidget(self.prompt_save_btn)
        defaults.body.addLayout(prompt_row)

        self.default_preset_combo = QComboBox()
        self.default_preset_combo.setMinimumWidth(220)
        self.default_preset_combo.currentIndexChanged.connect(self._on_default_preset_changed)
        defaults.body.addWidget(self._field(
            "Default preset",
            "Sampling preset used for new chats. Manage presets anytime from Chat → Manage presets or the Playground.",
            self.default_preset_combo,
        ))
        layout.addWidget(defaults)

        behavior = Card(
            "Behaviour & privacy", "How replies are displayed, streamed and stored on this computer.",
            "shield", margins=(18, 14, 18, 16), spacing=10,
        )
        row, self.markdown_toggle = self._toggle_row(
            "Render Markdown in replies",
            "Formats headings, lists, tables and code blocks with syntax highlighting. Raw HTML from models is never executed.",
            self._on_markdown_toggled,
        )
        behavior.body.addWidget(row)
        row, self.stream_toggle = self._toggle_row(
            "Stream replies while generating",
            "Shows tokens as they arrive. Turn off to show the complete reply only when generation finishes.",
            self._on_stream_toggled,
        )
        behavior.body.addWidget(row)
        row, self.persist_toggle = self._toggle_row(
            "Save conversations on this computer",
            "Stores conversations and messages in studio.db in your user data folder. Nothing is uploaded. "
            "When off, chats live only in memory and disappear when the app closes.",
            self._on_persist_toggled,
        )
        behavior.body.addWidget(row)
        layout.addWidget(behavior)
        layout.addStretch(1)

    def _prompt_dirty_changed(self) -> None:
        if self._loading:
            return
        dirty = self.default_prompt_edit.toPlainText() != self.ctx.settings.chat.default_system_prompt
        self.prompt_dirty.setText("Unsaved changes" if dirty else "")
        self.prompt_dirty.setStyleSheet(f"color: {active_palette().warning};" if dirty else "")
        self.prompt_save_btn.setEnabled(dirty)

    def _save_default_prompt(self) -> None:
        text = self.default_prompt_edit.toPlainText()
        self._apply("chat", lambda s: setattr(s.chat, "default_system_prompt", text))
        self._prompt_dirty_changed()

    def _reset_default_prompt(self) -> None:
        self.default_prompt_edit.setPlainText(DEFAULT_SYSTEM_PROMPT)
        if self.default_prompt_edit.toPlainText() != self.ctx.settings.chat.default_system_prompt:
            self._save_default_prompt()

    def _on_default_preset_changed(self, _index: int) -> None:
        if self._loading:
            return
        preset_id = self.default_preset_combo.currentData() or ""
        if not preset_id or preset_id == self.ctx.settings.chat.default_preset_id:
            return
        self._apply("chat", lambda s: setattr(s.chat, "default_preset_id", preset_id))

    def _on_markdown_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("chat", lambda s: setattr(s.chat, "markdown_enabled", bool(checked)))

    def _on_stream_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("chat", lambda s: setattr(s.chat, "stream_responses", bool(checked)))

    def _on_persist_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        if not checked:
            if not confirm(
                self, "Stop saving conversations?",
                "New conversations will be kept in memory only and will be gone after you close the app.\n\n"
                "Conversations already saved in studio.db are not deleted and remain visible while saving is off "
                "until you turn this back on.",
                "Turn off saving",
            ):
                self._sync_controls()
                return
        self._apply("chat", lambda s: setattr(s.chat, "persist_conversations", bool(checked)))

    def _reload_preset_combo(self) -> None:
        if not hasattr(self, "default_preset_combo"):
            return
        selected = self.ctx.settings.chat.default_preset_id
        try:
            presets = self.ctx.presets_repo.list()
        except Exception:
            presets = []
        prev_loading = self._loading
        self._loading = True
        self.default_preset_combo.blockSignals(True)
        try:
            self.default_preset_combo.clear()
            for preset in presets:
                self.default_preset_combo.addItem(preset.name, preset.id)
                if preset.id == selected:
                    self.default_preset_combo.setCurrentIndex(self.default_preset_combo.count() - 1)
            self.default_preset_combo.setEnabled(bool(presets))
        finally:
            self.default_preset_combo.blockSignals(False)
            self._loading = prev_loading

    def _on_presets_changed(self) -> None:
        self._reload_preset_combo()
        selected = self.ctx.settings.chat.default_preset_id
        if self.default_preset_combo.findData(selected) < 0 and self.default_preset_combo.count():
            self.default_preset_combo.setCurrentIndex(0)

    # ================================================================== Performance

    def _build_performance(self, layout: QVBoxLayout) -> None:
        sampling = Card(
            "Metric sampling",
            "Controls how often hardware metrics are read and how much history is kept in memory and in saved sessions.",
            "activity", margins=(18, 14, 18, 16), spacing=10,
        )
        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setRange(0.5, 5.0)
        self.interval_spin.setSingleStep(0.1)
        self.interval_spin.setDecimals(1)
        self.interval_spin.setSuffix(" s")
        self.interval_spin.setKeyboardTracking(False)
        self._fixed_width(self.interval_spin, 130)
        self.interval_spin.valueChanged.connect(self._on_interval_changed)
        sampling.body.addWidget(self._field(
            "Refresh interval", "How often CPU, memory and GPU readings are taken (0.5–5.0 seconds).",
            self.interval_spin,
        ))
        self.chart_window_spin = QSpinBox()
        self.chart_window_spin.setRange(60, 1800)
        self.chart_window_spin.setSingleStep(30)
        self.chart_window_spin.setSuffix(" s")
        self.chart_window_spin.setKeyboardTracking(False)
        self._fixed_width(self.chart_window_spin, 130)
        self.chart_window_spin.valueChanged.connect(self._on_chart_window_changed)
        sampling.body.addWidget(self._field(
            "Default chart window", "Default time span shown in Performance charts (60–1800 seconds). The page also has a quick selector.",
            self.chart_window_spin,
        ))
        self.retention_spin = QSpinBox()
        self.retention_spin.setRange(5, 120)
        self.retention_spin.setSuffix(" min")
        self.retention_spin.setKeyboardTracking(False)
        self._fixed_width(self.retention_spin, 130)
        self.retention_spin.valueChanged.connect(self._on_retention_changed)
        sampling.body.addWidget(self._field(
            "In-memory history", "How much recent history remains available in charts and CSV exports (5–120 minutes).",
            self.retention_spin,
        ))
        row, self.gpu_monitor_toggle = self._toggle_row(
            "Monitor GPU metrics",
            "Reads GPU utilization, temperature and VRAM from the NVIDIA driver (NVML or nvidia-smi). "
            "When off, GPU figures show as unavailable rather than guessed.",
            self._on_gpu_monitor_toggled,
        )
        sampling.body.addWidget(row)
        self.perf_note = muted("", small=True, wrap=True)
        sampling.body.addWidget(self.perf_note)
        layout.addWidget(sampling)

        info = Card(
            "Saved sessions", "Each time the app runs, samples are written to studio.db as a session.",
            "clock", margins=(18, 14, 18, 16), spacing=8,
        )
        info.body.addWidget(muted(
            "The Performance page can switch between the live session and up to 10 saved historical sessions. "
            "Old sessions are pruned automatically; the newest 10 are kept. Use Export CSV there to save any session to a file.",
            small=True, wrap=True,
        ))
        layout.addWidget(info)
        layout.addStretch(1)

    def _on_interval_changed(self, value: float) -> None:
        if self._loading:
            return
        self._apply("performance", lambda s: setattr(s.performance, "refresh_interval_s", round(float(value), 1)))

    def _on_chart_window_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("performance", lambda s: setattr(s.performance, "chart_window_s", int(value)))

    def _on_retention_changed(self, value: int) -> None:
        if self._loading:
            return
        self._apply("performance", lambda s: setattr(s.performance, "retention_minutes", int(value)))

    def _on_gpu_monitor_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._apply("performance", lambda s: setattr(s.performance, "monitor_gpu", bool(checked)))

    # ================================================================== Advanced

    def _build_advanced(self, layout: QVBoxLayout) -> None:
        diag = Card(
            "Diagnostics",
            "Application logging helps troubleshoot backend and download issues. Logs stay on this computer.",
            "terminal", margins=(18, 14, 18, 16), spacing=10,
        )
        self.log_combo = QComboBox()
        for level in LOG_LEVELS:
            self.log_combo.addItem(level.title(), level)
        self._fixed_width(self.log_combo, 160)
        self.log_combo.currentIndexChanged.connect(self._on_log_level_changed)
        diag.body.addWidget(self._field(
            "Log level", "DEBUG is very verbose; INFO is recommended for normal use. Changes apply immediately.",
            self.log_combo,
        ))
        paths_card = Card(
            "Local data locations",
            "All writable data lives in one folder. Use the buttons to inspect it in File Explorer.",
            "folder", margins=(18, 14, 18, 16), spacing=10,
        )
        for label, path_value in (
            ("Data folder", paths.data_dir()),
            ("Settings file", paths.settings_file()),
            ("Conversations & presets", paths.database_file()),
            ("Encrypted secrets", paths.secrets_file()),
            ("Logs", paths.logs_dir()),
        ):
            path_row = QHBoxLayout()
            path_row.setSpacing(8)
            name = QLabel(label)
            name.setObjectName("Muted")
            name.setFixedWidth(170)
            path_row.addWidget(name)
            value = QLabel(str(path_value))
            value.setObjectName("Mono")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            value.setWordWrap(True)
            path_row.addWidget(value, 1)
            paths_card.body.addLayout(path_row)
        open_row = QHBoxLayout()
        open_row.setSpacing(8)
        open_row.addWidget(self._btn("Open data folder", "secondary", "folder-open", lambda: open_path(str(paths.data_dir()))))
        open_row.addWidget(self._btn("Open log folder", "secondary", "file", lambda: open_path(str(paths.logs_dir()))))
        open_row.addStretch(1)
        paths_card.body.addLayout(open_row)
        layout.addWidget(diag)
        layout.addWidget(paths_card)

        reset_card = Card(
            "Reset",
            "Restore every setting on this page to its default value. This does not delete models, conversations, presets or logs.",
            "restart", margins=(18, 14, 18, 16), spacing=10,
        )
        reset_row = QHBoxLayout()
        reset_row.setSpacing(8)
        self.reset_btn = self._btn("Reset all settings…", "danger", "restart", self._reset_all)
        reset_row.addWidget(self.reset_btn)
        reset_row.addStretch(1)
        reset_card.body.addLayout(reset_row)
        self.about_label = muted(
            f"{APP_NAME} {VERSION} · Built with Python, PySide6 and llama.cpp · Local-first, no telemetry.",
            small=True, wrap=True,
        )
        reset_card.body.addWidget(self.about_label)
        layout.addWidget(reset_card)
        layout.addStretch(1)

    def _on_log_level_changed(self, _index: int) -> None:
        if self._loading:
            return
        level = self.log_combo.currentData() or "INFO"
        self._apply("advanced", lambda s: setattr(s.advanced, "log_level", level))

    def _reset_all(self) -> None:
        if not confirm(
            self, "Reset all settings",
            "Restore all settings to their defaults?\n\n"
            "This resets appearance, startup, folders, inference, chat and performance options. "
            "Your models, conversations, presets, downloaded files and logs are kept.\n\n"
            "The app will ask for the first-run setup again the next time it starts.",
            "Reset everything", danger=True,
        ):
            return
        self._clear_error("advanced")
        self._loading = True
        try:
            self.ctx.reset_settings()
        finally:
            self._loading = False
        try:
            if autostart.is_enabled():
                autostart.apply(False)
        except Exception:
            pass
        self._reload_preset_combo()
        self._sync_controls()
        self._refresh_backend_status()
        self._refresh_scan_summary()
        self._refresh_token_state()
        self._refresh_inference_note()
        self.ctx.probe_backend(None)
        self._flash_saved()
        self.ctx.notify("All settings were restored to their defaults.", "success")

    # ================================================================== lifecycle & sync

    def show_category(self, key: str) -> None:
        keys = [k for k, _label, _icon in _CATEGORIES]
        if key not in keys:
            key = "general"
        index = keys.index(key)
        self.stack.setCurrentIndex(index)
        for k, btn in self.nav_buttons.items():
            active = k == key
            btn.setChecked(active)
            btn.setProperty("active", "true" if active else "false")
            repolish(btn)

    def on_show(self, payload: Any = None) -> None:
        if isinstance(payload, str) and payload:
            self.show_category(payload)
        self._reload_preset_combo()
        self._sync_controls()
        self._refresh_backend_status()
        self._refresh_scan_summary()
        self._refresh_token_state()
        self._refresh_inference_note()

    def on_theme_changed(self) -> None:
        p = active_palette()
        for (key, _label, icon_name), btn in zip(_CATEGORIES, self.nav_buttons.values()):
            btn.setIcon(icon(icon_name, p.accent_hover if btn.isChecked() else p.text2, 17))
        refresh_icons(self)
        self.prompt_dirty.setStyleSheet(f"color: {p.warning};" if self.prompt_dirty.text() else "")
        self.host_warning.setStyleSheet(
            f"color: {p.warning};" if self.ctx.settings.inference.binds_beyond_loopback else ""
        )
        for btn, icon_name, tone in (
            (self.rescan_btn, "refresh", p.text2),
            (self.add_folder_btn, "plus", p.text),
            (self.remove_folder_btn, "trash", p.text2),
            (self.open_folder_btn, "folder-open", p.text2),
            (self.open_download_btn, "folder-open", p.text2),
            (self.exe_validate_btn, "shield", p.text),
            (self.prompt_save_btn, "check", p.on_accent),
            (self.reset_btn, "restart", p.text),
        ):
            if btn.isEnabled():
                btn.setIcon(icon(icon_name, tone, 15))

    def _on_settings_changed(self, _settings: Any) -> None:
        if self._loading:
            return
        self._reload_preset_combo()
        self._sync_controls()
        self._refresh_backend_status()
        self._refresh_scan_summary()
        self._refresh_inference_note()
        self._refresh_token_state()

    def _sync_controls(self) -> None:
        if not hasattr(self, "theme_combo"):
            return
        s = self.ctx.settings
        prev = self._loading
        self._loading = True
        try:
            # General
            self._select_data(self.theme_combo, s.general.appearance.theme)
            self._select_data(self.accent_combo, s.general.appearance.accent)
            self.scale_spin.setValue(float(s.general.appearance.ui_scale))
            st = s.general.startup
            self.launch_toggle.setChecked(bool(st.launch_on_startup))
            self.minimized_toggle.setChecked(bool(st.start_minimized))
            self.minimize_tray_toggle.setChecked(bool(st.minimize_to_tray))
            self.close_tray_toggle.setChecked(bool(st.close_to_tray))
            self.keep_server_toggle.setChecked(bool(st.keep_server_on_exit))
            self._select_data(self.default_page_combo, st.default_page)
            # Folders
            self.folders_list.blockSignals(True)
            self.folders_list.clear()
            for directory in s.models.directories:
                self.folders_list.addItem(directory)
            self.folders_list.blockSignals(False)
            self._refresh_folder_buttons()
            self.download_dir_edit.setText(s.models.download_directory)
            self.auto_scan_toggle.setChecked(bool(s.models.auto_scan_on_startup))
            # Inference
            inf = s.inference
            if not self.exe_edit.hasFocus():
                self.exe_edit.setText(inf.server_executable)
            if not self.host_edit.hasFocus():
                self.host_edit.setText(inf.host)
            self.host_warning.setText(
                f"Warning: {inf.host} is not a loopback address. The server will be reachable from your network when it runs."
                if inf.binds_beyond_loopback
                else "Local-only: only apps on this computer can reach the server."
            )
            self.host_warning.setStyleSheet(
                f"color: {active_palette().warning};" if inf.binds_beyond_loopback else ""
            )
            self.port_spin.setValue(int(inf.port))
            self.timeout_spin.setValue(int(inf.startup_timeout_s))
            self.context_spin.setValue(int(inf.context_size))
            self.gpu_layers_spin.setValue(int(inf.gpu_layers))
            self.threads_spin.setValue(int(inf.cpu_threads))
            self.slots_spin.setValue(int(inf.parallel_slots))
            self.batch_spin.setValue(int(inf.batch_size))
            self.ubatch_spin.setValue(int(inf.ubatch_size))
            self._select_data(self.flash_combo, inf.flash_attn)
            if not self.extra_args_edit.hasFocus():
                self.extra_args_edit.setText(inf.extra_args)
            # Chat
            if not self.default_prompt_edit.hasFocus() or self.default_prompt_edit.toPlainText() == "":
                self.default_prompt_edit.setPlainText(s.chat.default_system_prompt)
            elif self.default_prompt_edit.toPlainText() != s.chat.default_system_prompt and not self.prompt_dirty.text():
                self.default_prompt_edit.setPlainText(s.chat.default_system_prompt)
            self._prompt_dirty_changed()
            self.markdown_toggle.setChecked(bool(s.chat.markdown_enabled))
            self.stream_toggle.setChecked(bool(s.chat.stream_responses))
            self.persist_toggle.setChecked(bool(s.chat.persist_conversations))
            # Performance
            perf = s.performance
            self.interval_spin.setValue(float(perf.refresh_interval_s))
            self.chart_window_spin.setValue(int(perf.chart_window_s))
            self.retention_spin.setValue(int(perf.retention_minutes))
            self.gpu_monitor_toggle.setChecked(bool(perf.monitor_gpu))
            self._select_data(self.log_combo, s.advanced.log_level)
            # Locano Probe / tensor capture settings
            probe = s.probe
            if hasattr(self, "probe_cpu_toggle"):
                self.probe_cpu_toggle.setChecked(bool(probe.capture_cpu))
                self.probe_cuda_toggle.setChecked(bool(probe.capture_cuda))
                self.probe_max_bytes_spin.setValue(int(probe.max_tensor_bytes))
                self.probe_max_pending_spin.setValue(int(probe.max_pending_events))
                self.probe_max_tps_spin.setValue(int(probe.max_tensors_per_second))
            self.perf_note.setText(
                f"Next sample: up to {perf.refresh_interval_s:.1f} s apart · up to {perf.retention_minutes} min kept in memory. "
                "Pause and resume sampling from the Performance page."
            )
        finally:
            self._loading = prev
        self._reload_preset_combo()

    @staticmethod
    def _select_data(combo: QComboBox, value: Any) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.blockSignals(True)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
