"""First-run setup wizard.

Shown once (until ``general.first_run_complete`` is saved) to help a new user:

1. understand what the app does and that it is local-first,
2. locate and validate ``llama-server.exe`` (llama.cpp),
3. choose model folders and a download folder,
4. finish and start the first library scan.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget, QStackedWidget,
    QVBoxLayout, QWidget,
)

from .. import APP_NAME
from ..backends.base import BackendCapabilities
from ..controller import AppContext
from .icons import draw_logo, icon
from .theme import active_palette
from .widgets import Banner, IconBadge, Pill, make_button, muted, refresh_icons

log = logging.getLogger(__name__)

_STEP_TITLES = ["Welcome", "Backend", "Model folders", "Finish"]


class FirstRunWizard(QDialog):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.step = 0
        self._panels: list[QWidget] = []
        self.setWindowTitle(f"Set up {APP_NAME}")
        self.setModal(True)
        self.resize(900, 660)
        self.setMinimumSize(820, 600)

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 20)
        root.setSpacing(14)

        # ---- header: stepper ---------------------------------------------------------
        header = QHBoxLayout()
        header.setSpacing(10)
        self._step_widgets: list[tuple[QLabel, QLabel]] = []
        for index, title in enumerate(_STEP_TITLES):
            num = QLabel(str(index + 1))
            num.setObjectName("StepNumber")
            num.setAlignment(Qt.AlignCenter)
            lbl = QLabel(title)
            lbl.setObjectName("Muted")
            header.addWidget(num)
            header.addWidget(lbl)
            self._step_widgets.append((num, lbl))
            if index < len(_STEP_TITLES) - 1:
                sep = QFrame()
                sep.setFrameShape(QFrame.HLine)
                sep.setFixedWidth(26)
                sep.setStyleSheet("color: transparent; background: transparent; border: none;")
                header.addSpacing(2)
                header.addWidget(sep)
                header.addSpacing(2)
        header.addStretch(1)
        self.step_caption = QLabel("")
        self.step_caption.setObjectName("Caption")
        header.addWidget(self.step_caption)
        root.addLayout(header)

        # ---- panel stack -------------------------------------------------------------
        panel = QFrame()
        panel.setObjectName("WizardPanel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(28, 24, 28, 24)
        panel_layout.setSpacing(12)
        self.stack = QStackedWidget()
        panel_layout.addWidget(self.stack, 1)
        root.addWidget(panel, 1)

        self._build_welcome()
        self._build_backend()
        self._build_folders()
        self._build_finish()

        # ---- footer buttons ------------------------------------------------------------
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.skip_btn = make_button("Skip setup", variant="ghost", tooltip="Close the wizard and finish setup later in Settings")
        self.skip_btn.clicked.connect(self._skip)
        footer.addWidget(self.skip_btn)
        footer.addStretch(1)
        self.back_btn = make_button("Back", variant="secondary", icon_name="chevron-left")
        self.back_btn.clicked.connect(self._back)
        footer.addWidget(self.back_btn)
        self.next_btn = make_button("Continue", variant="primary", icon_name="chevron-right")
        self.next_btn.clicked.connect(self._next)
        footer.addWidget(self.next_btn)
        root.addLayout(footer)

        # ---- live wiring ---------------------------------------------------------------
        ctx.backend_status_changed.connect(self._on_backend_status)
        ctx.backend_checking_changed.connect(self._on_backend_checking)
        ctx.library_changed.connect(self._on_library_changed)
        ctx.library_scan_started.connect(self._on_scan_started)
        ctx.library_scan_finished.connect(self._on_scan_finished)
        ctx.library_scan_failed.connect(self._on_scan_failed)
        ctx.settings_changed.connect(self._on_settings_changed)

        self._refresh_wizard_icons()
        self._goto(0)
        # Kick off detection with cached capabilities when available.
        self.ctx.probe_backend(None, force=False)

    # ================================================================== pages

    def _page(self) -> tuple[QVBoxLayout, QWidget]:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(10)
        self._panels.append(page)
        self.stack.addWidget(page)
        return layout, page

    def _build_welcome(self) -> None:
        layout, page = self._page()
        top = QHBoxLayout()
        top.setSpacing(16)
        logo = QLabel()
        logo.setPixmap(draw_logo(64))
        logo.setFixedSize(64, 64)
        top.addWidget(logo, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(6)
        title = QLabel(f"Welcome to {APP_NAME}")
        title.setObjectName("WizardTitle")
        title.setWordWrap(True)
        col.addWidget(title)
        text = QLabel(
            "Run GGUF language models on this computer with llama.cpp. Discover the models already on "
            "your disk, load one with a single click, chat or experiment in the Playground, and watch "
            "real hardware metrics while it generates."
        )
        text.setObjectName("WizardText")
        text.setWordWrap(True)
        col.addWidget(text)
        top.addLayout(col, 1)
        layout.addLayout(top)
        layout.addSpacing(6)

        features: list[tuple[str, str, str, str]] = [
            ("layers", "accent", "Your models stay yours",
             f"{APP_NAME} scans folders you choose for .gguf files. Nothing is uploaded and no telemetry is collected."),
            ("server", "success", "llama.cpp backend",
             "Starts and stops llama-server for you, validates supported flags first, and only claims GPU offload when the server's own logs confirm it."),
            ("chat", "accent", "Chat, Playground & presets",
             "Stream replies, tune temperature, top-p, top-k and more, save presets and keep conversations in a local SQLite database."),
            ("activity", "warning", "Real performance data",
             "CPU, RAM, GPU utilization, temperature, VRAM and generation speed are read from this machine — unavailable metrics are shown as unavailable, never invented."),
        ]
        for icon_name, tone, heading, body in features:
            row = QHBoxLayout()
            row.setSpacing(12)
            badge = IconBadge(icon_name, tone=tone, size=36, icon_size=18)
            row.addWidget(badge, 0, Qt.AlignTop)
            col = QVBoxLayout()
            col.setSpacing(1)
            h = QLabel(heading)
            h.setStyleSheet("font-weight: 600;")
            col.addWidget(h)
            b = muted(body, small=True, wrap=True)
            col.addWidget(b)
            row.addLayout(col, 1)
            layout.addLayout(row)
        layout.addStretch(1)
        note = muted(
            "Next: locate llama-server.exe, then choose where your models live. This takes about a minute "
            "and can all be changed later in Settings.",
            small=True, wrap=True,
        )
        layout.addWidget(note)

    def _build_backend(self) -> None:
        layout, _page = self._page()
        title = QLabel("Connect llama-server")
        title.setObjectName("WizardTitle")
        title.setWordWrap(True)
        layout.addWidget(title)
        text = QLabel(
            f"{APP_NAME} uses llama-server from llama.cpp to load models. If it is not already on this "
            "computer, download a llama.cpp release for Windows (choose a CUDA build for an NVIDIA GPU, or "
            "a CPU build otherwise), extract it, then locate llama-server.exe below."
        )
        text.setObjectName("WizardText")
        text.setWordWrap(True)
        layout.addWidget(text)

        status_card = QFrame()
        status_card.setObjectName("CardInner")
        sc = QVBoxLayout(status_card)
        sc.setContentsMargins(16, 14, 16, 14)
        sc.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.backend_status_pill = Pill("Checking…", "warning")
        head.addWidget(self.backend_status_pill)
        self.backend_path_label = QLabel("")
        self.backend_path_label.setObjectName("Mono")
        self.backend_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.backend_path_label.setWordWrap(True)
        head.addWidget(self.backend_path_label, 1)
        sc.addLayout(head)
        self.backend_detail = muted("", small=True, wrap=True)
        self.backend_detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        sc.addWidget(self.backend_detail)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.locate_btn = make_button("Locate llama-server…", variant="secondary", icon_name="folder-open")
        self.locate_btn.clicked.connect(self._locate_backend)
        row.addWidget(self.locate_btn)
        self.revalidate_btn = make_button("Validate again", variant="ghost", icon_name="refresh")
        self.revalidate_btn.clicked.connect(self._revalidate_backend)
        row.addWidget(self.revalidate_btn)
        row.addStretch(1)
        sc.addLayout(row)
        layout.addWidget(status_card)

        self.backend_banner = Banner("", "info")
        layout.addWidget(self.backend_banner)

        hints = muted(
            "How to get llama-server:\n"
            "  1. Download the latest llama.cpp Windows release (llama-…-bin-win-cuda-x64.zip for NVIDIA GPUs).\n"
            "  2. Extract the archive to a folder such as C:\\AI\\llama.cpp.\n"
            "  3. Click Locate llama-server… and pick llama-server.exe in that folder.\n"
            f"  4. {APP_NAME} runs it once with --version / --help to confirm which flags it supports.",
            small=True, wrap=True,
        )
        layout.addWidget(hints)
        layout.addStretch(1)

    def _build_folders(self) -> None:
        layout, _page = self._page()
        title = QLabel("Find your models")
        title.setObjectName("WizardTitle")
        title.setWordWrap(True)
        layout.addWidget(title)
        text = QLabel(
            "Add folders that contain GGUF model files (.gguf). Folders are scanned recursively; nothing is "
            "moved, renamed or deleted. You can also download new models later from Hugging Face."
        )
        text.setObjectName("WizardText")
        text.setWordWrap(True)
        layout.addWidget(text)

        self.folders_list = QListWidget()
        self.folders_list.setMinimumHeight(140)
        self.folders_list.itemSelectionChanged.connect(self._refresh_folder_buttons)
        layout.addWidget(self.folders_list, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.add_folder_btn = make_button("Add folder…", variant="secondary", icon_name="plus")
        self.add_folder_btn.clicked.connect(self._add_folder)
        row.addWidget(self.add_folder_btn)
        self.remove_folder_btn = make_button("Remove selected", variant="ghost", icon_name="trash")
        self.remove_folder_btn.clicked.connect(self._remove_folder)
        row.addWidget(self.remove_folder_btn)
        row.addStretch(1)
        layout.addLayout(row)
        self.scan_summary = muted("", small=True, wrap=True)
        layout.addWidget(self.scan_summary)

        dl_label = QLabel("Download folder")
        dl_label.setStyleSheet("font-weight: 600;")
        layout.addSpacing(4)
        layout.addWidget(dl_label)
        layout.addWidget(muted(
            "Hugging Face downloads are saved here. Make sure the drive has room for the model file "
            "(several gigabytes for larger models).", small=True, wrap=True,
        ))
        dl_row = QHBoxLayout()
        dl_row.setSpacing(8)
        self.download_edit = QLineEdit()
        self.download_edit.setReadOnly(True)
        dl_row.addWidget(self.download_edit, 1)
        self.change_dl_btn = make_button("Change…", variant="secondary", icon_name="folder")
        self.change_dl_btn.clicked.connect(self._change_download_dir)
        dl_row.addWidget(self.change_dl_btn)
        layout.addLayout(dl_row)

    def _build_finish(self) -> None:
        layout, _page = self._page()
        title = QLabel("You're ready to go")
        title.setObjectName("WizardTitle")
        layout.addWidget(title)
        text = QLabel("Review your setup. Everything can be changed later in Settings.")
        text.setObjectName("WizardText")
        text.setWordWrap(True)
        layout.addWidget(text)

        summary_card = QFrame()
        summary_card.setObjectName("CardInner")
        self.summary_layout = QVBoxLayout(summary_card)
        self.summary_layout.setContentsMargins(16, 14, 16, 14)
        self.summary_layout.setSpacing(8)
        layout.addWidget(summary_card)

        tips = muted(
            "What happens next:\n"
            "  • Your model folders are scanned and every GGUF file is inspected for architecture, "
            "quantization and context length.\n"
            f"  • Open Models → pick a file → Load model. {APP_NAME} starts llama-server on "
            "127.0.0.1 and reports real load status and logs on the Server page.\n"
            "  • Use Chat for conversations and the Playground for raw prompt experiments and "
            "parameter comparisons.",
            small=True, wrap=True,
        )
        layout.addWidget(tips)
        layout.addStretch(1)

    # ================================================================== navigation

    def _goto(self, index: int) -> None:
        index = max(0, min(len(_STEP_TITLES) - 1, index))
        self.step = index
        self.stack.setCurrentIndex(index)
        p = active_palette()
        for i, (num, lbl) in enumerate(self._step_widgets):
            current = i == index
            done = i < index
            num.setStyleSheet(
                f"background: {p.accent if current else (p.success_soft if done else p.elevated2)};"
                f"color: {p.on_accent if current else (p.success if done else p.text3)};"
                "border-radius: 12px; font-weight: 700; min-width: 24px; max-width: 24px;"
                "min-height: 24px; max-height: 24px;"
            )
            lbl.setStyleSheet(
                f"color: {p.text if current else (p.text2 if done else p.text3)};"
                f"font-weight: {'700' if current else '500'};"
            )
        self.step_caption.setText(f"STEP {index + 1} OF {len(_STEP_TITLES)}")
        self.back_btn.setEnabled(index > 0)
        if index == len(_STEP_TITLES) - 1:
            self.next_btn.setText("Finish")
            self.next_btn.setIcon(icon("check", p.on_accent, 16))
        else:
            self.next_btn.setText("Continue")
            self.next_btn.setIcon(icon("chevron-right", p.on_accent, 16))
        if index == 0:
            self.skip_btn.setVisible(True)
        elif index == len(_STEP_TITLES) - 1:
            self.skip_btn.setVisible(False)
        else:
            self.skip_btn.setVisible(True)
        if index == 1:
            self._refresh_backend()
        elif index == 2:
            self._refresh_folders()
            if self.ctx.settings.models.directories and not self.ctx.snapshot.scanned_at:
                if not self.ctx._scanning:
                    self.ctx.scan_library()
        elif index == 3:
            self._refresh_finish()
        if index == len(_STEP_TITLES) - 1:
            self.next_btn.setEnabled(True)

    def _back(self) -> None:
        if self.step > 0:
            self._goto(self.step - 1)

    def _next(self) -> None:
        if self.step < len(_STEP_TITLES) - 1:
            self._goto(self.step + 1)
            return
        self._finish()

    def _skip(self) -> None:
        self._finish(skipped=True)

    def _finish(self, skipped: bool = False) -> None:
        ok, error = self.ctx.update_settings(
            lambda s: setattr(s.general, "first_run_complete", True)
        )
        if not ok:
            log.warning("Could not save first_run_complete: %s", error)
        settings = self.ctx.settings
        if settings.models.auto_scan_on_startup or skipped is False:
            self.ctx.scan_library()
        self.accept()

    # ================================================================== backend step

    def _on_backend_checking(self, checking: bool) -> None:
        if checking:
            self.revalidate_btn.setEnabled(False)
            self.locate_btn.setEnabled(False)
        else:
            self.revalidate_btn.setEnabled(True)
            self.locate_btn.setEnabled(True)
        self._refresh_backend()

    def _on_backend_status(self, _caps: BackendCapabilities) -> None:
        self._refresh_backend()

    def _refresh_backend(self) -> None:
        if not hasattr(self, "backend_status_pill"):
            return
        ctx = self.ctx
        caps = ctx.capabilities
        checking = bool(ctx.backend_checking)
        self.backend_path_label.setText(ctx.resolve_backend_path() or "No llama-server found yet")
        if checking:
            self.backend_status_pill.set("Validating…", "warning")
            self.backend_detail.setText(
                "Running llama-server with --version and --help to confirm the supported flags…"
            )
            self.backend_banner.set_message(
                "Validating the executable. This usually takes a few seconds.", "info"
            )
            self.backend_banner.show()
            self.next_btn.setEnabled(True)
            return
        if caps is None:
            self.backend_status_pill.set("Not checked", "neutral")
            self.backend_detail.setText("llama-server has not been validated yet.")
            self.backend_banner.set_message(
                "llama-server is not validated yet. You can continue and validate it later in Settings → Inference.",
                "warning",
            )
            self.backend_banner.show()
        elif caps.ok:
            self.backend_status_pill.set("Validated", "success")
            detail = f"Version: {caps.version or 'reported by llama-server'}"
            if caps.flags:
                detail += f" · {len(caps.flags)} command-line flags detected"
            if caps.supports("-ngl", "--gpu-layers", "--n-gpu-layers"):
                detail += " · GPU layer offload supported"
            self.backend_detail.setText(detail)
            self.backend_banner.set_message(
                "llama-server is ready. You can load models with it on the Models page.", "success"
            )
            self.backend_banner.show()
        else:
            self.backend_status_pill.set("Not available", "danger")
            self.backend_detail.setText(caps.error or "llama-server could not be validated.")
            self.backend_banner.set_message(
                "llama-server was not found or could not be validated. You can continue without it and "
                "set it up later in Settings → Inference, or locate llama-server.exe above.",
                "warning",
            )
            self.backend_banner.show()
        self.next_btn.setEnabled(True)

    def _locate_backend(self) -> None:
        current = self.ctx.resolve_backend_path()
        start = str(Path(current).parent) if current and Path(current).parent.is_dir() else ""
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Locate llama-server",
            start,
            "llama-server (llama-server*.exe);;Executables (*.exe);;All files (*)",
        )
        if not path:
            return
        ok, error = self.ctx.update_settings(
            lambda s: setattr(s.inference, "server_executable", path)
        )
        if not ok:
            self.backend_status_pill.set("Invalid path", "danger")
            self.backend_detail.setText(error or "That path could not be saved.")
            self.backend_banner.set_message(error or "That path could not be saved.", "danger")
            self.backend_banner.show()
            return
        self.backend_path_label.setText(path)
        self.ctx.probe_backend(path, force=True)
        self._refresh_backend()

    def _revalidate_backend(self) -> None:
        self.ctx.probe_backend(None, force=True)
        self._refresh_backend()

    # ================================================================== folders step

    def _refresh_folders(self) -> None:
        if not hasattr(self, "folders_list"):
            return
        current = self.ctx.settings.models.directories
        self.folders_list.blockSignals(True)
        self.folders_list.clear()
        for directory in current:
            self.folders_list.addItem(directory)
        self.folders_list.blockSignals(False)
        self.download_edit.setText(self.ctx.settings.models.download_directory)
        self._refresh_folder_buttons()
        self._refresh_scan_summary()

    def _refresh_folder_buttons(self) -> None:
        has_selection = self.folders_list.currentItem() is not None
        self.remove_folder_btn.setEnabled(has_selection)

    def _refresh_scan_summary(self) -> None:
        if not hasattr(self, "scan_summary"):
            return
        ctx = self.ctx
        snap = ctx.snapshot
        if getattr(ctx, "_scanning", False):
            self.scan_summary.setText("Scanning model folders…")
            return
        if not ctx.settings.models.directories:
            self.scan_summary.setText("No model folders added yet. You can add them later from Models → Folders.")
            return
        if not snap.scanned_at:
            self.scan_summary.setText("Folders are scanned when you finish this wizard.")
            return
        count = len(snap.models)
        loadable = snap.loadable_count
        text = (
            f"Found {count} GGUF file{'s' if count != 1 else ''} ({loadable} loadable) "
            f"in {len(ctx.settings.models.directories)} folder{'s' if len(ctx.settings.models.directories) != 1 else ''}."
        )
        if snap.missing_dirs:
            text += f" {len(snap.missing_dirs)} folder(s) were not found."
        if snap.missing:
            text += f" {len(snap.missing)} previously seen file(s) are missing."
        self.scan_summary.setText(text)

    def _on_library_changed(self, _snapshot: Any) -> None:
        self._refresh_scan_summary()
        if self.step == len(_STEP_TITLES) - 1:
            self._refresh_finish()

    def _on_scan_started(self) -> None:
        self._refresh_scan_summary()

    def _on_scan_finished(self) -> None:
        self._refresh_scan_summary()
        if self.step == len(_STEP_TITLES) - 1:
            self._refresh_finish()

    def _on_scan_failed(self, message: str) -> None:
        if hasattr(self, "scan_summary"):
            self.scan_summary.setText(f"Scan failed: {message}")

    def _on_settings_changed(self, _settings: Any) -> None:
        if hasattr(self, "folders_list"):
            self._refresh_folders()

    def _add_folder(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Add a folder to scan for GGUF models")
        if not directory:
            return
        ok, message = self.ctx.add_model_directory(directory)
        if not ok:
            self.scan_summary.setText(message)
            return
        self._refresh_folders()
        self.ctx.scan_library()

    def _remove_folder(self) -> None:
        item = self.folders_list.currentItem()
        if item is None:
            return
        self.ctx.remove_model_directory(item.text())
        self._refresh_folders()

    def _change_download_dir(self) -> None:
        start = self.ctx.settings.models.download_directory
        directory = QFileDialog.getExistingDirectory(
            self,
            "Choose a folder for downloaded models",
            start if Path(start).is_dir() else "",
        )
        if not directory:
            return
        ok, error = self.ctx.update_settings(
            lambda s: setattr(s.models, "download_directory", directory)
        )
        if ok:
            self.download_edit.setText(directory)
        else:
            self.download_edit.setText(self.ctx.settings.models.download_directory)
            self.scan_summary.setText(error or "Could not save the download folder.")

    # ================================================================== finish step

    def _refresh_finish(self) -> None:
        if not hasattr(self, "summary_layout"):
            return
        while self.summary_layout.count():
            item = self.summary_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        ctx = self.ctx
        caps = ctx.capabilities
        if ctx.backend_checking:
            backend = "Validating llama-server…"
            tone = "warning"
        elif caps is not None and caps.ok:
            backend = f"llama-server validated ({caps.version or 'version reported at runtime'})"
            tone = "success"
        elif caps is not None and caps.executable:
            backend = "llama-server not validated — models cannot load until it is set up in Settings → Inference"
            tone = "danger"
        else:
            backend = "llama-server not found — models cannot load until it is set up in Settings → Inference"
            tone = "danger"
        snap = ctx.snapshot
        dirs = ctx.settings.models.directories
        if snap.scanned_at:
            models = f"{len(snap.models)} GGUF file{'s' if len(snap.models) != 1 else ''} found ({snap.loadable_count} loadable)"
        elif getattr(ctx, "_scanning", False):
            models = "Scanning model folders…"
        else:
            models = "Folders will be scanned when you finish"
        rows = [
            ("server", "Backend", backend, tone),
            ("folder", "Model folders", f"{len(dirs)} folder{'s' if len(dirs) != 1 else ''} configured" if dirs else "No folders configured yet", "success" if dirs else "warning"),
            ("layers", "Model library", models, "success" if snap.loadable_count else "neutral"),
            ("download", "Downloads", ctx.settings.models.download_directory, "neutral"),
        ]
        p = active_palette()
        for icon_name, label, value, row_tone in rows:
            row = QHBoxLayout()
            row.setSpacing(10)
            badge = IconBadge(icon_name, tone=row_tone if row_tone in ("success", "warning", "danger", "accent") else "accent", size=30, icon_size=16)
            row.addWidget(badge, 0, Qt.AlignTop)
            lbl = QLabel(label)
            lbl.setObjectName("Muted")
            lbl.setFixedWidth(120)
            lbl.setWordWrap(True)
            row.addWidget(lbl, 0, Qt.AlignTop)
            val = QLabel(value)
            val.setWordWrap(True)
            val.setStyleSheet("font-weight: 600;")
            if row_tone == "danger":
                val.setStyleSheet(f"font-weight: 600; color: {p.danger};")
            elif row_tone == "success":
                val.setStyleSheet("font-weight: 600;")
            row.addWidget(val, 1)
            host = QWidget()
            host.setLayout(row)
            self.summary_layout.addWidget(host)

    # ================================================================== appearance

    def _refresh_wizard_icons(self) -> None:
        p = active_palette()
        self.back_btn.setIcon(icon("chevron-left", p.text, 16))
        last = self.step == len(_STEP_TITLES) - 1
        self.next_btn.setIcon(icon("check" if last else "chevron-right", p.on_accent, 16))
        self.locate_btn.setIcon(icon("folder-open", p.text, 16))
        self.revalidate_btn.setIcon(icon("refresh", p.text2, 16))
        self.add_folder_btn.setIcon(icon("plus", p.text, 16))
        self.remove_folder_btn.setIcon(icon("trash", p.text2, 16))
        self.change_dl_btn.setIcon(icon("folder", p.text, 16))
        refresh_icons(self)

    def on_theme_changed(self) -> None:
        self._refresh_wizard_icons()
        self._goto(self.step)

    # ---- Esc rejects the dialog (app treats that as "quit without setup") --------------
    def reject(self) -> None:
        super().reject()
