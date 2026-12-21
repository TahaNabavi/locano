"""Modal dialogs: confirmations, preset manager and model-folder manager."""

from __future__ import annotations

import copy
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from ..controller import AppContext
from ..data.types import GenerationParams, Preset
from .icons import icon
from .widgets import Card, ParamsPanel, Pill, clear_layout, make_button, muted


def confirm(parent: QWidget, title: str, text: str, accept_text: str = "Confirm", *, danger: bool = False) -> bool:
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Warning if danger else QMessageBox.Question)
    box.setText(text)
    accept = box.addButton(accept_text, QMessageBox.AcceptRole)
    cancel = box.addButton("Cancel", QMessageBox.RejectRole)
    box.setDefaultButton(cancel)
    box.exec()
    return box.clickedButton() is accept


def info(parent: QWidget, title: str, text: str) -> None:
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Information)
    box.setText(text)
    box.addButton("OK", QMessageBox.AcceptRole)
    box.exec()


def ask_text(parent: QWidget, title: str, label: str, initial: str = "") -> str | None:
    text, ok = QInputDialog.getText(parent, title, label, QLineEdit.Normal, initial)
    if not ok:
        return None
    return text


class PresetManagerDialog(QDialog):
    """Create, edit, duplicate, delete and set-default for sampling presets."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Sampling presets")
        self.setModal(True)
        self.resize(880, 640)
        self.setMinimumSize(760, 560)
        self._presets: list[Preset] = []
        self._current: Preset | None = None
        self._draft = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Sampling presets")
        title.setObjectName("PageTitle")
        title_col.addWidget(title)
        title_col.addWidget(muted(
            "Presets bundle sampling settings for chat and playground. Built-in presets can be "
            "edited and duplicated but not deleted. Higher temperature or extra tokens never "
            "guarantee a better answer.", wrap=True,
        ))
        header.addLayout(title_col, 1)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)
        root.addLayout(body, 1)

        # left: list + actions
        left = Card(margins=(14, 14, 14, 14), spacing=8)
        left.setFixedWidth(246)
        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self._row_changed)
        left.body.addWidget(self.list_widget, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.new_btn = make_button("New", variant="subtle", icon_name="plus", small=True)
        self.dup_btn = make_button("Duplicate", variant="secondary", icon_name="copy", small=True)
        self.del_btn = make_button("Delete", variant="ghost", icon_name="trash", small=True)
        self.new_btn.clicked.connect(self._new_preset)
        self.dup_btn.clicked.connect(self._duplicate_preset)
        self.del_btn.clicked.connect(self._delete_preset)
        row.addWidget(self.new_btn)
        row.addWidget(self.dup_btn)
        row.addStretch(1)
        left.body.addLayout(row)
        left.body.addWidget(self.del_btn)
        body.addWidget(left)

        # right: editor
        right = Card(margins=(18, 16, 18, 16), spacing=10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        content = QWidget()
        form = QVBoxLayout(content)
        form.setContentsMargins(0, 0, 8, 0)
        form.setSpacing(10)
        label = muted("Name")
        form.addWidget(label)
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(60)
        self.name_edit.setPlaceholderText("Preset name")
        form.addWidget(self.name_edit)
        form.addWidget(muted("Description"))
        self.desc_edit = QLineEdit()
        self.desc_edit.setMaxLength(240)
        self.desc_edit.setPlaceholderText("What is this preset for?")
        form.addWidget(self.desc_edit)
        self.params_panel = ParamsPanel(show_presets=False)
        form.addWidget(self.params_panel)
        form.addStretch(1)
        scroll.setWidget(content)
        right.body.addWidget(scroll, 1)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.default_pill = Pill("Not default", "neutral")
        footer.addWidget(self.default_pill)
        self.default_btn = make_button("Set as default", variant="secondary")
        self.default_btn.clicked.connect(self._set_default)
        footer.addWidget(self.default_btn)
        footer.addStretch(1)
        self.status = muted("", small=True)
        footer.addWidget(self.status)
        self.save_btn = make_button("Save", variant="primary", icon_name="check")
        self.save_btn.clicked.connect(self._save)
        footer.addWidget(self.save_btn)
        right.body.addLayout(footer)
        body.addWidget(right, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        close_btn = make_button("Close", variant="secondary")
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        root.addLayout(bottom)

        self._reload(select_id=ctx.settings.chat.default_preset_id)

    # ---- data --------------------------------------------------------------------

    def _reload(self, select_id: str = "") -> None:
        self._presets = self.ctx.presets_repo.list()
        default_id = self.ctx.settings.chat.default_preset_id
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        select_row = 0
        for index, preset in enumerate(self._presets):
            suffix = "  ·  default" if preset.id == default_id else ""
            self.list_widget.addItem(QListWidgetItem(f"{preset.name}{suffix}"))
            if preset.id == select_id:
                select_row = index
        self.list_widget.blockSignals(False)
        if self._presets:
            self.list_widget.setCurrentRow(select_row)
            self._load_preset(self._presets[select_row])
        else:
            self._load_preset(None)

    def _row_changed(self, row: int) -> None:
        if 0 <= row < len(self._presets):
            self._load_preset(self._presets[row])

    def _load_preset(self, preset: Preset | None) -> None:
        self._draft = preset is None
        self._current = preset
        if preset is None:
            self.name_edit.setText("")
            self.desc_edit.setText("")
            self.params_panel.set_params(GenerationParams())
        else:
            self.name_edit.setText(preset.name)
            self.desc_edit.setText(preset.description)
            self.params_panel.set_params(preset.params)
        self.status.setText("")
        self._refresh_controls()

    def _refresh_controls(self) -> None:
        preset = self._current
        default_id = self.ctx.settings.chat.default_preset_id
        if preset is None or self._draft:
            self.default_pill.set("Unsaved preset", "warning")
            self.default_btn.setEnabled(False)
            self.del_btn.setEnabled(False)
            self.dup_btn.setEnabled(preset is not None)
            self.save_btn.setText("Create preset")
        else:
            is_default = preset.id == default_id
            self.default_pill.set("Default for new chats" if is_default else "Not default", "accent" if is_default else "neutral")
            self.default_btn.setEnabled(not is_default)
            self.del_btn.setEnabled(not preset.is_builtin)
            self.del_btn.setToolTip(
                "Built-in presets cannot be deleted." if preset.is_builtin else "Delete this preset"
            )
            self.dup_btn.setEnabled(True)
            self.save_btn.setText("Save changes")

    # ---- validation ----------------------------------------------------------------

    def _editor_params(self) -> tuple[str, str, GenerationParams] | None:
        name = " ".join(self.name_edit.text().split())
        if not name:
            self.status.setText("Give the preset a name first.")
            self.name_edit.setFocus()
            return None
        return name, self.desc_edit.text().strip(), self.params_panel.params()

    # ---- actions --------------------------------------------------------------------

    def _new_preset(self) -> None:
        self.list_widget.blockSignals(True)
        self.list_widget.setCurrentRow(-1)
        self.list_widget.blockSignals(False)
        self._load_preset(None)
        self.name_edit.setFocus()

    def _duplicate_preset(self) -> None:
        if self._current is None or self._draft:
            return
        copy_preset = self.ctx.presets_repo.duplicate(self._current.id)
        if copy_preset is None:
            return
        self.ctx.presets_changed.emit()
        self._reload(select_id=copy_preset.id)
        self.status.setText("Duplicated.")

    def _delete_preset(self) -> None:
        preset = self._current
        if preset is None or self._draft:
            return
        if preset.is_builtin:
            self.status.setText("Built-in presets cannot be deleted.")
            return
        if not confirm(self, "Delete preset", f"Delete the preset “{preset.name}”? This cannot be undone.", "Delete", danger=True):
            return
        was_default = self.ctx.settings.chat.default_preset_id == preset.id
        if not self.ctx.presets_repo.delete(preset.id):
            self.status.setText("This preset could not be deleted.")
            return
        if was_default:
            fallback = self.ctx.presets_repo.next_fallback()
            fallback_id = fallback.id if fallback else "balanced"
            self.ctx.update_settings(lambda s: setattr(s.chat, "default_preset_id", fallback_id))
        self.ctx.presets_changed.emit()
        self._reload()
        self.status.setText("Preset deleted.")

    def _save(self) -> None:
        edited = self._editor_params()
        if edited is None:
            return
        name, description, params = edited
        if self._draft or self._current is None:
            try:
                created = self.ctx.presets_repo.create(name, description, params)
            except Exception as exc:
                self.status.setText(f"Could not create preset: {exc}")
                return
            self.ctx.presets_changed.emit()
            self._reload(select_id=created.id)
            self.status.setText("Preset created.")
            return
        preset = self._current
        if not preset.is_builtin and preset.id == self.ctx.settings.chat.default_preset_id:
            pass
        preset.name = name
        preset.description = description
        preset.params = params
        self.ctx.presets_repo.update(preset)
        self.ctx.presets_changed.emit()
        self._reload(select_id=preset.id)
        self.status.setText("Changes saved.")

    def _set_default(self) -> None:
        preset = self._current
        if preset is None or self._draft:
            return
        ok, error = self.ctx.update_settings(lambda s: setattr(s.chat, "default_preset_id", preset.id))
        if not ok:
            self.status.setText(error)
            return
        self.ctx.presets_changed.emit()
        self._reload(select_id=preset.id)
        self.status.setText("Used for new chats.")


class FoldersDialog(QDialog):
    """Add/remove scanned model folders and pick the download folder."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Model folders")
        self.setModal(True)
        self.resize(600, 460)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)
        title = QLabel("Model folders")
        title.setObjectName("PageTitle")
        root.addWidget(title)
        root.addWidget(muted(
            "Locano AI Studio searches these folders recursively for .gguf files. "
            "Nothing is uploaded or modified.", wrap=True,
        ))
        self.list_widget = QListWidget()
        self.list_widget.itemSelectionChanged.connect(self._update_buttons)
        root.addWidget(self.list_widget, 1)
        row = QHBoxLayout()
        add_btn = make_button("Add folder…", variant="subtle", icon_name="plus")
        add_btn.clicked.connect(self._add)
        remove_btn = make_button("Remove", variant="secondary", icon_name="trash")
        remove_btn.clicked.connect(self._remove)
        open_btn = make_button("Open", variant="ghost", icon_name="folder-open")
        open_btn.clicked.connect(self._open)
        row.addWidget(add_btn)
        row.addWidget(remove_btn)
        row.addWidget(open_btn)
        row.addStretch(1)
        root.addLayout(row)
        self.remove_btn = remove_btn
        self.open_btn = open_btn

        dl = QHBoxLayout()
        dl.setSpacing(8)
        dl.addWidget(muted("Download folder"))
        self.download_label = QLabel(self.ctx.settings.models.download_directory)
        self.download_label.setObjectName("Mono")
        self.download_label.setWordWrap(True)
        dl.addWidget(self.download_label, 1)
        change_btn = make_button("Change…", variant="secondary", small=True)
        change_btn.clicked.connect(self._change_download)
        dl.addWidget(change_btn)
        root.addLayout(dl)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        close_btn = make_button("Done", variant="primary")
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        root.addLayout(bottom)
        self.refresh()

    def refresh(self) -> None:
        self.list_widget.clear()
        for directory in self.ctx.settings.models.directories:
            self.list_widget.addItem(directory)
        self.download_label.setText(self.ctx.settings.models.download_directory)
        self._update_buttons()

    def _update_buttons(self) -> None:
        has_selection = self.list_widget.currentItem() is not None
        self.remove_btn.setEnabled(has_selection)
        self.open_btn.setEnabled(has_selection)

    def _add(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Add model folder")
        if not directory:
            return
        ok, message = self.ctx.add_model_directory(directory)
        if not ok:
            QMessageBox.warning(self, "Could not add folder", message)
            return
        self.refresh()
        self.ctx.scan_library()

    def _remove(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            return
        directory = item.text()
        if not confirm(
            self, "Remove folder",
            f"Stop scanning “{directory}”?\n\nFiles on disk are not deleted. Models that were only in this "
            "folder will be marked as missing in the library.", "Remove folder", danger=False,
        ):
            return
        self.ctx.remove_model_directory(directory)
        self.refresh()

    def _open(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(item.text()))

    def _change_download(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Choose download folder", self.ctx.settings.models.download_directory
        )
        if not directory:
            return
        ok, error = self.ctx.update_settings(lambda s: setattr(s.models, "download_directory", directory))
        if not ok:
            QMessageBox.warning(self, "Could not update download folder", error)
            return
        self.refresh()
