"""Downloads: Hugging Face search/browse on top, resumable download queue below.

This is the only part of the application (besides the optional token editor in
Settings) that talks to the internet. Search and browsing are read-only API
requests; nothing is downloaded until the user confirms a specific file.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QProgressBar, QScrollArea, QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...core.errors import HuggingFaceError
from ...data.types import DownloadRecord
from ...services.downloads import DownloadError, DownloadProgress
from ...services.huggingface import (
    HFFile, HFModelSummary, HFRepoInfo, parse_repo_input,
)
from ..icons import icon
from ..theme import active_palette
from ..widgets import (
    Banner, Card, IconBadge, LoadingBar, Pill, SearchField, ToggleSwitch, caption, clear_layout,
    elide, fmt_eta, fmt_speed, human_bytes, icon_button, make_button, muted, refresh_icons,
    repolish, set_prop,
)
from .common import open_path

_STATUS_TONE = {
    "queued": ("Queued", "neutral"),
    "downloading": ("Downloading", "accent"),
    "verifying": ("Verifying", "info"),
    "paused": ("Paused", "warning"),
    "failed": ("Failed", "danger"),
    "cancelled": ("Cancelled", "neutral"),
    "completed": ("Completed", "success"),
}


class DownloadRow(QFrame):
    """One queue entry with live progress and state-dependent action buttons."""

    def __init__(
        self,
        ctx: AppContext,
        record: DownloadRecord,
        progress: DownloadProgress | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.record = record
        self.setObjectName("ListRow")
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(8)
        badge = IconBadge("download", "accent", 28, 15)
        top.addWidget(badge, 0, Qt.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(1)
        self.name_label = QLabel(record.display_name)
        self.name_label.setStyleSheet("font-weight: 600;")
        self.name_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.name_label.setToolTip(record.filename)
        text.addWidget(self.name_label)
        sub = QLabel(f"{record.repo_id}  ·  {record.filename}")
        sub.setObjectName("MutedSmall")
        sub.setTextInteractionFlags(Qt.TextSelectableByMouse)
        sub.setToolTip(record.filename)
        text.addWidget(sub)
        top.addLayout(text, 1)
        self.pill = Pill("Queued", "neutral")
        top.addWidget(self.pill, 0, Qt.AlignTop)
        root.addLayout(top)

        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        root.addWidget(self.bar)

        self.detail = QLabel("")
        self.detail.setObjectName("MutedSmall")
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(self.detail)

        self.error_label = QLabel("")
        self.error_label.setObjectName("InlineError")
        self.error_label.setWordWrap(True)
        self.error_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.error_label.hide()
        root.addWidget(self.error_label)

        actions = QHBoxLayout()
        actions.setSpacing(2)
        actions.addStretch(1)
        self.pause_btn = icon_button("pause", "Pause download", button_size=28, size=15)
        self.resume_btn = icon_button("play", "Resume download", button_size=28, size=15)
        self.retry_btn = icon_button("refresh", "Retry download", button_size=28, size=15)
        self.cancel_btn = icon_button("x", "Cancel download and delete partial data", button_size=28, size=15)
        self.verify_btn = icon_button("shield", "Re-verify file on disk", button_size=28, size=15)
        self.open_btn = icon_button("folder-open", "Open downloaded file", button_size=28, size=15)
        self.remove_btn = icon_button("trash", "Remove from list", button_size=28, size=15)
        self.pause_btn.clicked.connect(lambda: ctx.downloads.pause(record.id))
        self.resume_btn.clicked.connect(lambda: ctx.downloads.resume(record.id))
        self.retry_btn.clicked.connect(lambda: ctx.downloads.retry(record.id))
        self.cancel_btn.clicked.connect(lambda: ctx.downloads.cancel(record.id))
        self.verify_btn.clicked.connect(self._verify)
        self.open_btn.clicked.connect(lambda: open_path(record.dest_path))
        self.remove_btn.clicked.connect(self._remove)
        for btn in (
            self.pause_btn, self.resume_btn, self.retry_btn, self.cancel_btn,
            self.verify_btn, self.open_btn, self.remove_btn,
        ):
            actions.addWidget(btn)
        root.addLayout(actions)
        self.apply(progress)

    def _verify(self) -> None:
        self.ctx.downloads.verify(self.record.id)
        self.ctx.notify("Verifying file on disk…", "info")

    def _remove(self) -> None:
        try:
            self.ctx.downloads.remove(self.record.id)
        except Exception as exc:
            self.ctx.notify(str(exc), "error")

    def apply(self, progress: DownloadProgress | None) -> None:
        status = progress.status if progress is not None else self.record.status
        downloaded = progress.downloaded if progress is not None else self.record.downloaded
        size = progress.size if progress is not None else self.record.size
        error = (progress.error if progress is not None else self.record.error) or self.record.error
        speed = progress.speed_bps if progress is not None else 0.0
        eta = progress.eta_s if progress is not None else None
        fraction = progress.fraction if progress is not None else 0.0
        label, tone = _STATUS_TONE.get(status, (status.title(), "neutral"))
        self.pill.set(label, tone)
        self.bar.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
        set_prop(self.bar, "tone", {"success": "success", "danger": "danger", "warning": "warning"}.get(tone, ""))

        if status == "downloading":
            if size > 0:
                pct = downloaded / size * 100.0
                parts = [f"{human_bytes(downloaded)} of {human_bytes(size)}", f"{pct:.0f}%"]
                if speed > 0:
                    parts.append(fmt_speed(speed))
                    if eta is not None:
                        parts.append(f"ETA {fmt_eta(eta)}")
                self.detail.setText(" · ".join(parts))
            else:
                self.detail.setText(f"{human_bytes(downloaded)} downloaded · size unknown")
        elif status == "queued":
            self.detail.setText(f"Waiting for a slot · {human_bytes(size)}" if size else "Waiting for a slot")
        elif status == "paused":
            if size:
                self.detail.setText(f"Paused at {downloaded / size * 100.0:.0f}% · Resume continues from this point using HTTP Range.")
            else:
                self.detail.setText("Paused · Resume continues where it stopped.")
        elif status == "verifying":
            frac = (progress.verify_fraction if progress is not None else None) or 0.0
            self.detail.setText(f"Verifying SHA-256 checksum… {frac * 100.0:.0f}%")
        elif status == "completed":
            checks = "size and SHA-256 verified" if self.record.sha256 else "size verified (no published checksum)"
            self.detail.setText(f"{human_bytes(size)} · {checks} · saved to {self.record.dest_path}")
        elif status == "cancelled":
            self.detail.setText("Cancelled — partial data was removed.")
        elif status == "failed":
            self.detail.setText(f"{human_bytes(downloaded)} of {human_bytes(size) if size else 'unknown size'}")
        else:
            self.detail.setText("")

        if status == "failed" and error:
            self.error_label.setText(error)
            self.error_label.show()
        elif status == "cancelled" and error:
            self.error_label.setText(error)
            self.error_label.show()
        else:
            self.error_label.hide()

        active = status in ("queued", "downloading", "verifying")
        self.pause_btn.setVisible(status in ("queued", "downloading"))
        self.resume_btn.setVisible(status == "paused")
        self.retry_btn.setVisible(status in ("failed", "cancelled"))
        self.cancel_btn.setVisible(active or status == "paused")
        self.verify_btn.setVisible(status == "completed")
        self.open_btn.setVisible(status == "completed")
        self.remove_btn.setVisible(not active)


class DownloadsView(QWidget):
    """Hugging Face discovery + download queue, embedded in the Models page."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._search_seq = 0
        self._repo_seq = 0
        self._search_results: list[HFModelSummary] = []
        self._repo: HFRepoInfo | None = None
        self._repo_files: list[HFFile] = []
        self._selected_file: HFFile | None = None
        self._rows: dict[str, DownloadRow] = {}
        self._last_dir = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)

        # ---- discovery card --------------------------------------------------------
        self.discovery = Card(
            "Find models on Hugging Face",
            "Search public GGUF repositories or paste a repository link or owner/model ID. "
            "This is the only feature that uses the internet besides downloading files.",
            "globe", margins=(18, 16, 18, 16), spacing=10,
        )
        self.token_pill = Pill("No token", "neutral")
        self.token_pill.setToolTip("An optional Hugging Face read token can be saved (DPAPI-encrypted) in Settings → General.")
        self.discovery.add_action(self.token_pill)
        root.addWidget(self.discovery)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        self.search_edit = SearchField("Search GGUF models, e.g. Qwen2.5 1.5B Instruct")
        self.search_edit.returnPressed.connect(self._search)
        search_row.addWidget(self.search_edit, 1)
        self.search_btn = make_button("Search", variant="primary", icon_name="search")
        self.search_btn.clicked.connect(self._search)
        search_row.addWidget(self.search_btn)
        self.discovery.body.addLayout(search_row)

        suggestions = QHBoxLayout()
        suggestions.setSpacing(2)
        suggestions.addWidget(muted("Try:", small=True))
        for term in ("Qwen2.5 1.5B GGUF", "Llama 3.2 3B GGUF", "Gemma 2 2B GGUF"):
            btn = make_button(term, variant="link", small=True)
            btn.clicked.connect(lambda _checked=False, t=term: self._use_suggestion(t))
            suggestions.addWidget(btn)
        suggestions.addStretch(1)
        self.discovery.body.addLayout(suggestions)

        repo_row = QHBoxLayout()
        repo_row.setSpacing(8)
        self.repo_edit = QLineEdit()
        self.repo_edit.setPlaceholderText("…or paste a Hugging Face repo URL / ID: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF")
        self.repo_edit.returnPressed.connect(self._browse_repo)
        repo_row.addWidget(self.repo_edit, 1)
        self.browse_btn = make_button("Browse files", variant="secondary", icon_name="folder-open")
        self.browse_btn.clicked.connect(self._browse_repo)
        repo_row.addWidget(self.browse_btn)
        self.discovery.body.addLayout(repo_row)

        self.banner = Banner("", "error")
        self.discovery.body.addWidget(self.banner)

        # stack: 0 search results / prompt, 1 loading, 2 repo files
        self.stack = QStackedWidget()
        self.stack.setMinimumHeight(238)
        self.stack.setMaximumHeight(310)
        self.discovery.body.addWidget(self.stack)

        # page 0: prompt + search results table (table hidden until results exist)
        self.search_page = QWidget()
        sp = QVBoxLayout(self.search_page)
        sp.setContentsMargins(0, 0, 0, 0)
        sp.setSpacing(6)
        self.search_prompt = QLabel(
            "Search results appear here. Select a repository to list its GGUF files, sizes and quantization labels."
        )
        self.search_prompt.setObjectName("Muted")
        self.search_prompt.setWordWrap(True)
        self.search_prompt.setAlignment(Qt.AlignCenter)
        sp.addWidget(self.search_prompt, 1)
        self.results_table = QTableWidget(0, 4)
        self.results_table.setHorizontalHeaderLabels(["Repository", "Downloads", "Likes", "Last updated"])
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.setShowGrid(False)
        self.results_table.setAlternatingRowColors(False)
        self.results_table.setFocusPolicy(Qt.StrongFocus)
        self.results_table.verticalHeader().setDefaultSectionSize(36)
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.results_table.cellClicked.connect(self._result_clicked)
        self.results_table.hide()
        sp.addWidget(self.results_table, 1)
        self.stack.addWidget(self.search_page)

        # page 1: loading
        self.loading_page = QWidget()
        lp = QVBoxLayout(self.loading_page)
        lp.setAlignment(Qt.AlignCenter)
        lp.setSpacing(10)
        self.loading_label = QLabel("Contacting huggingface.co…")
        self.loading_label.setObjectName("Muted")
        self.loading_label.setAlignment(Qt.AlignCenter)
        lp.addWidget(self.loading_label)
        bar = LoadingBar()
        bar.setRange(0, 0)
        bar.setFixedWidth(220)
        bar.show()
        lp.addWidget(bar, 0, Qt.AlignHCenter)
        self.stack.addWidget(self.loading_page)

        # page 2: repo detail
        self.repo_page = QWidget()
        rp = QVBoxLayout(self.repo_page)
        rp.setContentsMargins(0, 0, 0, 0)
        rp.setSpacing(6)
        repo_head = QHBoxLayout()
        repo_head.setSpacing(8)
        self.back_btn = make_button("Back to search", variant="ghost", icon_name="chevron-left", small=True)
        self.back_btn.clicked.connect(self._back_to_search)
        repo_head.addWidget(self.back_btn)
        self.repo_title = QLabel("")
        self.repo_title.setObjectName("CardTitle")
        self.repo_title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        repo_head.addWidget(self.repo_title, 1)
        self.repo_gated_pill = Pill("Gated", "warning")
        self.repo_private_pill = Pill("Private", "danger")
        self.repo_open_btn = make_button("Open on Hugging Face", variant="link", icon_name="external", small=True)
        self.repo_open_btn.clicked.connect(self._open_repo_page)
        repo_head.addWidget(self.repo_gated_pill)
        repo_head.addWidget(self.repo_private_pill)
        repo_head.addWidget(self.repo_open_btn)
        rp.addLayout(repo_head)
        self.repo_meta = muted("", small=True)
        rp.addWidget(self.repo_meta)

        files_row = QHBoxLayout()
        files_row.setSpacing(8)
        self.files_table = QTableWidget(0, 4)
        self.files_table.setHorizontalHeaderLabels(["File", "Quant", "Size", "Type"])
        self.files_table.verticalHeader().setVisible(False)
        self.files_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.files_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.files_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.files_table.setShowGrid(False)
        self.files_table.setFocusPolicy(Qt.StrongFocus)
        self.files_table.verticalHeader().setDefaultSectionSize(34)
        fh = self.files_table.horizontalHeader()
        fh.setSectionResizeMode(0, QHeaderView.Stretch)
        fh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        fh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        fh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.files_table.itemSelectionChanged.connect(self._file_selection_changed)
        files_row.addWidget(self.files_table, 1)
        rp.addWidget(self.files_table, 1)

        pick_row = QHBoxLayout()
        pick_row.setSpacing(8)
        self.gguf_only = ToggleSwitch(True)
        self.gguf_only.setToolTip("Show only .gguf files (and mmproj projectors)")
        self.gguf_only.toggled.connect(lambda _checked: self._fill_files_table())
        pick_row.addWidget(self.gguf_only)
        gguf_label = QLabel("GGUF files only")
        gguf_label.setObjectName("Muted")
        pick_row.addWidget(gguf_label)
        self.selected_label = muted("Select a GGUF file to download.", small=True, wrap=True)
        pick_row.addWidget(self.selected_label, 1)
        self.download_btn = make_button("Download selected file…", variant="primary", icon_name="download")
        self.download_btn.clicked.connect(self._download_selected)
        self.download_btn.setEnabled(False)
        pick_row.addWidget(self.download_btn)
        rp.addLayout(pick_row)
        self.stack.addWidget(self.repo_page)
        self.stack.setCurrentWidget(self.search_page)

        # ---- queue card ------------------------------------------------------------
        self.queue_card = Card(
            "Download queue", "Downloads run in the background and resume with HTTP Range after pause or restart.",
            "download", margins=(18, 16, 18, 16), spacing=10,
        )
        self.queue_pill = Pill("Idle", "neutral")
        self.queue_card.add_action(self.queue_pill)
        root.addWidget(self.queue_card, 1)

        folder_row = QHBoxLayout()
        folder_row.setSpacing(8)
        folder_row.addWidget(muted("Save to", small=True))
        self.folder_label = QLabel("")
        self.folder_label.setObjectName("Mono")
        self.folder_label.setStyleSheet(f"color: {active_palette().text2};")
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.folder_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        folder_row.addWidget(self.folder_label, 1)
        choose_btn = make_button("Change folder…", variant="secondary", small=True, icon_name="folder")
        choose_btn.clicked.connect(self._choose_folder)
        folder_row.addWidget(choose_btn)
        open_folder_btn = make_button("Open folder", variant="ghost", small=True, icon_name="folder-open")
        open_folder_btn.clicked.connect(self._open_download_folder)
        folder_row.addWidget(open_folder_btn)
        self.queue_card.body.addLayout(folder_row)

        self.queue_scroll = QScrollArea()
        self.queue_scroll.setWidgetResizable(True)
        self.queue_scroll.setFrameShape(QFrame.NoFrame)
        self.queue_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.queue_scroll.setMinimumHeight(120)
        self.queue_host = QWidget()
        self.queue_layout = QVBoxLayout(self.queue_host)
        self.queue_layout.setContentsMargins(0, 0, 4, 0)
        self.queue_layout.setSpacing(8)
        self.queue_layout.addStretch(1)
        self.queue_scroll.setWidget(self.queue_host)
        self.queue_card.body.addWidget(self.queue_scroll, 1)
        self.queue_empty = muted(
            "No downloads yet. Search above or paste a repository link, then choose a GGUF file to download.",
            wrap=True,
        )
        self.queue_card.body.addWidget(self.queue_empty)

        # ---- wiring -----------------------------------------------------------------
        ctx.downloads.progress.connect(self._on_progress)
        ctx.downloads.status_changed.connect(self._on_status)
        ctx.downloads.verified.connect(self._on_verified)
        ctx.settings_changed.connect(lambda _s: self._refresh_folder())
        ctx.library_changed.connect(lambda _s: None)

        self._refresh_folder()
        self._refresh_token_pill()
        self._rebuild_rows()

    # ------------------------------------------------------------------ public refresh

    def on_show(self) -> None:
        self._refresh_folder()
        self._refresh_token_pill()
        self._rebuild_rows()
        self.search_edit.setFocus()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        p = active_palette()
        self.folder_label.setStyleSheet(f"color: {p.text2}; font-family: 'Cascadia Mono','Consolas',monospace; font-size: 8.8pt;")
        self._rebuild_rows()

    def _refresh_token_pill(self) -> None:
        if self.ctx.has_hf_token():
            self.token_pill.set("Token saved", "success")
        else:
            self.token_pill.set("No token", "neutral")

    def _refresh_folder(self) -> None:
        directory = self.ctx.settings.models.download_directory
        self.folder_label.setText(directory)
        self.folder_label.setToolTip(directory)
        self._last_dir = directory

    def _choose_folder(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        current = self.ctx.settings.models.download_directory
        start = current if Path(current).is_dir() else str(Path.home())
        directory = QFileDialog.getExistingDirectory(self, "Choose download folder", start)
        if not directory:
            return
        ok, error = self.ctx.update_settings(lambda s: setattr(s.models, "download_directory", directory))
        if not ok:
            self.ctx.notify(f"Could not change download folder: {error}", "error")
            return
        self._refresh_folder()
        self.ctx.notify("Download folder updated.", "success")

    def _open_download_folder(self) -> None:
        path = Path(self.ctx.settings.models.download_directory)
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.ctx.notify(f"Could not create the download folder: {exc}", "error")
            return
        open_path(str(path))

    # ------------------------------------------------------------------ search / browse

    def _use_suggestion(self, term: str) -> None:
        self.search_edit.setText(term)
        self._search()

    def _set_busy(self, busy: bool) -> None:
        self.search_btn.setEnabled(not busy)
        self.browse_btn.setEnabled(not busy)

    def _show_error(self, message: str) -> None:
        self.banner.set_message(message, "error")
        self.banner.show()

    def _clear_error(self) -> None:
        self.banner.clear()

    def _search(self) -> None:
        query = self.search_edit.text().strip()
        if not query:
            self._clear_error()
            self.stack.setCurrentWidget(self.search_page)
            self.results_table.hide()
            self.search_prompt.setText(
                "Type a model name such as “Qwen2.5 1.5B GGUF” and press Search, or paste a repository URL below."
            )
            self.search_prompt.show()
            self.search_edit.setFocus()
            return
        self._search_seq += 1
        seq = self._search_seq
        self._clear_error()
        self.loading_label.setText(f"Searching Hugging Face for “{elide(query, 48)}”…")
        self.stack.setCurrentWidget(self.loading_page)
        self._set_busy(True)

        def work() -> list[HFModelSummary]:
            return self.ctx.hf.search_models(query, 20)

        def done(results: Any) -> None:
            if seq != self._search_seq:
                return
            self._set_busy(False)
            self._search_results = list(results)
            self._fill_results_table()
            self.stack.setCurrentWidget(self.search_page)

        def failed(message: str, detail: str) -> None:
            if seq != self._search_seq:
                return
            self._set_busy(False)
            self.stack.setCurrentWidget(self.search_page)
            self.results_table.hide()
            self.search_prompt.setText("The search could not be completed.")
            self.search_prompt.show()
            self._show_error(message)

        self.ctx.tasks.run(work, on_success=done, on_error=failed)

    def _fill_results_table(self) -> None:
        table = self.results_table
        table.setRowCount(0)
        results = self._search_results
        if not results:
            table.hide()
            self.search_prompt.setText(
                "No GGUF repositories matched that search. Try a shorter model name, or paste a repository URL below."
            )
            self.search_prompt.show()
            return
        self.search_prompt.hide()
        table.show()
        table.setRowCount(len(results))
        for row, item in enumerate(results):
            name = QTableWidgetItem(item.id)
            markers = []
            if item.gated:
                markers.append("gated")
            if item.private:
                markers.append("private")
            name.setText(item.id + (f"  ({', '.join(markers)})" if markers else ""))
            name.setToolTip(f"Open {item.id} and list its files")
            name.setData(Qt.UserRole, item.id)
            table.setItem(row, 0, name)
            for col, text in (
                (1, f"{item.downloads:,}"),
                (2, f"{item.likes:,}"),
                (3, item.last_modified[:10] if item.last_modified else "—"),
            ):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter if col in (1, 2) else Qt.AlignLeft | Qt.AlignVCenter)
                table.setItem(row, col, cell)

    def _result_clicked(self, row: int, _column: int) -> None:
        if 0 <= row < len(self._search_results):
            item = self._search_results[row]
            self.repo_edit.setText(item.id)
            self._browse_repo()

    def _back_to_search(self) -> None:
        self._repo_seq += 1
        self._repo = None
        self._selected_file = None
        self.gguf_only.setChecked(True)
        self.stack.setCurrentWidget(self.search_page)
        if self._search_results:
            self.results_table.show()
            self.search_prompt.hide()
        else:
            self.results_table.hide()
            self.search_prompt.show()

    def _browse_repo(self, *_args: Any) -> None:
        raw = self.repo_edit.text().strip() or self.search_edit.text().strip()
        if not raw:
            self._show_error("Paste a Hugging Face repository URL or an owner/model ID first.")
            self.repo_edit.setFocus()
            return
        try:
            parsed = parse_repo_input(raw)
        except HuggingFaceError as exc:
            self._show_error(str(exc))
            return
        self._clear_error()
        self._repo_seq += 1
        seq = self._repo_seq
        self.loading_label.setText(f"Reading files in {parsed.repo_id}…")
        self.stack.setCurrentWidget(self.loading_page)
        self._set_busy(True)

        def work() -> HFRepoInfo:
            return self.ctx.hf.get_repo(parsed.repo_id)

        def done(info: Any) -> None:
            if seq != self._repo_seq:
                return
            self._set_busy(False)
            assert isinstance(info, HFRepoInfo)
            self._repo = info
            self._repo_files = list(info.files)
            self.gguf_only.blockSignals(True)
            self.gguf_only.setChecked(True)
            self.gguf_only.blockSignals(False)
            self._show_repo(parsed.filename)

        def failed(message: str, detail: str) -> None:
            if seq != self._repo_seq:
                return
            self._set_busy(False)
            self._show_error(message)
            self._back_to_search()
            self._show_error(message)

        self.ctx.tasks.run(work, on_success=done, on_error=failed)

    def _show_repo(self, preselect_filename: str | None = None) -> None:
        repo = self._repo
        if repo is None:
            return
        self.stack.setCurrentWidget(self.repo_page)
        self.repo_title.setText(repo.id)
        self.repo_title.setToolTip(repo.id)
        parts = [repo.author or repo.id.split("/", 1)[0]]
        if repo.downloads:
            parts.append(f"{repo.downloads:,} downloads")
        if repo.likes:
            parts.append(f"{repo.likes:,} likes")
        if repo.last_modified:
            parts.append(f"updated {repo.last_modified[:10]}")
        parts.append(f"{len(repo.gguf_files)} GGUF file(s)")
        self.repo_meta.setText(" · ".join(parts))
        self.repo_gated_pill.setVisible(repo.gated)
        self.repo_private_pill.setVisible(repo.private)
        self._selected_file = None
        self._fill_files_table(preselect_filename)

    def _visible_files(self) -> list[HFFile]:
        files = self._repo_files
        if self.gguf_only.isChecked():
            files = [f for f in files if f.is_gguf]
        return files

    def _fill_files_table(self, preselect_filename: str | None = None) -> None:
        repo = self._repo
        if repo is None:
            return
        table = self.files_table
        visible = self._visible_files()
        table.blockSignals(True)
        table.setRowCount(0)
        table.setRowCount(len(visible))
        select_row: int | None = None
        for row, f in enumerate(visible):
            kind = "mmproj (projector)" if f.is_mmproj else ("GGUF" if f.is_gguf else "other")
            name = QTableWidgetItem(f.filename)
            name.setToolTip(f.filename)
            name.setData(Qt.UserRole, row)
            table.setItem(row, 0, name)
            quant = QTableWidgetItem(f.quant or ("—" if f.is_gguf else ""))
            table.setItem(row, 1, quant)
            size = QTableWidgetItem(human_bytes(f.size) if f.size else "—")
            size.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(row, 2, size)
            kind_item = QTableWidgetItem(kind)
            table.setItem(row, 3, kind_item)
            if preselect_filename and f.filename == preselect_filename:
                select_row = row
        table.blockSignals(False)
        if visible:
            if select_row is None:
                select_row = next((i for i, f in enumerate(visible) if f.is_gguf and not f.is_mmproj), 0)
            table.selectRow(select_row)
        self._file_selection_changed()

    def _file_selection_changed(self) -> None:
        visible = self._visible_files()
        rows = self.files_table.selectionModel().selectedRows() if self.files_table.selectionModel() else []
        row = rows[0].row() if rows else -1
        selected: HFFile | None = None
        if 0 <= row < len(visible):
            selected = visible[row]
        self._selected_file = selected
        if selected is None:
            self.selected_label.setText("Select a GGUF file to download.")
            self.download_btn.setEnabled(False)
            self.download_btn.setToolTip("")
            return
        size_text = human_bytes(selected.size) if selected.size else "size unknown"
        if selected.is_gguf and not selected.is_mmproj:
            quant = selected.quant or "quant unknown"
            self.selected_label.setText(
                f"Selected: {selected.base_name} · {quant} · {size_text}"
                + (" · checksum published" if selected.sha256 else " · no checksum published")
            )
            self.download_btn.setEnabled(True)
            self.download_btn.setToolTip(f"Download {selected.base_name} ({size_text})")
        elif selected.is_mmproj:
            self.selected_label.setText(
                f"{selected.base_name} is a multimodal projector (mmproj), not a standalone model. "
                "This download queue only installs GGUF models."
            )
            self.download_btn.setEnabled(False)
            self.download_btn.setToolTip("mmproj files are not models.")
        else:
            self.selected_label.setText(f"{selected.base_name} is not a GGUF model file.")
            self.download_btn.setEnabled(False)
            self.download_btn.setToolTip("Only .gguf model files can be downloaded.")

    def _open_repo_page(self) -> None:
        repo = self._repo
        if repo is not None:
            QDesktopServices.openUrl(QUrl(f"https://huggingface.co/{repo.id}"))

    # ------------------------------------------------------------------ enqueue

    def _download_selected(self) -> None:
        repo = self._repo
        f = self._selected_file
        if repo is None or f is None:
            return
        if not f.is_gguf or f.is_mmproj:
            self._show_error("Only GGUF model files (not mmproj projectors) can be downloaded.")
            return
        if repo.gated and not self.ctx.has_hf_token():
            QMessageBox.warning(
                self, "Access token needed?",
                f"{repo.id} is gated on Hugging Face.\n\n"
                "You usually need to accept its license on huggingface.co and save a read token in "
                "Settings → General before the download will work. You can still try without one.",
            )
        download_dir = self.ctx.settings.models.download_directory
        dest = Path(download_dir) / repo.id / f.filename
        size_text = human_bytes(f.size) if f.size else "unknown size"
        details = [
            f"<b>File:</b> {f.filename}",
            f"<b>Repository:</b> {repo.id}",
            f"<b>Size:</b> {size_text}" + (f" · quantization {f.quant}" if f.quant else ""),
            f"<b>Save to:</b> {dest}",
        ]
        if f.sha256:
            details.append("<b>Integrity:</b> size and SHA-256 will be checked against Hugging Face metadata.")
        else:
            details.append("<b>Integrity:</b> Hugging Face published no SHA-256 for this file; only the size will be checked.")
        if repo.gated:
            details.append("<b>Access:</b> this repository is gated on Hugging Face.")
        try:
            free = shutil.disk_usage(download_dir if Path(download_dir).exists() else str(Path.home())).free
            if f.size and free < f.size + 64 * 1024 * 1024:
                details.append(
                    f"<b style='color:#F2707C'>Disk space warning:</b> only {human_bytes(free)} free at the destination; "
                    f"about {human_bytes(f.size + 64 * 1024 * 1024)} is needed."
                )
        except OSError:
            pass
        box = QMessageBox(self)
        box.setWindowTitle("Confirm download")
        box.setIcon(QMessageBox.Question)
        box.setText("Download this model file to your computer?")
        box.setInformativeText("<br><br>".join(details) + "<br><br>You can pause or cancel from the download queue at any time.")
        box.setTextFormat(Qt.RichText)
        accept = box.addButton("Download", QMessageBox.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() is not accept:
            return
        url = self.ctx.hf.resolve_url(repo.id, f.filename)
        try:
            self.ctx.downloads.enqueue(
                repo_id=repo.id, filename=f.filename, url=url, size=f.size,
                sha256=f.sha256, dest_dir=download_dir,
            )
        except DownloadError as exc:
            self.ctx.notify(str(exc), "error")
            return
        except Exception as exc:
            self.ctx.notify(f"Could not queue download: {exc}", "error")
            return
        self.ctx.notify(f"Queued {f.base_name}", "success")
        self._rebuild_rows()

    # ------------------------------------------------------------------ queue rows

    def _on_progress(self, download_id: str, progress: Any) -> None:
        row = self._rows.get(download_id)
        if row is not None and isinstance(progress, DownloadProgress):
            row.apply(progress)

    def _on_status(self, _download_id: str, _status: str) -> None:
        self._rebuild_rows()

    def _on_verified(self, _download_id: str, ok: bool, message: str) -> None:
        self.ctx.notify(message, "success" if ok else "error")

    def _rebuild_rows(self) -> None:
        # Remove old widgets completely before adding fresh state-dependent buttons.
        while self.queue_layout.count():
            item = self.queue_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._rows = {}
        try:
            records = self.ctx.downloads.list()
        except Exception:
            records = []
        active = 0
        for record in records:
            progress = self.ctx.downloads.progress_for(record.id)
            status = progress.status if progress is not None else record.status
            if status in ("queued", "downloading", "verifying"):
                active += 1
            row = DownloadRow(self.ctx, record, progress)
            self._rows[record.id] = row
            self.queue_layout.addWidget(row)
        self.queue_layout.addStretch(1)
        self.queue_empty.setVisible(not records)
        self.queue_scroll.setVisible(bool(records))
        if active:
            self.queue_pill.set(f"{active} active", "accent")
        elif records:
            self.queue_pill.set(f"{len(records)} item(s)", "neutral")
        else:
            self.queue_pill.set("Idle", "neutral")
