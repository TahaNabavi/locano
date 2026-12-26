"""Models page: the GGUF library browser and the download workspace."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QScrollArea, QSizePolicy, QStackedWidget, QTabBar, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...services.models import LibrarySnapshot, ModelEntry, ValidationResult
from ...services.server import check_port_available
from ..dialogs import FoldersDialog
from ..icons import icon
from ..theme import active_palette
from ..widgets import (
    Banner, Card, EmptyState, IconBadge, LoadingBar, LoadingState, PageHeader, Pill, SearchField,
    caption, clear_layout, elide, fmt_ago, fmt_datetime, human_bytes, make_button, muted,
    refresh_icons, repolish, set_combo_data, vline,
)
from .common import fmt_num, safe_load_model
from .downloads import DownloadsView

_GB = 1024 ** 3
_SIZE_FILTERS: list[tuple[str, Callable[[int], bool]]] = [
    ("Any size", lambda s: True),
    ("Under 1 GB", lambda s: s < _GB),
    ("1 – 4 GB", lambda s: _GB <= s < 4 * _GB),
    ("4 – 8 GB", lambda s: 4 * _GB <= s < 8 * _GB),
    ("8 – 16 GB", lambda s: 8 * _GB <= s < 16 * _GB),
    ("Over 16 GB", lambda s: s >= 16 * _GB),
]


class ModelsPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._selected_key: str | None = None
        self._visible_entries: list[ModelEntry] = []
        self._scanning = False
        self._scan_error = ""
        self._validate_seq = 0
        self._validate_pending = ""
        self._validation_message: tuple[bool, str] | None = None
        self._validation_for = ""
        self._rebuilding_filters = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        self.header = PageHeader("Models", "Scanning your model folders…")
        self.folders_btn = make_button("Folders", variant="secondary", icon_name="folder", tooltip="Add or remove scanned model folders")
        self.folders_btn.clicked.connect(self._open_folders)
        self.refresh_btn = make_button("Refresh", variant="primary", icon_name="refresh", tooltip="Rescan all folders for GGUF files")
        self.refresh_btn.clicked.connect(self._refresh)
        self.header.add_action(self.folders_btn)
        self.header.add_action(self.refresh_btn)
        root.addWidget(self.header)

        self.alerts = QVBoxLayout()
        self.alerts.setContentsMargins(0, 0, 0, 0)
        self.alerts.setSpacing(6)
        root.addLayout(self.alerts)

        # tabs
        tab_row = QHBoxLayout()
        tab_row.setContentsMargins(0, 0, 0, 0)
        tab_row.setSpacing(8)
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.tabs.addTab("Model library")
        self.tabs.addTab("Download models")
        self.tabs.setFocusPolicy(Qt.StrongFocus)
        self.tabs.currentChanged.connect(self._tab_changed)
        tab_row.addWidget(self.tabs)
        self.scan_label = muted("", small=True)
        tab_row.addWidget(self.scan_label, 1, Qt.AlignRight | Qt.AlignVCenter)
        root.addLayout(tab_row)

        self.loading_bar = LoadingBar()
        root.addWidget(self.loading_bar)

        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)

        # ---- library page ----------------------------------------------------------
        library = QWidget()
        lib_layout = QVBoxLayout(library)
        lib_layout.setContentsMargins(0, 4, 0, 0)
        lib_layout.setSpacing(12)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.search = SearchField("Search by name, architecture, quantization or folder")
        self.search.textChanged.connect(self._apply_filters)
        toolbar.addWidget(self.search, 1)
        self.clear_filters_btn = make_button("Clear", variant="ghost", small=True, tooltip="Reset search, filters and sorting")
        self.clear_filters_btn.clicked.connect(self._clear_filters)
        toolbar.addWidget(self.clear_filters_btn)
        lib_layout.addLayout(toolbar)

        # Second row: filter chips/combos (wraps at narrow widths)
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.size_combo = QComboBox()
        self.size_combo.setMinimumWidth(100)
        for label, _fn in _SIZE_FILTERS:
            self.size_combo.addItem(label)
        self.size_combo.setToolTip("Filter by file size")
        filter_row.addWidget(self.size_combo)
        self.arch_combo = QComboBox()
        self.arch_combo.setMinimumWidth(90)
        self.arch_combo.setToolTip("Filter by model architecture")
        filter_row.addWidget(self.arch_combo)
        self.quant_combo = QComboBox()
        self.quant_combo.setMinimumWidth(90)
        self.quant_combo.setToolTip("Filter by quantization")
        filter_row.addWidget(self.quant_combo)
        self.status_combo = QComboBox()
        self.status_combo.setMinimumWidth(96)
        for label in ("Any status", "Loadable", "Loaded", "Recent", "Duplicate", "Invalid", "Missing"):
            self.status_combo.addItem(label)
        self.status_combo.setToolTip("Filter by status")
        filter_row.addWidget(self.status_combo)
        self.sort_combo = QComboBox()
        self.sort_combo.setMinimumWidth(120)
        for label in (
            "Name (A–Z)", "Name (Z–A)", "Size (largest first)", "Size (smallest first)",
            "Recently used", "Context length", "Quantization",
        ):
            self.sort_combo.addItem(label)
        self.sort_combo.setToolTip("Sort models")
        filter_row.addWidget(self.sort_combo)
        filter_row.addStretch(1)
        lib_layout.addLayout(filter_row)

        for combo in (self.size_combo, self.arch_combo, self.quant_combo, self.status_combo, self.sort_combo):
            combo.currentIndexChanged.connect(self._apply_filters)
        lib_layout.addLayout(toolbar)

        body = QHBoxLayout()
        body.setSpacing(14)
        lib_layout.addLayout(body, 1)

        # left: table / empty state
        self.list_stack = QStackedWidget()
        body.addWidget(self.list_stack, 3)

        table_host = QFrame()
        table_host.setObjectName("Card")
        th = QVBoxLayout(table_host)
        th.setContentsMargins(8, 8, 8, 8)
        th.setSpacing(0)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Model", "Quant", "Size", "Context", "Architecture", "Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setFocusPolicy(Qt.StrongFocus)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setIconSize(QSize(16, 16))
        thd = self.table.horizontalHeader()
        thd.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2, 3, 4, 5):
            thd.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        thd.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        th.addWidget(self.table)
        self.list_stack.addWidget(table_host)

        loading_host = QFrame()
        loading_host.setObjectName("Card")
        lh = QVBoxLayout(loading_host)
        lh.setContentsMargins(12, 12, 12, 12)
        lh.setSpacing(8)
        self.library_loading = LoadingState(
            "Scanning model folders",
            "Looking for .gguf files — layouts fill in as real results arrive.",
            mode="skeleton", rows=5,
        )
        lh.addWidget(self.library_loading)
        lh.addStretch(1)
        self.list_stack.addWidget(loading_host)

        self.empty = EmptyState(
            "layers",
            "No models yet",
            "Add a folder containing GGUF files, or download a model from Hugging Face.",
            "Add model folder",
        )
        self.empty.action_clicked.connect(self._empty_action)
        self.list_stack.addWidget(self.empty)

        # right: details panel
        self.details_card = QFrame()
        self.details_card.setObjectName("Card")
        self.details_card.setMinimumWidth(260)
        dc = QVBoxLayout(self.details_card)
        dc.setContentsMargins(0, 0, 0, 0)
        dc.setSpacing(0)
        self.details_scroll = QScrollArea()
        self.details_scroll.setWidgetResizable(True)
        self.details_scroll.setFrameShape(QFrame.NoFrame)
        self.details_scroll.setObjectName("PlainScroll")
        self.details_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.details_host = QWidget()
        self.details_body = QVBoxLayout(self.details_host)
        self.details_body.setContentsMargins(14, 12, 14, 14)
        self.details_body.setSpacing(10)
        self.details_scroll.setWidget(self.details_host)
        dc.addWidget(self.details_scroll)
        body.addWidget(self.details_card, 2)

        self.pages.addWidget(library)

        # ---- downloads page --------------------------------------------------------
        self.downloads = DownloadsView(ctx)
        self.pages.addWidget(self.downloads)

        # ---- wiring -----------------------------------------------------------------
        ctx.library_scan_started.connect(self._on_scan_started)
        ctx.library_scan_progress.connect(self._on_scan_progress)
        ctx.library_scan_finished.connect(self._on_scan_finished)
        ctx.library_scan_failed.connect(self._on_scan_failed)
        ctx.library_changed.connect(self._on_library_changed)
        ctx.model_loaded.connect(self._on_model_state)
        ctx.model_unloaded.connect(self._on_model_state)
        ctx.server.state_changed.connect(lambda _s: self._on_model_state())
        ctx.settings_changed.connect(lambda _s: self._on_settings_changed())
        ctx.backend_checking_changed.connect(lambda _b: self._render_details())
        ctx.backend_status_changed.connect(lambda _c: self._render_details())

        self._reload_filters()
        self._render_details()
        self._update_header()
        self._update_alerts()

    # ------------------------------------------------------------------ navigation / theme

    def on_show(self, payload: Any = None) -> None:
        if payload == "downloads":
            self.tabs.setCurrentIndex(1)
        elif payload == "library":
            self.tabs.setCurrentIndex(0)
        if self.tabs.currentIndex() == 1:
            self.downloads.on_show()
        self._update_header()
        self._update_alerts()
        self._render_details()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        self.downloads.on_theme_changed()
        self._fill_table()
        self._render_details()

    def _tab_changed(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        self.scan_label.setVisible(index == 0)
        if index == 1:
            self.downloads.on_show()

    # ------------------------------------------------------------------ folders / scan

    def _open_folders(self) -> None:
        dialog = FoldersDialog(self.ctx, self)
        dialog.exec()
        dialog.deleteLater()
        self._update_alerts()
        self._update_header()

    def _refresh(self) -> None:
        if self._scanning:
            return
        self._scan_error = ""
        self.ctx.scan_library()

    def _empty_action(self) -> None:
        # When filters hide everything, the action clears filters; otherwise manage folders.
        if self.ctx.snapshot.models or self.ctx.snapshot.missing:
            self._clear_filters()
        else:
            self._open_folders()

    def _on_scan_started(self) -> None:
        self._scanning = True
        self._scan_error = ""
        self.loading_bar.show()
        self.scan_label.setText("Scanning folders for GGUF files…")
        self.refresh_btn.setEnabled(False)
        self.refresh_btn.setText("Scanning…")
        self._update_header()
        self._update_empty_state()
        self._render_details()

    def _on_scan_progress(self, message: str) -> None:
        self.scan_label.setText(message)
        self.library_loading.set_detail(message)

    def _on_scan_finished(self) -> None:
        self._scanning = False
        self.loading_bar.hide()
        self.refresh_btn.setEnabled(True)
        self.refresh_btn.setText("Refresh")
        snap = self.ctx.snapshot
        if not self._scan_error:
            self.scan_label.setText(
                f"Last scan {fmt_ago(snap.scanned_at)} · {len(snap.models)} file(s) in {snap.duration_s:.2f}s"
                if snap.scanned_at else ""
            )
        self._update_header()
        self._update_alerts()
        self._update_empty_state()
        self._render_details()

    def _on_scan_failed(self, message: str) -> None:
        self._scanning = False
        self._scan_error = message
        self.loading_bar.hide()
        self.refresh_btn.setEnabled(True)
        self.refresh_btn.setText("Refresh")
        self.scan_label.setText("Scan failed")
        self._update_alerts()
        self._update_header()
        self._update_empty_state()
        self._render_details()

    def _on_library_changed(self, _snapshot: Any) -> None:
        self._reload_filters()
        self._update_header()
        self._update_alerts()
        self._update_empty_state()
        self._render_details()

    def _on_model_state(self, *_args: Any) -> None:
        self._fill_table()
        self._render_details()

    def _on_settings_changed(self) -> None:
        self._update_header()
        self._render_details()

    def _update_header(self) -> None:
        snap = self.ctx.snapshot
        if self._scanning:
            self.header.set_subtitle("Scanning your model folders for .gguf files…")
        elif self._scan_error:
            self.header.set_subtitle("The last scan failed. See the message below.")
        elif not snap.scanned_at:
            self.header.set_subtitle("No scan has run yet. Add a folder containing GGUF models.")
        elif not snap.models and not snap.missing:
            self.header.set_subtitle(
                "No GGUF models found yet. Add a folder with .gguf files or download one from Hugging Face."
            )
        else:
            parts = [
                f"{len(snap.models)} model file(s)",
                f"{snap.loadable_count} loadable",
                f"{human_bytes(snap.total_size)} on disk",
                f"scanned {fmt_ago(snap.scanned_at)}",
            ]
            if snap.missing:
                parts.append(f"{len(snap.missing)} missing")
            if snap.duplicate_groups:
                parts.append(f"{snap.duplicate_groups} duplicate group(s)")
            self.header.set_subtitle(" · ".join(parts))

    # ------------------------------------------------------------------ alerts

    def _update_alerts(self) -> None:
        clear_layout(self.alerts)
        snap = self.ctx.snapshot
        if self._scan_error:
            banner = Banner(f"Library scan failed: {self._scan_error}", "error")
            banner.set_action("Try again", self._refresh)
            self.alerts.addWidget(banner)
        if snap.missing_dirs:
            names = ", ".join(elide(d, 54) for d in snap.missing_dirs[:3])
            more = f" (+{len(snap.missing_dirs) - 3} more)" if len(snap.missing_dirs) > 3 else ""
            banner = Banner(f"Configured model folder(s) not found: {names}{more}. Remove or reconnect them in Folders.", "warning")
            banner.set_action("Manage folders", self._open_folders)
            self.alerts.addWidget(banner)
        if snap.inaccessible:
            names = "; ".join(elide(d, 70) for d in snap.inaccessible[:2])
            more = f" (+{len(snap.inaccessible) - 2} more)" if len(snap.inaccessible) > 2 else ""
            banner = Banner(f"Some folders or files could not be read: {names}{more}", "warning")
            self.alerts.addWidget(banner)
        if snap.duplicate_groups:
            banner = Banner(
                f"{snap.duplicate_groups} duplicate group(s) detected by file fingerprint. "
                "Nothing is deleted automatically; duplicate copies are flagged in the table.",
                "info",
            )
            self.alerts.addWidget(banner)
        for warning in getattr(self.ctx.store, "load_warnings", [])[:1]:
            banner = Banner(warning, "warning")
            self.alerts.addWidget(banner)
        if self.ctx.backend_checking:
            self.alerts.addWidget(Banner("Validating llama-server executable…", "info"))

    # ------------------------------------------------------------------ filters

    def _reload_filters(self) -> None:
        self._rebuilding_filters = True
        try:
            archs = sorted({(e.arch_label or e.arch or "Unknown") for e in self._all_entries()}, key=str.lower)
            quants = sorted({(e.quant or "Unknown") for e in self._all_entries()}, key=str.lower)
            for combo, values, first in (
                (self.arch_combo, archs, "Any architecture"),
                (self.quant_combo, quants, "Any quant"),
            ):
                current = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                combo.addItem(first)
                combo.addItems(values)
                idx = combo.findText(current)
                combo.setCurrentIndex(idx if idx >= 0 else 0)
                combo.blockSignals(False)
        finally:
            self._rebuilding_filters = False
        self._apply_filters()

    def _clear_filters(self) -> None:
        self._rebuilding_filters = True
        try:
            self.search.blockSignals(True)
            self.search.clear()
            self.search.blockSignals(False)
            for combo in (self.size_combo, self.arch_combo, self.quant_combo, self.status_combo, self.sort_combo):
                combo.blockSignals(True)
                combo.setCurrentIndex(0)
                combo.blockSignals(False)
        finally:
            self._rebuilding_filters = False
        self._apply_filters()

    def _all_entries(self) -> list[ModelEntry]:
        snap = self.ctx.snapshot
        return list(snap.models) + list(snap.missing)

    def _entry_status(self, entry: ModelEntry, loaded_keys: set[str], starting_keys: set[str]) -> tuple[str, str, str]:
        """(status text, tone, icon name)."""
        if entry.missing:
            return "Missing", "warning", "warning"
        if entry.parse_error or not entry.valid:
            return "Invalid", "danger", "warning"
        if entry.path_key in loaded_keys:
            return "Loaded", "success", "layers"
        if entry.path_key in starting_keys:
            return "Loading…", "warning", "refresh"
        if entry.is_split_continuation:
            return "Shard", "neutral", "layers"
        if entry.is_duplicate:
            return "Duplicate", "warning", "copy"
        if entry.last_loaded_at:
            return "Recent", "accent", "clock"
        return "Ready", "neutral", "file"

    def _apply_filters(self, *_args: Any) -> None:
        if self._rebuilding_filters:
            return
        entries = self._all_entries()
        term = self.search.text().strip().lower()
        size_fn = _SIZE_FILTERS[max(0, self.size_combo.currentIndex())][1]
        arch = self.arch_combo.currentText()
        quant = self.quant_combo.currentText()
        status = self.status_combo.currentText()
        sort_idx = self.sort_combo.currentIndex()
        loaded_keys = {self.ctx.loaded_entry.path_key} if self.ctx.loaded_entry is not None else set()
        starting_keys: set[str] = set()
        if self.ctx.server.state in ("starting", "stopping"):
            if self.ctx.pending_load is not None:
                starting_keys.add(self.ctx.pending_load.path_key)
            elif self.ctx.loaded_entry is not None:
                starting_keys.add(self.ctx.loaded_entry.path_key)

        def keep(entry: ModelEntry) -> bool:
            if term:
                haystack = " ".join((entry.name, entry.display_name, entry.arch, entry.arch_label, entry.quant, entry.dir, entry.path)).lower()
                if term not in haystack:
                    return False
            if not size_fn(entry.size):
                return False
            if arch != "Any architecture" and (entry.arch_label or entry.arch or "Unknown") != arch:
                return False
            if quant != "Any quant" and (entry.quant or "Unknown") != quant:
                return False
            if status != "Any status":
                if status == "Loadable" and not entry.is_loadable:
                    return False
                if status == "Loaded" and entry.path_key not in loaded_keys:
                    return False
                if status == "Recent" and not entry.last_loaded_at:
                    return False
                if status == "Duplicate" and not entry.is_duplicate:
                    return False
                if status == "Invalid" and (entry.missing or entry.valid):
                    return False
                if status == "Missing" and not entry.missing:
                    return False
            return True

        filtered = [e for e in entries if keep(e)]
        if sort_idx == 0:
            filtered.sort(key=lambda e: e.display_name.lower())
        elif sort_idx == 1:
            filtered.sort(key=lambda e: e.display_name.lower(), reverse=True)
        elif sort_idx == 2:
            filtered.sort(key=lambda e: e.size, reverse=True)
        elif sort_idx == 3:
            filtered.sort(key=lambda e: e.size)
        elif sort_idx == 4:
            filtered.sort(key=lambda e: (e.last_loaded_at is None, -(e.last_loaded_at or 0.0), e.display_name.lower()))
        elif sort_idx == 5:
            filtered.sort(key=lambda e: (-(e.context_length or 0), e.display_name.lower()))
        elif sort_idx == 6:
            filtered.sort(key=lambda e: ((e.quant or "zzz").lower(), e.display_name.lower()))
        self._visible_entries = filtered
        self._fill_table()
        self._update_empty_state()

    def _fill_table(self) -> None:
        table = self.table
        entries = self._visible_entries
        loaded_keys = {self.ctx.loaded_entry.path_key} if self.ctx.loaded_entry is not None else set()
        starting_keys: set[str] = set()
        if self.ctx.server.state in ("starting", "stopping"):
            if self.ctx.pending_load is not None:
                starting_keys.add(self.ctx.pending_load.path_key)
            elif self.ctx.loaded_entry is not None:
                starting_keys.add(self.ctx.loaded_entry.path_key)
        p = active_palette()
        if self._selected_key and not any(e.path_key == self._selected_key for e in entries):
            # Keep a selection when the item still exists in the wider library.
            if self.ctx.find_entry(self._selected_key) is None:
                self._selected_key = None
        table.blockSignals(True)
        table.setRowCount(0)
        table.setRowCount(len(entries))
        select_row = -1
        for row, entry in enumerate(entries):
            status_text, tone, icon_name = self._entry_status(entry, loaded_keys, starting_keys)
            color = {
                "success": p.success, "warning": p.warning, "danger": p.danger,
                "accent": p.accent_hover, "neutral": p.text2,
            }.get(tone, p.text2)
            name_item = QTableWidgetItem(icon(icon_name, color, 16), entry.display_name)
            name_item.setToolTip(f"{entry.name}\n{entry.path}")
            name_item.setData(Qt.UserRole, entry.path_key)
            table.setItem(row, 0, name_item)
            quant = QTableWidgetItem(entry.quant or "—")
            if entry.quant and entry.quant_source == "filename":
                quant.setToolTip("Detected from the filename, not the GGUF metadata")
            table.setItem(row, 1, quant)
            size = QTableWidgetItem(entry.size_text)
            size.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(row, 2, size)
            ctx_text = f"{entry.context_length:,}" if entry.context_length else ("—" if not entry.missing else "—")
            ctx_item = QTableWidgetItem(ctx_text)
            ctx_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(row, 3, ctx_item)
            arch = QTableWidgetItem(entry.arch_label or entry.arch or "—")
            table.setItem(row, 4, arch)
            status_item = QTableWidgetItem(status_text)
            table.setItem(row, 5, status_item)
            if self._selected_key == entry.path_key:
                select_row = row
        table.blockSignals(False)
        if select_row < 0 and entries:
            if self.ctx.loaded_entry is not None:
                select_row = next((i for i, e in enumerate(entries) if e.path_key == self.ctx.loaded_entry.path_key), -1)  # type: ignore[union-attr]
            if select_row < 0:
                select_row = 0
        if 0 <= select_row < len(entries):
            table.selectRow(select_row)
            self._selected_key = entries[select_row].path_key
        else:
            self._selected_key = None
            table.clearSelection()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if hasattr(self, "details_scroll"):
            self.details_scroll.verticalScrollBar().setValue(0)

    def _update_empty_state(self) -> None:
        entries = self._visible_entries
        if entries:
            self.list_stack.setCurrentIndex(0)
            return
        all_entries = self._all_entries()
        snap = self.ctx.snapshot
        if self._scanning and not all_entries:
            self.list_stack.setCurrentIndex(1)
            return
        self.list_stack.setCurrentIndex(2)
        if all_entries:
            self.empty.title_label.setText("No models match these filters")
            self.empty.text_label.setText("Adjust the search or filter options to see more of your library.")
            self.empty.set_action("Clear filters", self._clear_filters)
        elif not self.ctx.settings.models.directories:
            self.empty.title_label.setText("No model folders yet")
            self.empty.text_label.setText("Add a folder containing GGUF files, or download a model from Hugging Face.")
            self.empty.set_action("Add model folder", self._open_folders)
        else:
            dirs = ", ".join(elide(d, 42) for d in self.ctx.settings.models.directories[:3])
            self.empty.title_label.setText("No GGUF models found")
            self.empty.text_label.setText(
                f"Nothing was found in: {dirs}. Put .gguf files there, add another folder, or download a model "
                "from the Download models tab."
            )
            self.empty.set_action("Add another folder", self._open_folders)

    # ------------------------------------------------------------------ selection / details

    def _selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            if not self._visible_entries:
                self._selected_key = None
                self._render_details()
            return
        row = rows[0].row()
        if 0 <= row < len(self._visible_entries):
            key = self._visible_entries[row].path_key
            if key != self._selected_key:
                self._selected_key = key
                self._validation_message = None
                self._validation_for = ""
                self._render_details()
                self.details_scroll.verticalScrollBar().setValue(0)

    def _selected_entry(self) -> ModelEntry | None:
        if not self._selected_key:
            return None
        entry = self.ctx.find_entry(self._selected_key)
        if entry is None:
            return None
        # Prefer catalogued duplicate paths from the current snapshot if the DB copy is stale.
        for candidate in self._all_entries():
            if candidate.path_key == entry.path_key:
                return candidate
        return entry

    def _render_details(self) -> None:
        if not hasattr(self, "details_body"):
            return
        body = self.details_body
        clear_layout(body)
        entry = self._selected_entry()
        p = active_palette()
        if entry is None and self._scanning and not self._all_entries():
            body.addWidget(LoadingState(
                "Reading model metadata",
                "Details appear as soon as the library scan completes.",
                mode="skeleton", rows=6,
            ))
            body.addStretch(1)
            return
        if entry is None:
            icon_badge = IconBadge("layers", "neutral", 48, 24)
            body.addWidget(icon_badge, 0, Qt.AlignHCenter)
            title = QLabel("Select a model")
            title.setObjectName("EmptyTitle")
            title.setAlignment(Qt.AlignCenter)
            body.addWidget(title)
            hint = muted(
                "Choose a file on the left to inspect its GGUF metadata, validate it, see a VRAM estimate and load it.",
                wrap=True,
            )
            hint.setAlignment(Qt.AlignCenter)
            body.addWidget(hint)
            body.addStretch(1)
            return

        facts = self.ctx.server.facts
        loaded_keys = {self.ctx.loaded_entry.path_key} if self.ctx.loaded_entry is not None else set()
        starting = self.ctx.server.state in ("starting", "stopping")
        pending = self.ctx.pending_load if starting else None
        if pending is None and starting and self.ctx.loaded_entry is not None:
            pending = self.ctx.loaded_entry
        is_loaded = entry.path_key in loaded_keys and facts.state == "running"
        is_starting_this = pending is not None and pending.path_key == entry.path_key
        is_stopping_this = is_loaded and self.ctx.server.state == "stopping"
        status_text, tone, _icon = self._entry_status(
            entry, loaded_keys, {pending.path_key} if pending is not None else set()
        )

        # Port-occupation check: only relevant when we are not the ones using the port.
        port_in_use = False
        port_num = 0
        if not is_loaded and not starting and not is_stopping_this:
            rt = self.ctx.preview_runtime()
            port_free, _reason = check_port_available(rt.host, rt.port)
            port_in_use = not port_free
            port_num = int(rt.port)

        # ---- title block ----
        title = QLabel(entry.display_name)
        title.setObjectName("SectionTitle")
        title.setWordWrap(True)
        title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        body.addWidget(title)
        pill_row = QHBoxLayout()
        pill_row.setSpacing(6)
        pill_row.addWidget(Pill(status_text, tone))
        if entry.quant:
            pill_row.addWidget(Pill(entry.quant, "neutral"))
        if entry.context_length:
            pill_row.addWidget(Pill(f"{entry.context_length:,} ctx", "neutral"))
        if entry.is_split_continuation or (entry.split_count and entry.split_count > 1):
            shard_label = entry.shard_text or "Split model"
            pill_row.addWidget(Pill(shard_label, "neutral"))
        pill_row.addStretch(1)
        body.addLayout(pill_row)
        if entry.name != entry.display_name:
            file_label = QLabel(entry.name)
            file_label.setObjectName("MutedSmall")
            file_label.setWordWrap(True)
            file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            body.addWidget(file_label)

        path_label = QLabel(entry.path)
        path_label.setWordWrap(True)
        path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        path_label.setStyleSheet(
            f"color: {p.text2}; font-family: 'Cascadia Mono','Consolas',monospace; font-size: 8.3pt; "
            f"background: {p.bg}; border: 1px solid {p.border_soft}; border-radius: 3px; padding: 8px;"
        )
        body.addWidget(path_label)

        # ---- action buttons ----
        loadable = entry.is_loadable
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        if entry.missing:
            forget_btn = make_button("Remove from library", variant="secondary", icon_name="trash", tooltip="Forget this missing entry")
            forget_btn.clicked.connect(lambda: self._forget_missing(entry))
            btn_row.addWidget(forget_btn)
        elif is_loaded:
            chat_btn = make_button("Open chat", variant="primary", icon_name="chat")
            chat_btn.clicked.connect(lambda: self.ctx.navigate("chat"))
            btn_row.addWidget(chat_btn)
            unload_btn = make_button("Unload", variant="danger", icon_name="stop", tooltip="Stop the server and unload this model")
            unload_btn.setEnabled(not is_stopping_this)
            unload_btn.clicked.connect(self.ctx.unload_model)
            btn_row.addWidget(unload_btn)
        else:
            if is_starting_this:
                label_text = "Stopping…" if self.ctx.server.state == "stopping" else "Loading model…"
            elif starting:
                label_text = "Starting another model…"
            elif self.ctx.server.state == "running":
                label_text = "Switch to this model"
            else:
                label_text = "Load model"
            load_btn = make_button(label_text, variant="primary", icon_name="play" if not starting else "clock")
            load_btn.setEnabled(loadable and not starting)
            if not loadable:
                load_btn.setToolTip(
                    entry.parse_error or "This file cannot be loaded directly. Load the first shard of a split model instead."
                )
            load_btn.clicked.connect(lambda: self._load_entry(entry))
            btn_row.addWidget(load_btn)
            if port_in_use:
                kill_btn = make_button(
                    "Kill port",
                    variant="danger",
                    icon_name="stop",
                    small=True,
                    tooltip=f"Terminate the process using port {port_num} so this model can load.",
                )
                kill_btn.clicked.connect(self._kill_port)
                btn_row.addWidget(kill_btn)
        btn_row.addStretch(1)
        body.addLayout(btn_row)

        tool_row = QHBoxLayout()
        tool_row.setSpacing(4)
        validate_btn = make_button("Validate file", variant="ghost", icon_name="shield", small=True, tooltip="Re-read the GGUF header from disk and check split shards")
        validate_btn.setEnabled(not entry.missing and self._validate_pending != entry.path_key)
        validate_btn.clicked.connect(lambda: self._validate_entry(entry))
        tool_row.addWidget(validate_btn)
        folder_btn = make_button("Show folder", variant="ghost", icon_name="folder-open", small=True)
        folder_btn.setEnabled(Path(entry.dir).is_dir())
        folder_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(entry.dir)))
        tool_row.addWidget(folder_btn)
        copy_btn = make_button("Copy path", variant="ghost", icon_name="copy", small=True)
        copy_btn.clicked.connect(lambda: self._copy_path(entry.path))
        tool_row.addWidget(copy_btn)
        tool_row.addStretch(1)
        body.addLayout(tool_row)

        if self._validation_for == entry.path_key and self._validation_message is not None:
            ok, message = self._validation_message
            body.addWidget(Banner(message, "success" if ok else "error"))

        if entry.missing:
            body.addWidget(Banner(
                "This file was indexed earlier but is no longer present at its path. "
                "Reconnect the drive or folder, or remove the entry from the library.",
                "warning",
            ))
        if entry.parse_error:
            body.addWidget(Banner(f"GGUF metadata could not be read: {entry.parse_error}", "error"))
        elif not entry.valid and not entry.missing:
            body.addWidget(Banner("This file is not currently usable.", "error"))
        if entry.is_split_continuation:
            body.addWidget(Banner(
                f"This is {entry.shard_text.lower()}. Load the first shard — llama.cpp finds the remaining shards automatically.",
                "info",
            ))
        if entry.is_duplicate:
            dup_lines = "\n".join(entry.duplicate_paths[:4])
            body.addWidget(Banner(
                f"Duplicate: an identical copy (same file fingerprint) exists at:\n{dup_lines}",
                "warning",
            ))

        # ---- runtime recommendation ----
        if entry.parsed:
            self._build_recommendation(body, entry)
        elif not entry.missing:
            body.addWidget(Banner(
                "Runtime recommendations need readable GGUF metadata. This file only has filename hints.",
                "info",
            ))

        # ---- metadata ----
        if entry.parsed:
            body.addWidget(self._section_title("GGUF metadata"))
            grid_host = QWidget()
            grid = QGridLayout(grid_host)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(12)
            grid.setVerticalSpacing(6)
            rows: list[tuple[str, str]] = []
            if entry.arch_label or entry.arch:
                rows.append(("Architecture", f"{entry.arch_label or entry.arch}" + (f"  ({entry.arch})" if entry.arch and entry.arch != entry.arch_label else "")))
            if entry.params_label:
                rows.append(("Parameters", entry.params_label))
            if entry.tensor_params:
                rows.append(("Tensor parameter count", f"{entry.tensor_params:,}"))
            if entry.quant:
                source_note = " (from filename)" if entry.quant_source == "filename" else " (from metadata)"
                rows.append(("Quantization", entry.quant + source_note))
            if entry.context_length:
                rows.append(("Training context", f"{entry.context_length:,} tokens"))
            if entry.embedding_length:
                rows.append(("Embedding length", f"{entry.embedding_length:,}"))
            if entry.block_count:
                rows.append(("Transformer layers", f"{entry.block_count}"))
            kv_text = ", ".join(str(x) for x in entry.head_count_kv) if entry.head_count_kv else ""
            if entry.head_count:
                rows.append(("Attention heads" + (" (KV)" if kv_text else ""), f"{entry.head_count}" + (f" / {kv_text}" if kv_text else "")))
            if entry.key_length and entry.value_length:
                rows.append(("Key / value length", f"{entry.key_length} / {entry.value_length}"))
            if entry.gguf_version is not None:
                rows.append(("GGUF version", f"{entry.gguf_version}"))
            rows.append(("Chat template", "Present in metadata" if entry.has_chat_template else "Not present"))
            if entry.tokenizer_model:
                rows.append(("Tokenizer", entry.tokenizer_model))
            if entry.split_count:
                rows.append(("Split shards", f"{entry.split_count} part(s), this is part {(entry.split_no or 0) + 1}"))
            grid.setColumnStretch(1, 1)
            for index, (key, value) in enumerate(rows):
                key_label = QLabel(key)
                key_label.setObjectName("Muted")
                key_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
                value_label = QLabel(value)
                value_label.setWordWrap(True)
                value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
                value_label.setAlignment(Qt.AlignRight | Qt.AlignTop)
                grid.addWidget(key_label, index, 0)
                grid.addWidget(value_label, index, 1)
            body.addWidget(grid_host)

        body.addWidget(self._section_title("File"))
        file_host = QWidget()
        fgrid = QGridLayout(file_host)
        fgrid.setContentsMargins(0, 0, 0, 0)
        fgrid.setHorizontalSpacing(12)
        fgrid.setVerticalSpacing(6)
        file_rows = [
            ("Size", f"{human_bytes(entry.size)}  ({entry.size:,} bytes)"),
            ("Modified", fmt_datetime(entry.mtime)),
            ("Folder", entry.dir),
            ("Fingerprint", entry.fingerprint[:24] + "…" if entry.fingerprint else "Not computed"),
            ("Last loaded", fmt_ago(entry.last_loaded_at) if entry.last_loaded_at else "Never"),
            ("Times loaded", f"{entry.load_count}" if entry.load_count else "0"),
        ]
        if entry.first_seen:
            file_rows.append(("First indexed", fmt_datetime(entry.first_seen)))
        for index, (key, value) in enumerate(file_rows):
            key_label = QLabel(key)
            key_label.setObjectName("Muted")
            key_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            value_label = QLabel(value)
            value_label.setWordWrap(True)
            value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            value_label.setAlignment(Qt.AlignRight | Qt.AlignTop)
            fgrid.addWidget(key_label, index, 0)
            fgrid.addWidget(value_label, index, 1)
        fgrid.setColumnStretch(1, 1)
        body.addWidget(file_host)
        body.addStretch(1)

    def _section_title(self, text: str) -> QLabel:
        label = caption(text.upper())
        return label

    def _build_recommendation(self, body: QVBoxLayout, entry: ModelEntry) -> None:
        inf = self.ctx.settings.inference
        latest = self.ctx.monitor.latest()
        free_vram: int | None = None
        total_vram: int | None = None
        if latest is not None and latest.vram_total and latest.vram_used is not None:
            total_vram = int(latest.vram_total)
            free_vram = max(0, total_vram - int(latest.vram_used))
        else:
            free_vram, total_vram = self.ctx.monitor.free_vram()
        try:
            rec = self.ctx.library.recommend(
                entry, default_context=inf.context_size, default_gpu_layers=inf.gpu_layers,
                free_vram=free_vram, vram_total=total_vram,
            )
        except Exception as exc:
            body.addWidget(Banner(f"Could not estimate runtime settings: {exc}", "warning"))
            return
        body.addWidget(self._section_title("RECOMMENDED RUNTIME"))
        rec_card = QFrame()
        rec_card.setObjectName("CardInner")
        rl = QVBoxLayout(rec_card)
        rl.setContentsMargins(12, 10, 12, 10)
        rl.setSpacing(7)

        head = QHBoxLayout()
        head.setSpacing(8)
        if rec.fits_vram is True:
            fits_text, fits_tone = "Fits in free VRAM (estimate)", "success"
        elif rec.fits_vram is False:
            fits_text, fits_tone = "May exceed free VRAM", "warning"
        else:
            fits_text, fits_tone = "VRAM fit unknown", "neutral"
        head.addWidget(Pill(fits_text, fits_tone))
        head.addStretch(1)
        rl.addLayout(head)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(5)
        est_total = human_bytes(rec.estimated_vram.total_bytes)
        items = [
            ("Context size", f"{rec.context_size:,} tokens"),
            ("GPU layers", f"{rec.gpu_layers}"),
            ("Estimated VRAM", f"{est_total}" + (f" of {human_bytes(total_vram)} total" if total_vram else "")),
        ]
        for row, (key, value) in enumerate(items):
            k = QLabel(key)
            k.setObjectName("Muted")
            v = QLabel(value)
            v.setStyleSheet("font-weight: 600;")
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(k, row, 0)
            grid.addWidget(v, row, 1)
        grid.setColumnStretch(1, 1)
        rl.addLayout(grid)

        if rec.context_size != inf.context_size:
            note = QLabel(f"Current setting is {inf.context_size:,} tokens; the recommendation is limited to the model's context ({rec.context_size:,}).")
            note.setObjectName("MutedSmall")
            note.setWordWrap(True)
            rl.addWidget(note)
        for warning in rec.warnings:
            w = QLabel("Warning: " + warning)
            w.setWordWrap(True)
            w.setStyleSheet(f"color: {active_palette().warning}; font-size: 8.6pt;")
            rl.addWidget(w)
        for note_text in rec.notes:
            n = QLabel(note_text)
            n.setObjectName("MutedSmall")
            n.setWordWrap(True)
            rl.addWidget(n)

        apply_row = QHBoxLayout()
        apply_row.setSpacing(6)
        apply_btn = make_button("Apply context & GPU layers", variant="subtle", small=True, icon_name="check")
        apply_btn.clicked.connect(lambda: self._apply_recommendation(rec.context_size, rec.gpu_layers))
        apply_row.addWidget(apply_btn)
        apply_row.addStretch(1)
        rl.addLayout(apply_row)
        body.addWidget(rec_card)

    def _apply_recommendation(self, context_size: int, gpu_layers: int) -> None:
        def mutate(s: Any) -> None:
            s.inference.context_size = int(context_size)
            s.inference.gpu_layers = int(gpu_layers)

        ok, error = self.ctx.update_settings(mutate)
        if not ok:
            self.ctx.notify(f"Could not apply recommendation: {error}", "error")
            return
        self.ctx.notify(
            f"Saved inference settings: context {context_size:,}, GPU layers {gpu_layers}. "
            "Reload the model to apply them.",
            "success",
        )
        self._render_details()

    # ------------------------------------------------------------------ actions

    def _load_entry(self, entry: ModelEntry) -> None:
        if not entry.is_loadable:
            self.ctx.notify(entry.parse_error or "This model file cannot be loaded.", "error")
            return
        if not self.ctx.backend_ready():
            self.ctx.notify(
                "llama-server has not been validated yet. Open Settings → Inference, locate llama-server.exe and validate it.",
                "warning",
            )
            self.ctx.navigate("settings", "inference")
            return
        ok = safe_load_model(self.ctx, entry, self)
        if ok:
            self._render_details()

    def _kill_port(self) -> None:
        ok, message = self.ctx.kill_port()
        if ok:
            self.ctx.notify(message, "success")
        else:
            self.ctx.notify(message, "error")
        self._render_details()

    def _forget_missing(self, entry: ModelEntry) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("Remove missing entry")
        box.setIcon(QMessageBox.Question)
        box.setText("Remove this missing file from the library index?")
        box.setInformativeText("The file is already gone from disk; this only clears the library entry.")
        remove = box.addButton("Remove entry", QMessageBox.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() is not remove:
            return
        self.ctx.library.ignore_missing(entry.path_key)
        self._selected_key = None
        self.ctx.scan_library()

    def _copy_path(self, path: str) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(path)
        self.ctx.notify("Path copied to clipboard.", "success")

    def _validate_entry(self, entry: ModelEntry) -> None:
        self._validate_seq += 1
        seq = self._validate_seq
        self._validate_pending = entry.path_key
        self._validation_message = None
        self._validation_for = entry.path_key
        self._render_details()
        key = entry.path_key
        path = entry.path

        def work() -> ValidationResult:
            return self.ctx.library.validate(path)

        def done(result: Any) -> None:
            assert isinstance(result, ValidationResult)
            if seq != self._validate_seq:
                return
            self._validate_pending = ""
            if self._selected_key == key:
                self._validation_message = (result.ok and result.loadable, result.message)
                self._validation_for = key
                self._render_details()
            self.ctx.scan_library()

        def failed(message: str, detail: str) -> None:
            if seq != self._validate_seq:
                return
            self._validate_pending = ""
            if self._selected_key == key:
                self._validation_message = (False, f"Validation failed: {message}")
                self._validation_for = key
                self._render_details()

        self.ctx.tasks.run(work, on_success=done, on_error=failed)
