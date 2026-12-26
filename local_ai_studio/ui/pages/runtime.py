"""Multi-Model Runtime page: managed instances, orchestration controls, details and logs.

Everything on this page is driven by :class:`RuntimeOrchestrator` signals and real
backend probes; no placeholder data or fake timers are used.
"""

from __future__ import annotations

import html
import logging
import subprocess
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
    QSpinBox, QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...runtime import InstanceRecord, InstanceSpec, InstanceStatus, PRIMARY_INSTANCE_ID
from ...runtime.state import (
    STATUS_LABELS,
    STARTABLE_STATUSES,
    STOPPABLE_STATUSES,
    coerce_status,
    is_active,
    status_label,
    status_tone,
)
from ..dialogs import confirm
from ..theme import active_palette
from ..widgets import (
    Banner, Card, EmptyState, LoadingBar, PageHeader, Pill, SearchField, StatTile, ToggleSwitch,
    elide, fmt_ago, fmt_clock, fmt_datetime, fmt_uptime, make_button, muted,
    refresh_icons,
)
from .common import apply_state_pill
from .resource_panel import ResourceMonitorPanel

log = logging.getLogger(__name__)

_LOG_LIMIT = 2500
_LOG_FILTERS = (
    ("All entries", "all"),
    ("Warnings & errors", "problems"),
    ("Errors", "error"),
    ("Warnings", "warning"),
    ("Lifecycle", "lifecycle"),
)

_DETAIL_KEYS = (
    ("instance", "Instance ID"),
    ("model", "Model"),
    ("model_path", "Model file"),
    ("backend", "Backend"),
    ("endpoint", "API endpoint"),
    ("configuration", "Configuration"),
    ("launch_args", "Launch arguments"),
    ("process", "Process"),
    ("timing", "Started / uptime"),
    ("health", "Health"),
    ("warnings", "Startup notes"),
    ("error", "Last error / status"),
)


def _short_path(path: str, limit: int = 64) -> str:
    text = str(path or "")
    if len(text) <= limit:
        return text
    return "…" + text[-(limit - 1):]


class InstanceDialog(QDialog):
    """Create a runtime instance or view/edit an existing one.

    Editing is only allowed while the instance is stopped/failed; the primary
    instance is shown read-only because it follows Settings -> Inference.
    """

    def __init__(
        self,
        ctx: AppContext,
        record: InstanceRecord | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.record = record
        self.created_instance_id = ""
        self._primary = bool(record is not None and record.is_primary)
        self._editable = record is None or (
            not self._primary
            and coerce_status(record.status) in STARTABLE_STATUSES
        )
        if record is None:
            self.setWindowTitle("New runtime instance")
        else:
            self.setWindowTitle(f"Instance configuration · {record.instance_id}")
        self.setModal(True)
        self.setMinimumWidth(650)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        heading = QLabel(self.windowTitle())
        heading.setObjectName("SectionTitle")
        root.addWidget(heading)

        if self._primary:
            note = (
                "The primary instance is managed through Settings → Inference and the "
                "Models / Server pages. Its configuration is shown here read-only."
            )
        elif record is not None and not self._editable:
            note = "Stop the instance before changing its configuration."
        else:
            note = (
                "Each instance gets its own isolated process, port reservation, health "
                "checks and log buffer. Changes take effect the next time it starts."
            )
        note_label = muted(note, small=True, wrap=True)
        root.addWidget(note_label)

        spec = record.spec.copy() if record is not None else None
        inf = ctx.settings.inference

        self.error_label = QLabel("")
        self.error_label.setObjectName("InlineError")
        self.error_label.setWordWrap(True)
        self.error_label.hide()
        root.addWidget(self.error_label)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        row = 0

        # ---- model path ----------------------------------------------------------
        grid.addWidget(self._form_label("Model file"), row, 0)
        path_row = QHBoxLayout()
        path_row.setSpacing(6)
        self.model_path_edit = QLineEdit(spec.model_path if spec else "")
        self.model_path_edit.setPlaceholderText("Path to a .gguf model file")
        self.model_path_edit.setClearButtonEnabled(True)
        path_row.addWidget(self.model_path_edit, 1)
        self.browse_btn = make_button("Browse", variant="secondary", icon_name="folder", small=True)
        self.browse_btn.clicked.connect(self._browse_model)
        path_row.addWidget(self.browse_btn)
        grid.addLayout(path_row, row, 1)
        row += 1

        # ---- model name / backend ------------------------------------------------
        grid.addWidget(self._form_label("Model name"), row, 0)
        self.model_name_edit = QLineEdit(spec.model_name if spec else "")
        self.model_name_edit.setPlaceholderText("Optional display name (defaults to the file name)")
        grid.addWidget(self.model_name_edit, row, 1)
        row += 1

        grid.addWidget(self._form_label("Backend"), row, 0)
        self.backend_combo = QComboBox()
        self._populate_backends(spec.backend_id if spec else "llama_cpp")
        grid.addWidget(self.backend_combo, row, 1)
        row += 1

        # ---- host / port ---------------------------------------------------------
        grid.addWidget(self._form_label("Host"), row, 0)
        self.host_edit = QLineEdit(spec.host if spec else inf.host)
        self.host_edit.setToolTip("Use 127.0.0.1 to keep the API local to this computer.")
        grid.addWidget(self.host_edit, row, 1)
        row += 1

        grid.addWidget(self._form_label("Port"), row, 0)
        port_row = QHBoxLayout()
        port_row.setSpacing(8)
        self.port_spin = self._spin(1, 65535, 1)
        self.port_spin.setValue(int(spec.port) if spec and spec.port else int(inf.port))
        port_row.addWidget(self.port_spin)
        self.auto_port_check = QCheckBox("Assign a free port automatically")
        self.auto_port_check.setChecked(bool(spec.port_auto) if spec else True)
        self.auto_port_check.toggled.connect(lambda checked: self.port_spin.setEnabled(not checked))
        port_row.addWidget(self.auto_port_check)
        port_row.addStretch(1)
        grid.addLayout(port_row, row, 1)
        row += 1

        # ---- generation / launch configuration ----------------------------------
        grid.addWidget(self._form_label("Context size"), row, 0)
        self.context_spin = self._spin(512, 1_048_576, 512, suffix=" tokens")
        self.context_spin.setValue(int(spec.context_size) if spec else int(inf.context_size))
        grid.addWidget(self.context_spin, row, 1)
        row += 1

        grid.addWidget(self._form_label("GPU layers"), row, 0)
        self.gpu_layers_spin = self._spin(0, 512, 1)
        self.gpu_layers_spin.setValue(int(spec.gpu_layers) if spec else int(inf.gpu_layers))
        self.gpu_layers_spin.setToolTip("Number of layers offloaded to the GPU (99 = all when supported).")
        grid.addWidget(self.gpu_layers_spin, row, 1)
        row += 1

        grid.addWidget(self._form_label("CPU threads"), row, 0)
        self.threads_spin = self._spin(0, 256, 1)
        self.threads_spin.setValue(int(spec.threads) if spec else int(inf.cpu_threads))
        self.threads_spin.setToolTip("0 lets the backend choose.")
        grid.addWidget(self.threads_spin, row, 1)
        row += 1

        grid.addWidget(self._form_label("Parallel slots"), row, 0)
        self.parallel_spin = self._spin(1, 64, 1)
        self.parallel_spin.setValue(int(spec.parallel) if spec else int(inf.parallel_slots))
        self.parallel_spin.setToolTip("Concurrent request slots exposed by this instance.")
        grid.addWidget(self.parallel_spin, row, 1)
        row += 1

        grid.addWidget(self._form_label("Batch / micro-batch"), row, 0)
        batch_row = QHBoxLayout()
        batch_row.setSpacing(8)
        self.batch_spin = self._spin(32, 65_536, 32, prefix="batch ")
        self.batch_spin.setValue(int(spec.batch_size) if spec else int(inf.batch_size))
        self.ubatch_spin = self._spin(16, 65_536, 16, prefix="ubatch ")
        self.ubatch_spin.setValue(int(spec.ubatch_size) if spec else int(inf.ubatch_size))
        batch_row.addWidget(self.batch_spin)
        batch_row.addWidget(self.ubatch_spin)
        batch_row.addStretch(1)
        grid.addLayout(batch_row, row, 1)
        row += 1

        grid.addWidget(self._form_label("Flash attention"), row, 0)
        self.flash_combo = QComboBox()
        for label, value in (("Auto", "auto"), ("On", "on"), ("Off", "off")):
            self.flash_combo.addItem(label, value)
        chosen_flash = (spec.flash_attn if spec else inf.flash_attn) or "auto"
        idx = self.flash_combo.findData(chosen_flash)
        if idx >= 0:
            self.flash_combo.setCurrentIndex(idx)
        grid.addWidget(self.flash_combo, row, 1)
        row += 1

        grid.addWidget(self._form_label("Startup timeout"), row, 0)
        self.timeout_spin = self._spin(5, 3600, 5, suffix=" s")
        self.timeout_spin.setValue(
            int(spec.startup_timeout_s) if spec else int(inf.startup_timeout_s)
        )
        grid.addWidget(self.timeout_spin, row, 1)
        row += 1

        grid.addWidget(self._form_label("Extra arguments"), row, 0)
        self.extra_edit = QLineEdit(spec.extra_args if spec else inf.extra_args)
        self.extra_edit.setPlaceholderText("Optional extra llama-server flags, e.g. --no-mmap")
        grid.addWidget(self.extra_edit, row, 1)
        row += 1

        root.addLayout(grid)
        root.addStretch(1)

        for widget in (
            self.model_path_edit, self.browse_btn, self.model_name_edit, self.backend_combo,
            self.host_edit, self.port_spin, self.auto_port_check, self.context_spin,
            self.gpu_layers_spin, self.threads_spin, self.parallel_spin, self.batch_spin,
            self.ubatch_spin, self.flash_combo, self.timeout_spin, self.extra_edit,
        ):
            widget.setEnabled(self._editable)
        self.port_spin.setEnabled(self._editable and not self.auto_port_check.isChecked())

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)
        self.cancel_btn = make_button("Close" if not self._editable else "Cancel", variant="ghost")
        self.cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_btn)
        self.save_btn = make_button(
            "Create instance" if record is None else "Save configuration",
            variant="primary",
            icon_name="check",
        )
        self.save_btn.clicked.connect(self._submit)
        self.save_btn.setVisible(self._editable)
        buttons.addWidget(self.save_btn)
        root.addLayout(buttons)

    # ---- helpers ------------------------------------------------------------------

    @staticmethod
    def _form_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("Muted")
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        label.setMinimumWidth(128)
        return label

    @staticmethod
    def _spin(minimum: int, maximum: int, step: int, *, suffix: str = "", prefix: str = "") -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        if suffix:
            spin.setSuffix(suffix)
        if prefix:
            spin.setPrefix(prefix)
        spin.setMinimumWidth(150)
        return spin

    def _populate_backends(self, selected_id: str) -> None:
        adapters = self.ctx.runtime.available_backends(managed_only=True)
        found = False
        for info in adapters:
            bid = str(info["backend_id"])
            label = str(info["display_name"])
            self.backend_combo.addItem(label, bid)
            if bid == selected_id:
                self.backend_combo.setCurrentIndex(self.backend_combo.count() - 1)
                found = True
        if not found:
            self.backend_combo.addItem("llama.cpp (llama-server)", selected_id or "llama_cpp")
            self.backend_combo.setCurrentIndex(self.backend_combo.count() - 1)

    def _browse_model(self) -> None:
        start_dir = ""
        current = self.model_path_edit.text().strip()
        if current and Path(current).parent.is_dir():
            start_dir = str(Path(current).parent)
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Choose a GGUF model file",
            start_dir,
            "GGUF models (*.gguf);;All files (*)",
        )
        if path:
            self.model_path_edit.setText(path)
            if not self.model_name_edit.text().strip():
                self.model_name_edit.setText(Path(path).stem)

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()

    def _submit(self) -> None:
        self.error_label.hide()
        try:
            backend_id = str(self.backend_combo.currentData() or "llama_cpp")
            existing = self.record
            same_backend = bool(existing is not None and existing.spec.backend_id == backend_id)
            auto_port = self.auto_port_check.isChecked()
            host = self.host_edit.text().strip()
            if host not in ("127.0.0.1", "localhost", "::1"):
                if not confirm(
                    self,
                    "Expose the API beyond this computer?",
                    f"Binding to {host} lets other devices reach this model's API. "
                    "Anyone who can reach that address can use the loaded model. "
                    "Continue only if you intend to expose it.",
                    "Expose on this host",
                    danger=True,
                ):
                    return
            spec = InstanceSpec(
                instance_id=existing.instance_id if existing is not None else "",
                model_id=existing.spec.model_id if existing is not None else "",
                model_name=self.model_name_edit.text().strip(),
                model_path=self.model_path_edit.text().strip(),
                backend_id=backend_id,
                executable=existing.spec.executable if existing is not None and same_backend else "",
                host=host,
                port=0 if auto_port else int(self.port_spin.value()),
                port_auto=auto_port,
                context_size=int(self.context_spin.value()),
                gpu_layers=int(self.gpu_layers_spin.value()),
                threads=int(self.threads_spin.value()),
                parallel=int(self.parallel_spin.value()),
                batch_size=int(self.batch_spin.value()),
                ubatch_size=int(self.ubatch_spin.value()),
                flash_attn=str(self.flash_combo.currentData() or "auto"),
                extra_args=self.extra_edit.text().strip(),
                startup_timeout_s=int(self.timeout_spin.value()),
            )
            if existing is None:
                created = self.ctx.runtime.create_instance(spec)
                self.created_instance_id = created.instance_id
            else:
                self.ctx.runtime.update_instance(existing.instance_id, spec=spec)
        except Exception as exc:
            self._show_error(str(exc) or "The configuration could not be saved.")
            return
        self.accept()


class InstanceRow(QFrame):
    """One compact row in the managed instance list with its action controls."""

    selected = Signal(str)

    def __init__(self, page: "RuntimePage", instance_id: str) -> None:
        super().__init__()
        self.page = page
        self.instance_id = instance_id
        self.record: InstanceRecord | None = None
        self.setObjectName("CardInner")
        self.setCursor(Qt.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.status_pill = Pill("Stopped", "neutral")
        top.addWidget(self.status_pill)
        self.primary_pill = Pill("Primary", "info")
        self.primary_pill.hide()
        top.addWidget(self.primary_pill)
        self.name_label = QLabel("Unnamed model")
        self.name_label.setStyleSheet("font-weight: 600;")
        self.name_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        top.addWidget(self.name_label, 1)
        self.id_label = QLabel(instance_id)
        self.id_label.setObjectName("Mono")
        self.id_label.setProperty("muted", True)
        self.id_label.setStyleSheet("font-size: 8.5pt;")
        top.addWidget(self.id_label)
        layout.addLayout(top)

        self.meta_label = QLabel("")
        self.meta_label.setObjectName("MutedSmall")
        self.meta_label.setWordWrap(True)
        self.meta_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.meta_label)

        self.health_label = QLabel("")
        self.health_label.setObjectName("MutedSmall")
        self.health_label.setWordWrap(True)
        layout.addWidget(self.health_label)

        self.detail_label = QLabel("")
        self.detail_label.setObjectName("MutedSmall")
        self.detail_label.setWordWrap(True)
        self.detail_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.detail_label.hide()
        layout.addWidget(self.detail_label)

        row1 = QHBoxLayout()
        row1.setSpacing(4)
        self.start_btn = make_button("Start", variant="secondary", icon_name="play", small=True)
        self.stop_btn = make_button("Stop", variant="secondary", icon_name="stop", small=True)
        self.force_btn = make_button("Force stop", variant="ghost", icon_name="warning", small=True)
        self.restart_btn = make_button("Restart", variant="ghost", icon_name="refresh", small=True)
        self.unload_btn = make_button("Unload", variant="ghost", icon_name="x", small=True)
        for btn in (self.start_btn, self.stop_btn, self.force_btn, self.restart_btn, self.unload_btn):
            row1.addWidget(btn)
        row1.addStretch(1)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(4)
        self.logs_btn = make_button("View logs", variant="ghost", icon_name="list", small=True)
        self.config_btn = make_button("Configure", variant="ghost", icon_name="edit", small=True)
        self.remove_btn = make_button("Remove", variant="ghost", icon_name="trash", small=True)
        row2.addWidget(self.logs_btn)
        row2.addWidget(self.config_btn)
        row2.addWidget(self.remove_btn)
        row2.addStretch(1)
        layout.addLayout(row2)

        self.start_btn.clicked.connect(lambda: page._on_start(instance_id))
        self.stop_btn.clicked.connect(lambda: page._on_stop(instance_id))
        self.force_btn.clicked.connect(lambda: page._on_force_stop(instance_id))
        self.restart_btn.clicked.connect(lambda: page._on_restart(instance_id))
        self.unload_btn.clicked.connect(lambda: page._on_unload(instance_id))
        self.logs_btn.clicked.connect(lambda: page._on_view_logs(instance_id))
        self.config_btn.clicked.connect(lambda: page._on_configure(instance_id))
        self.remove_btn.clicked.connect(lambda: page._on_remove(instance_id))

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            self.selected.emit(self.instance_id)
        super().mousePressEvent(event)

    def update_record(self, record: InstanceRecord, *, busy: bool, backend_ready: bool) -> None:
        self.record = record
        status = record.status_enum
        spec = record.spec
        name = spec.model_name or (Path(spec.model_path).stem if spec.model_path else "Unnamed model")
        self.name_label.setText(name)
        self.name_label.setToolTip(spec.model_path)
        self.id_label.setText(record.instance_id)
        self.primary_pill.setVisible(record.is_primary)
        self.status_pill.set(status_label(status), status_tone(status))

        runtime_restarting = self.page.runtime.is_restart_pending(record.instance_id)
        state_suffix = " · restart pending" if runtime_restarting else ""
        self.status_pill.set(status_label(status) + state_suffix, status_tone(status))

        backend_name = self.page._backend_name(spec.backend_id)
        pid_text = str(record.pid) if record.pid else "—"
        port_text = str(spec.port) if spec.port else "—"
        endpoint = record.api_endpoint or "no endpoint yet"
        self.meta_label.setText(
            f"{backend_name}  ·  PID {pid_text}  ·  port {port_text}  ·  {endpoint}"
        )
        self.meta_label.setToolTip(f"{spec.executable or 'Executable resolved at launch'}\n{endpoint}")

        if record.health_ok is True:
            latency = f" · {record.health_latency_ms:.0f} ms" if record.health_latency_ms is not None else ""
            checked = f" · checked {fmt_clock(record.health_checked_at)}" if record.health_checked_at else ""
            health_text = f"Health: healthy{latency}{checked}"
        elif record.health_ok is False:
            detail = record.health_detail or "no detail"
            health_text = f"Health: unhealthy · {detail}"
        else:
            health_text = "Health: not checked yet"
        self.health_label.setText(health_text)

        problems: list[str] = []
        if record.last_error:
            problems.append("Last error: " + elide(record.last_error.replace("\n", " "), 180))
        if record.status_detail:
            problems.append(elide(record.status_detail.replace("\n", " "), 180))
        if record.expose_warning:
            problems.append(f"Listening on {spec.host} exposes the API beyond loopback.")
        if problems:
            self.detail_label.setText(" · ".join(problems))
            self.detail_label.setToolTip("\n\n".join(filter(None, [record.last_error, record.status_detail])))
            self.detail_label.show()
            if record.status_enum == InstanceStatus.FAILED or record.last_error:
                self.detail_label.setStyleSheet(f"color: {active_palette().danger};")
            else:
                self.detail_label.setStyleSheet(f"color: {active_palette().warning};")
        else:
            self.detail_label.hide()

        can_start = (
            status in STARTABLE_STATUSES
            and backend_ready
            and not busy
            and not runtime_restarting
            and not self.page._is_busy(record.instance_id)
        )
        can_stop = status in STOPPABLE_STATUSES and not self.page._is_busy(record.instance_id)
        can_force = (
            status in (
                InstanceStatus.STARTING, InstanceStatus.LOADING, InstanceStatus.READY,
                InstanceStatus.RUNNING, InstanceStatus.IDLE, InstanceStatus.STOPPING,
                InstanceStatus.UNKNOWN,
            )
            and not self.page._is_busy(record.instance_id, allow_force=True)
        )
        can_restart = (
            status in (
                InstanceStatus.STOPPED, InstanceStatus.FAILED, InstanceStatus.READY,
                InstanceStatus.RUNNING, InstanceStatus.IDLE, InstanceStatus.UNKNOWN,
            )
            and backend_ready
            and not runtime_restarting
            and not self.page._is_busy(record.instance_id)
        )
        can_unload = (
            status in (
                InstanceStatus.STARTING, InstanceStatus.LOADING, InstanceStatus.READY,
                InstanceStatus.RUNNING, InstanceStatus.IDLE, InstanceStatus.UNKNOWN,
                InstanceStatus.FAILED,
            )
            and not self.page._is_busy(record.instance_id)
        )

        self.start_btn.setEnabled(bool(can_start))
        self.start_btn.setToolTip(
            "Start this instance." if can_start
            else ("Stop the instance before starting again." if status in (
                InstanceStatus.STARTING, InstanceStatus.LOADING, InstanceStatus.READY,
                InstanceStatus.RUNNING, InstanceStatus.IDLE, InstanceStatus.STOPPING,
            ) else ("Stop or restart the previous-session process first." if status == InstanceStatus.UNKNOWN
                    else ("The backend is not ready. Validate llama-server in Settings → Inference."
                          if status in STARTABLE_STATUSES and not self.page.ctx.backend_ready()
                          else "Wait for the current action to finish.")))
        )
        self.stop_btn.setEnabled(bool(can_stop))
        self.stop_btn.setToolTip(
            "Gracefully stop this instance and unload its model." if can_stop
            else ("Already stopping — use Force stop if it is stuck." if status == InstanceStatus.STOPPING
                  else "This instance is not running.")
        )
        self.force_btn.setEnabled(bool(can_force))
        self.force_btn.setToolTip(
            "Immediately terminate this instance's process tree." if can_force
            else "This instance has no running process to force-stop."
        )
        self.restart_btn.setEnabled(bool(can_restart))
        self.restart_btn.setToolTip(
            "Stop (if needed) and start this instance again."
            if can_restart
            else (
                "A restart is already pending."
                if runtime_restarting
                else (
                    "The backend is not ready. Validate llama-server in Settings → Inference."
                    if status not in (InstanceStatus.STARTING, InstanceStatus.LOADING, InstanceStatus.STOPPING)
                    and not backend_ready
                    else "Wait for the current transition to finish."
                )
            )
        )
        self.unload_btn.setEnabled(bool(can_unload))
        self.unload_btn.setToolTip(
            "Stop the process and clear the failed/loaded state." if can_unload
            else "Nothing to unload."
        )
        self.logs_btn.setToolTip("Show this instance's isolated logs in the panel on the right.")
        self.config_btn.setToolTip(
            "View the configuration (stop the instance to edit it)."
        )
        can_remove = (
            not record.is_primary
            and status in (InstanceStatus.STOPPED, InstanceStatus.FAILED)
            and not runtime_restarting
            and not self.page._is_busy(record.instance_id)
        )
        self.remove_btn.setVisible(not record.is_primary)
        self.remove_btn.setEnabled(bool(can_remove))
        self.remove_btn.setToolTip(
            "Remove this instance and its saved configuration." if can_remove
            else "Stop the instance before removing it."
        )


class RuntimePage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.runtime = ctx.runtime
        self._rows: dict[str, InstanceRow] = {}
        self._selected_id: str | None = None
        self._busy: dict[str, str] = {}
        self._backend_names: dict[str, str] = {}
        self._detail_values: dict[str, QLabel] = {}
        self._detail_widgets: dict[str, QWidget] = {}
        self._last_error_text = ""
        self._known_log_key: tuple[str, int] | None = None
        self._refresh_backend_names()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        page_scroll = QScrollArea()
        page_scroll.setObjectName("PlainScroll")
        page_scroll.setWidgetResizable(True)
        page_scroll.setFrameShape(QFrame.NoFrame)
        page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page_content = QWidget()
        root = QVBoxLayout(page_content)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)
        page_scroll.setWidget(page_content)
        outer.addWidget(page_scroll)

        self.header = PageHeader(
            "Multi-Model Runtime",
            "Run several local model instances side by side. Each instance has its own "
            "process, port reservation, health checks, log buffer and saved configuration.",
        )
        self.new_btn = make_button(
            "New instance", variant="primary", icon_name="plus",
            tooltip="Create another managed inference instance",
        )
        self.new_btn.clicked.connect(self._new_instance)
        self.refresh_btn = make_button(
            "Refresh", variant="secondary", icon_name="refresh",
            tooltip="Re-read instance state and logs from the runtime orchestrator",
        )
        self.refresh_btn.clicked.connect(self._refresh_all)
        self.header.add_action(self.refresh_btn)
        self.header.add_action(self.new_btn)
        root.addWidget(self.header)
        self.action_bar = LoadingBar()
        root.addWidget(self.action_bar)

        self.error_banner = Banner("", "error")
        self.error_banner.set_action("Clear error", self._dismiss_error)
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        # ---- runtime overview ---------------------------------------------------------
        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.tiles: dict[str, StatTile] = {
            "total": StatTile("server", "Total instances", "accent"),
            "running": StatTile("play", "Running", "success"),
            "loading": StatTile("clock", "Loading", "warning"),
            "idle": StatTile("pause", "Idle", "info"),
            "failed": StatTile("warning", "Failed", "danger"),
        }
        for tile in self.tiles.values():
            tiles.addWidget(tile, 1)
        root.addLayout(tiles)

        # ---- resource intelligence & smart scheduling (Category 02) -------------
        self.resource_panel = ResourceMonitorPanel(ctx)
        root.addWidget(self.resource_panel)

        # ---- main area ----------------------------------------------------------------
        main = QHBoxLayout()
        main.setSpacing(12)
        root.addLayout(main, 1)

        left = QVBoxLayout()
        left.setSpacing(10)
        main.addLayout(left, 3)

        self.instances_card = Card(
            "Instances",
            "Start, stop, restart or unload each managed process independently.",
            "server",
            margins=(14, 12, 14, 12),
            spacing=6,
        )
        self.instance_count_pill = Pill("0 instances", "neutral")
        self.instances_card.add_action(self.instance_count_pill)
        scroll = QScrollArea()
        scroll.setObjectName("PlainScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumHeight(160)
        host = QWidget()
        self.rows_layout = QVBoxLayout(host)
        self.rows_layout.setContentsMargins(0, 0, 6, 0)
        self.rows_layout.setSpacing(8)
        self.empty_state = EmptyState(
            "server",
            "No runtime instances yet",
            "Add an instance to run another local model alongside the primary server. "
            "Each instance uses its own port and process.",
            "New instance",
            compact=True,
        )
        self.empty_state.set_action("New instance", self._new_instance)
        self.rows_layout.addWidget(self.empty_state)
        self.rows_layout.addStretch(1)
        scroll.setWidget(host)
        self.instances_scroll = scroll
        self.instances_card.body.addWidget(scroll, 1)
        left.addWidget(self.instances_card, 5)

        self.details_card = Card(
            "Instance details",
            "Select an instance (or use View logs) to inspect its real configuration and process state.",
            "info",
            margins=(14, 12, 14, 12),
            spacing=6,
        )
        self.detail_status_pill = Pill("No selection", "neutral")
        self.details_card.add_action(self.detail_status_pill)
        self.health_check_btn = make_button(
            "Check health", variant="ghost", icon_name="activity", small=True,
            tooltip="Probe the real /health endpoint of the selected instance now",
        )
        self.health_check_btn.clicked.connect(self._check_selected_health)
        self.details_card.add_action(self.health_check_btn)

        details_scroll = QScrollArea()
        details_scroll.setObjectName("PlainScroll")
        details_scroll.setWidgetResizable(True)
        details_scroll.setFrameShape(QFrame.NoFrame)
        details_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        details_scroll.setMinimumHeight(130)
        details_host = QWidget()
        details_layout = QVBoxLayout(details_host)
        details_layout.setContentsMargins(0, 0, 6, 0)
        details_layout.setSpacing(0)
        details_grid = QGridLayout()
        details_grid.setContentsMargins(0, 0, 0, 0)
        details_grid.setHorizontalSpacing(12)
        details_grid.setVerticalSpacing(7)
        details_grid.setColumnStretch(1, 1)
        for row_index, (key, title) in enumerate(_DETAIL_KEYS):
            key_label = QLabel(title)
            key_label.setObjectName("MutedSmall")
            key_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            key_label.setFixedWidth(112)
            details_grid.addWidget(key_label, row_index, 0, Qt.AlignTop)
            value = QLabel("—")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            if key in ("model_path", "launch_args", "endpoint", "configuration"):
                value.setObjectName("Mono")
                value.setStyleSheet("font-size: 8.6pt;")
            else:
                value.setStyleSheet("font-size: 9pt;")
            self._detail_values[key] = value
            if key == "endpoint":
                ep_row = QHBoxLayout()
                ep_row.setContentsMargins(0, 0, 0, 0)
                ep_row.setSpacing(6)
                ep_row.addWidget(value, 1)
                self.copy_endpoint_btn = make_button(
                    "Copy", variant="ghost", icon_name="copy", small=True,
                    tooltip="Copy this instance's API address",
                )
                self.copy_endpoint_btn.clicked.connect(self._copy_endpoint)
                self.copy_endpoint_btn.setEnabled(False)
                ep_row.addWidget(self.copy_endpoint_btn, 0, Qt.AlignTop)
                container = QWidget()
                container.setLayout(ep_row)
                details_grid.addWidget(container, row_index, 1)
                self._detail_widgets[key] = container
            else:
                details_grid.addWidget(value, row_index, 1)
        details_layout.addLayout(details_grid)
        details_layout.addStretch(1)
        details_scroll.setWidget(details_host)
        self.details_scroll = details_scroll
        self.details_card.body.addWidget(details_scroll, 1)
        left.addWidget(self.details_card, 4)

        # ---- logs ---------------------------------------------------------------------
        self.logs_card = Card(
            "Instance logs",
            "Select an instance to inspect its isolated runtime log buffer.",
            "list",
            margins=(14, 12, 14, 12),
            spacing=6,
        )
        self.log_count_pill = Pill("0 errors · 0 warnings", "neutral")
        self.logs_card.add_action(self.log_count_pill)
        self.clear_logs_btn = make_button(
            "Clear", variant="ghost", icon_name="trash", small=True,
            tooltip="Clear the selected instance's logs",
        )
        self.clear_logs_btn.clicked.connect(self._clear_logs)
        self.logs_card.add_action(self.clear_logs_btn)
        self.copy_logs_btn = make_button(
            "Copy", variant="ghost", icon_name="copy", small=True,
            tooltip="Copy the selected instance's logs",
        )
        self.copy_logs_btn.clicked.connect(self._copy_logs)
        self.logs_card.add_action(self.copy_logs_btn)
        self.export_logs_btn = make_button(
            "Export", variant="ghost", icon_name="download", small=True,
            tooltip="Save the selected instance's logs to a text file",
        )
        self.export_logs_btn.clicked.connect(self._export_logs)
        self.logs_card.add_action(self.export_logs_btn)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.log_filter = QComboBox()
        for label, value in _LOG_FILTERS:
            self.log_filter.addItem(label, value)
        self.log_filter.currentIndexChanged.connect(lambda _i: self._render_logs())
        self.log_filter.setFixedWidth(166)
        controls.addWidget(self.log_filter)
        self.log_search = SearchField("Filter log text…")
        self.log_search.textChanged.connect(lambda _t: self._render_logs())
        controls.addWidget(self.log_search, 1)
        self.autoscroll = ToggleSwitch(True)
        self.autoscroll.setToolTip("Keep the newest log line visible")
        controls.addWidget(muted("Auto-scroll", small=True))
        controls.addWidget(self.autoscroll)
        self.logs_card.body.addLayout(controls)

        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.log_view.setMaximumBlockCount(_LOG_LIMIT)
        self.log_view.setMinimumHeight(150)
        self.log_view.setFocusPolicy(Qt.ClickFocus)
        self.logs_card.body.addWidget(self.log_view, 1)
        self.log_empty = muted(
            "Select an instance to see its startup, loading, warning and error output.",
            small=True,
            wrap=True,
        )
        self.logs_card.body.addWidget(self.log_empty)
        main.addWidget(self.logs_card, 4)

        # ---- wiring -------------------------------------------------------------------
        self.runtime.instance_added.connect(self._on_instance_added)
        self.runtime.instance_removed.connect(self._on_instance_removed)
        self.runtime.instance_changed.connect(self._on_instance_changed)
        self.runtime.overview_changed.connect(self._on_overview_changed)
        self.runtime.log_added.connect(self._on_log_added)
        self.runtime.logs_cleared.connect(self._on_logs_cleared)
        self.runtime.error_occurred.connect(self._on_runtime_error)
        ctx.backend_status_changed.connect(lambda _caps: self._refresh_rows())
        ctx.backend_checking_changed.connect(lambda _checking: self._refresh_rows())
        ctx.settings_changed.connect(lambda _s: self._refresh_all())
        ctx.library_changed.connect(lambda _s: self._refresh_rows())

        self._ensure_selection()
        self._refresh_all()

    # ================================================================== helpers

    def _refresh_backend_names(self) -> None:
        names: dict[str, str] = {"llama_cpp": "llama.cpp", "external_openai": "OpenAI-compatible (external)"}
        try:
            for info in self.runtime.available_backends(managed_only=False):
                names[str(info["backend_id"])] = str(info["display_name"])
        except Exception:
            pass
        self._backend_names = names

    def _backend_name(self, backend_id: str) -> str:
        names = getattr(self, "_backend_names", {})
        return names.get(str(backend_id or "llama_cpp"), str(backend_id or "llama_cpp"))

    def _is_busy(self, instance_id: str, *, allow_force: bool = False) -> bool:
        action = self._busy.get(instance_id)
        if action is None:
            return False
        return not (allow_force and action in ("start", "stop", "restart", "unload"))

    def _instances(self) -> list[InstanceRecord]:
        return self.runtime.instances()

    def _ensure_selection(self) -> None:
        ids = [record.instance_id for record in self._instances()]
        if self._selected_id in ids:
            return
        if PRIMARY_INSTANCE_ID in ids:
            self._selected_id = PRIMARY_INSTANCE_ID
        elif ids:
            self._selected_id = ids[0]
        else:
            self._selected_id = None

    def _select_instance(self, instance_id: str, *, render_logs: bool = True) -> None:
        if self.runtime.instance(instance_id) is None:
            return
        changed = instance_id != self._selected_id
        self._selected_id = instance_id
        self._refresh_details()
        self._update_log_controls()
        if changed or render_logs:
            self._render_logs()
        else:
            self._update_log_counts()

    # ================================================================== updates

    def _refresh_all(self, *_args: Any) -> None:
        if not hasattr(self, "instances_card"):
            return
        self._refresh_overview()
        self._refresh_rows()
        self._refresh_details()
        self._render_logs()

    def _on_overview_changed(self, _overview: Any) -> None:
        self._refresh_overview()

    def _refresh_overview(self) -> None:
        overview = self.runtime.overview()
        self.tiles["total"].set_value(
            str(overview.get("total", 0)),
            f"{overview.get('stopped', 0)} stopped · {overview.get('queued', 0)} queued · "
            f"{overview.get('unknown', 0)} unknown",
        )
        running = int(overview.get("running", 0)) + int(overview.get("ready", 0))
        self.tiles["running"].set_value(
            str(running),
            f"{overview.get('ready', 0)} ready · {overview.get('stopping', 0)} stopping",
            tone="success" if running else None,
        )
        loading = int(overview.get("loading", 0))
        self.tiles["loading"].set_value(
            str(loading),
            "starting processes or loading weights",
            tone="warning" if loading else None,
        )
        idle = int(overview.get("idle", 0))
        self.tiles["idle"].set_value(
            str(idle),
            "no recent inference activity",
            tone="info" if idle else None,
        )
        failed = int(overview.get("failed", 0))
        self.tiles["failed"].set_value(
            str(failed),
            "inspect logs and last error",
            tone="danger" if failed else None,
        )

    def _refresh_rows(self, *_args: Any) -> None:
        if not hasattr(self, "rows_layout"):
            return
        records = self._instances()
        ids = [record.instance_id for record in records]
        for stale in [iid for iid in self._rows if iid not in ids]:
            row = self._rows.pop(stale)
            self.rows_layout.removeWidget(row)
            row.deleteLater()
        backend_ready = self.ctx.backend_ready()
        for record in records:
            iid = record.instance_id
            row = self._rows.get(iid)
            if row is None:
                row = InstanceRow(self, iid)
                row.selected.connect(self._on_row_selected)
                self._rows[iid] = row
                self.rows_layout.insertWidget(self.rows_layout.count() - 1, row)
            row.update_record(
                record,
                busy=bool(self._busy.get(iid)),
                backend_ready=backend_ready,
            )
        self.empty_state.setVisible(not records)
        transitioning = any(
            record.status_enum in (InstanceStatus.STARTING, InstanceStatus.LOADING, InstanceStatus.STOPPING)
            for record in records
        )
        self.action_bar.setVisible(bool(self._busy) or transitioning)
        count = len(records)
        active = sum(1 for record in records if is_active(record.status))
        self.instance_count_pill.set(
            f"{count} instance{'s' if count != 1 else ''} · {active} active",
            "info" if active else "neutral",
        )

    def _on_row_selected(self, instance_id: str) -> None:
        self._select_instance(instance_id)

    def _on_instance_added(self, record: Any) -> None:
        if not isinstance(record, InstanceRecord):
            return
        if self._selected_id is None or record.is_primary:
            self._selected_id = record.instance_id
        self._refresh_overview()
        self._refresh_rows()
        self._refresh_details()
        self._render_logs()

    def _on_instance_removed(self, instance_id: str) -> None:
        if self._selected_id == instance_id:
            self._selected_id = None
            self._ensure_selection()
        self._refresh_overview()
        self._refresh_rows()
        self._refresh_details()
        self._render_logs()

    def _on_instance_changed(self, record: Any) -> None:
        if not isinstance(record, InstanceRecord):
            return
        if record.instance_id not in self._rows and self.runtime.instance(record.instance_id) is None:
            return
        if self._selected_id is None:
            self._selected_id = record.instance_id
        self._refresh_overview()
        self._refresh_row(record)
        if record.instance_id == self._selected_id:
            self._refresh_details()
            self._update_log_counts()
        self._update_log_controls()

    def _refresh_row(self, record: InstanceRecord) -> None:
        iid = record.instance_id
        row = self._rows.get(iid)
        if row is None:
            self._refresh_rows()
            return
        # Prefer the latest live snapshot from the orchestrator (may contain newer facts).
        latest = self.runtime.instance(iid) or record
        row.update_record(
            latest,
            busy=bool(self._busy.get(iid)),
            backend_ready=self.ctx.backend_ready(),
        )

    def _refresh_details(self) -> None:
        if not hasattr(self, "_detail_values"):
            return
        record = self.runtime.instance(self._selected_id) if self._selected_id else None
        values = self._detail_values
        if record is None:
            for key in values:
                values[key].setText("—")
            self.detail_status_pill.set("No selection", "neutral")
            self.details_card.set_subtitle(
                "Select an instance (or use View logs) to inspect its real configuration and process state."
            )
            self.health_check_btn.setEnabled(False)
            self.copy_endpoint_btn.setEnabled(False)
            return
        status = record.status_enum
        spec = record.spec
        self.detail_status_pill.set(status_label(status), status_tone(status))
        self.details_card.set_subtitle(
            f"Inspecting {record.instance_id} · live state from the runtime orchestrator"
        )

        values["instance"].setText(
            record.instance_id + ("  (primary — managed by Settings → Inference)" if record.is_primary else "")
        )
        model_text = spec.model_name or (Path(spec.model_path).stem if spec.model_path else "Unnamed model")
        if spec.model_id:
            model_text += f"  ·  {spec.model_id}"
        values["model"].setText(model_text)
        values["model_path"].setText(spec.model_path or "—")
        values["model_path"].setToolTip(spec.model_path)

        version = record.backend_version
        backend_line = self._backend_name(spec.backend_id)
        if version:
            backend_line += f"  ·  {version}"
        if spec.executable:
            backend_line += f"\n{spec.executable}"
        values["backend"].setText(backend_line)

        endpoint = record.api_endpoint
        if endpoint:
            endpoint_text = endpoint
            if record.expose_warning or (spec.host not in ("127.0.0.1", "localhost", "::1")):
                endpoint_text += f"\nPublic bind: {record.public_endpoint} (exposed beyond loopback)"
            values["endpoint"].setText(endpoint_text)
            values["endpoint"].setToolTip(endpoint)
            self.copy_endpoint_btn.setEnabled(True)
        else:
            values["endpoint"].setText("No endpoint assigned")
            values["endpoint"].setToolTip("")
            self.copy_endpoint_btn.setEnabled(False)

        lines = [
            f"context {record.effective_context_size:,} tokens · GPU layers {spec.gpu_layers}",
            f"CPU threads {spec.threads or 'auto'} · parallel slots {record.effective_parallel_slots}",
            f"batch {spec.batch_size} / ubatch {spec.ubatch_size} · flash attention {spec.flash_attn}",
            f"startup timeout {spec.startup_timeout_s}s · host {spec.host}:{spec.port}",
        ]
        if record.server_n_ctx or record.server_slots or record.server_model_id:
            lines.append(
                f"reported by server: n_ctx {record.server_n_ctx or '—'} · slots "
                f"{record.server_slots or '—'} · model {record.server_model_id or '—'}"
            )
        if spec.extra_args:
            lines.append(f"extra args: {spec.extra_args}")
        values["configuration"].setText("\n".join(lines))

        if record.launch_args:
            values["launch_args"].setText(subprocess.list2cmdline(record.launch_args))
        else:
            values["launch_args"].setText("No process launched yet.")

        process_bits = []
        if record.pid:
            process_bits.append(f"PID {record.pid}")
            process_bits.append("owned by this app" if record.owned_process else "ownership not confirmed")
        else:
            process_bits.append("No managed process")
        if record.exit_code is not None:
            process_bits.append(f"exit code {record.exit_code}")
        if record.listening_url:
            process_bits.append(f"listening {record.listening_url}")
        if record.gpu_backend or record.gpu_device:
            gpu_line = f"GPU {record.gpu_backend or 'backend unknown'} · {record.gpu_device or 'device unknown'}"
            if record.gpu_layers is not None:
                gpu_line += f" · offload {record.gpu_layers}/{record.gpu_total_layers or '?'} layers"
            process_bits.append(gpu_line)
        values["process"].setText("\n".join(process_bits))

        timing_lines = [
            f"started {fmt_datetime(record.started_at)}" if record.started_at else "not started",
            f"uptime {fmt_uptime(record.uptime_s)} · last activity {fmt_ago(record.last_activity_at)}",
        ]
        values["timing"].setText("\n".join(timing_lines))

        if record.health_ok is True:
            latency = (
                f" · {record.health_latency_ms:.0f} ms"
                if record.health_latency_ms is not None else ""
            )
            checked = (
                f" · checked {fmt_clock(record.health_checked_at)}"
                if record.health_checked_at else ""
            )
            health_text = f"Healthy{latency}{checked} · {record.health_detail or 'ok'}"
        elif record.health_ok is False:
            health_text = f"Unhealthy · {record.health_detail or 'no detail'}"
            if record.health_checked_at:
                health_text += f" · checked {fmt_clock(record.health_checked_at)}"
        else:
            health_text = "Not checked yet"
        values["health"].setText(health_text)

        warning_lines = list(record.startup_warnings)
        if record.expose_warning:
            warning_lines.insert(
                0,
                f"Listening on {spec.host} exposes the API beyond this computer. "
                "Anyone who can reach it can use the model.",
            )
        values["warnings"].setText("\n".join(warning_lines) if warning_lines else "None")
        if warning_lines:
            values["warnings"].setStyleSheet(f"font-size: 9pt; color: {active_palette().warning};")
        else:
            values["warnings"].setStyleSheet("font-size: 9pt;")

        error_bits = []
        if record.last_error:
            error_bits.append(record.last_error)
        if record.status_detail:
            error_bits.append(record.status_detail)
        values["error"].setText("\n".join(error_bits) if error_bits else "None")
        if record.last_error or status == InstanceStatus.FAILED:
            values["error"].setStyleSheet(f"font-size: 9pt; color: {active_palette().danger};")
        else:
            values["error"].setStyleSheet("font-size: 9pt;")

        self.health_check_btn.setEnabled(
            status in (InstanceStatus.READY, InstanceStatus.RUNNING, InstanceStatus.IDLE)
        )

    # ================================================================== actions

    def _show_error(self, message: str) -> None:
        self._last_error_text = message
        self.error_banner.set_message(message, "error")
        self.error_banner.set_action("Dismiss", self._dismiss_error)
        self.error_banner.show()

    def _dismiss_error(self) -> None:
        self._last_error_text = ""
        self.error_banner.hide()

    def _run_action(
        self,
        instance_id: str,
        action: str,
        callback: Callable[[], Any],
        *,
        success_message: str = "",
    ) -> None:
        if instance_id in self._busy:
            return
        self._busy[instance_id] = action
        self._refresh_rows()
        self._refresh_details()
        try:
            callback()
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            log.warning("Runtime action %s failed for %s: %s", action, instance_id, message)
            self._show_error(message)
            self.ctx.notify(message, "error")
        else:
            self._dismiss_error()
            if success_message:
                self.ctx.notify(success_message, "info")
        finally:
            self._busy.pop(instance_id, None)
            self._refresh_overview()
            self._refresh_rows()
            self._refresh_details()
            self._update_log_controls()

    def _on_start(self, instance_id: str) -> None:
        record = self.runtime.instance(instance_id)
        name = record.spec.model_name if record is not None else instance_id
        self._run_action(
            instance_id, "start",
            lambda: self.runtime.start_instance(instance_id),
            success_message=f"Starting {name}…",
        )

    def _on_stop(self, instance_id: str) -> None:
        self._run_action(
            instance_id, "stop",
            lambda: self.runtime.stop_instance(instance_id),
            success_message="Stopping instance…",
        )

    def _on_force_stop(self, instance_id: str) -> None:
        self._run_action(
            instance_id, "force",
            lambda: self.runtime.force_stop_instance(instance_id),
            success_message="Force-stopping instance process tree…",
        )

    def _on_restart(self, instance_id: str) -> None:
        self._run_action(
            instance_id, "restart",
            lambda: self.runtime.restart_instance(instance_id),
            success_message="Restart requested.",
        )

    def _on_unload(self, instance_id: str) -> None:
        self._run_action(
            instance_id, "unload",
            lambda: self.runtime.unload_instance(instance_id),
        )

    def _on_view_logs(self, instance_id: str) -> None:
        self._select_instance(instance_id)
        self.log_view.setFocus()

    def _on_configure(self, instance_id: str) -> None:
        record = self.runtime.instance(instance_id)
        if record is None:
            return
        dialog = InstanceDialog(self.ctx, record, self)
        dialog.exec()
        self._refresh_all()

    def _new_instance(self) -> None:
        dialog = InstanceDialog(self.ctx, None, self)
        if dialog.exec() == QDialog.Accepted:
            created = dialog.created_instance_id
            if created:
                self._selected_id = created
            self._refresh_all()
            if created:
                self.ctx.notify(f"Created runtime instance {created}.", "success")

    def _on_remove(self, instance_id: str) -> None:
        if not confirm(
            self,
            "Remove runtime instance",
            f"Remove instance {instance_id} and its saved configuration? Its log buffer will be deleted too.",
            "Remove",
            danger=True,
        ):
            return
        self._run_action(
            instance_id, "remove",
            lambda: self.runtime.remove_instance(instance_id),
            success_message=f"Removed {instance_id}.",
        )
        if self._selected_id == instance_id:
            self._selected_id = None
            self._ensure_selection()
            self._refresh_all()

    def _check_selected_health(self) -> None:
        if not self._selected_id:
            return
        record = self.runtime.instance(self._selected_id)
        if record is None:
            return
        if record.status_enum not in (
            InstanceStatus.READY, InstanceStatus.RUNNING, InstanceStatus.IDLE
        ):
            return
        try:
            self.runtime.check_health(self._selected_id)
        except Exception as exc:
            self._show_error(str(exc) or "Health check could not be scheduled.")

    def _copy_endpoint(self) -> None:
        record = self.runtime.instance(self._selected_id) if self._selected_id else None
        if record is None or not record.api_endpoint:
            return
        QApplication.clipboard().setText(record.api_endpoint)
        self.ctx.notify(f"Copied API endpoint {record.api_endpoint}", "success")

    # ================================================================== logs

    def _matches_log(self, entry: dict[str, Any]) -> bool:
        filter_key = self.log_filter.currentData() if hasattr(self, "log_filter") else "all"
        level = str(entry.get("level", "info")).lower()
        kind = str(entry.get("kind", "info")).lower()
        if filter_key == "problems" and level not in ("error", "warning"):
            return False
        if filter_key == "error" and level != "error":
            return False
        if filter_key == "warning" and level != "warning":
            return False
        if filter_key == "lifecycle" and kind not in ("lifecycle", "command", "recovery", "warning", "error"):
            return False
        needle = self.log_search.text().strip().lower() if hasattr(self, "log_search") else ""
        if needle:
            haystack = f"{entry.get('text', '')} {kind} {level}".lower()
            if needle not in haystack:
                return False
        return True

    def _format_log_html(self, entry: dict[str, Any]) -> str:
        p = active_palette()
        level = str(entry.get("level", "info")).lower()
        kind = str(entry.get("kind", "lifecycle")).lower()
        ts = entry.get("ts")
        stamp = fmt_clock(ts) if isinstance(ts, (int, float)) else "--:--:--"
        color = {
            "error": p.danger,
            "warning": p.warning,
            "success": p.success,
        }.get(level, p.text2 if kind != "stdout" else p.text)
        prefix = f"{stamp}  {level.upper():<7} [{kind}] "
        text = f"{prefix}{entry.get('text', '')}"
        return (
            f'<span style="color:{color}; white-space:pre-wrap;">'
            f"{html.escape(text)}</span>"
        )

    def _selected_logs(self) -> list[dict[str, Any]]:
        if not self._selected_id:
            return []
        return self.runtime.logs(self._selected_id)

    def _render_logs(self) -> None:
        if not hasattr(self, "log_view"):
            return
        entries = self._selected_logs()
        self.log_view.clear()
        visible = [entry for entry in entries if self._matches_log(entry)]
        if len(visible) > _LOG_LIMIT:
            visible = visible[-_LOG_LIMIT:]
        for entry in visible:
            self.log_view.appendHtml(self._format_log_html(entry))
        self.log_view.setVisible(bool(visible))
        if self._selected_id is None:
            empty_text = "Select an instance to see its startup, loading, warning and error output."
        elif not entries:
            empty_text = "No log lines yet for this instance. Start it to see real backend output here."
        elif not visible:
            empty_text = "No log lines match the current filter."
        else:
            empty_text = ""
        self.log_empty.setText(empty_text)
        self.log_empty.setVisible(bool(empty_text))
        self._known_log_key = (self._selected_id or "", len(entries))
        self._update_log_controls()
        if self.autoscroll.isChecked() and visible:
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def _on_log_added(self, instance_id: str, entry: Any) -> None:
        if not isinstance(entry, dict) or instance_id != self._selected_id:
            return
        self._update_log_counts()
        if not self._matches_log(entry):
            return
        if self.log_empty.isVisible():
            self.log_empty.hide()
            self.log_view.show()
        sb = self.log_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        self.log_view.appendHtml(self._format_log_html(entry))
        if self.autoscroll.isChecked() and at_bottom:
            sb.setValue(sb.maximum())

    def _on_logs_cleared(self, instance_id: str) -> None:
        if instance_id != self._selected_id:
            return
        self.log_view.clear()
        self._known_log_key = (instance_id, 0)
        self._render_logs()

    def _update_log_controls(self) -> None:
        if not hasattr(self, "logs_card"):
            return
        record = self.runtime.instance(self._selected_id) if self._selected_id else None
        if record is None:
            self.logs_card.set_subtitle(
                "Select an instance to inspect its isolated runtime log buffer."
            )
        else:
            name = record.spec.model_name or record.instance_id
            self.logs_card.set_subtitle(
                f"Selected: {name} ({record.instance_id}) · isolated buffer, newest lines shown"
            )
        self._update_log_counts()

    def _update_log_counts(self) -> None:
        if not hasattr(self, "log_count_pill"):
            return
        if not self._selected_id:
            errors = warnings = total = 0
        else:
            errors, warnings = self.runtime.log_counts(self._selected_id)
            total = len(self.runtime.logs(self._selected_id))
        tone = "danger" if errors else ("warning" if warnings else "neutral")
        self.log_count_pill.set(
            f"{errors} error{'s' if errors != 1 else ''} · {warnings} warning{'s' if warnings != 1 else ''}",
            tone,
        )
        has_logs = total > 0
        self.clear_logs_btn.setEnabled(has_logs)
        self.copy_logs_btn.setEnabled(has_logs)
        self.export_logs_btn.setEnabled(has_logs)

    def _clear_logs(self) -> None:
        if not self._selected_id:
            return
        if not self.runtime.logs(self._selected_id):
            return
        if not confirm(
            self,
            "Clear instance logs",
            f"Remove all captured log lines for {self._selected_id}?",
            "Clear logs",
        ):
            return
        try:
            self.runtime.clear_logs(self._selected_id)
        except Exception as exc:
            self._show_error(str(exc) or "Logs could not be cleared.")
            return
        self._render_logs()

    def _copy_logs(self) -> None:
        if not self._selected_id:
            return
        entries = self._selected_logs()
        if not entries:
            return
        text = self.runtime.export_logs(self._selected_id)
        QApplication.clipboard().setText(text)
        self.ctx.notify(f"Copied {len(entries)} log line(s) to clipboard.", "success")

    def _export_logs(self) -> None:
        if not self._selected_id:
            return
        entries = self._selected_logs()
        if not entries:
            return
        default_name = f"runtime-{self._selected_id}-logs.txt"
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Export instance logs",
            default_name,
            "Text files (*.txt);;All files (*)",
        )
        if not path:
            return
        try:
            Path(path).write_text(self.runtime.export_logs(self._selected_id), encoding="utf-8")
        except Exception as exc:
            self._show_error(f"Could not export logs: {exc}")
            return
        self.ctx.notify(f"Exported logs to {path}", "success")

    # ================================================================== runtime events

    def _on_runtime_error(self, instance_id: str, message: str, detail: str) -> None:
        if not message:
            return
        text = f"{instance_id}: {message}"
        if detail:
            text += f" — {elide(detail.replace(chr(10), ' '), 180)}"
        self._show_error(text)
        if instance_id == PRIMARY_INSTANCE_ID:
            # Primary also surfaces via the legacy Server page; keep the banner
            # informative without duplicating toast spam from background health.
            self._refresh_overview()
            self._refresh_rows()
            if instance_id == self._selected_id:
                self._refresh_details()

    def on_show(self, payload: Any = None) -> None:
        self._ensure_selection()
        self._refresh_all()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        self._refresh_all()


__all__ = ["InstanceDialog", "InstanceRow", "RuntimePage"]
