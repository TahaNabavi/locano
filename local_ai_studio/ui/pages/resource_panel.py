"""Resource monitoring, budgets, alerts and scheduler panel.

The panel is a thin view over real services:

* ``ResourceMonitorService`` (attached to ``SystemMonitor`` sampling) provides
  global + per-instance resource samples, alerts, bounded history and events.
* ``RuntimeOrchestrator`` provides budgets, global/scheduler/idle policies,
  the launch queue and pre-launch memory estimates.

Every value shown is either measured, process-attributed, explicitly marked
estimated, or labelled unavailable. No hardware value is invented here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...runtime.budgets import (
    AlertThresholds,
    GlobalResourcePolicy,
    IdleUnloadPolicy,
    InstanceBudget,
    SchedulerPolicy,
)
from ...runtime.state import status_label, status_tone
from ...services.resource_monitor import (
    SOURCE_ATTRIBUTED,
    SOURCE_ESTIMATED,
    SOURCE_LABELS,
    SOURCE_MEASURED,
    SOURCE_UNAVAILABLE,
)
from ..charts import ChartSeries, LineChart
from ..theme import active_palette
from ..widgets import (
    Card,
    Pill,
    StatTile,
    fmt_ago,
    fmt_clock,
    human_bytes,
    make_button,
    muted,
)

log = logging.getLogger(__name__)

_MIB = 1024 * 1024
_PRIORITIES = (
    ("Critical", "critical"),
    ("High", "high"),
    ("Normal", "normal"),
    ("Low", "low"),
)
_IDLE_MODES = (
    ("Disabled", "disabled"),
    ("Idle timeout", "idle_timeout"),
    ("Only when resources are needed", "when_resources_needed"),
)
_IDLE_SHORT = {
    "disabled": "disabled",
    "idle_timeout": "idle timeout",
    "when_resources_needed": "when needed",
}
_SOURCE_SHORT = {
    SOURCE_MEASURED: "measured",
    SOURCE_ATTRIBUTED: "attributed",
    SOURCE_ESTIMATED: "estimated",
    SOURCE_UNAVAILABLE: "unavailable",
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _bytes_to_mib(value: int | None) -> int:
    if not value:
        return 0
    return max(1, int(round(float(value) / _MIB)))


def _mib_to_bytes(value: int) -> int | None:
    if not value or value <= 0:
        return None
    return int(value) * _MIB


def _source_short(source: str | None) -> str:
    return _SOURCE_SHORT.get(str(source or ""), str(source or "unavailable"))


def _fmt_measurement(value: Any, source: str | None, formatter: Any) -> str:
    if value is None:
        return "— (unavailable)"
    try:
        text = formatter(value)
    except Exception:
        text = str(value)
    return f"{text} ({_source_short(source)})"


def _fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f} %"


def _fmt_alert_value(value: Any, unit: str) -> str:
    if value is None:
        return "—"
    unit = str(unit or "")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return f"{value} {unit}".strip()
    if unit in ("%", "percent"):
        return f"{number:.1f} %"
    if unit in ("bytes", "B"):
        return human_bytes(int(number))
    if unit in ("°C", "C", "c"):
        return f"{number:.0f} °C"
    if unit in ("W", "w"):
        return f"{number:.1f} W"
    return f"{number:g} {unit}".strip()


def _clean_detail(detail: Any, limit: int = 180) -> str:
    if not isinstance(detail, dict):
        return str(detail or "")
    parts: list[str] = []
    for key, value in detail.items():
        if isinstance(value, (list, tuple)):
            rendered = ", ".join(str(v) for v in value[:4])
            if len(value) > 4:
                rendered += "…"
        elif isinstance(value, dict):
            rendered = "{" + ", ".join(f"{k}={v}" for k, v in list(value.items())[:4]) + "}"
        else:
            rendered = str(value)
        parts.append(f"{key}={rendered}")
    text = ", ".join(parts)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _configure_table(table: QTableWidget, headers: list[str], *, stretch_col: int | None = 1) -> None:
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    header = table.horizontalHeader()
    header.setHighlightSections(False)
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    if stretch_col is not None and 0 <= stretch_col < len(headers):
        header.setSectionResizeMode(stretch_col, QHeaderView.ResizeMode.Stretch)
    header.setStretchLastSection(True)


def _table_item(text: str, *, tooltip: str = "", data: Any = None, right: bool = False) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if tooltip:
        item.setToolTip(tooltip)
    if data is not None:
        item.setData(Qt.ItemDataRole.UserRole, data)
    if right:
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return item


# ---------------------------------------------------------------------------
# Dialogs
# ---------------------------------------------------------------------------


class _TextDialog(QDialog):
    """Read-only selectable text dialog used for reports."""

    def __init__(self, title: str, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(680, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setPlainText(text)
        view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(view, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


def _budget_form_field(
    label: str,
    spin: QSpinBox,
    *,
    tooltip: str = "",
) -> tuple[QLabel, QSpinBox]:
    spin.setRange(0, 16_000_000)
    spin.setSingleStep(128)
    spin.setSuffix(" MiB")
    spin.setSpecialValueText("No limit")
    if tooltip:
        spin.setToolTip(tooltip)
    lbl = QLabel(label)
    lbl.setToolTip(tooltip)
    return lbl, spin


class BudgetDialog(QDialog):
    """Edit soft budgets for one runtime instance."""

    def __init__(self, ctx: Any, instance_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.instance_id = instance_id
        self.setWindowTitle(f"Resource budget · {instance_id}")
        self.setMinimumWidth(460)
        record = ctx.runtime.instance(instance_id)
        budget = ctx.runtime.get_budget(instance_id)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        name = ""
        if record is not None:
            name = record.spec.model_name or Path(record.spec.model_path).stem
        title = QLabel(f"Budget for {instance_id}" + (f" · {name}" if name else ""))
        title.setObjectName("CardTitle")
        root.addWidget(title)
        note = muted(
            "Budgets are soft policy targets, not hard hardware caps. Measured usage, "
            "configured launch limits and budget checks stay separate; the scheduler "
            "uses these values for admission warnings, alerts and idle-unload protection.",
            small=True,
            wrap=True,
        )
        root.addWidget(note)

        form = QFormLayout()
        form.setSpacing(8)
        self.max_ram_spin = QSpinBox()
        form.addRow(
            *_budget_form_field(
                "Max RAM (soft)", self.max_ram_spin,
                tooltip="Soft limit for the instance's attributed working set.",
            )
        )
        self.soft_vram_spin = QSpinBox()
        form.addRow(
            *_budget_form_field(
                "Soft VRAM", self.soft_vram_spin,
                tooltip="Soft limit for process-attributed GPU memory. VRAM is never hard-capped.",
            )
        )
        self.max_context_spin = QSpinBox()
        self.max_context_spin.setRange(0, 16_000_000)
        self.max_context_spin.setSingleStep(1024)
        self.max_context_spin.setSpecialValueText("No limit")
        self.max_context_spin.setToolTip("Soft maximum context length (tokens) for budget checks.")
        form.addRow("Max context length", self.max_context_spin)
        self.cpu_threads_spin = QSpinBox()
        self.cpu_threads_spin.setRange(0, 4096)
        self.cpu_threads_spin.setSpecialValueText("No limit")
        form.addRow("CPU threads", self.cpu_threads_spin)
        self.gpu_offload_spin = QSpinBox()
        self.gpu_offload_spin.setRange(-1, 9999)
        self.gpu_offload_spin.setSpecialValueText("No limit")
        self.gpu_offload_spin.setToolTip(
            "Soft maximum GPU layers. -1 means no limit; 0 means no GPU offload."
        )
        form.addRow("GPU offload layers", self.gpu_offload_spin)
        self.min_free_ram_spin = QSpinBox()
        form.addRow(
            *_budget_form_field(
                "Min free system RAM", self.min_free_ram_spin,
                tooltip="Preferred free system memory to keep while this instance runs.",
            )
        )
        self.priority_combo = QComboBox()
        for label, value in _PRIORITIES:
            self.priority_combo.addItem(label, value)
        self.priority_combo.setToolTip(
            "Queue and idle-unload order. Critical instances are never auto-unloaded."
        )
        form.addRow("Priority", self.priority_combo)
        self.protected_check = QCheckBox("Never auto-unload this instance")
        form.addRow("Protection", self.protected_check)
        root.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        # Load existing values.
        self.max_ram_spin.setValue(_bytes_to_mib(budget.max_ram_bytes))
        self.soft_vram_spin.setValue(_bytes_to_mib(budget.soft_vram_bytes))
        self.max_context_spin.setValue(int(budget.max_context_length or 0))
        self.cpu_threads_spin.setValue(int(budget.cpu_threads or 0))
        self.gpu_offload_spin.setValue(
            int(budget.gpu_offload) if budget.gpu_offload is not None else -1
        )
        self.min_free_ram_spin.setValue(_bytes_to_mib(budget.min_free_system_memory_bytes))
        index = self.priority_combo.findData(budget.priority)
        if index >= 0:
            self.priority_combo.setCurrentIndex(index)
        self.protected_check.setChecked(bool(budget.protected))

    def build_budget(self) -> InstanceBudget:
        offload = int(self.gpu_offload_spin.value())
        return InstanceBudget(
            instance_id=self.instance_id,
            max_ram_bytes=_mib_to_bytes(int(self.max_ram_spin.value())),
            soft_vram_bytes=_mib_to_bytes(int(self.soft_vram_spin.value())),
            max_context_length=(int(self.max_context_spin.value()) or None),
            cpu_threads=(int(self.cpu_threads_spin.value()) or None),
            gpu_offload=(offload if offload >= 0 else None),
            min_free_system_memory_bytes=_mib_to_bytes(int(self.min_free_ram_spin.value())),
            priority=str(self.priority_combo.currentData() or "normal"),
            protected=bool(self.protected_check.isChecked()),
        )


class PoliciesDialog(QDialog):
    """Global resource policy, scheduler, idle-unload and alert thresholds."""

    def __init__(self, ctx: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Resource policies & alert thresholds")
        self.resize(560, 560)
        runtime = ctx.runtime
        monitor = getattr(ctx, "resource_monitor", None)
        policy = runtime.global_policy()
        sched = runtime.scheduler_policy()
        idle = runtime.idle_unload_policy()
        thresholds = getattr(monitor, "thresholds", None) or AlertThresholds()

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        root.addWidget(tabs, 1)

        # ---- global policy -------------------------------------------------
        global_tab = QWidget()
        gform = QFormLayout(global_tab)
        gform.setSpacing(8)
        self.max_vram_util = QDoubleSpinBox()
        self.max_vram_util.setRange(1.0, 100.0)
        self.max_vram_util.setDecimals(1)
        self.max_vram_util.setSuffix(" %")
        self.max_vram_util.setValue(float(policy.max_vram_utilization_percent))
        gform.addRow("Max recommended VRAM utilization", self.max_vram_util)
        self.max_ram_util = QDoubleSpinBox()
        self.max_ram_util.setRange(1.0, 100.0)
        self.max_ram_util.setDecimals(1)
        self.max_ram_util.setSuffix(" %")
        self.max_ram_util.setValue(float(policy.max_ram_utilization_percent))
        gform.addRow("Max recommended RAM utilization", self.max_ram_util)
        self.reserved_vram = QSpinBox()
        self.reserved_vram.setRange(0, 16_000_000)
        self.reserved_vram.setSingleStep(128)
        self.reserved_vram.setSuffix(" MiB")
        self.reserved_vram.setValue(_bytes_to_mib(policy.reserved_free_vram_bytes))
        gform.addRow("Reserved free VRAM", self.reserved_vram)
        self.reserved_ram = QSpinBox()
        self.reserved_ram.setRange(0, 16_000_000)
        self.reserved_ram.setSingleStep(256)
        self.reserved_ram.setSuffix(" MiB")
        self.reserved_ram.setValue(_bytes_to_mib(policy.reserved_free_ram_bytes))
        gform.addRow("Reserved free RAM", self.reserved_ram)
        self.max_active = QSpinBox()
        self.max_active.setRange(0, 1024)
        self.max_active.setSpecialValueText("No limit")
        self.max_active.setValue(int(policy.max_active_instances or 0))
        gform.addRow("Max active instances", self.max_active)
        self.safety_margin = QDoubleSpinBox()
        self.safety_margin.setRange(0.0, 50.0)
        self.safety_margin.setDecimals(1)
        self.safety_margin.setSuffix(" %")
        self.safety_margin.setValue(float(policy.default_safety_margin_percent))
        gform.addRow("Default estimate safety margin", self.safety_margin)
        self.enforce_admission = QCheckBox("Enforce admission checks before launching")
        self.enforce_admission.setChecked(bool(policy.enforce_admission))
        gform.addRow("Admission", self.enforce_admission)
        self.allow_queue = QCheckBox("Queue launches when resources are currently insufficient")
        self.allow_queue.setChecked(bool(policy.allow_queue))
        gform.addRow("Queueing", self.allow_queue)
        self.require_verified = QCheckBox("Require verified GGUF metadata for admission")
        self.require_verified.setChecked(bool(policy.require_verified_estimate))
        gform.addRow("Verification", self.require_verified)
        tabs.addTab(global_tab, "Global policy")

        # ---- scheduler -----------------------------------------------------
        sched_tab = QWidget()
        sform = QFormLayout(sched_tab)
        sform.setSpacing(8)
        self.scheduler_enabled = QCheckBox("Enable smart resource scheduler")
        self.scheduler_enabled.setChecked(bool(sched.enabled))
        sform.addRow("Scheduler", self.scheduler_enabled)
        self.max_queue = QSpinBox()
        self.max_queue.setRange(1, 1000)
        self.max_queue.setValue(int(sched.max_queue_size))
        sform.addRow("Max queue size", self.max_queue)
        self.max_retries = QSpinBox()
        self.max_retries.setRange(0, 50)
        self.max_retries.setValue(int(sched.max_retries))
        sform.addRow("Max launch retries", self.max_retries)
        self.retry_delay = QDoubleSpinBox()
        self.retry_delay.setRange(0.0, 300.0)
        self.retry_delay.setDecimals(1)
        self.retry_delay.setSuffix(" s")
        self.retry_delay.setValue(float(sched.retry_delay_s))
        sform.addRow("Retry delay base", self.retry_delay)
        tabs.addTab(sched_tab, "Scheduler")

        # ---- idle unload ---------------------------------------------------
        idle_tab = QWidget()
        iform = QFormLayout(idle_tab)
        iform.setSpacing(8)
        self.idle_mode = QComboBox()
        for label, value in _IDLE_MODES:
            self.idle_mode.addItem(label, value)
        idx = self.idle_mode.findData(idle.mode)
        if idx >= 0:
            self.idle_mode.setCurrentIndex(idx)
        iform.addRow("Idle unload mode", self.idle_mode)
        self.idle_seconds = QDoubleSpinBox()
        self.idle_seconds.setRange(1.0, 86_400.0)
        self.idle_seconds.setDecimals(0)
        self.idle_seconds.setSuffix(" s")
        self.idle_seconds.setValue(float(idle.idle_seconds))
        iform.addRow("Idle duration", self.idle_seconds)
        self.protect_primary = QCheckBox("Protect the primary instance")
        self.protect_primary.setChecked(bool(idle.protect_primary))
        iform.addRow("Primary", self.protect_primary)
        self.protected_instances = QLineEdit(", ".join(idle.protected_instances))
        self.protected_instances.setPlaceholderText("instance_id, instance_id")
        iform.addRow("Protected instances", self.protected_instances)
        self.active_guard = QDoubleSpinBox()
        self.active_guard.setRange(0.0, 3600.0)
        self.active_guard.setDecimals(1)
        self.active_guard.setSuffix(" s")
        self.active_guard.setValue(float(idle.active_guard_seconds))
        iform.addRow("Active guard window", self.active_guard)
        self.active_cpu = QDoubleSpinBox()
        self.active_cpu.setRange(0.0, 100.0)
        self.active_cpu.setDecimals(1)
        self.active_cpu.setSuffix(" %")
        self.active_cpu.setValue(float(idle.active_cpu_percent))
        iform.addRow("Active CPU threshold", self.active_cpu)
        self.check_interval = QDoubleSpinBox()
        self.check_interval.setRange(0.5, 600.0)
        self.check_interval.setDecimals(1)
        self.check_interval.setSuffix(" s")
        self.check_interval.setValue(float(idle.check_interval_s))
        iform.addRow("Check interval", self.check_interval)
        tabs.addTab(idle_tab, "Idle unload")

        # ---- alert thresholds ----------------------------------------------
        alerts_tab = QWidget()
        aform = QFormLayout(alerts_tab)
        aform.setSpacing(8)
        self.alerts_enabled = QCheckBox("Evaluate resource alerts on each sample")
        self.alerts_enabled.setChecked(bool(thresholds.enabled))
        aform.addRow("Alerts", self.alerts_enabled)
        self.vram_high = QDoubleSpinBox()
        self.vram_high.setRange(1.0, 100.0)
        self.vram_high.setDecimals(1)
        self.vram_high.setSuffix(" %")
        self.vram_high.setValue(float(thresholds.vram_high_percent))
        aform.addRow("High VRAM utilization", self.vram_high)
        self.ram_high = QDoubleSpinBox()
        self.ram_high.setRange(1.0, 100.0)
        self.ram_high.setDecimals(1)
        self.ram_high.setSuffix(" %")
        self.ram_high.setValue(float(thresholds.ram_high_percent))
        aform.addRow("High RAM utilization", self.ram_high)
        self.low_ram = QSpinBox()
        self.low_ram.setRange(0, 16_000_000)
        self.low_ram.setSingleStep(256)
        self.low_ram.setSuffix(" MiB")
        self.low_ram.setValue(_bytes_to_mib(thresholds.low_available_ram_bytes))
        aform.addRow("Low available system RAM", self.low_ram)
        self.low_vram = QSpinBox()
        self.low_vram.setRange(0, 16_000_000)
        self.low_vram.setSingleStep(128)
        self.low_vram.setSuffix(" MiB")
        self.low_vram.setValue(_bytes_to_mib(thresholds.low_available_vram_bytes))
        aform.addRow("Low available VRAM", self.low_vram)
        self.sudden_increase = QDoubleSpinBox()
        self.sudden_increase.setRange(1.0, 100.0)
        self.sudden_increase.setDecimals(1)
        self.sudden_increase.setSuffix(" %")
        self.sudden_increase.setValue(float(thresholds.sudden_increase_percent))
        aform.addRow("Sudden increase", self.sudden_increase)
        self.gpu_pressure = QDoubleSpinBox()
        self.gpu_pressure.setRange(1.0, 100.0)
        self.gpu_pressure.setDecimals(1)
        self.gpu_pressure.setSuffix(" %")
        self.gpu_pressure.setValue(float(thresholds.gpu_pressure_percent))
        aform.addRow("GPU pressure threshold", self.gpu_pressure)
        self.gpu_temp_high = QDoubleSpinBox()
        self.gpu_temp_high.setRange(1.0, 150.0)
        self.gpu_temp_high.setDecimals(1)
        self.gpu_temp_high.setSuffix(" °C")
        self.gpu_temp_high.setValue(float(thresholds.gpu_temp_high_c))
        aform.addRow("High GPU temperature", self.gpu_temp_high)
        self.dedupe_cooldown = QDoubleSpinBox()
        self.dedupe_cooldown.setRange(0.0, 3600.0)
        self.dedupe_cooldown.setDecimals(0)
        self.dedupe_cooldown.setSuffix(" s")
        self.dedupe_cooldown.setValue(float(thresholds.dedupe_cooldown_s))
        aform.addRow("Alert dedupe cooldown", self.dedupe_cooldown)
        tabs.addTab(alerts_tab, "Alert thresholds")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _apply(self) -> None:
        ctx = self.ctx
        try:
            ctx.runtime.set_global_policy(
                GlobalResourcePolicy(
                    max_vram_utilization_percent=float(self.max_vram_util.value()),
                    max_ram_utilization_percent=float(self.max_ram_util.value()),
                    reserved_free_vram_bytes=_mib_to_bytes(int(self.reserved_vram.value())) or 0,
                    reserved_free_ram_bytes=_mib_to_bytes(int(self.reserved_ram.value())) or 0,
                    max_active_instances=int(self.max_active.value()),
                    default_safety_margin_percent=float(self.safety_margin.value()),
                    enforce_admission=bool(self.enforce_admission.isChecked()),
                    allow_queue=bool(self.allow_queue.isChecked()),
                    require_verified_estimate=bool(self.require_verified.isChecked()),
                )
            )
            ctx.runtime.set_scheduler_policy(
                SchedulerPolicy(
                    enabled=bool(self.scheduler_enabled.isChecked()),
                    max_queue_size=int(self.max_queue.value()),
                    max_retries=int(self.max_retries.value()),
                    retry_delay_s=float(self.retry_delay.value()),
                )
            )
            raw_protected = str(self.protected_instances.text() or "")
            protected = [part.strip() for part in raw_protected.split(",") if part.strip()]
            ctx.runtime.set_idle_unload_policy(
                IdleUnloadPolicy(
                    mode=str(self.idle_mode.currentData() or "disabled"),
                    idle_seconds=float(self.idle_seconds.value()),
                    protected_instances=protected,
                    protect_primary=bool(self.protect_primary.isChecked()),
                    active_guard_seconds=float(self.active_guard.value()),
                    active_cpu_percent=float(self.active_cpu.value()),
                    check_interval_s=float(self.check_interval.value()),
                )
            )
            thresholds = AlertThresholds(
                enabled=bool(self.alerts_enabled.isChecked()),
                vram_high_percent=float(self.vram_high.value()),
                ram_high_percent=float(self.ram_high.value()),
                low_available_ram_bytes=_mib_to_bytes(int(self.low_ram.value())) or 0,
                low_available_vram_bytes=_mib_to_bytes(int(self.low_vram.value())) or 0,
                sudden_increase_percent=float(self.sudden_increase.value()),
                gpu_pressure_percent=float(self.gpu_pressure.value()),
                gpu_temp_high_c=float(self.gpu_temp_high.value()),
                dedupe_cooldown_s=float(self.dedupe_cooldown.value()),
            )
            monitor = getattr(ctx, "resource_monitor", None)
            if monitor is not None:
                monitor.update_settings(alert_thresholds=thresholds, persist=True)
        except Exception as exc:
            ctx.notify(f"Could not save resource policies: {exc}", "error")
            return
        ctx.notify("Resource policies and alert thresholds saved.", "success")
        self.accept()


def _format_report(report: Any) -> str:
    est = getattr(report, "estimate", None)
    lines: list[str] = []
    lines.append("Pre-launch resource estimate (approximate — configuration is not changed)")
    lines.append("=" * 78)
    lines.append(f"Instance: {getattr(report, 'instance_id', '') or '—'}")
    model_name = getattr(report, "model_name", "") or (
        Path(str(getattr(report, "model_path", "") or "")).name
    )
    lines.append(f"Model: {model_name or '—'}")
    lines.append(f"Model file: {getattr(report, 'model_path', '') or '—'}")
    metadata_ok = bool(getattr(report, "metadata_available", False))
    lines.append(
        "GGUF metadata: "
        + (
            f"parsed ({getattr(est, 'metadata_source', '') or 'metadata'})"
            if metadata_ok
            else f"unavailable — {getattr(report, 'insufficient_metadata_reason', '') or 'insufficient metadata'}"
        )
    )
    if est is not None:
        lines.append(
            "Architecture: "
            f"{getattr(est, 'architecture', '') or 'unknown'} · quantization "
            f"{getattr(est, 'quantization', '') or 'unknown'} · layers "
            f"{getattr(est, 'layer_count', 0) or 'unknown'} · confidence "
            f"{getattr(est, 'confidence', 'low')}"
        )
        lines.append(
            "Configuration: "
            f"context {getattr(est, 'context_size', 0):,} tokens · batch "
            f"{getattr(est, 'batch_size', 0)} / ubatch {getattr(est, 'ubatch_size', 0)} · "
            f"parallel {getattr(est, 'parallel', 1)} · GPU layers "
            f"{getattr(est, 'layers_offloaded', 0)}/{getattr(est, 'layer_count', 0) or '?'} "
            f"(offload {float(getattr(est, 'offload_fraction', 0.0)) * 100.0:.0f} %) · "
            f"flash attention {getattr(est, 'flash_attn', 'auto')} · KV cache type "
            f"{getattr(est, 'kv_cache_type', 'f16')}"
        )
        lines.append("")
        lines.append("Estimated breakdown (includes safety margin):")
        lines.append(
            f"  Weights:            total {human_bytes(est.weights_total_bytes)} "
            f"(GPU {human_bytes(est.weights_gpu_bytes)} / CPU {human_bytes(est.weights_cpu_bytes)})"
        )
        lines.append(
            f"  KV cache:           total {human_bytes(est.kv_cache_total_bytes)} "
            f"(GPU {human_bytes(est.kv_cache_gpu_bytes)} / CPU {human_bytes(est.kv_cache_cpu_bytes)})"
        )
        lines.append(
            f"  Compute buffers:    GPU {human_bytes(est.compute_buffer_gpu_bytes)} / "
            f"CPU {human_bytes(est.compute_buffer_cpu_bytes)}"
        )
        lines.append(
            f"  Runtime overhead:   GPU {human_bytes(est.runtime_overhead_gpu_bytes)} / "
            f"CPU {human_bytes(est.runtime_overhead_cpu_bytes)}"
        )
        lines.append(
            f"  Uncertainty margin: {float(getattr(est, 'safety_margin_percent', 0.0)):.1f} % "
            f"({human_bytes(est.uncertainty_margin_bytes)})"
        )
        assumptions = list(getattr(est, "assumptions", []) or [])
        if assumptions:
            lines.append("  Assumptions: " + "; ".join(str(a) for a in assumptions))
    lines.append("")
    lines.append("Comparison with currently available resources:")

    def fits_text(value: Any) -> str:
        if value is True:
            return "fits"
        if value is False:
            return "DOES NOT FIT"
        return "unverified"

    lines.append(
        f"  VRAM required {human_bytes(getattr(report, 'estimated_vram_required_bytes', 0))} "
        f"vs available {human_bytes(getattr(report, 'available_vram_bytes', None))} "
        f"(reserved {human_bytes(getattr(report, 'reserved_vram_bytes', 0))}) — "
        f"{fits_text(getattr(report, 'fits_vram', None))}"
    )
    lines.append(
        f"  RAM required {human_bytes(getattr(report, 'estimated_ram_required_bytes', 0))} "
        f"vs available {human_bytes(getattr(report, 'available_ram_bytes', None))} "
        f"(reserved {human_bytes(getattr(report, 'reserved_ram_bytes', 0))}) — "
        f"{fits_text(getattr(report, 'fits_ram', None))}"
    )
    if not getattr(report, "gpu_available", False):
        lines.append("  GPU telemetry: unavailable — VRAM fit could not be verified.")
    lines.append(
        "  Budget compatibility: "
        + ("compatible" if getattr(report, "budget_compatible", True) else "violations found")
    )
    evaluations = list(getattr(report, "budget_evaluations", []) or [])
    for item in evaluations:
        if getattr(item, "violated", False):
            lines.append(f"    - [{getattr(item, 'severity', 'warning')}] {getattr(item, 'message', '')}")
    warnings = list(getattr(report, "warnings", []) or [])
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")
    recommendations = list(getattr(report, "recommendations", []) or [])
    if recommendations:
        lines.append("")
        lines.append("Recommendations:")
        for rec in recommendations:
            lines.append(f"  - {rec}")
    lines.append("")
    lines.append(
        "This report is an estimate; it never modifies runtime configuration automatically."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------


class ResourceMonitorPanel(Card):
    """Embedded resource overview, charts, budgets, alerts, queue and history."""

    def __init__(self, ctx: Any, parent: QWidget | None = None) -> None:
        super().__init__(
            "Resource intelligence & smart scheduling",
            "Live hardware telemetry, per-instance attribution, soft budgets, alerts, "
            "pre-launch memory estimates and scheduler queue state.",
            "activity",
            "info",
            margins=(16, 12, 16, 14),
            spacing=8,
            parent=parent,
        )
        self.ctx = ctx
        self.runtime = ctx.runtime
        self.monitor = getattr(ctx, "resource_monitor", None)
        self._latest: Any | None = None
        self._selected_id: str | None = None
        self._selected_queue_id: str | None = None
        self._selected_alert_id: int | None = None

        self.state_pill = Pill("Waiting for samples", "warning")
        self.policy_pill = Pill("Policies", "neutral")
        self.policy_btn = make_button(
            "Policies…",
            variant="secondary",
            icon_name="sliders",
            small=True,
            tooltip="Configure admission, queueing, idle unload and alert thresholds",
        )
        self.policy_btn.clicked.connect(self._edit_policies)
        self.add_action(self.state_pill)
        self.add_action(self.policy_pill)
        self.add_action(self.policy_btn)

        # ---- overview tiles -------------------------------------------------
        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.tiles: dict[str, StatTile] = {
            "cpu": StatTile("cpu", "CPU", "accent"),
            "ram": StatTile("memory", "System memory", "info"),
            "gpu": StatTile("gpu", "GPU utilization", "success"),
            "vram": StatTile("layers", "VRAM", "accent"),
            "temp": StatTile("activity", "Temperature", "warning"),
            "power": StatTile("bolt", "GPU power", "warning"),
        }
        for tile in self.tiles.values():
            tiles.addWidget(tile, 1)
        self.body.addLayout(tiles)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.body.addWidget(self.tabs, 1)

        self._build_monitor_tab()
        self._build_instances_tab()
        self._build_operations_tab()
        self._build_history_tab()

        # ---- wiring ---------------------------------------------------------
        if self.monitor is not None:
            try:
                self.monitor.snapshot_ready.connect(self._on_snapshot)
                self.monitor.alerts_changed.connect(self._on_alerts_changed)
                self.monitor.history_event.connect(self._on_history_event)
            except Exception as exc:
                log.debug("Could not connect resource monitor signals: %s", exc)
        try:
            self.runtime.instance_added.connect(self._on_runtime_changed)
            self.runtime.instance_changed.connect(self._on_runtime_changed)
            self.runtime.instance_removed.connect(self._on_runtime_removed)
            self.runtime.queue_changed.connect(self._on_queue_changed)
            self.runtime.admission_changed.connect(self._on_admission_changed)
            self.runtime.resource_policy_changed.connect(self._on_policy_changed)
            self.runtime.resource_action.connect(self._on_resource_action)
        except Exception as exc:
            log.debug("Could not connect runtime resource signals: %s", exc)

        self._refresh_all()

    # ================================================================== construction

    def _build_monitor_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 8, 6, 6)
        layout.setSpacing(6)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.gpu_pill = Pill("GPU: detecting…", "neutral")
        status_row.addWidget(self.gpu_pill)
        self.monitor_note = muted(
            "Waiting for the first hardware sample from the system monitor…",
            small=True,
            wrap=True,
        )
        status_row.addWidget(self.monitor_note, 1)
        layout.addLayout(status_row)

        charts = QHBoxLayout()
        charts.setSpacing(12)
        self.chart_core = LineChart(
            "CPU & system memory · %",
            unit="%",
            window_s=300.0,
            fixed_max=100.0,
            min_height=150,
        )
        self.chart_gpu = LineChart(
            "GPU utilization & VRAM · %",
            unit="%",
            window_s=300.0,
            fixed_max=100.0,
            min_height=150,
        )
        charts.addWidget(self.chart_core, 1)
        charts.addWidget(self.chart_gpu, 1)
        layout.addLayout(charts)
        self.tabs.addTab(tab, "Live monitor")

    def _build_instances_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 8, 6, 6)
        layout.setSpacing(6)

        self.instances_table = QTableWidget()
        _configure_table(
            self.instances_table,
            [
                "Instance",
                "Model",
                "Status",
                "CPU",
                "RAM working set",
                "RAM private",
                "GPU memory",
                "Device",
                "Active req",
                "Last sample",
            ],
            stretch_col=1,
        )
        self.instances_table.setMinimumHeight(132)
        self.instances_table.setMaximumHeight(170)
        self.instances_table.itemSelectionChanged.connect(self._on_instance_selected)
        layout.addWidget(self.instances_table, 1)
        self.instances_empty = muted(
            "No runtime instances to attribute yet. Create an instance on the runtime page "
            "and start it; process-tree CPU/RAM and driver-attributed GPU memory will appear here.",
            small=True,
            wrap=True,
        )
        layout.addWidget(self.instances_empty)

        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        self.instance_detail = QLabel("Select an instance to inspect its measurement provenance and budget.")
        self.instance_detail.setWordWrap(True)
        self.instance_detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.instance_detail.setStyleSheet("font-size: 9pt;")
        bottom.addWidget(self.instance_detail, 1)

        actions = QVBoxLayout()
        actions.setSpacing(5)
        self.edit_budget_btn = make_button(
            "Edit budget…",
            variant="secondary",
            icon_name="sliders",
            small=True,
            tooltip="Edit soft memory/context/thread budgets and priority for the selected instance",
        )
        self.edit_budget_btn.clicked.connect(self._edit_budget)
        self.clear_budget_btn = make_button(
            "Clear budget",
            variant="ghost",
            icon_name="trash",
            small=True,
            tooltip="Remove the stored budget for the selected instance",
        )
        self.clear_budget_btn.clicked.connect(self._clear_budget)
        self.estimate_btn = make_button(
            "Pre-launch estimate…",
            variant="ghost",
            icon_name="cpu",
            small=True,
            tooltip="Inspect the model file and show an approximate memory/KV-cache report",
        )
        self.estimate_btn.clicked.connect(self._show_estimate)
        actions.addWidget(self.edit_budget_btn)
        actions.addWidget(self.clear_budget_btn)
        actions.addWidget(self.estimate_btn)
        bottom.addLayout(actions)
        layout.addLayout(bottom)
        self.tabs.addTab(tab, "Instances & budgets")

    def _build_operations_tab(self) -> None:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(6, 8, 6, 6)
        layout.setSpacing(12)

        # ---- alerts ---------------------------------------------------------
        left = QVBoxLayout()
        left.setSpacing(5)
        alert_header = QHBoxLayout()
        alert_header.setSpacing(6)
        self.alert_pill = Pill("No alerts", "neutral")
        alert_header.addWidget(self.alert_pill)
        alert_header.addStretch(1)
        self.ack_alert_btn = make_button(
            "Acknowledge", variant="ghost", icon_name="check", small=True,
            tooltip="Mark the selected alert as acknowledged",
        )
        self.ack_alert_btn.clicked.connect(self._ack_selected_alert)
        self.ack_alert_btn.setEnabled(False)
        alert_header.addWidget(self.ack_alert_btn)
        self.clear_alerts_btn = make_button(
            "Clear alerts", variant="ghost", icon_name="trash", small=True,
            tooltip="Clear all resource alerts from memory and persisted history",
        )
        self.clear_alerts_btn.clicked.connect(self._clear_alerts)
        alert_header.addWidget(self.clear_alerts_btn)
        left.addLayout(alert_header)

        self.alerts_table = QTableWidget()
        _configure_table(
            self.alerts_table,
            ["Time", "Severity", "Resource", "Instance", "Actual", "Threshold", "Message"],
            stretch_col=6,
        )
        self.alerts_table.setMinimumHeight(120)
        self.alerts_table.itemSelectionChanged.connect(self._on_alert_selected)
        left.addWidget(self.alerts_table, 1)
        self.alerts_empty = muted(
            "No resource alerts. Thresholds, sudden increases, budget violations and GPU "
            "pressure are evaluated on every real sample.",
            small=True,
            wrap=True,
        )
        left.addWidget(self.alerts_empty)
        self.alert_detail = muted("Select an alert to see its suggested resolution.", small=True, wrap=True)
        left.addWidget(self.alert_detail)
        layout.addLayout(left, 3)

        # ---- queue ----------------------------------------------------------
        right = QVBoxLayout()
        right.setSpacing(5)
        queue_header = QHBoxLayout()
        queue_header.setSpacing(6)
        self.queue_pill = Pill("Queue empty", "neutral")
        queue_header.addWidget(self.queue_pill)
        queue_header.addStretch(1)
        self.cancel_queue_btn = make_button(
            "Cancel selected",
            variant="ghost",
            icon_name="x",
            small=True,
            tooltip="Cancel the selected queued launch (leaves any running process untouched)",
        )
        self.cancel_queue_btn.clicked.connect(self._cancel_selected_queue)
        self.cancel_queue_btn.setEnabled(False)
        queue_header.addWidget(self.cancel_queue_btn)
        right.addLayout(queue_header)

        self.queue_table = QTableWidget()
        _configure_table(
            self.queue_table,
            ["Pos", "Instance", "Priority", "Attempts", "Waiting", "Reason"],
            stretch_col=5,
        )
        self.queue_table.setMinimumHeight(120)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selected)
        right.addWidget(self.queue_table, 1)
        self.queue_empty = muted(
            "Queue is empty. Launches are admitted immediately when both estimates and "
            "resources fit the active policy.",
            small=True,
            wrap=True,
        )
        right.addWidget(self.queue_empty)
        layout.addLayout(right, 2)

        self.tabs.addTab(tab, "Alerts & queue")

    def _build_history_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 8, 6, 6)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.history_pill = Pill("0 samples", "neutral")
        header.addWidget(self.history_pill)
        layout.addLayout(header)

        self.history_summary_label = QLabel("No bounded resource history yet.")
        self.history_summary_label.setWordWrap(True)
        self.history_summary_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.history_summary_label.setStyleSheet("font-size: 9pt;")
        layout.addWidget(self.history_summary_label)

        self.history_table = QTableWidget()
        _configure_table(
            self.history_table,
            ["Time", "Event", "Instance", "Detail"],
            stretch_col=3,
        )
        self.history_table.setMinimumHeight(110)
        layout.addWidget(self.history_table, 1)
        self.history_empty = muted(
            "No resource lifecycle events recorded yet. Launch, queue, stop, idle unload and "
            "shutdown events are recorded here and persisted in bounded history.",
            small=True,
            wrap=True,
        )
        layout.addWidget(self.history_empty)
        self.tabs.addTab(tab, "History & events")

    # ================================================================== refresh

    def _refresh_all(self) -> None:
        self._refresh_from_latest()
        self._refresh_alerts()
        self._refresh_queue()
        self._refresh_history()
        self._refresh_policy_summary()

    def _latest_sample(self) -> Any | None:
        if self.monitor is not None:
            try:
                latest = self.monitor.latest()
                if latest is not None:
                    self._latest = latest
                    return latest
            except Exception as exc:
                log.debug("Could not read latest resource sample: %s", exc)
        return self._latest

    def _on_snapshot(self, snapshot: Any) -> None:
        self._latest = snapshot
        self._refresh_from_latest()
        self._refresh_history_summary_only()

    def _on_alerts_changed(self, _alerts: Any) -> None:
        self._refresh_alerts()

    def _on_history_event(self, _event: Any) -> None:
        self._refresh_history()

    def _on_runtime_changed(self, _record: Any) -> None:
        self._refresh_from_latest()
        self._refresh_queue()
        self._refresh_policy_summary()

    def _on_runtime_removed(self, _instance_id: str) -> None:
        self._refresh_from_latest()
        self._refresh_queue()
        self._refresh_policy_summary()

    def _on_queue_changed(self, _state: Any = None) -> None:
        self._refresh_queue()
        self._refresh_policy_summary()

    def _on_admission_changed(self, _instance_id: str, _decision: Any) -> None:
        self._refresh_queue()
        self._refresh_history()

    def _on_policy_changed(self, _summary: Any = None) -> None:
        self._refresh_policy_summary()
        self._refresh_from_latest()
        self._refresh_queue()

    def _on_resource_action(self, *_args: Any) -> None:
        self._refresh_all()

    # ---- header pills -------------------------------------------------------

    def _refresh_policy_summary(self) -> None:
        try:
            policy = self.runtime.global_policy()
            sched = self.runtime.scheduler_policy()
            idle = self.runtime.idle_unload_policy()
            queue_size = int(self.runtime.resource_scheduler.queue_size())
        except Exception:
            return
        admission = "Admission enforced" if policy.enforce_admission else "Admission off"
        queue = "queue on" if (sched.enabled and policy.allow_queue) else "queue off"
        idle_text = _IDLE_SHORT.get(idle.mode, idle.mode)
        self.policy_pill.set(
            f"{admission} · {queue} ({queue_size}) · idle unload {idle_text}",
            "info" if policy.enforce_admission else "warning",
        )

    # ---- global tiles + charts + instances ---------------------------------

    def _refresh_from_latest(self) -> None:
        latest = self._latest_sample()
        if latest is None:
            self._render_no_sample()
        else:
            self._render_snapshot(latest)
        self._refresh_instances(latest)

    def _render_no_sample(self) -> None:
        for key, sub in (
            ("cpu", "No hardware sample received yet."),
            ("ram", "No hardware sample received yet."),
            ("gpu", "GPU telemetry has not been sampled yet."),
            ("vram", "VRAM telemetry has not been sampled yet."),
            ("temp", "No temperature sensor reading yet."),
            ("power", "No GPU power reading yet."),
        ):
            self.tiles[key].set_value("Waiting…", sub, tone="neutral")
        self.state_pill.set("Waiting for samples", "warning")
        self.gpu_pill.set("GPU: detecting…", "neutral")
        self.monitor_note.setText(
            "Waiting for the first hardware sample from the system monitor. "
            "Values appear after the real sampler runs; unavailable sensors stay marked unavailable."
        )
        self.chart_core.set_series([])
        self.chart_core.set_empty_message("Waiting for the first hardware sample…")
        self.chart_gpu.set_series([])
        self.chart_gpu.set_empty_message("Waiting for the first GPU sample…")

    def _render_snapshot(self, latest: Any) -> None:
        p = active_palette()
        samples: list[Any] = []
        if self.monitor is not None:
            try:
                samples = list(self.monitor.samples(window_s=300.0))
            except Exception:
                samples = []
        self.state_pill.set(
            f"Live · {len(samples)} samples · last {fmt_clock(latest.ts)}", "success"
        )

        # ---- CPU tile -------------------------------------------------------
        freq = getattr(latest, "cpu_frequency_mhz", None)
        temp = getattr(latest, "cpu_temp_c", None)
        cpu_bits = [f"{int(getattr(latest, 'cpu_logical_count', 0) or 0)} logical CPUs"]
        if freq is not None:
            cpu_bits.append(
                f"{float(freq):.0f} MHz ({_source_short(getattr(latest, 'cpu_frequency_source', ''))})"
            )
        else:
            cpu_bits.append("frequency unavailable")
        if temp is not None:
            cpu_bits.append(
                f"CPU {float(temp):.0f} °C ({_source_short(getattr(latest, 'cpu_temp_source', ''))})"
            )
        else:
            cpu_bits.append("CPU temp n/a")
        self.tiles["cpu"].set_value(
            f"{float(getattr(latest, 'cpu_percent', 0.0) or 0.0):.1f} %",
            " · ".join(cpu_bits),
            tooltip=" · ".join(cpu_bits),
        )

        # ---- RAM tile -------------------------------------------------------
        ram_total = int(getattr(latest, "ram_total", 0) or 0)
        ram_used = int(getattr(latest, "ram_used", 0) or 0)
        ram_avail = getattr(latest, "ram_available", None)
        if ram_total:
            self.tiles["ram"].set_value(
                f"{float(getattr(latest, 'ram_percent', 0.0) or 0.0):.1f} %",
                f"{human_bytes(ram_used)} used · {human_bytes(ram_avail)} free",
                tooltip=f"{human_bytes(ram_used)} used · {human_bytes(ram_avail)} available "
                f"of {human_bytes(ram_total)}",
            )
        else:
            self.tiles["ram"].set_value("Unavailable", "System memory size could not be read.", tone="neutral")

        # ---- GPU / VRAM / temperature / power -------------------------------
        gpu_avail = bool(getattr(latest, "gpu_available", False))
        gpu_reason = str(getattr(latest, "gpu_reason", "") or "GPU telemetry is unavailable")
        gpu_util = getattr(latest, "gpu_util", None)
        vram_total = getattr(latest, "vram_total", None)
        vram_used = getattr(latest, "vram_used", None)
        vram_avail = getattr(latest, "vram_available", None)
        vram_pct = getattr(latest, "vram_percent", None)
        gpu_temp = getattr(latest, "gpu_temp", None)
        gpu_power = getattr(latest, "gpu_power_w", None)
        gpu_name = str(getattr(latest, "gpu_name", "") or "")
        gpu_vendor = str(getattr(latest, "gpu_vendor", "") or "")
        gpu_provider = str(getattr(latest, "gpu_provider", "") or "")
        gpu_label = gpu_name or " · ".join(x for x in (gpu_vendor, gpu_provider) if x) or "detected GPU"

        if gpu_avail:
            gpu_sub = gpu_name or " · ".join(x for x in (gpu_vendor, gpu_provider) if x) or "real GPU sample"
            gpu_full = " · ".join(x for x in (gpu_name, gpu_vendor, gpu_provider) if x) or "real GPU sample"
            if gpu_util is not None:
                self.tiles["gpu"].set_value(f"{float(gpu_util):.1f} %", gpu_sub, tone="success", tooltip=gpu_full)
            else:
                self.tiles["gpu"].set_value(
                    "Not reported", gpu_sub, tone="neutral",
                    tooltip=f"{gpu_full} · driver returned no utilization value.",
                )
            self.gpu_pill.set(f"GPU: {gpu_label}", "success")
            self.gpu_pill.setToolTip(
                f"Provider: {gpu_provider or 'unknown'} · vendor: {gpu_vendor or 'unknown'}"
                + (f" · {gpu_reason}" if gpu_reason else "")
            )
        else:
            self.tiles["gpu"].set_value("Unavailable", gpu_reason, tone="neutral")
            self.tiles["vram"].set_value("Unavailable", gpu_reason, tone="neutral")
            self.tiles["temp"].set_value("Unavailable", gpu_reason, tone="neutral")
            self.gpu_pill.set("GPU unavailable", "warning")
            self.gpu_pill.setToolTip(gpu_reason)

        if gpu_avail:
            if vram_total and vram_used is not None:
                pct = (
                    float(vram_pct)
                    if vram_pct is not None
                    else (float(vram_used) / float(vram_total) * 100.0 if vram_total else 0.0)
                )
                self.tiles["vram"].set_value(
                    human_bytes(vram_used),
                    f"{pct:.1f} % of {human_bytes(vram_total)} · {human_bytes(vram_avail)} free",
                    tooltip=f"{human_bytes(vram_used)} used · {pct:.1f} % of {human_bytes(vram_total)} · "
                    f"{human_bytes(vram_avail)} available",
                )
            elif vram_total:
                self.tiles["vram"].set_value(
                    "Not reported", f"Total {human_bytes(vram_total)} · driver returned no used value.",
                    tone="neutral",
                )
            else:
                self.tiles["vram"].set_value(
                    "Unavailable", "VRAM size is not exposed by the current GPU provider.",
                    tone="neutral",
                )

            if gpu_temp is not None:
                self.tiles["temp"].set_value(
                    f"{float(gpu_temp):.0f} °C", "GPU temperature", tooltip=f"GPU temperature · {gpu_label}"
                )
            elif temp is not None:
                self.tiles["temp"].set_value(
                    f"{float(temp):.0f} °C",
                    f"CPU temperature ({_source_short(getattr(latest, 'cpu_temp_source', ''))})",
                )
            else:
                self.tiles["temp"].set_value(
                    "Not reported", "Neither GPU nor CPU temperature is exposed on this system.",
                    tone="neutral",
                )

            if gpu_power is not None:
                self.tiles["power"].set_value(
                    f"{float(gpu_power):.1f} W", "GPU power", tooltip=f"GPU power · {gpu_label}"
                )
            else:
                self.tiles["power"].set_value(
                    "Not reported", "Power draw is not exposed by this GPU provider.",
                    tone="neutral",
                )
        else:
            self.tiles["power"].set_value("Unavailable", gpu_reason, tone="neutral")

        # ---- notes / provenance --------------------------------------------
        gpu_process_support = bool(getattr(latest, "gpu_process_support", False))
        gpu_process_method = str(getattr(latest, "gpu_process_method", "") or "")
        gpu_process_reason = str(getattr(latest, "gpu_process_reason", "") or "")
        notes = [
            "System CPU/RAM and GPU utilization are measured machine-wide; per-instance values "
            "come from each instance's process tree (children de-duplicated).",
        ]
        if gpu_avail:
            if gpu_process_support:
                notes.append(
                    "Per-instance GPU memory is attributed from driver process queries"
                    + (f" ({gpu_process_method})" if gpu_process_method else "")
                    + "."
                )
            else:
                notes.append(
                    "Per-instance GPU memory is unavailable: "
                    + (gpu_process_reason or "the driver does not expose process GPU memory.")
                )
        else:
            notes.append(f"GPU metrics unavailable: {gpu_reason}")
        if temp is None:
            notes.append("CPU temperature is unavailable on this platform/sensor set.")
        self.monitor_note.setText(" ".join(notes))

        # ---- charts ---------------------------------------------------------
        core_series = [
            ChartSeries("CPU", p.accent, [(float(s.ts), s.cpu_percent) for s in samples]),
            ChartSeries(
                "System memory", p.info, [(float(s.ts), s.ram_percent) for s in samples]
            ),
        ]
        self.chart_core.set_series(core_series)
        self.chart_core.set_empty_message("Waiting for the first hardware sample…")

        if gpu_avail:
            gpu_points = [(float(s.ts), getattr(s, "gpu_util", None)) for s in samples]
            vram_points = []
            for s in samples:
                pct = getattr(s, "vram_percent", None)
                if pct is None:
                    used = getattr(s, "vram_used", None)
                    total = getattr(s, "vram_total", None)
                    if used is not None and total:
                        pct = float(used) / float(total) * 100.0
                vram_points.append((float(s.ts), pct))
            self.chart_gpu.set_series(
                [
                    ChartSeries("GPU util", p.success, gpu_points),
                    ChartSeries("VRAM", p.accent_hover, vram_points),
                ]
            )
            has_gpu_value = any(y is not None for _, y in gpu_points) or any(
                y is not None for _, y in vram_points
            )
            self.chart_gpu.set_empty_message(
                "Waiting for GPU readings…"
                if not has_gpu_value
                else "GPU readings are currently unavailable."
            )
        else:
            self.chart_gpu.set_series([])
            self.chart_gpu.set_empty_message(f"GPU metrics unavailable — {gpu_reason}")

    # ---- instances table + detail -------------------------------------------

    def _refresh_instances(self, latest: Any | None = None) -> None:
        try:
            records = list(self.runtime.instances())
        except Exception:
            records = []
        latest = latest if latest is not None else self._latest_sample()
        table = self.instances_table
        table.blockSignals(True)
        try:
            if not records:
                table.setRowCount(0)
                table.setVisible(False)
                self.instances_empty.setVisible(True)
                self._selected_id = None
            else:
                self.instances_empty.setVisible(False)
                table.setVisible(True)
                table.setRowCount(len(records))
                preferred = self._selected_id
                selected_row = -1
                for row_index, record in enumerate(records):
                    iid = str(record.instance_id)
                    spec = record.spec
                    inst = latest.instance(iid) if latest is not None and hasattr(latest, "instance") else None
                    model_name = spec.model_name or (Path(spec.model_path).stem if spec.model_path else "Unnamed model")
                    budget = self.runtime.get_budget(iid)
                    status_enum = record.status_enum

                    cpu_text = "— (unavailable)"
                    ram_text = "— (unavailable)"
                    private_text = "— (unavailable)"
                    gpu_text = "— (unavailable)"
                    device_text = "—"
                    active_text = str(int(getattr(record, "active_requests", 0) or 0))
                    last_text = "No sample yet"
                    tooltip = ""
                    if inst is not None:
                        cpu_text = _fmt_measurement(
                            inst.cpu_percent, inst.cpu_source, lambda v: f"{float(v):.1f} %"
                        )
                        ram_text = _fmt_measurement(
                            inst.ram_working_set_bytes,
                            inst.ram_working_set_source,
                            human_bytes,
                        )
                        private_text = _fmt_measurement(
                            inst.ram_private_bytes, inst.ram_private_source, human_bytes
                        )
                        gpu_text = _fmt_measurement(
                            inst.gpu_memory_bytes, inst.gpu_memory_source, human_bytes
                        )
                        device_text = inst.gpu_device or "—"
                        active_text = str(int(inst.active_requests or 0))
                        last_text = fmt_clock(inst.ts) if inst.ts else "—"
                        warnings = [
                            str(e.get("message") or "")
                            for e in (inst.budget_evaluations or [])
                            if isinstance(e, dict) and e.get("severity") in ("warning", "critical")
                        ]
                        tooltip_bits = [
                            f"PID: {inst.pid if inst.pid else '—'}",
                            f"Children: {', '.join(str(p) for p in inst.child_pids) or 'none'}",
                            f"GPU note: {inst.gpu_memory_note or '—'}",
                            f"Budget: {self._budget_summary(budget)}",
                        ]
                        if inst.error:
                            tooltip_bits.append(f"Error: {inst.error}")
                        if warnings:
                            tooltip_bits.append("Budget warnings: " + " | ".join(warnings))
                        tooltip = "\n".join(tooltip_bits)
                    elif str(getattr(record, "last_error", "") or ""):
                        tooltip = str(record.last_error)

                    cells = [
                        _table_item(iid, tooltip=tooltip, data=iid),
                        _table_item(model_name, tooltip=spec.model_path or model_name),
                        _table_item(status_label(status_enum), tooltip=status_tone(status_enum)),
                        _table_item(cpu_text, right=True),
                        _table_item(ram_text, right=True),
                        _table_item(private_text, right=True),
                        _table_item(gpu_text, right=True),
                        _table_item(device_text),
                        _table_item(active_text, right=True),
                        _table_item(last_text, right=True),
                    ]
                    for col, item in enumerate(cells):
                        table.setItem(row_index, col, item)
                    if iid == preferred:
                        selected_row = row_index
                if selected_row < 0:
                    selected_row = 0
                    self._selected_id = str(records[0].instance_id)
                else:
                    self._selected_id = str(records[selected_row].instance_id)
                table.selectRow(selected_row)
        finally:
            table.blockSignals(False)
        self._refresh_instance_detail(latest)

    def _budget_summary(self, budget: InstanceBudget | None) -> str:
        if budget is None:
            return "No stored budget"
        if not budget.has_limits and budget.priority == "normal" and not budget.protected:
            return "Default (no soft limits)"
        bits: list[str] = [f"priority {budget.priority}"]
        if budget.protected:
            bits.append("protected")
        if budget.max_ram_bytes is not None:
            bits.append(f"max RAM {human_bytes(budget.max_ram_bytes)}")
        if budget.soft_vram_bytes is not None:
            bits.append(f"soft VRAM {human_bytes(budget.soft_vram_bytes)}")
        if budget.max_context_length is not None:
            bits.append(f"max context {budget.max_context_length:,}")
        if budget.cpu_threads is not None:
            bits.append(f"CPU threads {budget.cpu_threads}")
        if budget.gpu_offload is not None:
            bits.append(f"GPU offload {budget.gpu_offload}")
        if budget.min_free_system_memory_bytes is not None:
            bits.append(f"min free RAM {human_bytes(budget.min_free_system_memory_bytes)}")
        return " · ".join(bits)

    def _refresh_instance_detail(self, latest: Any | None = None) -> None:
        iid = self._selected_id
        record = None
        if iid:
            try:
                record = self.runtime.instance(iid)
            except Exception:
                record = None
        if not iid or record is None:
            self.instance_detail.setText(
                "Select an instance to inspect its measurement provenance and budget."
            )
            self.edit_budget_btn.setEnabled(False)
            self.clear_budget_btn.setEnabled(False)
            self.estimate_btn.setEnabled(False)
            return
        latest = latest if latest is not None else self._latest_sample()
        inst = latest.instance(iid) if latest is not None and hasattr(latest, "instance") else None
        if inst is None and self.monitor is not None:
            try:
                inst = self.monitor.latest_instance(iid)
            except Exception:
                inst = None
        budget = self.runtime.get_budget(iid)
        lines: list[str] = []
        lines.append(
            f"Instance {iid} · status {status_label(record.status_enum)} · model "
            f"{record.spec.model_name or Path(record.spec.model_path).stem}"
        )
        if inst is None:
            lines.append(
                "No measurement yet for this instance. Start it and wait for the next "
                "hardware sample; measured/attributed sources will be shown here."
            )
        else:
            pid_text = f"PID {inst.pid}" if inst.pid else "No PID assigned"
            child_text = ", ".join(str(p) for p in inst.child_pids) if inst.child_pids else "none"
            lines.append(
                f"{pid_text} · children: {child_text} · alive: {'yes' if inst.alive else 'no'} · "
                f"active requests: {int(inst.active_requests or 0)} · last sample {fmt_clock(inst.ts)}"
            )
            lines.append(
                "CPU "
                + _fmt_measurement(inst.cpu_percent, inst.cpu_source, lambda v: f"{float(v):.1f} %")
                + " · RAM working set "
                + _fmt_measurement(inst.ram_working_set_bytes, inst.ram_working_set_source, human_bytes)
                + " · private "
                + _fmt_measurement(inst.ram_private_bytes, inst.ram_private_source, human_bytes)
            )
            lines.append(
                "GPU memory "
                + _fmt_measurement(inst.gpu_memory_bytes, inst.gpu_memory_source, human_bytes)
                + f" · device {inst.gpu_device or 'unavailable'}"
            )
            if inst.gpu_memory_note:
                lines.append(f"GPU attribution note: {inst.gpu_memory_note}")
            if inst.error:
                lines.append(f"Measurement note: {inst.error}")
            last_activity = getattr(inst, "last_activity_at", None)
            if last_activity:
                lines.append(f"Last activity: {fmt_ago(last_activity)}")
            evaluations = [
                e for e in (inst.budget_evaluations or []) if isinstance(e, dict)
            ]
            if evaluations:
                violated = [
                    e for e in evaluations if e.get("severity") in ("warning", "critical")
                ]
                if violated:
                    lines.append("Budget checks:")
                    for item in violated:
                        severity = str(item.get("severity", "warning")).upper()
                        kind = str(item.get("kind", "config"))
                        lines.append(
                            f"  - [{severity} · {kind}] {item.get('message', '')}"
                            + (
                                f" Suggestion: {item.get('suggestion')}"
                                if item.get("suggestion")
                                else ""
                            )
                        )
                else:
                    lines.append("Budget checks: all soft budget checks pass.")
        lines.append(f"Configured budget: {self._budget_summary(budget)}")
        lines.append(
            "Separate concepts: soft budgets (policy targets) · configured launch limits · "
            "measured/attributed usage. VRAM is never hard-capped by the app."
        )
        self.instance_detail.setText("\n".join(lines))
        self.edit_budget_btn.setEnabled(True)
        self.estimate_btn.setEnabled(True)
        self.clear_budget_btn.setEnabled(
            bool(budget.has_limits or budget.priority != "normal" or budget.protected)
        )

    def _on_instance_selected(self) -> None:
        items = self.instances_table.selectedItems()
        if not items:
            return
        row = items[0].row()
        item = self.instances_table.item(row, 0)
        if item is None:
            return
        iid = str(item.data(Qt.ItemDataRole.UserRole) or item.text())
        if not iid or iid == self._selected_id:
            return
        self._selected_id = iid
        self._refresh_instance_detail()

    def _selected_instance(self) -> str | None:
        return self._selected_id

    # ---- alerts -------------------------------------------------------------

    def _refresh_alerts(self) -> None:
        alerts: list[dict[str, Any]] = []
        if self.monitor is not None:
            try:
                alerts = list(self.monitor.alert_dicts())
            except Exception:
                alerts = []
        table = self.alerts_table
        table.blockSignals(True)
        try:
            table.setRowCount(len(alerts))
            for row, alert in enumerate(alerts):
                severity = str(alert.get("severity") or "warning")
                ack = bool(alert.get("acknowledged", False))
                severity_text = severity + (" · ack" if ack else "")
                actual = _fmt_alert_value(alert.get("actual"), str(alert.get("unit") or ""))
                threshold = _fmt_alert_value(alert.get("threshold"), str(alert.get("unit") or ""))
                message = str(alert.get("message") or "")
                suggestion = str(alert.get("suggestion") or "")
                tip = message + (f"\nSuggestion: {suggestion}" if suggestion else "")
                alert_id = alert.get("id")
                cells = [
                    _table_item(fmt_clock(alert.get("ts")), data=alert_id),
                    _table_item(severity_text, tooltip=severity),
                    _table_item(str(alert.get("resource") or "—")),
                    _table_item(str(alert.get("instance_id") or "—")),
                    _table_item(actual, right=True),
                    _table_item(threshold, right=True),
                    _table_item(message, tooltip=tip),
                ]
                for col, item in enumerate(cells):
                    table.setItem(row, col, item)
            if alerts:
                self.alert_detail.setText(
                    "Select an alert to see its full message and suggested resolution."
                )
        finally:
            table.blockSignals(False)
        has_alerts = bool(alerts)
        table.setVisible(has_alerts)
        self.alerts_empty.setVisible(not has_alerts)
        active = sum(1 for a in alerts if not a.get("acknowledged"))
        self.alert_pill.set(
            f"{len(alerts)} alert{'s' if len(alerts) != 1 else ''}"
            + (f" · {active} unacknowledged" if active else ""),
            "danger" if active else ("info" if alerts else "neutral"),
        )
        self.clear_alerts_btn.setEnabled(has_alerts)
        self.ack_alert_btn.setEnabled(False)
        self._selected_alert_id = None

    def _on_alert_selected(self) -> None:
        items = self.alerts_table.selectedItems()
        if not items:
            self.ack_alert_btn.setEnabled(False)
            self._selected_alert_id = None
            return
        row = items[0].row()
        first = self.alerts_table.item(row, 0)
        alert_id = first.data(Qt.ItemDataRole.UserRole) if first is not None else None
        self._selected_alert_id = int(alert_id) if isinstance(alert_id, int) else None
        self.ack_alert_btn.setEnabled(self._selected_alert_id is not None)
        alerts: list[dict[str, Any]] = []
        if self.monitor is not None:
            try:
                alerts = list(self.monitor.alert_dicts())
            except Exception:
                alerts = []
        alert = None
        for item in alerts:
            if item.get("id") == self._selected_alert_id:
                alert = item
                break
        if alert is None and 0 <= row < len(alerts):
            alert = alerts[row]
        if alert is None:
            return
        parts = [str(alert.get("message") or "")]
        if alert.get("suggestion"):
            parts.append(f"Suggested resolution: {alert.get('suggestion')}")
        if alert.get("acknowledged"):
            parts.append("Acknowledged")
        self.alert_detail.setText(" ".join(parts))

    def _ack_selected_alert(self) -> None:
        if self.monitor is None or self._selected_alert_id is None:
            return
        try:
            self.monitor.acknowledge_alert(self._selected_alert_id)
        except Exception as exc:
            self.ctx.notify(f"Could not acknowledge alert: {exc}", "error")
            return
        self.ctx.notify("Alert acknowledged.", "info")
        self._refresh_alerts()

    def _clear_alerts(self) -> None:
        if self.monitor is None:
            return
        try:
            self.monitor.clear_alerts()
        except Exception as exc:
            self.ctx.notify(f"Could not clear alerts: {exc}", "error")
            return
        self.ctx.notify("Resource alerts cleared.", "info")
        self._refresh_alerts()

    # ---- queue --------------------------------------------------------------

    def _refresh_queue(self) -> None:
        try:
            entries = list(self.runtime.queue_state())
        except Exception:
            entries = []
        table = self.queue_table
        table.blockSignals(True)
        try:
            table.setRowCount(len(entries))
            selected_row = -1
            preferred = self._selected_queue_id
            for row_index, entry in enumerate(entries):
                iid = str(entry.get("instance_id") or "")
                position = entry.get("position")
                attempts = int(entry.get("attempts", 0) or 0)
                max_retries = int(entry.get("max_retries", 0) or 0)
                waiting = entry.get("waiting_s")
                waiting_text = f"{float(waiting):.0f} s" if isinstance(waiting, (int, float)) else "—"
                reason = str(entry.get("reason") or "")
                decision = entry.get("decision")
                if isinstance(decision, dict):
                    reasons = decision.get("reasons") or []
                    warnings = decision.get("warnings") or []
                    tip_parts = []
                    if reasons:
                        tip_parts.append("Reasons: " + "; ".join(str(r) for r in reasons))
                    if warnings:
                        tip_parts.append("Warnings: " + "; ".join(str(w) for w in warnings))
                    tip_parts.append(f"Estimated RAM {human_bytes(decision.get('estimated_ram_bytes'))} · "
                                     f"VRAM {human_bytes(decision.get('estimated_vram_bytes'))}")
                    tooltip = "\n".join(tip_parts)
                else:
                    tooltip = reason
                cells = [
                    _table_item(str(position if position is not None else "—"), right=True),
                    _table_item(iid, tooltip=tooltip, data=iid),
                    _table_item(str(entry.get("priority") or "normal")),
                    _table_item(f"{attempts}/{max_retries}", right=True),
                    _table_item(waiting_text, right=True),
                    _table_item(reason, tooltip=tooltip),
                ]
                for col, item in enumerate(cells):
                    table.setItem(row_index, col, item)
                if iid == preferred:
                    selected_row = row_index
            if selected_row >= 0 and entries:
                table.selectRow(selected_row)
                self._selected_queue_id = str(entries[selected_row].get("instance_id") or "")
            else:
                self._selected_queue_id = None
        finally:
            table.blockSignals(False)
        has_entries = bool(entries)
        table.setVisible(has_entries)
        self.queue_empty.setVisible(not has_entries)
        self.queue_pill.set(
            f"{len(entries)} queued" if has_entries else "Queue empty",
            "warning" if has_entries else "neutral",
        )
        self.cancel_queue_btn.setEnabled(self._selected_queue_id is not None)
        self._refresh_policy_summary()

    def _on_queue_selected(self) -> None:
        items = self.queue_table.selectedItems()
        if not items:
            self._selected_queue_id = None
            self.cancel_queue_btn.setEnabled(False)
            return
        row = items[0].row()
        item = self.queue_table.item(row, 1)
        if item is not None:
            iid = str(item.data(Qt.ItemDataRole.UserRole) or item.text())
            self._selected_queue_id = iid or None
        self.cancel_queue_btn.setEnabled(self._selected_queue_id is not None)

    def _cancel_selected_queue(self) -> None:
        iid = self._selected_queue_id
        if not iid:
            return
        try:
            changed = bool(self.runtime.cancel_queued(iid))
        except Exception as exc:
            self.ctx.notify(f"Could not cancel queued launch: {exc}", "error")
            return
        if changed:
            self.ctx.notify(f"Cancelled queued launch {iid}.", "info")
            self._selected_queue_id = None
        self._refresh_queue()

    # ---- history ------------------------------------------------------------

    def _refresh_history_summary_only(self) -> None:
        """Update the cheap sample count while streaming samples; events stay intact."""
        try:
            summary = self.monitor.history_summary() if self.monitor is not None else {}
        except Exception:
            summary = {}
        count = int(summary.get("sample_count", 0) or 0)
        self.history_pill.set(
            f"{count} bounded sample{'s' if count != 1 else ''} · events {self.history_table.rowCount()}",
            "info" if count else "neutral",
        )

    def _refresh_history(self) -> None:
        summary: dict[str, Any] = {}
        events: list[dict[str, Any]] = []
        settings = getattr(self.monitor, "settings", None) if self.monitor is not None else None
        if self.monitor is not None:
            try:
                summary = self.monitor.history_summary()
            except Exception:
                summary = {}
            try:
                events = list(self.monitor.events(limit=120))
            except Exception:
                events = []
        count = int(summary.get("sample_count", 0) or 0)
        self.history_pill.set(
            f"{count} bounded sample{'s' if count != 1 else ''} · events {len(events)}",
            "info" if count else "neutral",
        )
        averages = summary.get("averages") if isinstance(summary.get("averages"), dict) else {}
        peaks = summary.get("peaks") if isinstance(summary.get("peaks"), dict) else {}

        def avg_text(key: str) -> str:
            value = averages.get(key)
            return f"{float(value):.1f} %" if isinstance(value, (int, float)) else "—"

        def peak_text(key: str) -> str:
            value = peaks.get(key)
            return f"{float(value):.1f} %" if isinstance(value, (int, float)) else "—"

        lines: list[str] = []
        if count:
            retention = int(getattr(settings, "history_retention_s", 0) or 0)
            max_samples = int(getattr(settings, "history_max_samples", 0) or 0)
            lines.append(
                f"{count} global samples in bounded memory history"
                + (f" · retention window {retention} s · max {max_samples} samples" if max_samples else "")
            )
            lines.append(
                "Averages: CPU "
                + avg_text("cpu_percent")
                + " · RAM "
                + avg_text("ram_percent")
                + " · GPU "
                + avg_text("gpu_util")
                + " · VRAM "
                + avg_text("vram_percent")
            )
            lines.append(
                "Peaks: CPU "
                + peak_text("cpu_percent")
                + " · RAM "
                + peak_text("ram_percent")
                + " · GPU "
                + peak_text("gpu_util")
                + " · VRAM "
                + peak_text("vram_percent")
                + (" · GPU temp " + f"{float(peaks['gpu_temp']):.0f} °C" if isinstance(peaks.get("gpu_temp"), (int, float)) else "")
            )
            inst_peaks = peaks.get("instances")
            if isinstance(inst_peaks, dict) and inst_peaks:
                peak_bits = []
                for iid, data in list(inst_peaks.items())[:8]:
                    if not isinstance(data, dict):
                        continue
                    cpu_peak = data.get("cpu_percent")
                    ram_peak = data.get("ram_working_set_bytes")
                    gpu_peak = data.get("gpu_memory_bytes")
                    bits = []
                    if isinstance(cpu_peak, (int, float)):
                        bits.append(f"CPU {float(cpu_peak):.1f} %")
                    if isinstance(ram_peak, (int, float)):
                        bits.append(f"RAM {human_bytes(ram_peak)}")
                    if isinstance(gpu_peak, (int, float)):
                        bits.append(f"GPU {human_bytes(gpu_peak)}")
                    peak_bits.append(f"{iid}: " + ", ".join(bits))
                if peak_bits:
                    lines.append("Per-instance peaks: " + " · ".join(peak_bits))
            if settings is not None and getattr(settings, "persist_history", False):
                lines.append(
                    "History is persisted in bounded batches (SQLite) and pruned to the retention window."
                )
        else:
            lines.append(
                "No bounded resource history yet. Samples are recorded from real hardware telemetry "
                "as soon as the system monitor runs."
            )
        self.history_summary_label.setText("\n".join(lines))

        table = self.history_table
        table.blockSignals(True)
        try:
            ordered = list(reversed(events))
            table.setRowCount(len(ordered))
            for row_index, event in enumerate(ordered):
                kind = str(event.get("kind") or "")
                iid = str(event.get("instance_id") or "—") or "—"
                detail = _clean_detail(event.get("detail"))
                cells = [
                    _table_item(fmt_clock(event.get("ts"))),
                    _table_item(kind),
                    _table_item(iid),
                    _table_item(detail, tooltip=detail),
                ]
                for col, item in enumerate(cells):
                    table.setItem(row_index, col, item)
        finally:
            table.blockSignals(False)
        has_events = bool(events)
        table.setVisible(has_events)
        self.history_empty.setVisible(not has_events)

    # ---- actions ------------------------------------------------------------

    def _edit_policies(self) -> None:
        dialog = PoliciesDialog(self.ctx, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._refresh_all()

    def _edit_budget(self) -> None:
        iid = self._selected_instance()
        if not iid:
            return
        dialog = BudgetDialog(self.ctx, iid, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.runtime.set_budget(iid, dialog.build_budget())
        except Exception as exc:
            self.ctx.notify(f"Could not save budget: {exc}", "error")
            return
        self.ctx.notify(f"Saved soft resource budget for {iid}.", "success")
        self._refresh_from_latest()
        self._refresh_alerts()

    def _clear_budget(self) -> None:
        iid = self._selected_instance()
        if not iid:
            return
        try:
            self.runtime.delete_budget(iid)
        except Exception as exc:
            self.ctx.notify(f"Could not clear budget: {exc}", "error")
            return
        self.ctx.notify(f"Cleared stored budget for {iid}.", "info")
        self._refresh_from_latest()
        self._refresh_alerts()

    def _show_estimate(self) -> None:
        iid = self._selected_instance()
        if not iid:
            return
        try:
            report = self.runtime.prelaunch_report(iid)
        except Exception as exc:
            if self.monitor is not None:
                try:
                    self.monitor.raise_estimation_failure(iid, str(exc) or type(exc).__name__)
                except Exception:
                    pass
            self.ctx.notify(f"Could not build pre-launch estimate: {exc}", "error")
            return
        dialog = _TextDialog(f"Pre-launch estimate · {iid}", _format_report(report), self)
        dialog.exec()


__all__ = ["BudgetDialog", "PoliciesDialog", "ResourceMonitorPanel"]
