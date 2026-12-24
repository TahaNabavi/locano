"""Resource budgets, global policies, alert thresholds and idle unload settings.

This module holds pure data structures and evaluation logic. Nothing here
touches the operating system directly, which keeps budgets testable and lets
the orchestrator use the same evaluation both before launch and during
monitoring.

Important semantics
-------------------
* Budgets are *soft* policy targets and scheduler inputs. They are not hard
  isolation: the operating system and the inference backend remain in control
  of actual memory placement.
* Runtime configuration limits (context size, threads, GPU layers) are stored
  separately from measured usage. A budget violation can be a configuration
  violation (configured thread/context/offload exceeds the budget) or a
  measured-usage violation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

MIB = 1024 * 1024
GIB = 1024 * MIB

PRIORITIES = ("critical", "high", "normal", "low")
_PRIORITY_RANK = {"critical": 0, "high": 1, "normal": 2, "low": 3}


def coerce_priority(value: Any) -> str:
    text = str(value or "normal").strip().lower()
    if text in _PRIORITY_RANK:
        return text
    if text in ("urgent", "highest"):
        return "critical"
    if text in ("medium", "default"):
        return "normal"
    return "normal"


def priority_rank(value: Any) -> int:
    return _PRIORITY_RANK.get(coerce_priority(value), 2)


def _positive_int_or_none(value: Any) -> int | None:
    if value in (None, "", 0, "0", False):
        return None
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _non_negative_int(value: Any, default: int = 0) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(0, number)


def _float(value: Any, default: float, *, minimum: float | None = None, maximum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if minimum is not None:
        number = max(minimum, number)
    if maximum is not None:
        number = min(maximum, number)
    return number


@dataclass
class InstanceBudget:
    """Per-instance soft budget and scheduler priority."""

    instance_id: str
    max_ram_bytes: int | None = None
    soft_vram_bytes: int | None = None
    max_context_length: int | None = None
    cpu_threads: int | None = None
    gpu_offload: int | None = None  # maximum GPU layers (soft)
    min_free_system_memory_bytes: int | None = None
    priority: str = "normal"
    protected: bool = False
    updated_at: float = 0.0

    def __post_init__(self) -> None:
        self.instance_id = str(self.instance_id or "").strip()
        self.max_ram_bytes = _positive_int_or_none(self.max_ram_bytes)
        self.soft_vram_bytes = _positive_int_or_none(self.soft_vram_bytes)
        self.max_context_length = _positive_int_or_none(self.max_context_length)
        self.cpu_threads = _positive_int_or_none(self.cpu_threads)
        self.gpu_offload = (
            _non_negative_int(self.gpu_offload)
            if self.gpu_offload not in (None, "", -1, "-1")
            else None
        )
        self.min_free_system_memory_bytes = _positive_int_or_none(self.min_free_system_memory_bytes)
        self.priority = coerce_priority(self.priority)
        self.protected = bool(self.protected)

    @property
    def has_limits(self) -> bool:
        return any(
            value is not None
            for value in (
                self.max_ram_bytes,
                self.soft_vram_bytes,
                self.max_context_length,
                self.cpu_threads,
                self.gpu_offload,
                self.min_free_system_memory_bytes,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "max_ram_bytes": self.max_ram_bytes,
            "soft_vram_bytes": self.soft_vram_bytes,
            "max_context_length": self.max_context_length,
            "cpu_threads": self.cpu_threads,
            "gpu_offload": self.gpu_offload,
            "min_free_system_memory_bytes": self.min_free_system_memory_bytes,
            "priority": self.priority,
            "protected": self.protected,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "InstanceBudget":
        data = data or {}
        return cls(
            instance_id=str(data.get("instance_id") or ""),
            max_ram_bytes=data.get("max_ram_bytes"),
            soft_vram_bytes=data.get("soft_vram_bytes"),
            max_context_length=data.get("max_context_length"),
            cpu_threads=data.get("cpu_threads"),
            gpu_offload=data.get("gpu_offload"),
            min_free_system_memory_bytes=data.get("min_free_system_memory_bytes"),
            priority=data.get("priority", "normal"),
            protected=bool(data.get("protected", False)),
            updated_at=float(data.get("updated_at") or 0.0),
        )


@dataclass
class GlobalResourcePolicy:
    """Machine-wide scheduling and admission safety limits."""

    max_vram_utilization_percent: float = 90.0
    max_ram_utilization_percent: float = 90.0
    reserved_free_vram_bytes: int = 512 * MIB
    reserved_free_ram_bytes: int = 1024 * MIB
    max_active_instances: int = 4
    default_safety_margin_percent: float = 12.0
    enforce_admission: bool = True
    allow_queue: bool = True
    require_verified_estimate: bool = False

    def __post_init__(self) -> None:
        self.max_vram_utilization_percent = _float(
            self.max_vram_utilization_percent, 90.0, minimum=1.0, maximum=100.0
        )
        self.max_ram_utilization_percent = _float(
            self.max_ram_utilization_percent, 90.0, minimum=1.0, maximum=100.0
        )
        self.reserved_free_vram_bytes = _non_negative_int(self.reserved_free_vram_bytes, 0)
        self.reserved_free_ram_bytes = _non_negative_int(self.reserved_free_ram_bytes, 0)
        self.max_active_instances = _non_negative_int(self.max_active_instances, 0)
        self.default_safety_margin_percent = _float(
            self.default_safety_margin_percent, 12.0, minimum=0.0, maximum=50.0
        )
        self.enforce_admission = bool(self.enforce_admission)
        self.allow_queue = bool(self.allow_queue)
        self.require_verified_estimate = bool(self.require_verified_estimate)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_vram_utilization_percent": self.max_vram_utilization_percent,
            "max_ram_utilization_percent": self.max_ram_utilization_percent,
            "reserved_free_vram_bytes": self.reserved_free_vram_bytes,
            "reserved_free_ram_bytes": self.reserved_free_ram_bytes,
            "max_active_instances": self.max_active_instances,
            "default_safety_margin_percent": self.default_safety_margin_percent,
            "enforce_admission": self.enforce_admission,
            "allow_queue": self.allow_queue,
            "require_verified_estimate": self.require_verified_estimate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "GlobalResourcePolicy":
        data = data or {}
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class AlertThresholds:
    enabled: bool = True
    vram_high_percent: float = 90.0
    ram_high_percent: float = 90.0
    low_available_ram_bytes: int = 2 * GIB
    low_available_vram_bytes: int = 512 * MIB
    sudden_increase_percent: float = 25.0
    gpu_pressure_percent: float = 90.0
    gpu_temp_high_c: float = 85.0
    dedupe_cooldown_s: float = 60.0

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.vram_high_percent = _float(self.vram_high_percent, 90.0, minimum=1.0, maximum=100.0)
        self.ram_high_percent = _float(self.ram_high_percent, 90.0, minimum=1.0, maximum=100.0)
        self.low_available_ram_bytes = _non_negative_int(self.low_available_ram_bytes, 0)
        self.low_available_vram_bytes = _non_negative_int(self.low_available_vram_bytes, 0)
        self.sudden_increase_percent = _float(self.sudden_increase_percent, 25.0, minimum=1.0, maximum=100.0)
        self.gpu_pressure_percent = _float(self.gpu_pressure_percent, 90.0, minimum=1.0, maximum=100.0)
        self.gpu_temp_high_c = _float(self.gpu_temp_high_c, 85.0, minimum=1.0, maximum=150.0)
        self.dedupe_cooldown_s = _float(self.dedupe_cooldown_s, 60.0, minimum=0.0, maximum=3600.0)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AlertThresholds":
        data = data or {}
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class SchedulerPolicy:
    enabled: bool = True
    max_queue_size: int = 32
    max_retries: int = 3
    retry_delay_s: float = 1.0

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.max_queue_size = max(1, _non_negative_int(self.max_queue_size, 32))
        self.max_retries = max(0, _non_negative_int(self.max_retries, 3))
        self.retry_delay_s = _float(self.retry_delay_s, 1.0, minimum=0.0, maximum=300.0)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SchedulerPolicy":
        data = data or {}
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


IDLE_POLICY_MODES = ("disabled", "idle_timeout", "when_resources_needed")


@dataclass
class IdleUnloadPolicy:
    """Controls automatic unloading of idle instances.

    ``mode``:
    * ``disabled`` - never auto-unload.
    * ``idle_timeout`` - unload after ``idle_seconds`` without activity.
    * ``when_resources_needed`` - unload only after ``idle_seconds`` *and* when
      a queued launch is waiting or memory/GPU pressure is detected.

    Instances are never unloaded while an inference request is active. When no
    request tracker information is available the orchestrator uses a
    conservative fallback: it additionally requires the instance to be in the
    IDLE lifecycle state and observes negligible recent CPU/GPU activity.
    """

    mode: str = "disabled"
    idle_seconds: float = 900.0
    protected_instances: list[str] = field(default_factory=list)
    protect_primary: bool = True
    active_guard_seconds: float = 5.0
    active_cpu_percent: float = 12.0
    check_interval_s: float = 5.0

    def __post_init__(self) -> None:
        mode = str(self.mode or "disabled").strip().lower()
        if mode not in IDLE_POLICY_MODES:
            mode = "disabled"
        self.mode = mode
        self.idle_seconds = _float(self.idle_seconds, 900.0, minimum=1.0, maximum=86_400.0)
        self.protected_instances = [
            str(item) for item in (self.protected_instances or []) if str(item).strip()
        ]
        self.protect_primary = bool(self.protect_primary)
        self.active_guard_seconds = _float(self.active_guard_seconds, 5.0, minimum=0.0, maximum=3600.0)
        self.active_cpu_percent = _float(self.active_cpu_percent, 12.0, minimum=0.0, maximum=100.0)
        self.check_interval_s = _float(self.check_interval_s, 5.0, minimum=0.5, maximum=600.0)

    @property
    def enabled(self) -> bool:
        return self.mode != "disabled"

    def is_protected(self, instance_id: str, *, is_primary: bool = False) -> bool:
        if instance_id in self.protected_instances:
            return True
        if is_primary and self.protect_primary:
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "IdleUnloadPolicy":
        data = data or {}
        if "mode" not in data and "enabled" in data:
            data = dict(data)
            data["mode"] = "idle_timeout" if data.pop("enabled") else "disabled"
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class MonitoringSettings:
    interval_s: float = 1.0
    gpu_query_interval_s: float = 2.0
    gpu_process_interval_s: float = 5.0
    history_retention_s: float = 1800.0
    history_max_samples: int = 3600
    per_instance_history_max: int = 900
    max_alert_history: int = 200
    sample_gpu: bool = True
    persist_history: bool = True

    def __post_init__(self) -> None:
        self.interval_s = _float(self.interval_s, 1.0, minimum=0.5, maximum=10.0)
        self.gpu_query_interval_s = _float(self.gpu_query_interval_s, 2.0, minimum=0.0, maximum=60.0)
        self.gpu_process_interval_s = _float(self.gpu_process_interval_s, 5.0, minimum=0.0, maximum=120.0)
        self.history_retention_s = _float(self.history_retention_s, 1800.0, minimum=60.0, maximum=86_400.0)
        self.history_max_samples = max(60, _non_negative_int(self.history_max_samples, 3600))
        self.per_instance_history_max = max(30, _non_negative_int(self.per_instance_history_max, 900))
        self.max_alert_history = max(10, _non_negative_int(self.max_alert_history, 200))
        self.sample_gpu = bool(self.sample_gpu)
        self.persist_history = bool(self.persist_history)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "MonitoringSettings":
        data = data or {}
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class BudgetEvaluation:
    """Result of comparing a budget with configuration and measurements."""

    instance_id: str
    resource: str
    severity: str  # info | warning | critical
    kind: str  # config | measured
    actual: float | None
    limit: float | None
    unit: str
    message: str
    suggestion: str = ""

    @property
    def violated(self) -> bool:
        return self.severity in ("warning", "critical")

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "resource": self.resource,
            "severity": self.severity,
            "kind": self.kind,
            "actual": self.actual,
            "limit": self.limit,
            "unit": self.unit,
            "message": self.message,
            "suggestion": self.suggestion,
        }


def _format_bytes(value: float | int | None) -> str:
    if value is None:
        return "unavailable"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(size) < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TiB"


class BudgetEvaluator:
    """Evaluate soft budgets against a spec/config and measured usage."""

    @staticmethod
    def evaluate(
        budget: InstanceBudget,
        *,
        context_size: int | None = None,
        cpu_threads: int | None = None,
        gpu_layers: int | None = None,
        measured_ram_bytes: int | None = None,
        measured_vram_bytes: int | None = None,
        available_system_ram_bytes: int | None = None,
        configured_vram_estimate_bytes: int | None = None,
    ) -> list[BudgetEvaluation]:
        results: list[BudgetEvaluation] = []
        iid = budget.instance_id

        if budget.max_context_length is not None and context_size is not None:
            if int(context_size) > int(budget.max_context_length):
                results.append(
                    BudgetEvaluation(
                        iid, "context", "warning", "config",
                        float(context_size), float(budget.max_context_length), "tokens",
                        f"Configured context {int(context_size):,} exceeds the budget limit "
                        f"{int(budget.max_context_length):,} tokens.",
                        "Reduce the context size or raise the budget.",
                    )
                )

        if budget.cpu_threads is not None and cpu_threads is not None:
            effective = int(cpu_threads) if int(cpu_threads) > 0 else None
            if effective is not None and effective > int(budget.cpu_threads):
                results.append(
                    BudgetEvaluation(
                        iid, "cpu_threads", "warning", "config",
                        float(effective), float(budget.cpu_threads), "threads",
                        f"Configured CPU threads ({effective}) exceed the budget limit "
                        f"({budget.cpu_threads}).",
                        "Lower the thread count or raise the budget.",
                    )
                )

        if budget.gpu_offload is not None and gpu_layers is not None:
            if int(gpu_layers) >= 0 and int(gpu_layers) > int(budget.gpu_offload):
                results.append(
                    BudgetEvaluation(
                        iid, "gpu_offload", "warning", "config",
                        float(gpu_layers), float(budget.gpu_offload), "layers",
                        f"Configured GPU offload ({gpu_layers} layers) exceeds the budget limit "
                        f"({budget.gpu_offload} layers).",
                        "Reduce GPU layers or raise the budget.",
                    )
                )

        if budget.max_ram_bytes is not None and measured_ram_bytes is not None:
            if measured_ram_bytes > budget.max_ram_bytes:
                over = measured_ram_bytes - budget.max_ram_bytes
                severity = "critical" if measured_ram_bytes > budget.max_ram_bytes * 1.15 else "warning"
                results.append(
                    BudgetEvaluation(
                        iid, "ram", severity, "measured",
                        float(measured_ram_bytes), float(budget.max_ram_bytes), "bytes",
                        f"Measured memory {_format_bytes(measured_ram_bytes)} exceeds the soft budget "
                        f"{_format_bytes(budget.max_ram_bytes)} by {_format_bytes(over)}.",
                        "Reduce context/batch size or stop the instance to free memory.",
                    )
                )

        if budget.soft_vram_bytes is not None:
            actual_vram = measured_vram_bytes
            if actual_vram is not None:
                if actual_vram > budget.soft_vram_bytes:
                    over = actual_vram - budget.soft_vram_bytes
                    severity = "critical" if actual_vram > budget.soft_vram_bytes * 1.15 else "warning"
                    results.append(
                        BudgetEvaluation(
                            iid, "vram", severity, "measured",
                            float(actual_vram), float(budget.soft_vram_bytes), "bytes",
                            f"Attributed GPU memory {_format_bytes(actual_vram)} exceeds the soft VRAM "
                            f"budget {_format_bytes(budget.soft_vram_bytes)} by {_format_bytes(over)}. "
                            "This is a soft budget; VRAM is not hard-capped.",
                            "Lower GPU offload/context or choose a smaller quantization.",
                        )
                    )
            elif configured_vram_estimate_bytes is not None and configured_vram_estimate_bytes > budget.soft_vram_bytes:
                results.append(
                    BudgetEvaluation(
                        iid, "vram", "info", "config",
                        float(configured_vram_estimate_bytes), float(budget.soft_vram_bytes), "bytes",
                        f"Estimated VRAM need {_format_bytes(configured_vram_estimate_bytes)} exceeds the "
                        f"soft VRAM budget {_format_bytes(budget.soft_vram_bytes)} (measured GPU memory "
                        "attribution is unavailable).",
                        "Lower GPU offload/context or raise the soft budget.",
                    )
                )

        if budget.min_free_system_memory_bytes is not None and available_system_ram_bytes is not None:
            if available_system_ram_bytes < budget.min_free_system_memory_bytes:
                results.append(
                    BudgetEvaluation(
                        iid, "system_free_ram", "warning", "measured",
                        float(available_system_ram_bytes),
                        float(budget.min_free_system_memory_bytes), "bytes",
                        f"Available system memory {_format_bytes(available_system_ram_bytes)} is below the "
                        f"instance preference of {_format_bytes(budget.min_free_system_memory_bytes)} free.",
                        "Unload an idle model or reduce memory usage.",
                    )
                )
        return results


__all__ = [
    "AlertThresholds",
    "BudgetEvaluation",
    "BudgetEvaluator",
    "GIB",
    "GlobalResourcePolicy",
    "IDLE_POLICY_MODES",
    "IdleUnloadPolicy",
    "InstanceBudget",
    "MIB",
    "MonitoringSettings",
    "PRIORITIES",
    "SchedulerPolicy",
    "coerce_priority",
    "priority_rank",
]
