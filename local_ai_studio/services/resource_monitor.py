"""Resource monitoring engine: hardware providers, process attribution, alerts.

This layer extends the existing ``SystemMonitor`` without duplicating hardware
detection. ``SystemMonitor`` keeps sampling the machine (CPU/RAM via psutil,
GPU via the existing NVML/nvidia-smi ``GpuReader``); the resource monitor
attaches to each completed ``SystemSample`` on the monitor's background thread
and adds:

* per-instance process-tree attribution (CPU/RAM, child de-duplication)
* GPU per-process memory attribution where the vendor driver exposes it
  (system-wide GPU utilization is never presented as a per-model metric)
* provenance labels (measured / attributed / estimated / unavailable)
* budget evaluation, alerts with deduplication, bounded history and persistence

Everything here is thread-safe and failures in GPU/process inspection are
isolated from runtime process management.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import psutil
from PySide6.QtCore import QObject, Qt, Signal

from ..runtime.budgets import (
    AlertThresholds,
    BudgetEvaluation,
    BudgetEvaluator,
    GlobalResourcePolicy,
    IdleUnloadPolicy,
    InstanceBudget,
    MonitoringSettings,
)
from ..runtime.persistence import ResourceRepository
from .gpu_providers import (
    GpuCapabilities,
    GpuProcessMemory,
    GpuProvider,
    NvidiaGpuProvider,
    UnavailableGpuProvider,
)
from .system import SystemMonitor, SystemSample

log = logging.getLogger(__name__)

MIB = 1024 * 1024
GIB = 1024 * MIB

# Provenance labels. Every nullable resource value is accompanied by one of
# these so the UI never presents a guess as a direct measurement.
SOURCE_MEASURED = "measured"
SOURCE_ATTRIBUTED = "attributed"
SOURCE_ESTIMATED = "estimated"
SOURCE_UNAVAILABLE = "unavailable"

SOURCE_LABELS = {
    SOURCE_MEASURED: "Measured",
    SOURCE_ATTRIBUTED: "Process-attributed",
    SOURCE_ESTIMATED: "Estimated",
    SOURCE_UNAVAILABLE: "Unavailable",
}


def source_label(source: str) -> str:
    return SOURCE_LABELS.get(str(source or SOURCE_UNAVAILABLE), str(source or SOURCE_UNAVAILABLE))


@dataclass
class ProcessTreeSample:
    pid: int = 0
    alive: bool = False
    child_pids: list[int] = field(default_factory=list)
    cpu_percent_raw: float | None = None
    cpu_percent: float | None = None
    ram_working_set_bytes: int | None = None
    ram_private_bytes: int | None = None
    ram_private_source: str = SOURCE_UNAVAILABLE
    ram_working_set_source: str = SOURCE_UNAVAILABLE
    cpu_source: str = SOURCE_UNAVAILABLE
    num_processes: int = 0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProcessTreeSampler:
    """Inspect one instance's process tree efficiently and without double counting."""

    def __init__(
        self,
        *,
        process_factory: Callable[[int], Any] | None = None,
        cpu_count: int | None = None,
    ) -> None:
        self._process_factory = process_factory or psutil.Process
        self._cpu_count = max(1, int(cpu_count or psutil.cpu_count(logical=True) or 1))
        self._lock = threading.Lock()
        self._cache: dict[int, Any] = {}

    def _proc(self, pid: int) -> Any:
        proc = self._cache.get(pid)
        if proc is None:
            proc = self._process_factory(int(pid))
            self._cache[pid] = proc
        return proc

    def _forget(self, pid: int) -> None:
        self._cache.pop(pid, None)

    def _dump_cache(self) -> None:
        # Bound cache growth if many short-lived child PIDs are observed.
        if len(self._cache) > 512:
            self._cache = {}

    def _alive(self, proc: Any) -> bool:
        try:
            is_running = getattr(proc, "is_running", None)
            if callable(is_running) and not is_running():
                return False
        except Exception:
            return False
        return True

    def _children(self, proc: Any) -> list[Any]:
        try:
            return list(proc.children(recursive=True))
        except TypeError:
            try:
                return list(proc.children())
            except Exception:
                return []
        except Exception:
            return []

    def sample(self, pid: int | None) -> ProcessTreeSample:
        if not pid or int(pid) <= 0:
            return ProcessTreeSample(error="No process ID for this instance.")
        pid = int(pid)
        with self._lock:
            try:
                root = self._proc(pid)
                if not self._alive(root):
                    self._forget(pid)
                    return ProcessTreeSample(pid=pid, alive=False, error="Process is not running.")
            except Exception as exc:
                self._forget(pid)
                return ProcessTreeSample(pid=pid, alive=False, error=f"Process is not running ({exc}).")

            procs: dict[int, Any] = {pid: root}
            for child in self._children(root):
                try:
                    cpid = int(getattr(child, "pid", 0) or 0)
                except (TypeError, ValueError):
                    cpid = 0
                if cpid > 0 and cpid not in procs:
                    procs[cpid] = child
            # Resume/refresh cached child handles only when still present.
            child_pids = sorted(c for c in procs if c != pid)

            cpu_raw = 0.0
            cpu_ok = False
            working = 0
            working_ok = False
            private = 0
            private_ok = False
            private_partial = False

            for cpid, proc in procs.items():
                try:
                    cpu_value = proc.cpu_percent(interval=None)
                    if cpu_value is not None:
                        cpu_raw += float(cpu_value)
                        cpu_ok = True
                except Exception:
                    self._forget(cpid)
                try:
                    mem = proc.memory_info()
                    rss = getattr(mem, "rss", None)
                    if rss is None:
                        rss = getattr(mem, "wset", None)
                    if rss is not None:
                        working += int(rss)
                        working_ok = True
                except Exception:
                    pass
                private_value: int | None = None
                # Private memory: USS from memory_full_info when available, or
                # Windows' private bytes from memory_info().private.
                try:
                    full_info = getattr(proc, "memory_full_info", None)
                    full = full_info() if callable(full_info) else None
                    if full is not None:
                        candidate = getattr(full, "uss", None)
                        if candidate is None:
                            candidate = getattr(full, "private", None)
                        if candidate is not None:
                            private_value = int(candidate)
                except Exception:
                    private_value = None
                if private_value is None:
                    try:
                        mem = proc.memory_info()
                        candidate = getattr(mem, "private", None)
                        if candidate is not None:
                            private_value = int(candidate)
                    except Exception:
                        private_value = None
                if private_value is not None:
                    private += private_value
                    private_ok = True
                else:
                    private_partial = True

            self._dump_cache()
            cpu_normalized = None
            if cpu_ok:
                cpu_normalized = max(0.0, min(100.0, cpu_raw / self._cpu_count))
            return ProcessTreeSample(
                pid=pid,
                alive=True,
                child_pids=child_pids,
                cpu_percent_raw=round(cpu_raw, 3) if cpu_ok else None,
                cpu_percent=round(cpu_normalized, 3) if cpu_normalized is not None else None,
                ram_working_set_bytes=working if working_ok else None,
                ram_private_bytes=private if private_ok else None,
                ram_private_source=(
                    SOURCE_UNAVAILABLE
                    if not private_ok
                    else (SOURCE_ESTIMATED if private_partial else SOURCE_ATTRIBUTED)
                ),
                ram_working_set_source=SOURCE_ATTRIBUTED if working_ok else SOURCE_UNAVAILABLE,
                cpu_source=SOURCE_ATTRIBUTED if cpu_ok else SOURCE_UNAVAILABLE,
                num_processes=len(procs),
            )


def _read_cpu_extra() -> dict[str, Any]:
    result: dict[str, Any] = {
        "frequency_mhz": None,
        "frequency_source": SOURCE_UNAVAILABLE,
        "temp_c": None,
        "temp_source": SOURCE_UNAVAILABLE,
    }
    try:
        freq = psutil.cpu_freq()
        if freq is not None:
            value = getattr(freq, "current", None) or getattr(freq, "max", None)
            if value and float(value) > 0:
                result["frequency_mhz"] = round(float(value), 1)
                result["frequency_source"] = SOURCE_MEASURED
    except Exception:
        pass
    try:
        sensors = psutil.sensors_temperatures()  # type: ignore[attr-defined]
    except Exception:
        sensors = None
    if sensors:
        preferred = ("coretemp", "k10temp", "zenpower", "cpu_thermal", "cpu-thermal", "acpitz")
        temps: list[float] = []
        for key in preferred:
            for entry in sensors.get(key, []) or []:
                current = getattr(entry, "current", None)
                if current is not None:
                    try:
                        temps.append(float(current))
                    except (TypeError, ValueError):
                        pass
        if not temps:
            for entries in sensors.values():
                for entry in entries or []:
                    current = getattr(entry, "current", None)
                    if current is not None:
                        try:
                            temps.append(float(current))
                        except (TypeError, ValueError):
                            pass
        if temps:
            result["temp_c"] = round(max(temps), 1)
            result["temp_source"] = SOURCE_MEASURED
    return result


@dataclass
class InstanceResourceSample:
    ts: float = 0.0
    instance_id: str = ""
    pid: int | None = None
    child_pids: list[int] = field(default_factory=list)
    alive: bool = False
    status: str = ""
    model_name: str = ""
    model_path: str = ""
    model_id: str = ""
    cpu_percent: float | None = None
    cpu_percent_raw: float | None = None
    cpu_source: str = SOURCE_UNAVAILABLE
    ram_working_set_bytes: int | None = None
    ram_working_set_source: str = SOURCE_UNAVAILABLE
    ram_private_bytes: int | None = None
    ram_private_source: str = SOURCE_UNAVAILABLE
    gpu_memory_bytes: int | None = None
    gpu_device: str = ""
    gpu_memory_source: str = SOURCE_UNAVAILABLE
    gpu_memory_note: str = ""
    active_requests: int = 0
    last_activity_at: float | None = None
    budget_evaluations: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GlobalResourceSample:
    ts: float = 0.0
    cpu_percent: float = 0.0
    cpu_logical_count: int = 0
    cpu_physical_count: int = 0
    cpu_frequency_mhz: float | None = None
    cpu_frequency_source: str = SOURCE_UNAVAILABLE
    cpu_temp_c: float | None = None
    cpu_temp_source: str = SOURCE_UNAVAILABLE
    ram_total: int = 0
    ram_available: int | None = None
    ram_used: int = 0
    ram_percent: float = 0.0
    gpu_available: bool = False
    gpu_util: float | None = None
    gpu_temp: float | None = None
    gpu_power_w: float | None = None
    vram_used: int | None = None
    vram_total: int | None = None
    vram_available: int | None = None
    vram_percent: float | None = None
    gpu_name: str = ""
    gpu_vendor: str = ""
    gpu_backend: str = ""
    gpu_provider: str = ""
    gpu_reason: str = ""
    gpu_capabilities: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    gpu_process_support: bool = False
    gpu_process_method: str = ""
    gpu_process_reason: str = ""
    instances: dict[str, InstanceResourceSample] = field(default_factory=dict)
    active_requests: int = 0
    gen_tps: float | None = None

    def to_dict(self, *, include_instances: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if not include_instances:
            data.pop("instances", None)
        return data

    def instance(self, instance_id: str) -> InstanceResourceSample | None:
        return self.instances.get(instance_id)


@dataclass
class Alert:
    severity: str = "warning"
    resource: str = ""
    kind: str = "threshold"
    instance_id: str = ""
    message: str = ""
    actual: float | None = None
    threshold: float | None = None
    unit: str = ""
    suggestion: str = ""
    dedupe_key: str = ""
    ts: float = field(default_factory=time.time)
    id: int | None = None
    acknowledged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Alert":
        return cls(
            severity=str(data.get("severity") or "warning"),
            resource=str(data.get("resource") or ""),
            kind=str(data.get("kind") or "threshold"),
            instance_id=str(data.get("instance_id") or ""),
            message=str(data.get("message") or ""),
            actual=data.get("actual"),
            threshold=data.get("threshold"),
            unit=str(data.get("unit") or ""),
            suggestion=str(data.get("suggestion") or ""),
            dedupe_key=str(data.get("dedupe_key") or ""),
            ts=float(data.get("ts") or 0.0),
            id=int(data["id"]) if data.get("id") is not None else None,
            acknowledged=bool(data.get("acknowledged", False)),
        )


class AlertEvaluator:
    """Evaluates thresholds, sudden jumps and budget violations with dedupe."""

    def __init__(self, thresholds: AlertThresholds | None = None) -> None:
        self.thresholds = thresholds or AlertThresholds()
        self._lock = threading.Lock()
        self._last_emitted: dict[str, float] = {}
        self._prev_system: dict[str, float] = {}
        self._prev_instances: dict[str, dict[str, float]] = {}

    def set_thresholds(self, thresholds: AlertThresholds) -> None:
        with self._lock:
            self.thresholds = thresholds

    def _make(
        self,
        *,
        severity: str,
        resource: str,
        kind: str,
        instance_id: str = "",
        message: str,
        actual: float | None,
        threshold: float | None,
        unit: str,
        suggestion: str,
        dedupe_key: str,
        now: float,
        out: list[Alert],
        force: bool = False,
    ) -> None:
        last = self._last_emitted.get(dedupe_key)
        if not force and last is not None and (now - last) < self.thresholds.dedupe_cooldown_s:
            return
        self._last_emitted[dedupe_key] = now
        out.append(
            Alert(
                severity=severity,
                resource=resource,
                kind=kind,
                instance_id=instance_id,
                message=message,
                actual=actual,
                threshold=threshold,
                unit=unit,
                suggestion=suggestion,
                dedupe_key=dedupe_key,
                ts=now,
            )
        )

    def evaluate(
        self,
        sample: GlobalResourceSample,
        *,
        budgets: dict[str, InstanceBudget] | None = None,
        budget_evaluations: dict[str, list[BudgetEvaluation]] | None = None,
        now: float | None = None,
    ) -> list[Alert]:
        with self._lock:
            thresholds = self.thresholds
            if not thresholds.enabled:
                return []
            now = float(now if now is not None else sample.ts or time.time())
            out: list[Alert] = []

            # ---- system thresholds ------------------------------------------
            if sample.vram_percent is not None and sample.vram_percent >= thresholds.vram_high_percent:
                severity = "critical" if sample.vram_percent >= 97.0 else "warning"
                self._make(
                    severity=severity, resource="vram", kind="high_usage", message=(
                        f"VRAM usage is {sample.vram_percent:.1f}% "
                        f"({sample.vram_used or 0} of {sample.vram_total or 0} bytes)."
                    ),
                    actual=round(sample.vram_percent, 2), threshold=thresholds.vram_high_percent,
                    unit="%", suggestion="Unload an idle model, lower GPU offload or reduce context size.",
                    dedupe_key="high_vram", now=now, out=out,
                )

            if sample.ram_percent >= thresholds.ram_high_percent:
                severity = "critical" if sample.ram_percent >= 97.0 else "warning"
                self._make(
                    severity=severity, resource="ram", kind="high_usage", message=(
                        f"System RAM usage is {sample.ram_percent:.1f}% "
                        f"({sample.ram_used} of {sample.ram_total} bytes)."
                    ),
                    actual=round(sample.ram_percent, 2), threshold=thresholds.ram_high_percent,
                    unit="%", suggestion="Close memory-heavy applications or unload an idle model.",
                    dedupe_key="high_ram", now=now, out=out,
                )

            if sample.ram_available is not None and sample.ram_available < thresholds.low_available_ram_bytes:
                severity = (
                    "critical"
                    if sample.ram_available < thresholds.low_available_ram_bytes / 2
                    else "warning"
                )
                self._make(
                    severity=severity, resource="ram_available", kind="low_available", message=(
                        f"Available system memory is low ({sample.ram_available / MIB:.0f} MiB)."
                    ),
                    actual=float(sample.ram_available), threshold=float(thresholds.low_available_ram_bytes),
                    unit="bytes", suggestion="Free memory before starting another model.",
                    dedupe_key="low_available_ram", now=now, out=out,
                )

            if (
                sample.vram_available is not None
                and sample.vram_available < thresholds.low_available_vram_bytes
            ):
                severity = (
                    "critical"
                    if sample.vram_available < thresholds.low_available_vram_bytes / 2
                    else "warning"
                )
                self._make(
                    severity=severity, resource="vram_available", kind="low_available", message=(
                        f"Available VRAM is low ({sample.vram_available / MIB:.0f} MiB)."
                    ),
                    actual=float(sample.vram_available), threshold=float(thresholds.low_available_vram_bytes),
                    unit="bytes", suggestion="Reduce GPU offload/context or unload an idle GPU model.",
                    dedupe_key="low_available_vram", now=now, out=out,
                )

            if sample.gpu_util is not None and sample.gpu_util >= thresholds.gpu_pressure_percent:
                self._make(
                    severity="warning", resource="gpu", kind="gpu_pressure", message=(
                        f"GPU utilization pressure: {sample.gpu_util:.1f}% (system-wide metric)."
                    ),
                    actual=round(sample.gpu_util, 2), threshold=thresholds.gpu_pressure_percent,
                    unit="%", suggestion="Wait for current work to finish; avoid launching another GPU-heavy instance.",
                    dedupe_key="gpu_pressure_util", now=now, out=out,
                )
            if sample.gpu_temp is not None and sample.gpu_temp >= thresholds.gpu_temp_high_c:
                self._make(
                    severity="warning", resource="gpu_temp", kind="gpu_pressure", message=(
                        f"GPU temperature is high ({sample.gpu_temp:.1f} C)."
                    ),
                    actual=round(sample.gpu_temp, 2), threshold=thresholds.gpu_temp_high_c,
                    unit="C", suggestion="Reduce GPU load or improve cooling.",
                    dedupe_key="gpu_pressure_temp", now=now, out=out,
                )

            # ---- sudden system increases ------------------------------------
            for key, value, label, resource, dedupe in (
                ("ram_percent", sample.ram_percent, "RAM", "ram", "sudden_ram"),
                ("vram_percent", sample.vram_percent, "VRAM", "vram", "sudden_vram"),
            ):
                if value is None:
                    continue
                previous = self._prev_system.get(key)
                self._prev_system[key] = float(value)
                if previous is not None:
                    delta = float(value) - previous
                    if delta >= thresholds.sudden_increase_percent:
                        self._make(
                            severity="warning", resource=resource, kind="sudden_increase", message=(
                                f"{label} usage increased suddenly by {delta:.1f} percentage points "
                                f"({previous:.1f}% -> {value:.1f}%)."
                            ),
                            actual=round(delta, 2), threshold=thresholds.sudden_increase_percent,
                            unit="pp", suggestion="Check which instance just loaded or allocated resources.",
                            dedupe_key=dedupe, now=now, out=out,
                        )

            # ---- per-instance sudden RAM jumps -------------------------------
            seen_instances: set[str] = set()
            for iid, inst in sample.instances.items():
                seen_instances.add(iid)
                ram = inst.ram_working_set_bytes
                if ram is None:
                    continue
                prev = self._prev_instances.setdefault(iid, {})
                prev_ram = prev.get("ram_working_set_bytes")
                prev["ram_working_set_bytes"] = float(ram)
                if prev_ram is not None and prev_ram >= 64 * MIB:
                    delta_pct = (float(ram) - prev_ram) / prev_ram * 100.0
                    if delta_pct >= thresholds.sudden_increase_percent:
                        self._make(
                            severity="warning", resource="instance_ram", kind="sudden_increase",
                            instance_id=iid, message=(
                                f"Instance memory increased suddenly by {delta_pct:.1f}% "
                                f"({prev_ram / MIB:.0f} -> {ram / MIB:.0f} MiB)."
                            ),
                            actual=round(delta_pct, 2), threshold=thresholds.sudden_increase_percent,
                            unit="%", suggestion="Monitor the instance; reload or reduce context if growth continues.",
                            dedupe_key=f"sudden_ram:{iid}", now=now, out=out,
                        )
            for stale in list(self._prev_instances):
                if stale not in seen_instances:
                    self._prev_instances.pop(stale, None)

            # ---- budget violations ------------------------------------------
            if budget_evaluations:
                for iid, evaluations in budget_evaluations.items():
                    for evaluation in evaluations:
                        if not evaluation.violated:
                            continue
                        self._make(
                            severity=evaluation.severity,
                            resource=evaluation.resource,
                            kind="budget_violation",
                            instance_id=iid,
                            message=evaluation.message,
                            actual=evaluation.actual,
                            threshold=evaluation.limit,
                            unit=evaluation.unit,
                            suggestion=evaluation.suggestion,
                            dedupe_key=f"budget:{iid}:{evaluation.resource}:{evaluation.kind}",
                            now=now,
                            out=out,
                        )
            return out

    def estimation_failed(self, instance_id: str, reason: str, *, now: float | None = None) -> Alert | None:
        with self._lock:
            thresholds = self.thresholds
            if not thresholds.enabled:
                return None
            now = float(now if now is not None else time.time())
            out: list[Alert] = []
            self._make(
                severity="warning", resource="memory_estimate", kind="estimation_failed",
                instance_id=instance_id, message=(
                    f"Memory estimation could not use verified GGUF metadata: {reason}"
                ),
                actual=None, threshold=None, unit="", suggestion=(
                    "Verify the model file is a valid GGUF; launch decisions use a low-confidence fallback estimate."
                ),
                dedupe_key=f"estimation_failed:{instance_id}", now=now, out=out,
            )
            return out[0] if out else None


class ResourceMonitorService(QObject):
    """Attaches resource attribution, alerts and bounded history to SystemMonitor."""

    snapshot_ready = Signal(object)
    alerts_changed = Signal(object)
    alert_raised = Signal(object)
    history_event = Signal(object)

    def __init__(
        self,
        db: Any | None,
        system_monitor: SystemMonitor | Any,
        *,
        repo: ResourceRepository | None = None,
        instance_provider: Callable[[], list[Any]] | None = None,
        gpu_provider: GpuProvider | None = None,
        process_sampler: ProcessTreeSampler | None = None,
        monitoring_settings: MonitoringSettings | None = None,
        alert_thresholds: AlertThresholds | None = None,
        budgets_provider: Callable[[], dict[str, InstanceBudget] | list[InstanceBudget]] | None = None,
        cpu_extra_provider: Callable[[], dict[str, Any]] | None = None,
        activity_provider: Callable[[], dict[str, Any]] | None = None,
        clock: Callable[[], float] | None = None,
        attach: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.repo = repo or (ResourceRepository(db) if db is not None else None)
        self.system_monitor = system_monitor
        self._clock = clock or time.time
        self._instance_provider = instance_provider
        self._budgets_provider = budgets_provider
        self._cpu_extra_provider = cpu_extra_provider or _read_cpu_extra
        self._activity_provider = activity_provider
        self._process_sampler = process_sampler or ProcessTreeSampler()
        self._lock = threading.RLock()

        stored_settings = None
        stored_thresholds = None
        if self.repo is not None:
            try:
                if monitoring_settings is None and self.repo.has_setting(ResourceRepository.KEY_MONITORING):
                    stored_settings = self.repo.load_monitoring_settings()
                if alert_thresholds is None and self.repo.has_setting(ResourceRepository.KEY_ALERTS):
                    stored_thresholds = self.repo.load_alert_thresholds()
            except Exception as exc:
                log.debug("Could not load resource settings: %s", exc)
        self.settings = monitoring_settings or stored_settings or MonitoringSettings()
        self.thresholds = alert_thresholds or stored_thresholds or AlertThresholds()
        self._evaluator = AlertEvaluator(self.thresholds)
        self._global_history: deque[GlobalResourceSample] = deque(maxlen=self.settings.history_max_samples)
        self._instance_history: dict[str, deque[InstanceResourceSample]] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=300)
        self._alerts: deque[Alert] = deque(maxlen=self.settings.max_alert_history)
        self._latest: GlobalResourceSample | None = None
        self._persist_buffer: list[tuple[float, str, str, dict[str, Any]]] = []
        self._persist_counter = 0
        self._last_publish: dict[str, float] = {}

        self._gpu_provider: GpuProvider | None = gpu_provider
        self._gpu_provider_initialized = False
        self._gpu_caps: GpuCapabilities | None = None
        self._gpu_process: GpuProcessMemory | None = None
        self._gpu_process_last_ts = 0.0
        if gpu_provider is None:
            # Reuse the existing monitor's GpuReader through the NVIDIA provider;
            # the provider is initialized lazily on the sampling thread.
            gpu_reader = getattr(getattr(system_monitor, "sampler", None), "gpu", None)
            if gpu_reader is not None:
                self._gpu_provider = NvidiaGpuProvider(
                    reader=gpu_reader, enabled=bool(getattr(gpu_reader, "enabled", True))
                )
            else:
                self._gpu_provider = UnavailableGpuProvider("No GPU telemetry reader available")

        if attach and system_monitor is not None and hasattr(system_monitor, "sample_ready"):
            try:
                system_monitor.sample_ready.connect(
                    self._on_system_sample, Qt.ConnectionType.DirectConnection
                )
            except Exception as exc:
                log.debug("Could not attach resource monitor to system monitor: %s", exc)

    # ================================================================== configuration

    @property
    def gpu_capabilities(self) -> GpuCapabilities:
        with self._lock:
            if self._gpu_caps is not None:
                return self._gpu_caps
            return GpuCapabilities(
                available=False,
                provider=getattr(self._gpu_provider, "provider_name", ""),
                vendor=getattr(self._gpu_provider, "vendor", ""),
                reason="GPU capabilities are being detected.",
            )

    def set_instance_provider(self, provider: Callable[[], list[Any]]) -> None:
        self._instance_provider = provider

    def set_budgets_provider(
        self, provider: Callable[[], dict[str, InstanceBudget] | list[InstanceBudget]]
    ) -> None:
        self._budgets_provider = provider

    def set_activity_provider(self, provider: Callable[[], dict[str, Any]] | None) -> None:
        self._activity_provider = provider

    def _active_by_instance(self) -> dict[str, int]:
        provider = self._activity_provider
        if provider is None:
            return {}
        try:
            data = provider() or {}
        except Exception:
            return {}
        if data.get("unattributed"):
            return {}
        raw = data.get("by_instance")
        if not isinstance(raw, dict):
            return {}
        result: dict[str, int] = {}
        for key, value in raw.items():
            try:
                count = int(value)
            except (TypeError, ValueError):
                continue
            if count > 0:
                result[str(key)] = count
        return result

    def set_gpu_provider(self, provider: GpuProvider) -> None:
        with self._lock:
            self._gpu_provider = provider
            self._gpu_provider_initialized = False
            self._gpu_caps = None
            self._gpu_process = None
            self._gpu_process_last_ts = 0.0

    def update_settings(
        self,
        *,
        monitoring: MonitoringSettings | None = None,
        alert_thresholds: AlertThresholds | None = None,
        persist: bool = True,
    ) -> None:
        with self._lock:
            if monitoring is not None:
                self.settings = monitoring
                self._global_history = deque(
                    list(self._global_history)[-monitoring.history_max_samples:],
                    maxlen=monitoring.history_max_samples,
                )
                for iid, hist in list(self._instance_history.items()):
                    self._instance_history[iid] = deque(
                        list(hist)[-monitoring.per_instance_history_max:],
                        maxlen=monitoring.per_instance_history_max,
                    )
                self._alerts = deque(list(self._alerts)[-monitoring.max_alert_history:], maxlen=monitoring.max_alert_history)
                if persist and self.repo is not None:
                    try:
                        self.repo.save_monitoring_settings(monitoring)
                    except Exception as exc:
                        log.warning("Could not persist monitoring settings: %s", exc)
            if alert_thresholds is not None:
                self.thresholds = alert_thresholds
                self._evaluator.set_thresholds(alert_thresholds)
                if persist and self.repo is not None:
                    try:
                        self.repo.save_alert_thresholds(alert_thresholds)
                    except Exception as exc:
                        log.warning("Could not persist alert thresholds: %s", exc)

    # ================================================================== sampling

    def _ensure_gpu_provider(self) -> GpuCapabilities:
        provider = self._gpu_provider
        if provider is None:
            provider = UnavailableGpuProvider("No GPU provider configured")
            self._gpu_provider = provider
        if not self._gpu_provider_initialized:
            try:
                caps = provider.initialize()
            except Exception as exc:
                log.warning("GPU provider initialization failed: %s", exc)
                caps = GpuCapabilities(
                    available=False,
                    provider=getattr(provider, "provider_name", ""),
                    vendor=getattr(provider, "vendor", ""),
                    reason=f"GPU provider failed: {exc}",
                )
            self._gpu_caps = caps
            self._gpu_provider_initialized = True
        return self._gpu_caps or GpuCapabilities(available=False, reason="GPU capabilities unavailable")

    def _query_gpu_processes(self, now_mono: float) -> GpuProcessMemory:
        provider = self._gpu_provider
        if provider is None:
            return GpuProcessMemory(supported=False, reason="No GPU provider configured")
        interval = max(0.0, float(self.settings.gpu_process_interval_s))
        if self._gpu_process is not None and (now_mono - self._gpu_process_last_ts) < interval:
            return self._gpu_process
        try:
            result = provider.per_process_memory()
        except Exception as exc:
            result = GpuProcessMemory(supported=False, reason=f"GPU process query failed: {exc}")
        self._gpu_process = result
        self._gpu_process_last_ts = now_mono
        return result

    def _provider_power(self) -> float | None:
        provider = self._gpu_provider
        if provider is None:
            return None
        try:
            fn = getattr(provider, "read_power", None)
            if callable(fn):
                value = fn()
            else:
                value = None
            return float(value) if value is not None else None
        except Exception:
            return None

    def _current_budgets(self) -> dict[str, InstanceBudget]:
        if self._budgets_provider is not None:
            try:
                data = self._budgets_provider()
                if isinstance(data, dict):
                    return dict(data)
                return {str(b.instance_id): b for b in data}
            except Exception as exc:
                log.debug("Budget provider failed: %s", exc)
        if self.repo is not None:
            try:
                return {b.instance_id: b for b in self.repo.list_budgets()}
            except Exception:
                pass
        return {}

    def _on_system_sample(self, sample: SystemSample) -> None:
        """Worker-thread callback for every SystemMonitor sample."""
        try:
            self.process_sample(sample)
        except Exception as exc:  # pragma: no cover - monitoring must never break sampling
            log.warning("Resource monitoring sample failed: %s", exc)

    def process_sample(self, sample: SystemSample) -> GlobalResourceSample:
        """Build and publish a fully attributed resource snapshot."""
        ts = float(sample.ts or self._clock())
        caps = self._ensure_gpu_provider()
        cpu_extra = {}
        try:
            cpu_extra = dict(self._cpu_extra_provider() or {})
        except Exception as exc:
            log.debug("CPU extra sensor read failed: %s", exc)
        power = self._provider_power() if caps.available and caps.supports_power else None

        gpu_avail = bool(sample.gpu_available and caps.available) or bool(sample.gpu_available)
        if sample.gpu_available and not caps.available:
            # The base sampler may have its own reading; capabilities remain
            # explicit and availability follows the real sample.
            gpu_avail = True
        vram_available = None
        if sample.vram_used is not None and sample.vram_total:
            vram_available = max(0, int(sample.vram_total) - int(sample.vram_used))

        sources: dict[str, str] = {
            "cpu": SOURCE_MEASURED,
            "ram": SOURCE_MEASURED,
            "cpu_frequency": str(cpu_extra.get("frequency_source") or SOURCE_UNAVAILABLE),
            "cpu_temperature": str(cpu_extra.get("temp_source") or SOURCE_UNAVAILABLE),
            "gpu_utilization": SOURCE_MEASURED if (gpu_avail and sample.gpu_util is not None) else SOURCE_UNAVAILABLE,
            "gpu_temperature": SOURCE_MEASURED if (gpu_avail and sample.gpu_temp is not None) else SOURCE_UNAVAILABLE,
            "gpu_power": SOURCE_MEASURED if power is not None else SOURCE_UNAVAILABLE,
            "vram": SOURCE_MEASURED if (gpu_avail and sample.vram_used is not None) else SOURCE_UNAVAILABLE,
        }

        snap = GlobalResourceSample(
            ts=ts,
            cpu_percent=float(sample.cpu_percent or 0.0),
            cpu_logical_count=int(getattr(self._process_sampler, "_cpu_count", 0) or 0),
            cpu_physical_count=int(psutil.cpu_count(logical=False) or 0),
            cpu_frequency_mhz=cpu_extra.get("frequency_mhz"),
            cpu_frequency_source=str(cpu_extra.get("frequency_source") or SOURCE_UNAVAILABLE),
            cpu_temp_c=cpu_extra.get("temp_c"),
            cpu_temp_source=str(cpu_extra.get("temp_source") or SOURCE_UNAVAILABLE),
            ram_total=int(sample.ram_total or 0),
            ram_available=max(0, int(sample.ram_total or 0) - int(sample.ram_used or 0))
            if sample.ram_total else None,
            ram_used=int(sample.ram_used or 0),
            ram_percent=float(sample.ram_percent or 0.0),
            gpu_available=gpu_avail,
            gpu_util=sample.gpu_util if gpu_avail else None,
            gpu_temp=sample.gpu_temp if gpu_avail else None,
            gpu_power_w=power,
            vram_used=sample.vram_used if gpu_avail else None,
            vram_total=sample.vram_total if gpu_avail else None,
            vram_available=vram_available if gpu_avail else None,
            vram_percent=sample.vram_percent if gpu_avail else None,
            gpu_name=(caps.device_names[0] if caps.device_names else ""),
            gpu_vendor=caps.vendor,
            gpu_backend=caps.backend or str(getattr(getattr(self.system_monitor, "sampler", None), "gpu", None) and getattr(getattr(getattr(self.system_monitor, "sampler", None), "gpu", None), "info", None) and getattr(getattr(getattr(self.system_monitor, "sampler", None), "gpu", None).info, "backend", "") or ""),
            gpu_provider=caps.provider,
            gpu_reason=(caps.reason or sample.gpu_reason or ""),
            gpu_capabilities=caps.to_dict(),
            sources=sources,
            active_requests=int(sample.active_requests or 0),
            gen_tps=sample.gen_tps,
        )
        # Prefer the real sampler GPU name/backend if provider metadata is sparse.
        if not snap.gpu_name or not snap.gpu_backend:
            gpu_info = getattr(getattr(self.system_monitor, "sampler", None), "gpu", None)
            info = getattr(gpu_info, "info", None)
            if info is not None:
                snap.gpu_name = snap.gpu_name or str(getattr(info, "name", "") or "")
                snap.gpu_backend = snap.gpu_backend or str(getattr(info, "backend", "") or "")

        now_mono = time.monotonic()
        gpu_process = self._query_gpu_processes(now_mono) if gpu_avail else GpuProcessMemory(
            supported=False, reason="GPU telemetry is unavailable"
        )
        snap.gpu_process_support = bool(gpu_process.supported)
        snap.gpu_process_method = gpu_process.method
        snap.gpu_process_reason = gpu_process.reason

        budgets = self._current_budgets()
        records: list[Any] = []
        if self._instance_provider is not None:
            try:
                records = list(self._instance_provider() or [])
            except Exception as exc:
                log.debug("Instance provider failed: %s", exc)
                records = []

        budget_evaluations: dict[str, list[BudgetEvaluation]] = {}
        active_by_instance = self._active_by_instance()
        for record in records:
            iid = str(getattr(record, "instance_id", "") or "")
            if not iid:
                continue
            inst = self._sample_instance(
                record, ts=ts, caps=caps, gpu_process=gpu_process, gpu_available=gpu_avail
            )
            if iid in active_by_instance:
                inst.active_requests = max(int(inst.active_requests or 0), active_by_instance[iid])
            budget = budgets.get(iid)
            if budget is not None and budget.has_limits:
                spec = getattr(record, "spec", None)
                evaluations = BudgetEvaluator.evaluate(
                    budget,
                    context_size=(
                        getattr(record, "effective_context_size", None)
                        or getattr(spec, "context_size", None)
                    ),
                    cpu_threads=getattr(spec, "threads", None),
                    gpu_layers=getattr(spec, "gpu_layers", None),
                    measured_ram_bytes=inst.ram_working_set_bytes,
                    measured_vram_bytes=inst.gpu_memory_bytes,
                    available_system_ram_bytes=snap.ram_available,
                )
                budget_evaluations[iid] = evaluations
                inst.budget_evaluations = [item.to_dict() for item in evaluations]
            snap.instances[iid] = inst

        # ---- history, alerts, persistence ---------------------------------
        new_alerts: list[Alert] = []
        with self._lock:
            self._latest = snap
            self._global_history.append(snap)
            for iid, inst in snap.instances.items():
                hist = self._instance_history.get(iid)
                if hist is None:
                    hist = deque(maxlen=self.settings.per_instance_history_max)
                    self._instance_history[iid] = hist
                hist.append(inst)
            # Drop histories for instances that no longer exist.
            existing = set(snap.instances)
            for stale in [iid for iid in self._instance_history if iid not in existing]:
                if len(self._instance_history) > 64:
                    self._instance_history.pop(stale, None)
            if self.settings.persist_history:
                self._persist_buffer.append((ts, "global", "", snap.to_dict(include_instances=False)))
                for iid, inst in snap.instances.items():
                    self._persist_buffer.append((ts, "instance", iid, inst.to_dict()))
        try:
            new_alerts = self._evaluator.evaluate(
                snap, budgets=budgets, budget_evaluations=budget_evaluations, now=ts
            )
        except Exception as exc:  # pragma: no cover
            log.debug("Alert evaluation failed: %s", exc)
        for alert in new_alerts:
            self._store_alert(alert)

        self._persist_counter += 1
        if self._persist_buffer and (
            len(self._persist_buffer) >= 12 or self._persist_counter % 15 == 0
        ):
            self._flush_persist()
        if self._persist_counter % 120 == 0:
            self._prune_persistence()

        try:
            self.snapshot_ready.emit(snap)
        except Exception:
            pass
        return snap

    def _sample_instance(
        self,
        record: Any,
        *,
        ts: float,
        caps: GpuCapabilities,
        gpu_process: GpuProcessMemory,
        gpu_available: bool,
    ) -> InstanceResourceSample:
        iid = str(getattr(record, "instance_id", "") or "")
        spec = getattr(record, "spec", None)
        pid = getattr(record, "pid", None)
        status_obj = getattr(record, "status", "")
        status = getattr(status_obj, "value", status_obj)
        status = str(status or "")
        inst = InstanceResourceSample(
            ts=ts,
            instance_id=iid,
            pid=int(pid) if pid else None,
            status=status,
            model_name=str(getattr(spec, "model_name", "") or ""),
            model_path=str(getattr(spec, "model_path", "") or ""),
            model_id=str(getattr(spec, "model_id", "") or ""),
            active_requests=int(getattr(record, "active_requests", 0) or 0),
            last_activity_at=getattr(record, "last_activity_at", None),
        )
        if pid:
            try:
                tree = self._process_sampler.sample(int(pid))
            except Exception as exc:
                tree = ProcessTreeSample(pid=int(pid), alive=False, error=f"Process inspection failed: {exc}")
            inst.alive = bool(tree.alive)
            inst.child_pids = list(tree.child_pids)
            inst.cpu_percent = tree.cpu_percent
            inst.cpu_percent_raw = tree.cpu_percent_raw
            inst.cpu_source = tree.cpu_source if tree.alive else SOURCE_UNAVAILABLE
            inst.ram_working_set_bytes = tree.ram_working_set_bytes if tree.alive else None
            inst.ram_working_set_source = tree.ram_working_set_source if tree.alive else SOURCE_UNAVAILABLE
            inst.ram_private_bytes = tree.ram_private_bytes if tree.alive else None
            inst.ram_private_source = tree.ram_private_source if tree.alive else SOURCE_UNAVAILABLE
            inst.error = tree.error
        else:
            inst.alive = False
            inst.error = "" if status not in ("starting",) else "Process has not been assigned a PID yet."

        # GPU per-process attribute: only from driver process-level queries.
        device = str(getattr(record, "gpu_device", "") or "")
        if not device and caps.available and caps.device_names:
            device = caps.device_names[0]
        inst.gpu_device = device
        if not gpu_available:
            inst.gpu_memory_source = SOURCE_UNAVAILABLE
            inst.gpu_memory_note = caps.reason or "GPU telemetry unavailable"
        elif not gpu_process.supported:
            inst.gpu_memory_source = SOURCE_UNAVAILABLE
            inst.gpu_memory_note = gpu_process.reason or "Per-process GPU memory is not supported by this driver/provider."
        elif not inst.alive or inst.pid is None:
            inst.gpu_memory_source = SOURCE_UNAVAILABLE
            inst.gpu_memory_note = "No live process to attribute GPU memory to."
        else:
            pids = [inst.pid, *inst.child_pids]
            exported = gpu_process.bytes_for(pids)
            if exported is None:
                inst.gpu_memory_source = SOURCE_UNAVAILABLE
                inst.gpu_memory_note = gpu_process.reason
            else:
                inst.gpu_memory_bytes = int(exported)
                inst.gpu_memory_source = SOURCE_ATTRIBUTED
                inst.gpu_memory_note = (
                    f"{gpu_process.method or 'driver'} process query (child processes de-duplicated); "
                    "system-wide GPU utilization is not attributable per model."
                )
        return inst

    # ================================================================== alerts

    def _store_alert(self, alert: Alert) -> None:
        if self.repo is not None:
            try:
                payload = alert.to_dict()
                alert.id = self.repo.add_alert(payload)
            except Exception as exc:
                log.warning("Could not persist resource alert: %s", exc)
        with self._lock:
            self._alerts.appendleft(alert)
        try:
            self.alert_raised.emit(alert)
            self.alerts_changed.emit(list(self._alerts))
        except Exception:
            pass

    def publish_alert(self, alert: Alert, *, dedupe: bool = True) -> bool:
        """Publish an alert from outside the sampler (e.g. estimator failure)."""
        key = alert.dedupe_key or f"{alert.kind}:{alert.resource}:{alert.instance_id}"
        now = float(alert.ts or self._clock())
        with self._lock:
            if dedupe:
                last = self._last_publish.get(key)
                if last is not None and (now - last) < self.thresholds.dedupe_cooldown_s:
                    return False
            self._last_publish[key] = now
        alert.dedupe_key = key
        self._store_alert(alert)
        return True

    def raise_estimation_failure(self, instance_id: str, reason: str) -> Alert | None:
        alert = self._evaluator.estimation_failed(instance_id, reason)
        if alert is None:
            return None
        if self.publish_alert(alert):
            return alert
        return None

    def alerts(self) -> list[Alert]:
        with self._lock:
            return list(self._alerts)

    def alert_dicts(self) -> list[dict[str, Any]]:
        return [alert.to_dict() for alert in self.alerts()]

    def acknowledge_alert(self, alert_id: int | None) -> None:
        if alert_id is None:
            return
        if self.repo is not None:
            try:
                self.repo.acknowledge_alert(alert_id)
            except Exception as exc:
                log.debug("Could not acknowledge alert: %s", exc)
        with self._lock:
            for alert in self._alerts:
                if alert.id == alert_id:
                    alert.acknowledged = True
        try:
            self.alerts_changed.emit(self.alerts())
        except Exception:
            pass

    def clear_alerts(self) -> None:
        if self.repo is not None:
            try:
                self.repo.clear_alerts()
            except Exception as exc:
                log.debug("Could not clear persisted alerts: %s", exc)
        with self._lock:
            self._alerts.clear()
            self._last_publish.clear()
        try:
            self.alerts_changed.emit([])
        except Exception:
            pass

    # ================================================================== history / events

    def latest(self) -> GlobalResourceSample | None:
        with self._lock:
            return self._latest

    def samples(self, window_s: float | None = None) -> list[GlobalResourceSample]:
        with self._lock:
            data = list(self._global_history)
        if window_s is not None:
            cutoff = self._clock() - float(window_s)
            data = [s for s in data if s.ts >= cutoff]
        return data

    def instance_samples(self, instance_id: str, window_s: float | None = None) -> list[InstanceResourceSample]:
        with self._lock:
            hist = self._instance_history.get(str(instance_id))
            data = list(hist) if hist is not None else []
        if window_s is not None:
            cutoff = self._clock() - float(window_s)
            data = [s for s in data if s.ts >= cutoff]
        return data

    def latest_instance(self, instance_id: str) -> InstanceResourceSample | None:
        with self._lock:
            latest = self._latest
            if latest is not None and instance_id in latest.instances:
                return latest.instances[instance_id]
            hist = self._instance_history.get(str(instance_id))
            return hist[-1] if hist else None

    def history_summary(self) -> dict[str, Any]:
        """Averages and peaks from the bounded in-memory history."""
        with self._lock:
            global_samples = list(self._global_history)
            instance_latest = {
                iid: list(hist) for iid, hist in self._instance_history.items()
            }
        denominators = len(global_samples)

        def _avg(name: str) -> float | None:
            values = [
                float(value)
                for value in (getattr(s, name) for s in global_samples)
                if value is not None
            ]
            return (sum(values) / len(values)) if values else None

        avg = {
            "cpu_percent": (
                sum(s.cpu_percent for s in global_samples) / denominators if denominators else None
            ),
            "ram_percent": (
                sum(s.ram_percent for s in global_samples) / denominators if denominators else None
            ),
            "vram_percent": _avg("vram_percent"),
            "gpu_util": _avg("gpu_util"),
        }
        peaks: dict[str, Any] = {
            "cpu_percent": max((s.cpu_percent for s in global_samples), default=None),
            "ram_percent": max((s.ram_percent for s in global_samples), default=None),
            "vram_percent": max(
                (s.vram_percent for s in global_samples if s.vram_percent is not None),
                default=None,
            ),
            "gpu_util": max(
                (s.gpu_util for s in global_samples if s.gpu_util is not None), default=None
            ),
            "gpu_temp": max(
                (s.gpu_temp for s in global_samples if s.gpu_temp is not None), default=None
            ),
            "instances": {},
        }
        for iid, hist in instance_latest.items():
            if not hist:
                continue
            peaks["instances"][iid] = {
                "cpu_percent": max(
                    (s.cpu_percent for s in hist if s.cpu_percent is not None), default=None
                ),
                "ram_working_set_bytes": max(
                    (s.ram_working_set_bytes for s in hist if s.ram_working_set_bytes is not None),
                    default=None,
                ),
                "gpu_memory_bytes": max(
                    (s.gpu_memory_bytes for s in hist if s.gpu_memory_bytes is not None),
                    default=None,
                ),
            }
        return {"sample_count": denominators, "averages": avg, "peaks": peaks}

    def record_event(self, kind: str, instance_id: str = "", detail: dict[str, Any] | None = None) -> None:
        ts = self._clock()
        event = {
            "ts": ts,
            "kind": str(kind),
            "instance_id": str(instance_id or ""),
            "detail": dict(detail or {}),
        }
        with self._lock:
            self._events.append(event)
            if self.settings.persist_history:
                self._persist_buffer.append((ts, "event", event["instance_id"], {"kind": event["kind"], **event["detail"]}))
        try:
            self.history_event.emit(event)
        except Exception:
            pass

    def events(self, *, kind: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            data = list(self._events)
        if kind is not None:
            data = [e for e in data if e["kind"] == kind]
        return data[-max(1, int(limit)):]

    # ================================================================== persistence

    def _flush_persist(self) -> None:
        if self.repo is None:
            return
        with self._lock:
            rows = self._persist_buffer
            self._persist_buffer = []
        if not rows:
            return
        try:
            self.repo.append_history(rows)
        except Exception as exc:
            log.warning("Could not persist resource history: %s", exc)

    def _prune_persistence(self) -> None:
        if self.repo is None:
            return
        try:
            self.repo.prune_history(
                self.settings.history_retention_s,
                max_rows=max(self.settings.history_max_samples * 4, 4000),
            )
            self.repo.prune_alerts(self.settings.max_alert_history)
        except Exception as exc:
            log.debug("Could not prune resource history: %s", exc)

    def flush(self) -> None:
        self._flush_persist()

    def close(self) -> None:
        """Flush buffered persistence; the owning SystemMonitor still stops itself."""
        self._flush_persist()
        self._prune_persistence()


__all__ = [
    "Alert",
    "AlertEvaluator",
    "GlobalResourceSample",
    "InstanceResourceSample",
    "ProcessTreeSample",
    "ProcessTreeSampler",
    "ResourceMonitorService",
    "SOURCE_ATTRIBUTED",
    "SOURCE_ESTIMATED",
    "SOURCE_LABELS",
    "SOURCE_MEASURED",
    "SOURCE_UNAVAILABLE",
    "source_label",
]
