"""Central Runtime Orchestrator: the single source of truth for model instances.

Responsibilities:
* own the registry of managed instances (primary + additional instances)
* validate lifecycle transitions and coordinate start/stop/restart/force-stop/unload
* reserve/allocate/verify ports and prevent duplicate launches/claims
* drive process lifecycles through one isolated ServerManager per instance
* keep per-instance logs/health independent and observable
* persist configuration/status through SQLite and safely recover on startup
* clean up all managed processes on shutdown (unless explicitly kept running)
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, Signal

from ..backends.base import BackendAdapter, BackendCapabilities, RuntimeConfig
from ..core.errors import (
    BackendError,
    BackendNotConfiguredError,
    InsufficientResourcesError,
    PortInUseError,
    ServerStartError,
)
from ..data.database import Database
from .adapter import RuntimeAdapter, RuntimeAdapterRegistry
from .budgets import (
    AlertThresholds,
    GlobalResourcePolicy,
    IdleUnloadPolicy,
    InstanceBudget,
    SchedulerPolicy,
)
from .health import HealthMonitor
from .logs import RuntimeLogManager
from .models import InstanceRecord, InstanceSpec
from .persistence import ResourceRepository, RuntimeInstanceRepository
from .ports import PortManager
from .process import ProcessManager, is_pid_alive
from .scheduler import (
    AdmissionDecision,
    IdleUnloadAction,
    QueueEntry,
    ResourceScheduler,
    ResourceState,
)
from .state import (
    ACTIVE_STATUSES,
    InstanceStatus,
    STARTABLE_STATUSES,
    can_transition,
    coerce_status,
    is_active,
    status_tone,
)
from ..services.server import (
    HealthResult,
    ServerFacts,
    ServerManager,
)

log = logging.getLogger(__name__)

PRIMARY_INSTANCE_ID = "primary"
_DISABLED_MANAGER_POLL_S = 86_400.0
_RESTART_DELAY_S = 0.02


def _copy_runtime(runtime: RuntimeConfig) -> RuntimeConfig:
    return dataclasses.replace(runtime)


def _model_id_for(path: str) -> str:
    norm = os.path.normcase(os.path.abspath(os.path.expanduser(path)))
    return "mdl-" + hashlib.sha1(norm.encode("utf-8", "replace")).hexdigest()[:12]


def _looks_like_loading(detail: str) -> bool:
    text = str(detail or "").strip().lower()
    if not text:
        return False
    unreachable = (
        "cannot reach",
        "timed out",
        "connection",
        "refused",
        "no process",
        "not listening",
        "network",
    )
    if any(marker in text for marker in unreachable):
        return False
    loading_markers = ("load", "starting", "503", "not ready", "initializ", "warm")
    return any(marker in text for marker in loading_markers)


class RuntimeOrchestrator(QObject):
    instance_added = Signal(object)
    instance_removed = Signal(str)
    instance_changed = Signal(object)
    status_changed = Signal(str, str)
    health_changed = Signal(str, bool, float, str)
    log_added = Signal(str, object)
    logs_cleared = Signal(str)
    error_occurred = Signal(str, str, str)
    overview_changed = Signal(object)
    admission_changed = Signal(str, object)
    queue_changed = Signal(object)
    resource_policy_changed = Signal(object)
    resource_action = Signal(str, str, str)

    def __init__(
        self,
        db: Database,
        backend: BackendAdapter,
        *,
        primary_server: ServerManager | None = None,
        adapter_registry: RuntimeAdapterRegistry | None = None,
        caps_provider: Callable[[str], BackendCapabilities | None] | None = None,
        probe_health: Callable[[str, float], HealthResult] | None = None,
        probe_info: Callable[[str, float], dict[str, Any]] | None = None,
        popen_factory: Callable[..., subprocess.Popen] | None = None,
        port_manager: PortManager | None = None,
        process_manager: ProcessManager | None = None,
        health_monitor: HealthMonitor | None = None,
        health_interval_s: float = 5.0,
        idle_timeout_s: float = 120.0,
        resource_scheduler: ResourceScheduler | None = None,
        resource_monitor: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.backend = backend
        self.health_interval_s = max(0.05, float(health_interval_s))
        self.idle_timeout_s = float(idle_timeout_s)
        self._caps_provider = caps_provider
        self._probe_health = probe_health
        self._probe_info = probe_info
        self._popen_factory = popen_factory

        self._lock = threading.RLock()
        self._records: dict[str, InstanceRecord] = {}
        self._servers: dict[str, ServerManager] = {}
        self._bound: set[str] = set()
        self._launching: set[str] = set()
        self._restart_pending: set[str] = set()
        self._pending_start: dict[str, tuple[RuntimeConfig | None, BackendCapabilities | None]] = {}
        self._health_busy: set[str] = set()
        self._shutting_down = False
        self._shutdown_done = False

        self._adapters = adapter_registry or RuntimeAdapterRegistry(backend=backend)
        self._ports = port_manager or PortManager()
        self._processes = process_manager or ProcessManager()
        self._health = health_monitor or HealthMonitor()
        self._logs = RuntimeLogManager()
        self.repo = RuntimeInstanceRepository(db)
        self.resource_repo = ResourceRepository(db)
        self._budgets: dict[str, InstanceBudget] = {}
        try:
            for budget in self.resource_repo.list_budgets():
                self._budgets[budget.instance_id] = budget
        except Exception as exc:
            log.debug("Could not load instance budgets: %s", exc)
        self.scheduler = resource_scheduler or ResourceScheduler(repo=self.resource_repo)
        if getattr(self.scheduler, "_state_provider", None) is None:
            self.scheduler.set_state_provider(self._resource_state)
        if getattr(self.scheduler, "_budget_provider", None) is None:
            self.scheduler.set_budget_provider(self._budget_for_scheduler)
        if getattr(self.scheduler, "_spec_provider", None) is None:
            self.scheduler.set_spec_provider(self._spec_for_scheduler)
        self.resource_monitor: Any | None = None
        self._last_resource_snapshot: Any | None = None
        self._activity_provider: Callable[[], dict[str, Any]] | None = None
        self._auto_unloading: set[str] = set()
        self._drain_lock = threading.Lock()
        self._drain_scheduled = False
        self._drain_again = False
        self._last_drain_request = 0.0

        if primary_server is not None:
            self._servers[PRIMARY_INSTANCE_ID] = primary_server
            primary_server.health_interval_s = _DISABLED_MANAGER_POLL_S
            self._bind_manager(PRIMARY_INSTANCE_ID, primary_server)

        self._restore_instances()
        if resource_monitor is not None:
            self.attach_resource_monitor(resource_monitor)
        self._notify_overview()

    # ================================================================== accessors

    @property
    def ports(self) -> PortManager:
        return self._ports

    @property
    def logs_manager(self) -> RuntimeLogManager:
        return self._logs

    @property
    def health_monitor(self) -> HealthMonitor:
        return self._health

    @property
    def primary_id(self) -> str:
        return PRIMARY_INSTANCE_ID

    @property
    def resource_scheduler(self) -> ResourceScheduler:
        return self.scheduler

    # ================================================================== resource scheduler / budgets

    def attach_resource_monitor(self, monitor: Any | None) -> None:
        if self.resource_monitor is monitor:
            return
        previous = self.resource_monitor
        if previous is not None:
            try:
                previous.snapshot_ready.disconnect(self._on_resource_snapshot)
            except Exception:
                pass
        self.resource_monitor = monitor
        if monitor is not None:
            try:
                monitor.snapshot_ready.connect(
                    self._on_resource_snapshot, Qt.ConnectionType.DirectConnection
                )
            except Exception as exc:
                log.debug("Could not connect resource monitor: %s", exc)
            try:
                latest = monitor.latest()
                if latest is not None:
                    self._last_resource_snapshot = latest
            except Exception:
                pass

    def set_activity_provider(self, provider: Callable[[], dict[str, Any]] | None) -> None:
        self._activity_provider = provider

    def _on_resource_snapshot(self, snapshot: Any) -> None:
        self._last_resource_snapshot = snapshot
        try:
            if self.scheduler is not None and self.scheduler.queue_size() > 0:
                now = time.monotonic()
                if now - self._last_drain_request >= 0.5:
                    self._last_drain_request = now
                    self._schedule_queue_drain()
        except Exception:
            pass

    def _resource_state(self) -> ResourceState:
        snapshot = self._last_resource_snapshot
        if snapshot is None and self.resource_monitor is not None:
            try:
                snapshot = self.resource_monitor.latest()
            except Exception:
                snapshot = None
        with self._lock:
            active = sum(
                1
                for record in self._records.values()
                if record.status_enum in ACTIVE_STATUSES
            )
        if snapshot is not None:
            state = ResourceState.from_snapshot(snapshot, active_instances=active)
            if state.ram_available_bytes is None or state.ram_total_bytes is None:
                try:
                    import psutil

                    vm = psutil.virtual_memory()
                    state.ram_total_bytes = state.ram_total_bytes or int(vm.total)
                    state.ram_available_bytes = (
                        state.ram_available_bytes
                        if state.ram_available_bytes is not None
                        else int(vm.available)
                    )
                except Exception:
                    pass
            return state
        state = ResourceState(ts=time.time(), active_instances=active)
        try:
            import psutil

            vm = psutil.virtual_memory()
            state.ram_total_bytes = int(vm.total)
            state.ram_available_bytes = int(vm.available)
        except Exception:
            pass
        return state

    def _budget_for_scheduler(self, instance_id: str) -> InstanceBudget | None:
        with self._lock:
            budget = self._budgets.get(instance_id)
            if budget is not None:
                return budget
        try:
            return self.resource_repo.get_budget(instance_id)
        except Exception:
            return None

    def _spec_for_scheduler(self, instance_id: str) -> InstanceSpec | None:
        with self._lock:
            record = self._records.get(instance_id)
            return record.spec.copy() if record is not None else None

    def _record_resource_event(
        self, kind: str, instance_id: str = "", detail: dict[str, Any] | None = None
    ) -> None:
        monitor = self.resource_monitor
        if monitor is None:
            return
        fn = getattr(monitor, "record_event", None)
        if callable(fn):
            try:
                fn(kind, instance_id, detail or {})
            except Exception:
                pass

    def _emit_admission(self, instance_id: str, decision: AdmissionDecision | None) -> None:
        if decision is None:
            return
        try:
            self.admission_changed.emit(instance_id, decision.to_dict())
        except Exception:
            pass

    def _emit_queue_changed(self) -> None:
        try:
            self.queue_changed.emit(self.queue_state())
        except Exception:
            pass

    def _emit_policy_changed(self) -> None:
        try:
            self.resource_policy_changed.emit(self.scheduler.status_summary())
        except Exception:
            pass

    def budgets(self) -> list[InstanceBudget]:
        with self._lock:
            items = list(self._budgets.values())
        existing = {r.instance_id for r in self.instances()}
        items = [b for b in items if b.instance_id in existing]
        return sorted(items, key=lambda b: b.instance_id)

    def get_budget(self, instance_id: str) -> InstanceBudget:
        with self._lock:
            budget = self._budgets.get(instance_id)
            if budget is not None:
                return budget
        try:
            stored = self.resource_repo.get_budget(instance_id)
        except Exception:
            stored = None
        return stored or InstanceBudget(instance_id=instance_id)

    def set_budget(
        self,
        instance_id: str,
        budget: InstanceBudget | None = None,
        **changes: Any,
    ) -> InstanceBudget:
        with self._lock:
            if instance_id not in self._records:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            if budget is not None:
                data = budget.to_dict()
                data["instance_id"] = instance_id
                candidate = InstanceBudget.from_dict(data)
            else:
                data = (self._budgets.get(instance_id) or InstanceBudget(instance_id=instance_id)).to_dict()
                known = set(InstanceBudget.__dataclass_fields__)
                unknown = set(changes) - known
                if unknown:
                    raise TypeError(f"Unknown budget fields: {', '.join(sorted(unknown))}")
                data.update(changes)
                data["instance_id"] = instance_id
                candidate = InstanceBudget.from_dict(data)
            self._budgets[instance_id] = candidate
        try:
            self.resource_repo.save_budget(candidate)
        except Exception as exc:
            log.warning("Could not persist budget for %s: %s", instance_id, exc)
        self._emit_policy_changed()
        return candidate

    def delete_budget(self, instance_id: str) -> None:
        with self._lock:
            self._budgets.pop(instance_id, None)
        try:
            self.resource_repo.delete_budget(instance_id)
        except Exception:
            pass
        self._emit_policy_changed()

    def global_policy(self) -> GlobalResourcePolicy:
        return self.scheduler.policy

    def set_global_policy(
        self, policy: GlobalResourcePolicy | dict[str, Any] | None = None, **changes: Any
    ) -> GlobalResourcePolicy:
        if policy is None:
            data = self.scheduler.policy.to_dict()
            data.update(changes)
            candidate = GlobalResourcePolicy.from_dict(data)
        elif isinstance(policy, dict):
            data = policy
            candidate = GlobalResourcePolicy.from_dict(data)
        else:
            candidate = policy
        self.scheduler.set_policy(candidate)
        self._emit_policy_changed()
        return candidate

    def scheduler_policy(self) -> SchedulerPolicy:
        return self.scheduler.scheduler_policy

    def set_scheduler_policy(
        self, policy: SchedulerPolicy | dict[str, Any] | None = None, **changes: Any
    ) -> SchedulerPolicy:
        if policy is None:
            data = self.scheduler.scheduler_policy.to_dict()
            data.update(changes)
            candidate = SchedulerPolicy.from_dict(data)
        elif isinstance(policy, dict):
            candidate = SchedulerPolicy.from_dict(policy)
        else:
            candidate = policy
        self.scheduler.set_scheduler_policy(candidate)
        self._emit_policy_changed()
        return candidate

    def idle_unload_policy(self) -> IdleUnloadPolicy:
        return self.scheduler.idle_policy

    def set_idle_unload_policy(
        self, policy: IdleUnloadPolicy | dict[str, Any] | None = None, **changes: Any
    ) -> IdleUnloadPolicy:
        if policy is None:
            data = self.scheduler.idle_policy.to_dict()
            data.update(changes)
            candidate = IdleUnloadPolicy.from_dict(data)
        elif isinstance(policy, dict):
            candidate = IdleUnloadPolicy.from_dict(policy)
        else:
            candidate = policy
        self.scheduler.set_idle_policy(candidate)
        self._emit_policy_changed()
        return candidate

    def prelaunch_report(
        self, instance_id: str, runtime_override: RuntimeConfig | None = None
    ) -> Any:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            spec = record.spec.copy()
        return self.scheduler.estimate(
            instance_id,
            spec,
            runtime_override=runtime_override,
            state=self._resource_state(),
        )

    def last_admission(self, instance_id: str) -> AdmissionDecision | None:
        return self.scheduler.last_decision(instance_id)

    def queue_state(self) -> list[dict[str, Any]]:
        return self.scheduler.queue_summaries()

    def cancel_queued(self, instance_id: str) -> bool:
        with self._lock:
            record = self._records.get(instance_id)
            if record is not None and record.status_enum == InstanceStatus.QUEUED:
                self.stop_instance(instance_id)
                return True
        return self.scheduler.cancel(instance_id)

    def reevaluate_queue(self) -> None:
        if self.scheduler.queue_size() <= 0:
            return
        self._schedule_queue_drain()

    def available_backends(self, *, managed_only: bool = False) -> list[dict[str, Any]]:
        """Describe registered runtime adapters (for configuration UIs/tests)."""
        result: list[dict[str, Any]] = []
        for adapter in self._adapters.available(managed_only=managed_only):
            result.append(
                {
                    "backend_id": adapter.backend_id,
                    "display_name": adapter.display_name,
                    "description": adapter.description,
                    "supports_process_management": bool(adapter.supports_process_management),
                }
            )
        return result

    def _record(self, instance_id: str) -> InstanceRecord | None:
        with self._lock:
            return self._records.get(instance_id)

    def instance(self, instance_id: str) -> InstanceRecord | None:
        with self._lock:
            record = self._records.get(instance_id)
            return record.snapshot() if record is not None else None

    def instances(self) -> list[InstanceRecord]:
        with self._lock:
            records = [record.snapshot() for record in self._records.values()]
        return sorted(
            records,
            key=lambda r: (0 if r.is_primary else 1, r.created_at, r.instance_id),
        )

    def primary_instance(self) -> InstanceRecord | None:
        return self.instance(PRIMARY_INSTANCE_ID)

    def overview(self) -> dict[str, int]:
        with self._lock:
            statuses = [record.status_enum for record in self._records.values()]
        counts = {status.value: 0 for status in InstanceStatus}
        for status in statuses:
            counts[status.value] = counts.get(status.value, 0) + 1
        loading = counts.get("starting", 0) + counts.get("loading", 0)
        active = sum(
            counts.get(name, 0)
            for name in ("starting", "loading", "ready", "running", "idle", "stopping")
        )
        return {
            "total": len(statuses),
            "running": counts.get("running", 0),
            "ready": counts.get("ready", 0),
            "loading": loading,
            "idle": counts.get("idle", 0),
            "queued": counts.get("queued", 0),
            "failed": counts.get("failed", 0),
            "stopped": counts.get("stopped", 0),
            "unknown": counts.get("unknown", 0),
            "stopping": counts.get("stopping", 0),
            "active": active,
        }

    def is_restart_pending(self, instance_id: str) -> bool:
        with self._lock:
            return instance_id in self._restart_pending

    # ================================================================== logs/health

    def logs(self, instance_id: str, *, limit: int | None = None) -> list[dict[str, Any]]:
        return self._logs.logs(instance_id, limit=limit)

    def log_counts(self, instance_id: str) -> tuple[int, int]:
        return self._logs.counts(instance_id)

    def log_ref(self, instance_id: str) -> str:
        return f"runtime:{instance_id}"

    def clear_logs(self, instance_id: str) -> None:
        with self._lock:
            manager = self._servers.get(instance_id)
            exists = instance_id in self._records
        if not exists:
            return
        if manager is not None:
            manager.clear_logs()
            return
        self._logs.clear(instance_id)
        self.logs_cleared.emit(instance_id)

    def export_logs(self, instance_id: str, *, limit: int | None = None) -> str:
        return self._logs.export_text(instance_id, limit=limit)

    def check_health(
        self,
        instance_id: str,
        callback: Callable[[HealthResult], None] | None = None,
    ) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            manager = self._servers.get(instance_id)
            live = record is not None and record.status_enum in (
                InstanceStatus.STARTING,
                InstanceStatus.LOADING,
                InstanceStatus.READY,
                InstanceStatus.RUNNING,
                InstanceStatus.IDLE,
            )
        if not live or manager is None or manager.state != "running":
            result = HealthResult(False, "Server is not running")
            if callback is not None:
                callback(result)
            return
        manager.check_health(callback)

    def set_health_interval(self, interval_s: float, instance_id: str | None = None) -> None:
        value = max(0.05, float(interval_s))
        if instance_id is None:
            self.health_interval_s = value
            for iid in self._health.registered_ids():
                self._health.set_interval(iid, value)
        else:
            self._health.set_interval(instance_id, value)

    def note_activity(self, instance_id: str) -> None:
        """Record inference/API activity: resets idle state and moves IDLE -> RUNNING."""
        transition = False
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            record.last_activity_at = time.time()
            if record.status_enum == InstanceStatus.IDLE:
                transition = True
                snapshot = record.snapshot()
            else:
                snapshot = None
        if transition:
            self._transition(instance_id, InstanceStatus.RUNNING, reason="Inference activity")
        elif snapshot is not None:
            self.instance_changed.emit(snapshot)

    def sweep_idle(self) -> None:
        if self.idle_timeout_s <= 0:
            return
        with self._lock:
            ids = list(self._records.keys())
        for iid in ids:
            self._idle_tick(iid)

    # ================================================================== restore / recovery

    def _restore_instances(self) -> None:
        try:
            restored = self.repo.list_all()
        except Exception as exc:
            log.warning("Could not restore runtime instances: %s", exc)
            return
        for record in restored:
            iid = record.instance_id
            if not iid:
                continue
            if iid == PRIMARY_INSTANCE_ID:
                record.is_primary = True
            record.health_ok = None
            record.health_checked_at = 0.0
            record.health_latency_ms = None
            record.active_requests = 0
            record.owned_process = False
            previous = record.status_enum
            note = ""

            if previous in ACTIVE_STATUSES or previous == InstanceStatus.UNKNOWN:
                pid = record.pid
                verified = False
                reason = ""
                if pid:
                    verified, reason = self._processes.verify_ownership(
                        pid,
                        record.spec.executable,
                        record.spec.model_path,
                        started_at=record.started_at,
                    )
                if verified:
                    record.status = InstanceStatus.UNKNOWN
                    record.owned_process = True
                    record.status_detail = (
                        f"Process from a previous session is still running "
                        f"(PID {pid} verified and owned). Stop or restart this instance."
                    )
                    record.last_error = ""
                    note = (
                        f"Recovered instance {iid}: previous process PID {pid} is still "
                        "running and verified as owned; state is UNKNOWN until stopped."
                    )
                else:
                    record.status = InstanceStatus.STOPPED
                    record.pid = None
                    record.status_detail = (
                        "The previous session ended while this instance was active. "
                        "The saved process state was not reused."
                    )
                    record.last_error = ""
                    note = (
                        f"Recovered instance {iid} as STOPPED: saved PID {pid} could not be "
                        f"verified ({reason}). No process was touched."
                    )
            elif previous == InstanceStatus.QUEUED:
                record.status = InstanceStatus.STOPPED
                record.pid = None
                record.status_detail = "Launch queue was cleared when the application restarted."
                record.last_error = ""
            elif previous == InstanceStatus.STOPPED:
                record.pid = None
                record.status_detail = record.status_detail or ""
            else:
                # FAILED is preserved with its error message; no process is adopted.
                record.pid = None

            record.runtime = None
            if record.spec.model_path:
                try:
                    record.runtime = record.spec.runtime_config()
                except Exception:
                    record.runtime = None
            self._records[iid] = record
            self._logs.register(iid)
            if note:
                self._logs.append(iid, "warning", "recovery", note)
            try:
                self.repo.save(record)
            except Exception as exc:
                log.warning("Could not persist recovered instance %s: %s", iid, exc)

    # ================================================================== manager binding

    def _new_manager(self) -> ServerManager:
        kwargs: dict[str, Any] = {}
        if self._probe_health is not None:
            kwargs["probe_health"] = self._probe_health
        if self._probe_info is not None:
            kwargs["probe_info"] = self._probe_info
        if self._popen_factory is not None:
            kwargs["popen_factory"] = self._popen_factory
        manager = ServerManager(self.backend, parent=self, **kwargs)
        manager.health_interval_s = _DISABLED_MANAGER_POLL_S
        return manager

    def _server_for(self, instance_id: str) -> ServerManager:
        with self._lock:
            manager = self._servers.get(instance_id)
            if manager is not None:
                return manager
            manager = self._new_manager()
            self._servers[instance_id] = manager
            self._bind_manager(instance_id, manager)
            return manager

    def _bind_manager(self, instance_id: str, manager: ServerManager) -> None:
        with self._lock:
            if instance_id in self._bound:
                return
            self._bound.add(instance_id)
        manager.state_changed.connect(
            lambda state, iid=instance_id: self._on_manager_state(iid, state),
            Qt.ConnectionType.DirectConnection,
        )
        manager.facts_changed.connect(
            lambda facts, iid=instance_id: self._on_manager_facts(iid, facts),
            Qt.ConnectionType.DirectConnection,
        )
        manager.started.connect(
            lambda facts, iid=instance_id: self._on_manager_started(iid, facts),
            Qt.ConnectionType.DirectConnection,
        )
        manager.failed.connect(
            lambda message, detail, iid=instance_id: self._on_manager_failed(iid, message, detail),
            Qt.ConnectionType.DirectConnection,
        )
        manager.health_changed.connect(
            lambda ok, latency, detail, iid=instance_id: self._on_manager_health(
                iid, bool(ok), float(latency), str(detail)
            ),
            Qt.ConnectionType.DirectConnection,
        )
        manager.log_added.connect(
            lambda entry, iid=instance_id: self._on_manager_log(iid, entry),
            Qt.ConnectionType.DirectConnection,
        )
        manager.logs_cleared.connect(
            lambda iid=instance_id: self._on_manager_logs_cleared(iid),
            Qt.ConnectionType.DirectConnection,
        )

    # ================================================================== manager events

    def _on_manager_state(self, instance_id: str, state: str) -> None:
        if state == "starting":
            with self._lock:
                record = self._records.get(instance_id)
                if record is not None and not can_transition(record.status_enum, InstanceStatus.STARTING):
                    return
            self._transition(instance_id, InstanceStatus.STARTING, reason="Process launch requested")
        elif state == "running":
            with self._lock:
                record = self._records.get(instance_id)
                status = record.status_enum if record is not None else None
            if status in (InstanceStatus.STARTING, InstanceStatus.LOADING):
                self._transition(instance_id, InstanceStatus.READY, reason="Health endpoint is ready")
        elif state == "stopping":
            with self._lock:
                record = self._records.get(instance_id)
                if record is None:
                    return
                status = record.status_enum
            if status in (InstanceStatus.STARTING, InstanceStatus.LOADING, InstanceStatus.READY,
                          InstanceStatus.RUNNING, InstanceStatus.IDLE, InstanceStatus.UNKNOWN):
                self._transition(instance_id, InstanceStatus.STOPPING, reason="Stop requested")
        elif state == "stopped":
            self._handle_manager_stopped(instance_id)
        elif state == "error":
            self._handle_manager_error_state(instance_id)

    def _on_manager_facts(self, instance_id: str, facts: ServerFacts) -> None:
        snapshot: InstanceRecord | None = None
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            self._apply_facts(record, facts)
            snapshot = record.snapshot()
        self.instance_changed.emit(snapshot)

    def _apply_facts(self, record: InstanceRecord, facts: ServerFacts) -> None:
        if facts.runtime is not None:
            record.runtime = _copy_runtime(facts.runtime)
        if facts.pid is not None:
            record.pid = int(facts.pid)
            record.owned_process = True
        if facts.started_at is not None:
            record.started_at = float(facts.started_at)
            if record.last_activity_at is None:
                record.last_activity_at = float(facts.started_at)
        if facts.backend_version:
            record.backend_version = facts.backend_version
        if facts.server_model_id:
            record.server_model_id = facts.server_model_id
        if facts.server_n_ctx is not None:
            record.server_n_ctx = int(facts.server_n_ctx)
        if facts.server_slots is not None:
            record.server_slots = int(facts.server_slots)
        if facts.gpu_backend:
            record.gpu_backend = facts.gpu_backend
        if facts.gpu_device:
            record.gpu_device = facts.gpu_device
        if facts.gpu_layers is not None:
            record.gpu_layers = facts.gpu_layers
        if facts.gpu_total_layers is not None:
            record.gpu_total_layers = facts.gpu_total_layers
        if facts.gpu_confirmed:
            record.gpu_confirmed = True
        if facts.listening_url:
            record.listening_url = facts.listening_url
        if facts.exit_code is not None:
            record.exit_code = facts.exit_code
        if facts.start_warnings:
            record.startup_warnings = [str(item) for item in facts.start_warnings]
        record.expose_warning = bool(facts.expose_warning)
        if facts.health_ok is not None:
            record.health_ok = bool(facts.health_ok)
            record.health_detail = facts.health_detail
            if facts.health_checked_at:
                record.health_checked_at = float(facts.health_checked_at)
            if facts.health_latency_ms is not None:
                record.health_latency_ms = float(facts.health_latency_ms)
        if facts.last_error:
            record.last_error = facts.last_error

    def _on_manager_started(self, instance_id: str, facts: ServerFacts) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            self._apply_facts(record, facts)
            if record.pid is None and facts.pid is not None:
                record.pid = int(facts.pid)
            record.owned_process = True
            now = time.time()
            if not record.started_at:
                record.started_at = float(facts.started_at or now)
            record.last_activity_at = now
            record.health_ok = True
            record.health_detail = "ok"
            record.health_checked_at = now
            record.health_latency_ms = facts.health_latency_ms
            record.last_error = ""
            record.status_detail = ""
            record.exit_code = None
            record.active_requests = 0
            status = record.status_enum

        if status in (InstanceStatus.STARTING, InstanceStatus.LOADING):
            self._transition(instance_id, InstanceStatus.READY, reason="Health endpoint confirmed readiness")
            status = InstanceStatus.READY
        if status in (InstanceStatus.READY, InstanceStatus.RUNNING):
            self._transition(instance_id, InstanceStatus.RUNNING, reason="Ready to serve inference requests")
        self._persist(instance_id)
        self._health.register(
            instance_id,
            self.health_interval_s,
            self._health_tick,
            idle=self._idle_tick,
        )
        with self._lock:
            record = self._records.get(instance_id)
            snapshot = record.snapshot() if record is not None else None
            started_detail = {
                "pid": record.pid,
                "endpoint": record.api_endpoint,
                "started_at": record.started_at,
                "model_name": record.spec.model_name,
                "model_path": record.spec.model_path,
            } if record is not None else {}
        self._record_resource_event("instance_started", instance_id, started_detail)
        if snapshot is not None:
            self.instance_changed.emit(snapshot)
            self._notify_overview()

    def _on_manager_health(self, instance_id: str, ok: bool, latency: float, detail: str) -> None:
        transition_loading = False
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            record.health_ok = bool(ok)
            record.health_detail = str(detail or "")
            record.health_latency_ms = float(latency or 0.0)
            record.health_checked_at = time.time()
            status = record.status_enum
            if (
                not ok
                and status == InstanceStatus.STARTING
                and _looks_like_loading(detail)
            ):
                transition_loading = True
        if transition_loading:
            self._transition(
                instance_id,
                InstanceStatus.LOADING,
                reason="Backend health endpoint reports the model is loading",
            )
        self.health_changed.emit(instance_id, bool(ok), float(latency or 0.0), str(detail or ""))
        with self._lock:
            record = self._records.get(instance_id)
            snapshot = record.snapshot() if record is not None else None
        if snapshot is not None:
            self.instance_changed.emit(snapshot)

    def _handle_manager_error_state(self, instance_id: str) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            status = record.status_enum
            port = int(record.spec.port or 0)
        self._health.unregister(instance_id)
        if port:
            self._ports.release(port, instance_id)
        if status in (
            InstanceStatus.STARTING,
            InstanceStatus.LOADING,
            InstanceStatus.READY,
            InstanceStatus.RUNNING,
            InstanceStatus.IDLE,
            InstanceStatus.STOPPING,
        ):
            self._transition(instance_id, InstanceStatus.FAILED, reason="Process reported an error")
        self._record_resource_event(
            "instance_failed",
            instance_id,
            {"reason": "Process reported an error", "previous_status": status.value},
        )
        self._schedule_queue_drain()

    def _on_manager_failed(self, instance_id: str, message: str, detail: str) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            record.last_error = str(message or "Runtime instance failed.") + (
                "\n" + str(detail) if detail else ""
            )
            record.pid = None
            record.owned_process = False
            record.active_requests = 0
            status = record.status_enum
            port = int(record.spec.port or 0)
            self._launching.discard(instance_id)
        self._health.unregister(instance_id)
        if port:
            self._ports.release(port, instance_id)
        if status != InstanceStatus.FAILED:
            if can_transition(status, InstanceStatus.FAILED):
                self._transition(instance_id, InstanceStatus.FAILED, reason="Runtime instance failed")
            else:
                with self._lock:
                    record = self._records.get(instance_id)
                    if record is not None:
                        record.status = InstanceStatus.FAILED
                        snapshot = record.snapshot()
                    else:
                        snapshot = None
                if snapshot is not None:
                    self._persist(instance_id)
                    self.status_changed.emit(instance_id, InstanceStatus.FAILED.value)
                    self.instance_changed.emit(snapshot)
                    self._notify_overview()
        self._persist(instance_id)
        self._record_resource_event(
            "instance_failed",
            instance_id,
            {"message": str(message or ""), "detail": str(detail or ""), "previous_status": status.value},
        )
        self.error_occurred.emit(instance_id, str(message or ""), str(detail or ""))
        with self._lock:
            record = self._records.get(instance_id)
            snapshot = record.snapshot() if record is not None else None
        if snapshot is not None:
            self.instance_changed.emit(snapshot)
        self._schedule_queue_drain()

    def _handle_manager_stopped(self, instance_id: str) -> None:
        restart_info: tuple[RuntimeConfig | None, BackendCapabilities | None] | None = None
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            status = record.status_enum
            port = int(record.spec.port or 0)
            record.pid = None
            record.owned_process = False
            record.active_requests = 0
            record.health_ok = None
            record.health_detail = ""
            record.health_checked_at = 0.0
            record.health_latency_ms = None
            self._launching.discard(instance_id)
        self._health.unregister(instance_id)
        if port:
            self._ports.release(port, instance_id)
        if status != InstanceStatus.STOPPED:
            if can_transition(status, InstanceStatus.STOPPED):
                self._transition(instance_id, InstanceStatus.STOPPED, reason="Process stopped")
            else:
                with self._lock:
                    record = self._records.get(instance_id)
                    if record is not None:
                        record.status = InstanceStatus.STOPPED
                        snapshot = record.snapshot()
                    else:
                        snapshot = None
                if snapshot is not None:
                    self._persist(instance_id)
                    self.status_changed.emit(instance_id, InstanceStatus.STOPPED.value)
                    self.instance_changed.emit(snapshot)
                    self._notify_overview()
        self._persist(instance_id)
        with self._lock:
            if instance_id in self._restart_pending and not self._shutting_down:
                # Keep the restart marker set until the delayed start actually
                # runs so rapid clicks on Start/Restart cannot slip into the gap.
                restart_info = self._pending_start.pop(instance_id, (None, None))
            else:
                self._pending_start.pop(instance_id, None)
        if restart_info is not None:
            runtime_override, caps = restart_info
            thread = threading.Thread(
                target=self._delayed_restart,
                args=(instance_id, runtime_override, caps),
                name=f"runtime-restart-{instance_id}",
                daemon=True,
            )
            thread.start()
        # Context event: distinguish a requested stop from an unexpected process
        # exit (crash / external termination) for history and diagnostics.
        with self._lock:
            shutting_down = self._shutting_down
            record = self._records.get(instance_id)
            exit_code = record.exit_code if record is not None else None
        if shutting_down:
            kind = "instance_stopped_on_shutdown"
        elif status == InstanceStatus.STOPPING:
            kind = "instance_stopped"
        elif status in (
            InstanceStatus.STARTING,
            InstanceStatus.LOADING,
            InstanceStatus.READY,
            InstanceStatus.RUNNING,
            InstanceStatus.IDLE,
            InstanceStatus.FAILED,
        ):
            kind = "unexpected_termination"
        else:
            kind = "instance_stopped"
        self._record_resource_event(
            kind,
            instance_id,
            {"previous_status": status.value, "exit_code": exit_code},
        )
        self._schedule_queue_drain()

    def _on_manager_log(self, instance_id: str, entry: Any) -> None:
        if not isinstance(entry, dict):
            return
        stored = self._logs.append_entry(instance_id, entry)
        self.log_added.emit(instance_id, stored)

    def _on_manager_logs_cleared(self, instance_id: str) -> None:
        self._logs.clear(instance_id)
        self.logs_cleared.emit(instance_id)

    # ================================================================== state helpers

    def _transition(
        self,
        instance_id: str,
        target: InstanceStatus | str,
        *,
        reason: str = "",
    ) -> InstanceStatus | None:
        dst = coerce_status(target)
        snapshot: InstanceRecord | None = None
        changed = False
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return None
            src = record.status_enum
            if src == dst:
                return src
            if not can_transition(src, dst):
                log.warning(
                    "Rejected runtime transition for %s: %s -> %s (%s)",
                    instance_id, src.value, dst.value, reason,
                )
                return None
            record.status = dst
            record.updated_at = time.time()
            if reason:
                record.status_detail = reason if dst not in (
                    InstanceStatus.STOPPED, InstanceStatus.FAILED
                ) else record.status_detail
            if dst == InstanceStatus.STOPPING:
                record.last_error = record.last_error
            snapshot = record.snapshot()
            changed = True
        if changed and snapshot is not None:
            self._persist(instance_id)
            self.status_changed.emit(instance_id, dst.value)
            self.instance_changed.emit(snapshot)
            self._notify_overview()
        return dst

    def _record_log(
        self, instance_id: str, level: str, kind: str, text: str
    ) -> dict[str, Any]:
        entry = self._logs.append(instance_id, level, kind, text)
        self.log_added.emit(instance_id, entry)
        return entry

    def _persist(self, instance_id: str) -> None:
        try:
            with self._lock:
                record = self._records.get(instance_id)
                snapshot = record.snapshot() if record is not None else None
            if snapshot is not None:
                self.repo.save(snapshot)
        except Exception as exc:
            log.warning("Could not persist runtime instance %s: %s", instance_id, exc)

    def _notify_overview(self) -> None:
        try:
            self.overview_changed.emit(self.overview())
        except Exception:
            pass

    def _idle_tick(self, instance_id: str) -> None:
        if self.idle_timeout_s > 0:
            now = time.time()
            transition_idle = False
            with self._lock:
                record = self._records.get(instance_id)
                if record is None:
                    return
                status = record.status_enum
                if status not in (InstanceStatus.RUNNING, InstanceStatus.READY, InstanceStatus.IDLE):
                    return
                if status != InstanceStatus.IDLE:
                    last = record.last_activity_at or record.started_at or 0.0
                    if last and (now - last) >= self.idle_timeout_s:
                        transition_idle = True
            if transition_idle:
                self._transition(instance_id, InstanceStatus.IDLE, reason="No recent inference activity")
        self._maybe_auto_unload(instance_id)

    def _activity_state(self) -> tuple[dict[str, int] | None, int | None]:
        provider = self._activity_provider
        if provider is None:
            return None, None
        try:
            data = provider() or {}
        except Exception:
            return None, None
        by_instance = data.get("by_instance")
        active = data.get("active")
        if by_instance is not None and not isinstance(by_instance, dict):
            by_instance = None
        try:
            active_int = int(active) if active is not None else None
        except (TypeError, ValueError):
            active_int = None
        if data.get("unattributed"):
            # Active requests could not be tied to a specific instance;
            # conservatively treat them as potentially belonging to any instance.
            return None, active_int
        return by_instance, active_int

    def _idle_action_for(self, instance_id: str) -> IdleUnloadAction | None:
        if self.scheduler is None or not self.scheduler.idle_policy.enabled:
            return None
        with self._lock:
            if self._shutting_down or instance_id in self._auto_unloading:
                return None
            record = self._records.get(instance_id)
            if record is None:
                return None
            snapshot = record.snapshot()
            all_records = [r.snapshot() for r in self._records.values()]
        active_by_instance, global_active = self._activity_state()
        cpu_map: dict[str, float | None] = {}
        if self.resource_monitor is not None:
            try:
                for item in all_records:
                    latest = self.resource_monitor.latest_instance(item.instance_id)
                    if latest is not None:
                        cpu_map[item.instance_id] = latest.cpu_percent
            except Exception:
                pass
        thresholds: AlertThresholds | None = None
        if self.resource_monitor is not None:
            thresholds = getattr(self.resource_monitor, "thresholds", None)
        actions = self.scheduler.evaluate_idle_unload(
            [snapshot],
            state=self._resource_state(),
            active_by_instance=active_by_instance,
            global_active_requests=global_active,
            cpu_by_instance=cpu_map or None,
            queue_waiting=self.scheduler.queue_size() > 0,
            thresholds=thresholds if isinstance(thresholds, AlertThresholds) else None,
        )
        return actions[0] if actions else None

    def _maybe_auto_unload(self, instance_id: str) -> None:
        action = self._idle_action_for(instance_id)
        if action is None:
            return
        with self._lock:
            if self._shutting_down or instance_id in self._auto_unloading:
                return
            self._auto_unloading.add(instance_id)
        self._record_log(
            instance_id, "info", "scheduler", f"Auto-unload requested: {action.reason}"
        )
        self._record_resource_event("idle_unload_requested", instance_id, action.to_dict())
        try:
            self.resource_action.emit("idle_unload", instance_id, action.reason)
        except Exception:
            pass
        thread = threading.Thread(
            target=self._auto_unload_worker,
            args=(instance_id, action),
            name=f"runtime-auto-unload-{instance_id}",
            daemon=True,
        )
        thread.start()

    def _auto_unload_worker(self, instance_id: str, action: IdleUnloadAction) -> None:
        try:
            # Re-check right before unloading so an inference request that
            # started while this thread was being spawned is never interrupted.
            recheck = self._idle_action_for_unlocked(instance_id)
            if recheck is None:
                return
            self.unload_instance(instance_id)
            self._record_log(
                instance_id, "info", "scheduler", f"Auto-unloaded idle instance: {recheck.reason}"
            )
            self._record_resource_event(
                "idle_unloaded", instance_id, recheck.to_dict()
            )
            try:
                self.resource_action.emit("idle_unloaded", instance_id, recheck.reason)
            except Exception:
                pass
        except Exception as exc:
            log.warning("Auto-unload failed for %s: %s", instance_id, exc)
        finally:
            with self._lock:
                self._auto_unloading.discard(instance_id)

    def _idle_action_for_unlocked(self, instance_id: str) -> IdleUnloadAction | None:
        # Same evaluation as _idle_action_for but ignoring the _auto_unloading
        # guard that the calling worker itself set.
        with self._lock:
            self._auto_unloading.discard(instance_id)
        try:
            return self._idle_action_for(instance_id)
        finally:
            with self._lock:
                if not self._shutting_down:
                    self._auto_unloading.add(instance_id)

    def _health_tick(self, instance_id: str) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            manager = self._servers.get(instance_id)
            if record is None or manager is None:
                return
            if record.status_enum not in (
                InstanceStatus.READY,
                InstanceStatus.RUNNING,
                InstanceStatus.IDLE,
                InstanceStatus.LOADING,
            ):
                return
            if instance_id in self._health_busy:
                return
            if manager.state != "running":
                return
            self._health_busy.add(instance_id)
        try:
            manager.check_health(
                lambda _result, iid=instance_id: self._health_done(iid)
            )
        except Exception as exc:
            log.debug("Could not schedule health check for %s: %s", instance_id, exc)
            self._health_done(instance_id)

    def _health_done(self, instance_id: str) -> None:
        with self._lock:
            self._health_busy.discard(instance_id)

    # ================================================================== primary / launch

    def _resolve_caps(self, spec: InstanceSpec) -> BackendCapabilities | None:
        if self._caps_provider is None:
            return None
        try:
            return self._caps_provider(spec.executable)
        except TypeError:
            try:
                return self._caps_provider()  # type: ignore[call-arg]
            except Exception:
                return None
        except Exception:
            return None

    def _apply_runtime_to_spec(self, spec: InstanceSpec, runtime: RuntimeConfig) -> None:
        spec.model_path = runtime.model_path or spec.model_path
        if runtime.model_name:
            spec.model_name = runtime.model_name
        spec.host = runtime.host
        spec.port = int(runtime.port)
        spec.context_size = int(runtime.context_size)
        spec.gpu_layers = int(runtime.gpu_layers)
        spec.threads = int(runtime.threads)
        spec.parallel = int(runtime.parallel)
        spec.batch_size = int(runtime.batch_size)
        spec.ubatch_size = int(runtime.ubatch_size)
        spec.flash_attn = runtime.flash_attn
        spec.extra_args = runtime.extra_args
        spec.startup_timeout_s = int(runtime.startup_timeout_s)

    def _spec_for_primary(
        self,
        entry: Any,
        runtime: RuntimeConfig,
        caps: BackendCapabilities | None,
    ) -> InstanceSpec:
        model_path = str(getattr(entry, "path", runtime.model_path) or runtime.model_path)
        model_name = str(getattr(entry, "display_name", "") or runtime.model_name or Path(model_path).stem)
        model_id = str(getattr(entry, "path_key", "") or _model_id_for(model_path))
        spec = InstanceSpec(
            instance_id=PRIMARY_INSTANCE_ID,
            model_id=model_id,
            model_name=model_name,
            model_path=model_path,
            backend_id=(caps.backend_id if caps is not None and caps.backend_id else self.backend.id),
            executable=(caps.executable if caps is not None else (existing.spec.executable if existing else "")),
            host=runtime.host,
            port=int(runtime.port),
            port_auto=False,
            context_size=int(runtime.context_size),
            gpu_layers=int(runtime.gpu_layers),
            threads=int(runtime.threads),
            parallel=int(runtime.parallel),
            batch_size=int(runtime.batch_size),
            ubatch_size=int(runtime.ubatch_size),
            flash_attn=runtime.flash_attn,
            extra_args=runtime.extra_args,
            startup_timeout_s=int(runtime.startup_timeout_s),
        )
        return spec

    def start_primary(
        self,
        entry: Any,
        runtime: RuntimeConfig,
        caps: BackendCapabilities | None = None,
    ) -> None:
        """Start/update the primary instance using the legacy Models/Server flow."""
        instance_id = PRIMARY_INSTANCE_ID
        with self._lock:
            if self._shutting_down:
                raise ServerStartError("The application is shutting down.")
            existing = self._records.get(instance_id)
            if instance_id in self._launching:
                raise ServerStartError("The inference server is already starting.")
            if existing is not None and existing.status_enum in ACTIVE_STATUSES:
                raise ServerStartError(
                    "The inference server is already running. Stop it before starting another model."
                )
            if existing is not None and existing.status_enum == InstanceStatus.QUEUED:
                raise ServerStartError(
                    "The inference server is already queued to start. Cancel the queue entry before starting again."
                )
            if existing is not None and existing.status_enum == InstanceStatus.UNKNOWN:
                raise ServerStartError(
                    "The previous primary process is still running. Stop or restart it from "
                    "the Multi-Model Runtime page first."
                )
            spec = self._spec_for_primary(entry, runtime, caps)
            is_new = existing is None
            if existing is None:
                record = InstanceRecord(
                    instance_id=instance_id,
                    spec=spec,
                    status=InstanceStatus.STOPPED,
                    is_primary=True,
                    created_at=time.time(),
                )
                self._records[instance_id] = record
                self._logs.register(instance_id)
            else:
                record = existing
                record.spec = spec
                record.is_primary = True
                record.runtime = _copy_runtime(runtime)
                record.launch_args = []
                record.last_error = ""
                record.status_detail = ""
                record.pid = None
                record.owned_process = False
                record.exit_code = None
            record.is_primary = True
            snapshot = record.snapshot()
            self._launching.add(instance_id)
            if is_new:
                self._logs.append(
                    instance_id, "info", "lifecycle",
                    "Primary runtime instance registered.",
                )
        if is_new:
            self.instance_added.emit(snapshot)
        self.instance_changed.emit(snapshot)
        self._notify_overview()
        self._do_launch(instance_id, runtime, caps)

    def start_instance(
        self,
        instance_id: str,
        *,
        runtime_override: RuntimeConfig | None = None,
        caps: BackendCapabilities | None = None,
    ) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            status = record.status_enum
            if self._shutting_down:
                raise ServerStartError("The application is shutting down.")
            if instance_id in self._launching:
                raise ServerStartError("This instance is already starting.")
            if status in (
                InstanceStatus.STARTING,
                InstanceStatus.LOADING,
                InstanceStatus.READY,
                InstanceStatus.RUNNING,
                InstanceStatus.IDLE,
            ):
                raise ServerStartError("This runtime instance is already running.")
            if status == InstanceStatus.STOPPING:
                raise ServerStartError("This runtime instance is still stopping.")
            if status == InstanceStatus.QUEUED:
                raise ServerStartError(
                    "This runtime instance is already queued to start. "
                    "Cancel the queue entry before starting again."
                )
            if status == InstanceStatus.UNKNOWN:
                raise ServerStartError(
                    "This instance has a verified process from a previous session. "
                    "Stop or restart it before starting a new process."
                )
            if status not in STARTABLE_STATUSES:
                raise ServerStartError(f"Cannot start an instance in state {status.value}.")
            self._launching.add(instance_id)
        self._do_launch(instance_id, runtime_override, caps)

    def _do_launch(
        self,
        instance_id: str,
        runtime_override: RuntimeConfig | None,
        caps: BackendCapabilities | None,
    ) -> None:
        claimed_port: int | None = None
        try:
            with self._lock:
                record = self._records.get(instance_id)
                if record is None:
                    raise BackendError(f"Unknown runtime instance: {instance_id}")
                spec = record.spec.copy()
                record.runtime = _copy_runtime(runtime_override) if runtime_override is not None else record.runtime
            adapter = self._adapters.get(spec.backend_id)
            adapter.validate_spec(spec)
            if not adapter.supports_process_management:
                raise BackendError(
                    f"{adapter.display_name} is not a managed process backend and cannot be launched."
                )

            manager = self._server_for(instance_id)
            resolved_caps = caps
            if resolved_caps is None:
                resolved_caps = self._resolve_caps(spec)
            if resolved_caps is None or not resolved_caps.ok:
                detail = resolved_caps.error if resolved_caps is not None else (
                    "Validate llama-server in Settings -> Inference first."
                )
                raise BackendNotConfiguredError(
                    f"The inference backend is not ready: {detail}"
                )

            if runtime_override is not None:
                runtime = _copy_runtime(runtime_override)
                self._apply_runtime_to_spec(spec, runtime)
            else:
                if spec.port > 0:
                    runtime = adapter.build_runtime(spec)
                else:
                    runtime = spec.runtime_config()
            if spec.backend_id == "llama_cpp":
                spec.executable = resolved_caps.executable

            model_path = runtime.model_path or spec.model_path
            if not model_path or not Path(model_path).is_file():
                raise BackendError(f"Model file not found: {model_path or spec.model_path}")

            # ---- resource admission ------------------------------------------
            decision: AdmissionDecision | None = None
            if self.scheduler is not None:
                with self._lock:
                    is_restart = instance_id in self._restart_pending
                try:
                    decision = self.scheduler.evaluate_launch(
                        instance_id,
                        spec,
                        runtime_override=runtime_override,
                        caps=resolved_caps,
                        state=self._resource_state(),
                        is_restart=is_restart,
                    )
                except Exception as exc:
                    log.warning("Admission evaluation failed for %s: %s", instance_id, exc)
                    if self.resource_monitor is not None:
                        fn = getattr(self.resource_monitor, "raise_estimation_failure", None)
                        if callable(fn):
                            try:
                                fn(instance_id, str(exc) or type(exc).__name__)
                            except Exception:
                                pass
                    decision = None
                if decision is not None:
                    self._emit_admission(instance_id, decision)
                    if decision.queued:
                        self._queue_instance(
                            instance_id,
                            spec,
                            decision,
                            runtime_override=runtime_override,
                            caps=resolved_caps,
                        )
                        with self._lock:
                            self._launching.discard(instance_id)
                        return
                    if decision.rejected:
                        raise InsufficientResourcesError(
                            decision.summary or "Insufficient resources to launch this instance.",
                            decision=decision,
                        )
                    self._record_resource_event(
                        "launch_admitted",
                        instance_id,
                        {
                            "outcome": decision.outcome,
                            "warnings": list(decision.warnings),
                            "estimated_ram_bytes": decision.estimated_ram_bytes,
                            "estimated_vram_bytes": decision.estimated_vram_bytes,
                        },
                    )

            # ---- port selection / reservation --------------------------------
            if spec.port_auto:
                with self._lock:
                    other_ports = {
                        int(other.spec.port)
                        for oid, other in self._records.items()
                        if oid != instance_id and int(other.spec.port or 0) > 0
                    }
                port = self._ports.allocate(
                    spec.host,
                    instance_id,
                    preferred=spec.port or runtime.port or None,
                    exclude=other_ports,
                )
                claimed_port = port
                runtime.port = port
                spec.port = port
            else:
                port = int(runtime.port or spec.port)
                if not (1 <= port <= 65535):
                    raise PortInUseError("Port must be between 1 and 65535.")
                runtime.port = port
                spec.port = port

            cmd, build = adapter.build_launch(runtime, resolved_caps)
            if not spec.port_auto:
                self._ports.claim(spec.host, port, instance_id)
                claimed_port = port

            launch_args = list(cmd)
            startup_warnings = [str(item) for item in build.warnings]
            if decision is not None:
                for warning in decision.warnings:
                    text = str(warning or "").strip()
                    if text and text not in startup_warnings:
                        startup_warnings.append(text)
            now = time.time()

            with self._lock:
                record = self._records.get(instance_id)
                if record is None:
                    raise BackendError(f"Unknown runtime instance: {instance_id}")
                spec.model_path = if_empty(model_path, spec.model_path)
                if spec.model_name and not spec.model_name.strip():
                    spec.model_name = Path(spec.model_path).stem
                record.spec = spec
                record.runtime = _copy_runtime(runtime)
                record.launch_args = launch_args
                record.startup_warnings = startup_warnings
                record.expose_warning = bool(runtime.binds_beyond_loopback)
                record.backend_version = str(getattr(resolved_caps, "version", "") or "")
                record.health_ok = None
                record.health_detail = ""
                record.health_checked_at = 0.0
                record.health_latency_ms = None
                record.last_error = ""
                record.status_detail = "Launching managed process"
                record.exit_code = None
                record.pid = None
                record.started_at = None
                record.last_activity_at = None
                record.server_model_id = ""
                record.server_n_ctx = None
                record.server_slots = None
                record.gpu_backend = ""
                record.gpu_device = ""
                record.gpu_layers = None
                record.gpu_total_layers = None
                record.gpu_confirmed = False
                record.listening_url = ""
                record.active_requests = 0
                record.owned_process = True
            if self.scheduler is not None:
                self.scheduler.cancel(instance_id)
            manager.start(runtime, resolved_caps)
            # Appended after manager.start() cleared the previous run's buffer so
            # the lifecycle line survives and is mirrored live to the UI.
            self._record_log(
                instance_id,
                "info",
                "lifecycle",
                f"Starting runtime instance {instance_id} on {runtime.host}:{runtime.port} "
                f"with model {spec.model_name or Path(spec.model_path).name}.",
            )
            if decision is not None and decision.outcome == "accepted_with_warning":
                for warning in decision.warnings[:3]:
                    self._record_log(
                        instance_id, "warning", "scheduler", f"Admission warning: {warning}"
                    )
                self._record_resource_event(
                    "launch_started_with_warning", instance_id, {"warnings": decision.warnings}
                )
            elif decision is not None:
                self._record_resource_event("launch_started", instance_id, {})
            with self._lock:
                self._launching.discard(instance_id)
                record = self._records.get(instance_id)
                snapshot = record.snapshot() if record is not None else None
            if snapshot is not None:
                self.instance_changed.emit(snapshot)
        except Exception as exc:
            if claimed_port is not None:
                self._ports.release(claimed_port, instance_id)
            with self._lock:
                self._launching.discard(instance_id)
                record = self._records.get(instance_id)
                status = record.status_enum if record is not None else None
                if record is not None:
                    record.last_error = str(exc) or type(exc).__name__
                    if status == InstanceStatus.STARTING:
                        # Process launch had begun; move to FAILED via valid transitions.
                        record.status_detail = "Launch failed"
                    elif isinstance(exc, InsufficientResourcesError):
                        record.status_detail = "Rejected by resource scheduler"
                    else:
                        record.status_detail = "Launch validation failed"
                    snapshot = record.snapshot()
                else:
                    snapshot = None
            rejected = isinstance(exc, InsufficientResourcesError)
            if rejected:
                decision_obj = getattr(exc, "decision", None)
                if isinstance(decision_obj, AdmissionDecision):
                    self._record_resource_event(
                        "launch_rejected",
                        instance_id,
                        {"reasons": list(decision_obj.reasons), "warnings": list(decision_obj.warnings)},
                    )
                    self._emit_admission(instance_id, decision_obj)
            if status == InstanceStatus.STARTING:
                self._transition(instance_id, InstanceStatus.FAILED, reason="Launch failed")
            self._persist(instance_id)
            if snapshot is not None:
                self._record_log(
                    instance_id,
                    "error",
                    "scheduler" if rejected else "lifecycle",
                    f"Launch rejected by resource scheduler: {str(exc) or type(exc).__name__}"
                    if rejected
                    else f"Launch failed: {str(exc) or type(exc).__name__}",
                )
                self.instance_changed.emit(snapshot)
                with self._lock:
                    record = self._records.get(instance_id)
                    latest = record.snapshot() if record is not None else snapshot
                self.error_occurred.emit(instance_id, str(exc) or type(exc).__name__, "")
                self.instance_changed.emit(latest)
            raise

    # ================================================================== scheduler queue

    def _queue_instance(
        self,
        instance_id: str,
        spec: Any,
        decision: AdmissionDecision,
        *,
        runtime_override: RuntimeConfig | None,
        caps: BackendCapabilities | None,
    ) -> None:
        entry = QueueEntry(
            instance_id=instance_id,
            requested_at=time.time(),
            priority=decision.priority,
            reason=decision.summary or "Waiting for resources.",
            spec=spec.copy() if hasattr(spec, "copy") else spec,
            runtime_override=_copy_runtime(runtime_override) if runtime_override is not None else None,
            caps=caps,
            max_retries=self.scheduler.scheduler_policy.max_retries,
            last_decision=decision,
        )
        self.scheduler.enqueue(entry)
        position = self.scheduler.queue_position(instance_id)
        decision.queue_position = position
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                self.scheduler.cancel(instance_id)
                return
            record.status_detail = decision.summary or "Waiting for resources."
            record.last_error = ""
            src = record.status_enum
            snapshot = record.snapshot()
        if src == InstanceStatus.QUEUED:
            self._persist(instance_id)
            self.instance_changed.emit(snapshot)
        elif can_transition(src, InstanceStatus.QUEUED):
            self._transition(instance_id, InstanceStatus.QUEUED, reason=record.status_detail)
            self._persist(instance_id)
        else:
            self.scheduler.cancel(instance_id)
            raise ServerStartError(
                f"Cannot queue an instance in state {src.value}."
            )
        reasons = "; ".join(decision.reasons) or "Waiting for resources."
        self._record_log(
            instance_id,
            "info",
            "scheduler",
            f"Launch queued at position {position or 1}: {reasons}",
        )
        self._record_resource_event(
            "launch_queued",
            instance_id,
            {
                "position": position,
                "reasons": list(decision.reasons),
                "priority": decision.priority,
                "estimated_ram_bytes": decision.estimated_ram_bytes,
                "estimated_vram_bytes": decision.estimated_vram_bytes,
            },
        )
        self._emit_admission(instance_id, decision)
        self._emit_queue_changed()
        self._notify_overview()

    def _schedule_queue_drain(self) -> None:
        if self.scheduler.queue_size() <= 0:
            return
        with self._lock:
            if self._shutting_down:
                return
            if self._drain_scheduled:
                self._drain_again = True
                return
            self._drain_scheduled = True
            self._drain_again = False
        thread = threading.Thread(
            target=self._drain_queue_worker, name="runtime-queue-drain", daemon=True
        )
        thread.start()

    def _drain_queue_worker(self) -> None:
        try:
            for _ in range(64):
                with self._lock:
                    if self._shutting_down:
                        break
                    self._drain_again = False
                if self.scheduler.queue_size() <= 0:
                    break
                progressed = False
                try:
                    progressed = self._drain_queue_pass()
                except Exception as exc:
                    log.warning("Scheduler queue drain failed: %s", exc)
                    progressed = False
                with self._lock:
                    again = self._drain_again
                if not progressed and not again:
                    break
        finally:
            with self._lock:
                self._drain_scheduled = False
                self._drain_again = False
            self._emit_queue_changed()
            self._notify_overview()

    def _drain_queue_pass(self) -> bool:
        changed = self.scheduler.reevaluate_queue(state=self._resource_state())
        progressed = False
        for entry, decision in changed:
            instance_id = entry.instance_id
            if decision.rejected:
                popped = self.scheduler.pop(instance_id)
                if popped is None:
                    continue
                self._reject_queued(instance_id, decision)
                progressed = True
                continue
            popped = self.scheduler.pop(instance_id)
            if popped is None:
                continue
            with self._lock:
                record = self._records.get(instance_id)
                if record is None or record.status_enum != InstanceStatus.QUEUED:
                    continue
                self._launching.add(instance_id)
            # Re-read queue entry attributes (pop returns the queue object).
            entry = popped
            self._emit_admission(instance_id, decision)
            self._record_log(
                instance_id,
                "info",
                "scheduler",
                "Resources available; dequeued and launching."
                + (f" Warnings: {'; '.join(decision.warnings[:2])}" if decision.warnings else ""),
            )
            self._record_resource_event(
                "launch_dequeued",
                instance_id,
                {
                    "attempt": entry.attempts + 1,
                    "warnings": list(decision.warnings),
                },
            )
            try:
                self._do_launch(instance_id, entry.runtime_override, entry.caps)
                progressed = True
            except Exception as exc:
                progressed = True
                with self._lock:
                    self._launching.discard(instance_id)
                self._handle_dequeued_launch_failure(entry, decision, exc)
        return progressed

    def _handle_dequeued_launch_failure(
        self,
        entry: QueueEntry,
        decision: AdmissionDecision,
        exc: Exception,
    ) -> None:
        instance_id = entry.instance_id
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            status = record.status_enum
            shutting_down = self._shutting_down
        policy = self.scheduler.scheduler_policy
        max_retries = max(0, min(int(entry.max_retries or policy.max_retries), int(policy.max_retries)))
        retryable = (
            not shutting_down
            and not isinstance(exc, InsufficientResourcesError)
            and status in (InstanceStatus.QUEUED, InstanceStatus.STOPPED, InstanceStatus.FAILED)
            and entry.attempts < max_retries
        )
        if retryable:
            entry.attempts += 1
            entry.next_attempt_at = time.time() + max(0.0, float(policy.retry_delay_s)) * entry.attempts
            entry.reason = str(exc) or "Queued launch failed."
            entry.last_decision = decision
            self.scheduler.enqueue(entry)
            if status in (InstanceStatus.STOPPED, InstanceStatus.FAILED) and can_transition(
                status, InstanceStatus.QUEUED
            ):
                self._transition(
                    instance_id,
                    InstanceStatus.QUEUED,
                    reason=f"Retry {entry.attempts}/{max_retries} scheduled after launch failure.",
                )
            else:
                with self._lock:
                    record = self._records.get(instance_id)
                    if record is not None:
                        record.status_detail = (
                            f"Queued launch failed; retry {entry.attempts}/{max_retries} scheduled."
                        )
                        snapshot = record.snapshot()
                    else:
                        snapshot = None
                if snapshot is not None:
                    self._persist(instance_id)
                    self.instance_changed.emit(snapshot)
            self._record_log(
                instance_id,
                "warning",
                "scheduler",
                f"Queued launch attempt failed ({entry.attempts}/{max_retries}); "
                f"retry scheduled: {exc}",
            )
            self._record_resource_event(
                "launch_retry_scheduled",
                instance_id,
                {"attempt": entry.attempts, "max_retries": max_retries, "error": str(exc)},
            )
            self._emit_queue_changed()
            self._notify_overview()
            return
        # Retries exhausted or non-retryable failure.
        self.scheduler.pop(instance_id)
        with self._lock:
            record = self._records.get(instance_id)
            if record is not None:
                record.last_error = str(exc) or type(exc).__name__
                record.status_detail = "Queued launch failed"
                status = record.status_enum
                snapshot = record.snapshot()
            else:
                status = None
                snapshot = None
        if status == InstanceStatus.QUEUED and can_transition(status, InstanceStatus.FAILED):
            self._transition(instance_id, InstanceStatus.FAILED, reason="Queued launch failed")
        self._persist(instance_id)
        if snapshot is not None:
            self._record_log(
                instance_id,
                "error",
                "scheduler",
                f"Queued launch failed permanently: {str(exc) or type(exc).__name__}",
            )
            self.instance_changed.emit(snapshot)
        self._record_resource_event(
            "launch_failed_permanent",
            instance_id,
            {"attempts": entry.attempts, "error": str(exc) or type(exc).__name__},
        )
        self.error_occurred.emit(instance_id, str(exc) or type(exc).__name__, "")
        self._emit_queue_changed()
        self._notify_overview()

    def _reject_queued(self, instance_id: str, decision: AdmissionDecision) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            record.last_error = decision.summary or "Insufficient resources."
            record.status_detail = "Rejected by resource scheduler"
            status = record.status_enum
            snapshot = record.snapshot()
        if status == InstanceStatus.QUEUED and can_transition(status, InstanceStatus.FAILED):
            self._transition(instance_id, InstanceStatus.FAILED, reason="Insufficient resources")
        self._persist(instance_id)
        self._record_log(
            instance_id,
            "error",
            "scheduler",
            f"Queued launch rejected: {decision.summary or 'Insufficient resources.'}",
        )
        self._record_resource_event(
            "launch_rejected",
            instance_id,
            {"reasons": list(decision.reasons), "was_queued": True},
        )
        self._emit_admission(instance_id, decision)
        if snapshot is not None:
            self.instance_changed.emit(snapshot)
        self._notify_overview()

    # ================================================================== CRUD

    def create_instance(
        self,
        spec: InstanceSpec | None = None,
        **kwargs: Any,
    ) -> InstanceRecord:
        if spec is None:
            spec = InstanceSpec(**kwargs)
        elif kwargs:
            fields = {item.name for item in dataclasses.fields(InstanceSpec)}
            unknown = set(kwargs) - fields
            if unknown:
                raise TypeError(f"Unknown instance fields: {', '.join(sorted(unknown))}")
            spec = dataclasses.replace(spec, **kwargs)
        else:
            spec = spec.copy()
        spec.instance_id = (spec.instance_id or "").strip()
        if spec.instance_id == PRIMARY_INSTANCE_ID:
            raise BackendError("The instance ID 'primary' is reserved for the primary server flow.")

        with self._lock:
            if self._shutting_down:
                raise BackendError("The application is shutting down.")
            if spec.instance_id:
                if spec.instance_id in self._records:
                    raise BackendError(f"Runtime instance {spec.instance_id!r} already exists.")
                iid = spec.instance_id
            else:
                iid = ""
                for _ in range(20):
                    candidate = "inst-" + uuid.uuid4().hex[:8]
                    if candidate not in self._records:
                        iid = candidate
                        break
                if not iid:
                    raise BackendError("Could not generate a unique instance ID.")
            spec.instance_id = iid
            if not spec.model_name:
                spec.model_name = Path(spec.model_path).stem if spec.model_path else ""
            if not spec.model_id:
                spec.model_id = _model_id_for(spec.model_path or iid)

        spec.validate(require_model=True)
        adapter = self._adapters.get(spec.backend_id)
        adapter.validate_spec(spec)
        if not adapter.supports_process_management:
            raise BackendError(
                f"{adapter.display_name} is not a managed process backend and cannot be created as a process instance."
            )
        model_path = str(Path(spec.model_path).expanduser())
        if not Path(model_path).is_file():
            raise BackendError(f"Model file not found: {model_path}")
        spec.model_path = model_path
        if not spec.executable:
            caps = self._resolve_caps(spec)
            if caps is not None and getattr(caps, "executable", ""):
                spec.executable = caps.executable

        with self._lock:
            if self._shutting_down:
                raise BackendError("The application is shutting down.")
            if iid in self._records:
                raise BackendError(f"Runtime instance {iid!r} already exists.")
            self._assign_port_for_spec(spec, instance_id=iid, check_socket=True)
            now = time.time()
            record = InstanceRecord(
                instance_id=iid,
                spec=spec,
                status=InstanceStatus.STOPPED,
                runtime=spec.runtime_config(),
                is_primary=False,
                created_at=now,
                updated_at=now,
            )
            self._records[iid] = record
            self._logs.register(iid)
            self._logs.append(
                iid, "info", "lifecycle",
                f"Created instance {iid} for {spec.model_name or Path(spec.model_path).name}.",
            )
            snapshot = record.snapshot()
            self._persist(iid)
        self.instance_added.emit(snapshot)
        self.instance_changed.emit(snapshot)
        self._notify_overview()
        return snapshot

    def update_instance(
        self,
        instance_id: str,
        spec: InstanceSpec | None = None,
        **changes: Any,
    ) -> InstanceRecord:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            status = record.status_enum
            if instance_id in self._launching or status not in STARTABLE_STATUSES:
                raise ServerStartError(
                    "Stop the runtime instance before changing its configuration."
                )
            current = record.spec.copy()
            if spec is not None:
                candidate = spec.copy()
                candidate.instance_id = instance_id
                if changes:
                    fields = {item.name for item in dataclasses.fields(InstanceSpec)}
                    unknown = set(changes) - fields
                    if unknown:
                        raise TypeError(f"Unknown instance fields: {', '.join(sorted(unknown))}")
                    candidate = dataclasses.replace(candidate, **changes)
            else:
                fields = {item.name for item in dataclasses.fields(InstanceSpec)}
                unknown = set(changes) - fields
                if unknown:
                    raise TypeError(f"Unknown instance fields: {', '.join(sorted(unknown))}")
                candidate = dataclasses.replace(current, **changes)
            candidate.instance_id = instance_id
            old_port = int(current.port or 0)
            old_host = current.host
            old_auto = current.port_auto

        candidate.validate(require_model=True)
        adapter = self._adapters.get(candidate.backend_id)
        adapter.validate_spec(candidate)
        if not adapter.supports_process_management:
            raise BackendError(f"{adapter.display_name} is not a managed process backend.")
        model_path = str(Path(candidate.model_path).expanduser())
        if not Path(model_path).is_file():
            raise BackendError(f"Model file not found: {model_path}")
        candidate.model_path = model_path
        if candidate.port_auto and candidate.port <= 0 and old_auto and candidate.host == old_host:
            candidate.port = old_port
        if not candidate.model_name:
            candidate.model_name = Path(model_path).stem

        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            if instance_id in self._launching or record.status_enum not in STARTABLE_STATUSES:
                raise ServerStartError(
                    "Stop the runtime instance before changing its configuration."
                )
            port_changed = (
                candidate.host != old_host or candidate.port != old_port or candidate.port_auto != old_auto
            )
            if candidate.port_auto:
                self._assign_port_for_spec(
                    candidate, instance_id=instance_id, check_socket=True,
                    preferred=current.port if old_auto else None,
                )
            elif port_changed:
                self._validate_custom_port(candidate, instance_id)
            if candidate.port != old_port or candidate.port_auto != old_auto:
                self._ports.release(old_port, instance_id)
            record.spec = candidate
            record.runtime = candidate.runtime_config()
            record.launch_args = []
            record.startup_warnings = []
            record.last_error = ""
            record.status_detail = ""
            record.exit_code = None
            snapshot = record.snapshot()
            self._logs.append(instance_id, "info", "lifecycle", "Configuration updated.")
            self._persist(instance_id)
        self.instance_changed.emit(snapshot)
        return snapshot

    def remove_instance(self, instance_id: str) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            if record.is_primary or instance_id == PRIMARY_INSTANCE_ID:
                raise ServerStartError(
                    "The primary instance is managed by the Models and Server pages and cannot be removed."
                )
            if instance_id in self._launching or record.status_enum in ACTIVE_STATUSES:
                raise ServerStartError("Stop the runtime instance before removing it.")
            if record.status_enum == InstanceStatus.UNKNOWN:
                raise ServerStartError("Stop the previous process before removing the instance.")
            port = int(record.spec.port or 0)
        self._health.unregister(instance_id)
        if port:
            self._ports.release(port, instance_id)
        manager = self._servers.pop(instance_id, None)
        self.scheduler.cancel(instance_id)
        with self._lock:
            self._bound.discard(instance_id)
            self._records.pop(instance_id, None)
            self._launching.discard(instance_id)
            self._restart_pending.discard(instance_id)
            self._pending_start.pop(instance_id, None)
            self._budgets.pop(instance_id, None)
        try:
            self.resource_repo.delete_budget(instance_id)
        except Exception:
            pass
        self._emit_queue_changed()
        if manager is not None:
            try:
                manager.deleteLater()
            except Exception:
                pass
        self._logs.remove(instance_id)
        try:
            self.repo.delete(instance_id)
        except Exception as exc:
            log.warning("Could not delete runtime instance %s from DB: %s", instance_id, exc)
        self.instance_removed.emit(instance_id)
        self._notify_overview()

    # ================================================================== ports for specs

    def _assign_port_for_spec(
        self,
        spec: InstanceSpec,
        *,
        instance_id: str,
        check_socket: bool,
        preferred: int | None = None,
    ) -> None:
        if spec.port_auto:
            with self._lock:
                exclude = {
                    int(other.spec.port)
                    for oid, other in self._records.items()
                    if oid != instance_id and int(other.spec.port or 0) > 0
                }
            chosen = self._ports.allocate(
                spec.host,
                instance_id,
                preferred=preferred or (spec.port if spec.port > 0 else None),
                exclude=exclude,
            )
            # Reservations are claimed for a launch, not while merely configured/stopped.
            self._ports.release(chosen, instance_id)
            spec.port = chosen
            return
        self._validate_custom_port(spec, instance_id, check_socket=check_socket)

    def _validate_custom_port(
        self,
        spec: InstanceSpec,
        instance_id: str,
        *,
        check_socket: bool = True,
    ) -> None:
        port = int(spec.port)
        if not (1 <= port <= 65535):
            raise PortInUseError("Port must be between 1 and 65535.")
        with self._lock:
            reserve_owner = self._ports.reserved_by(port)
            if reserve_owner is not None and reserve_owner != instance_id:
                raise PortInUseError(
                    f"Port {port} is already reserved by runtime instance {reserve_owner}."
                )
            for oid, other in self._records.items():
                if oid == instance_id:
                    continue
                if int(other.spec.port or 0) == port:
                    raise PortInUseError(
                        f"Port {port} is already assigned to runtime instance {other.instance_id}."
                    )
        if check_socket:
            ok, reason = self._ports.check_available(spec.host, port)
            if not ok:
                raise PortInUseError(
                    f"Port {port} on {spec.host} is already in use. "
                    f"Choose another port. ({reason})"
                )

    # ================================================================== stop / restart / unload

    def _delayed_restart(
        self,
        instance_id: str,
        runtime_override: RuntimeConfig | None,
        caps: BackendCapabilities | None,
    ) -> None:
        try:
            time.sleep(_RESTART_DELAY_S)
            with self._lock:
                if self._shutting_down:
                    return
                if instance_id not in self._records:
                    return
            try:
                self.start_instance(instance_id, runtime_override=runtime_override, caps=caps)
            except Exception as exc:
                log.warning("Restart failed for runtime instance %s: %s", instance_id, exc)
                self._mark_restart_failed(instance_id, exc)
        finally:
            with self._lock:
                self._restart_pending.discard(instance_id)
            self._notify_overview()

    def _mark_restart_failed(self, instance_id: str, exc: Exception) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            record.last_error = f"Restart failed: {exc}"
            record.status_detail = "Restart failed"
            status = record.status_enum
            snapshot = record.snapshot()
        if status in STARTABLE_STATUSES:
            self._transition(instance_id, InstanceStatus.FAILED, reason="Restart failed")
        self._persist(instance_id)
        self.instance_changed.emit(snapshot)
        self.error_occurred.emit(instance_id, f"Restart failed: {exc}", "")

    def stop_instance(
        self,
        instance_id: str,
        *,
        force: bool = False,
        _preserve_restart: bool = False,
    ) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            if not _preserve_restart and instance_id not in self._launching:
                # An explicit user stop/unload cancels a pending restart; the
                # internal stop performed by restart_instance preserves it.
                self._restart_pending.discard(instance_id)
                self._pending_start.pop(instance_id, None)
            status = record.status_enum
            manager = self._servers.get(instance_id)
            pid = record.pid
            port = int(record.spec.port or 0)
        if status == InstanceStatus.QUEUED:
            self.scheduler.cancel(instance_id)
            with self._lock:
                record = self._records.get(instance_id)
                if record is not None:
                    record.status_detail = "Cancelled while queued."
                    record.last_error = ""
            if can_transition(status, InstanceStatus.STOPPED):
                self._transition(instance_id, InstanceStatus.STOPPED, reason="Queue entry cancelled")
            self._persist(instance_id)
            self._record_log(instance_id, "info", "scheduler", "Removed from launch queue.")
            self._record_resource_event("queue_cancelled", instance_id, {})
            self._emit_queue_changed()
            self._notify_overview()
            return
        if status in (InstanceStatus.STOPPED, InstanceStatus.FAILED):
            return
        if status == InstanceStatus.STOPPING:
            if force and manager is not None:
                manager.force_stop()
            return
        if status == InstanceStatus.UNKNOWN:
            self._stop_unknown(instance_id, force=force)
            return
        if manager is None:
            # No process handle exists (for example a recovered/failed row).
            if pid and status not in (InstanceStatus.STOPPING,):
                self._stop_unknown(instance_id, force=force)
                return
            self._finalize_without_manager(instance_id)
            return
        if manager.state in ("stopped",) and manager.facts.pid is None:
            self._finalize_without_manager(instance_id)
            return
        self._record_resource_event("stop_requested", instance_id, {"force": bool(force)})
        self._transition(instance_id, InstanceStatus.STOPPING, reason="Stop requested")
        try:
            if force:
                manager.force_stop()
            else:
                manager.stop()
        except Exception as exc:
            log.warning("Stop request failed for %s: %s", instance_id, exc)
            self._mark_restart_failed(instance_id, exc)

    def _finalize_without_manager(self, instance_id: str) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            status = record.status_enum
            port = int(record.spec.port or 0)
            record.pid = None
            record.owned_process = False
            record.health_ok = None
            record.health_detail = ""
            record.active_requests = 0
        self._health.unregister(instance_id)
        if port:
            self._ports.release(port, instance_id)
        if status != InstanceStatus.STOPPED and can_transition(status, InstanceStatus.STOPPED):
            self._transition(instance_id, InstanceStatus.STOPPED, reason="Process stopped")
        self._persist(instance_id)
        self._maybe_schedule_restart(instance_id)
        self._schedule_queue_drain()

    def _stop_unknown(self, instance_id: str, *, force: bool) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            if record.status_enum == InstanceStatus.STOPPING:
                return
        self._transition(instance_id, InstanceStatus.STOPPING, reason="Stopping previous-session process")
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            pid = int(record.pid) if record.pid else None
            spec = record.spec.copy()
            started_at = record.started_at
        thread = threading.Thread(
            target=self._stop_unknown_worker,
            args=(instance_id, pid, spec, started_at, force),
            name=f"runtime-stop-unknown-{instance_id}",
            daemon=True,
        )
        thread.start()

    def _stop_unknown_worker(
        self,
        instance_id: str,
        pid: int | None,
        spec: InstanceSpec,
        started_at: float | None,
        force: bool,
    ) -> None:
        if not pid or not is_pid_alive(pid):
            self._finish_unknown_stop(instance_id, True, "Previous process is no longer running.")
            return
        verified, reason = self._processes.verify_ownership(
            pid, spec.executable, spec.model_path, started_at=started_at
        )
        if not verified:
            self._finish_unknown_stop(
                instance_id,
                True,
                f"PID {pid} was not verified as this instance's process ({reason}). "
                "State cleared; the process was left untouched.",
            )
            return
        ok, message = self._processes.stop_owned_pid(
            pid,
            executable=spec.executable,
            model_path=spec.model_path,
            started_at=started_at,
            grace_s=0.5 if force else 3.0,
            force=force,
        )
        if ok or not is_pid_alive(pid):
            self._finish_unknown_stop(instance_id, True, message)
            return
        self._finish_unknown_stop(instance_id, False, message)

    def _finish_unknown_stop(self, instance_id: str, ok: bool, message: str) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            record.pid = None
            record.owned_process = False
            record.health_ok = None
            record.health_detail = ""
            record.active_requests = 0
            if ok:
                record.status_detail = message
            else:
                record.last_error = message
            status = record.status_enum
        if ok:
            if status == InstanceStatus.STOPPING:
                self._transition(instance_id, InstanceStatus.STOPPED, reason="Previous process stopped")
            self._persist(instance_id)
            if status == InstanceStatus.STOPPING:
                self._maybe_schedule_restart(instance_id)
        else:
            if status == InstanceStatus.STOPPING and can_transition(status, InstanceStatus.FAILED):
                self._transition(instance_id, InstanceStatus.FAILED, reason="Could not stop previous process")
            self._persist(instance_id)
            self.error_occurred.emit(instance_id, message, "")
        self._notify_overview()
        if ok:
            self._schedule_queue_drain()

    def _maybe_schedule_restart(self, instance_id: str) -> None:
        restart_info: tuple[RuntimeConfig | None, BackendCapabilities | None] | None = None
        with self._lock:
            if instance_id in self._restart_pending and not self._shutting_down:
                restart_info = self._pending_start.pop(instance_id, (None, None))
            else:
                self._pending_start.pop(instance_id, None)
        if restart_info is not None:
            runtime_override, caps = restart_info
            threading.Thread(
                target=self._delayed_restart,
                args=(instance_id, runtime_override, caps),
                name=f"runtime-restart-{instance_id}",
                daemon=True,
            ).start()

    def restart_instance(
        self,
        instance_id: str,
        *,
        runtime_override: RuntimeConfig | None = None,
        caps: BackendCapabilities | None = None,
    ) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            if self._shutting_down:
                raise ServerStartError("The application is shutting down.")
            if instance_id in self._launching:
                raise ServerStartError("This instance is already starting.")
            if instance_id in self._restart_pending:
                raise ServerStartError("A restart is already pending for this instance.")
            status = record.status_enum
            if status in (InstanceStatus.STARTING, InstanceStatus.LOADING, InstanceStatus.STOPPING):
                raise ServerStartError("Wait for the instance to finish its current transition before restarting.")
        if status in STARTABLE_STATUSES:
            self.start_instance(instance_id, runtime_override=runtime_override, caps=caps)
            return
        if status in (
            InstanceStatus.READY,
            InstanceStatus.RUNNING,
            InstanceStatus.IDLE,
            InstanceStatus.UNKNOWN,
        ):
            if runtime_override is not None:
                self._pending_start[instance_id] = (_copy_runtime(runtime_override), caps)
            else:
                self._pending_start[instance_id] = (None, caps)
            self._restart_pending.add(instance_id)
            self.stop_instance(instance_id, _preserve_restart=True)
            return
        raise ServerStartError(f"Cannot restart an instance in state {status.value}.")

    def force_stop_instance(self, instance_id: str) -> None:
        self.stop_instance(instance_id, force=True)

    def unload_instance(self, instance_id: str) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                raise BackendError(f"Unknown runtime instance: {instance_id}")
            self._restart_pending.discard(instance_id)
            self._pending_start.pop(instance_id, None)
            status = record.status_enum
        if status in (InstanceStatus.STOPPED, InstanceStatus.FAILED):
            if status == InstanceStatus.FAILED:
                with self._lock:
                    record = self._records.get(instance_id)
                    if record is not None:
                        record.last_error = ""
                        record.status_detail = "Unloaded"
                self._transition(instance_id, InstanceStatus.STOPPED, reason="Unloaded")
                self._persist(instance_id)
            return
        self.stop_instance(instance_id)

    # ================================================================== shutdown / exit

    def _shutdown_manager(self, instance_id: str, manager: ServerManager, timeout: float) -> None:
        try:
            manager.shutdown(timeout=timeout)
        except Exception as exc:
            log.warning("Error shutting down runtime instance %s: %s", instance_id, exc)

    def _shutdown_unknown(self, instance_id: str, timeout: float) -> None:
        with self._lock:
            record = self._records.get(instance_id)
            if record is None:
                return
            pid = int(record.pid) if record.pid else None
            spec = record.spec.copy()
            started_at = record.started_at
        if not pid:
            return
        verified, _reason = self._processes.verify_ownership(
            pid, spec.executable, spec.model_path, started_at=started_at
        )
        if not verified:
            return
        self._processes.stop_owned_pid(
            pid,
            executable=spec.executable,
            model_path=spec.model_path,
            started_at=started_at,
            grace_s=max(0.5, min(3.0, timeout)),
            force=True,
        )

    def shutdown(self, timeout: float = 6.0) -> None:
        if self._shutdown_done:
            return
        with self._lock:
            self._shutting_down = True
            self._restart_pending.clear()
            self._pending_start.clear()
            self.scheduler.clear()
            ids = list(self._records.keys())
            managers: dict[str, ServerManager] = dict(self._servers)
        self._record_resource_event(
            "runtime_shutdown",
            "",
            {"instance_count": len(ids), "queued_cancelled": True},
        )
        self._health.shutdown()
        # Make sure every live record has a manager handle if one can exist.
        for iid in ids:
            with self._lock:
                record = self._records.get(iid)
                if record is None:
                    continue
                needs_manager = (
                    record.status_enum not in (InstanceStatus.STOPPED, InstanceStatus.FAILED, InstanceStatus.UNKNOWN)
                    and iid not in managers
                )
            if needs_manager:
                managers[iid] = self._server_for(iid)

        threads: list[threading.Thread] = []
        for iid in ids:
            with self._lock:
                record = self._records.get(iid)
                if record is None:
                    continue
                status = record.status_enum
                manager = managers.get(iid)
                has_pid = bool(record.pid)
            if status == InstanceStatus.UNKNOWN or (status == InstanceStatus.STOPPED and has_pid):
                target = self._shutdown_unknown
                args: tuple[Any, ...] = (iid, timeout)
            elif manager is not None and (
                status in ACTIVE_STATUSES or manager.state in ("starting", "running", "stopping", "error")
            ):
                target = self._shutdown_manager
                args = (iid, manager, timeout)
            else:
                continue
            thread = threading.Thread(
                target=target, args=args, name=f"runtime-shutdown-{iid}", daemon=True
            )
            thread.start()
            threads.append(thread)
        deadline = time.monotonic() + max(1.0, float(timeout) + 3.0)
        for thread in threads:
            remaining = max(0.05, deadline - time.monotonic())
            thread.join(timeout=remaining)
        # Normalize anything that completed outside signal handlers and persist.
        with self._lock:
            ids_after = list(self._records.keys())
        for iid in ids_after:
            self._persist(iid)
        with self._lock:
            self._shutdown_done = True
            self._notify_overview()

    def prepare_exit(self, *, stop: bool = True) -> None:
        """Prepare for application exit.

        ``stop=False`` is used when the user asked to keep the server running on
        exit: health threads stop, persisted state is kept as-is, and no process
        is signalled.
        """
        if stop:
            self.shutdown()
            return
        with self._lock:
            if self._shutdown_done:
                return
            self._shutting_down = True
            self._restart_pending.clear()
            self._pending_start.clear()
            self.scheduler.clear()
            ids = list(self._records.keys())
        self._health.shutdown()
        for iid in ids:
            self._persist(iid)
        with self._lock:
            self._shutdown_done = True


def if_empty(value: str, fallback: str) -> str:
    return value if value else fallback


__all__ = ["PRIMARY_INSTANCE_ID", "RuntimeOrchestrator"]
