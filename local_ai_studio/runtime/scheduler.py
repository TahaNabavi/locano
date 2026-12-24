"""Smart Resource Scheduler: admission, priority queue and idle unload policy.

The scheduler is deliberately separated from process management. It only makes
decisions from an explicit resource state, a pre-launch memory estimate and the
configured budgets/policies. ``RuntimeOrchestrator`` owns the queue side
effects (launching, retrying, unloading) so existing lifecycle rules remain in
one place.

Admission outcomes:
* ``accepted`` - fits current resources and budgets without warnings.
* ``accepted_with_warning`` - allowed to start, but soft budget/config or
  metadata/telemetry caveats were found.
* ``queued`` - currently insufficient resources or the active-instance limit
  has been reached; the entry waits in the priority queue and is re-evaluated
  when resources are released.
* ``rejected`` - unsafe or impossible to admit (for example the estimate
  exceeds total physical capacity, verification is required but metadata is
  missing, or queueing is disabled). Raises ``InsufficientResourcesError`` in
  the orchestrator.

Budgets are soft policy targets. VRAM is never hard-capped by this module.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .budgets import (
    AlertThresholds,
    BudgetEvaluation,
    GlobalResourcePolicy,
    IdleUnloadPolicy,
    InstanceBudget,
    InstanceBudget as _InstanceBudget,
    SchedulerPolicy,
    coerce_priority,
    priority_rank,
)
from ..services.memory_estimator import PreLaunchReport, build_prelaunch_report

log = logging.getLogger(__name__)


def _default_state() -> "ResourceState":
    state = ResourceState(ts=time.time())
    try:
        import psutil

        vm = psutil.virtual_memory()
        state.ram_total_bytes = int(vm.total)
        state.ram_available_bytes = int(vm.available)
    except Exception:
        pass
    return state


@dataclass
class ResourceState:
    ts: float = field(default_factory=time.time)
    ram_total_bytes: int | None = None
    ram_available_bytes: int | None = None
    vram_total_bytes: int | None = None
    vram_available_bytes: int | None = None
    gpu_available: bool = False
    gpu_name: str = ""
    gpu_provider: str = ""
    gpu_reason: str = ""
    active_instances: int = 0

    @property
    def ram_used_percent(self) -> float | None:
        if self.ram_total_bytes and self.ram_available_bytes is not None:
            used = max(0, self.ram_total_bytes - self.ram_available_bytes)
            return used / self.ram_total_bytes * 100.0
        return None

    @property
    def vram_used_percent(self) -> float | None:
        if self.vram_total_bytes and self.vram_available_bytes is not None:
            used = max(0, self.vram_total_bytes - self.vram_available_bytes)
            return used / self.vram_total_bytes * 100.0
        return None

    @classmethod
    def from_snapshot(cls, snapshot: Any, *, active_instances: int = 0) -> "ResourceState":
        """Build from a ``GlobalResourceSample``-like object."""
        return cls(
            ts=float(getattr(snapshot, "ts", 0.0) or time.time()),
            ram_total_bytes=getattr(snapshot, "ram_total", None),
            ram_available_bytes=getattr(snapshot, "ram_available", None),
            vram_total_bytes=getattr(snapshot, "vram_total", None),
            vram_available_bytes=getattr(snapshot, "vram_available", None),
            gpu_available=bool(getattr(snapshot, "gpu_available", False)),
            gpu_name=str(getattr(snapshot, "gpu_name", "") or ""),
            gpu_provider=str(getattr(snapshot, "gpu_provider", "") or ""),
            gpu_reason=str(getattr(snapshot, "gpu_reason", "") or ""),
            active_instances=int(active_instances),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "ram_total_bytes": self.ram_total_bytes,
            "ram_available_bytes": self.ram_available_bytes,
            "vram_total_bytes": self.vram_total_bytes,
            "vram_available_bytes": self.vram_available_bytes,
            "gpu_available": self.gpu_available,
            "gpu_name": self.gpu_name,
            "gpu_provider": self.gpu_provider,
            "gpu_reason": self.gpu_reason,
            "active_instances": self.active_instances,
        }


@dataclass
class AdmissionDecision:
    instance_id: str = ""
    outcome: str = "accepted"  # accepted | accepted_with_warning | queued | rejected
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    report: Any = None
    queue_position: int | None = None
    retry_count: int = 0
    priority: str = "normal"
    estimated_ram_bytes: int = 0
    estimated_vram_bytes: int = 0
    available_ram_bytes: int | None = None
    available_vram_bytes: int | None = None
    is_restart: bool = False
    timestamp: float = field(default_factory=time.time)

    @property
    def accepted(self) -> bool:
        return self.outcome in ("accepted", "accepted_with_warning")

    @property
    def queued(self) -> bool:
        return self.outcome == "queued"

    @property
    def rejected(self) -> bool:
        return self.outcome == "rejected"

    @property
    def summary(self) -> str:
        parts: list[str] = []
        if self.reasons:
            parts.append("; ".join(self.reasons))
        if self.warnings:
            parts.append("Warnings: " + "; ".join(self.warnings))
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        report_dict = None
        if self.report is not None:
            if hasattr(self.report, "to_dict"):
                try:
                    report_dict = self.report.to_dict()
                except Exception:
                    report_dict = None
            elif isinstance(self.report, dict):
                report_dict = self.report
        return {
            "instance_id": self.instance_id,
            "outcome": self.outcome,
            "accepted": self.accepted,
            "queued": self.queued,
            "rejected": self.rejected,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "report": report_dict,
            "queue_position": self.queue_position,
            "retry_count": self.retry_count,
            "priority": self.priority,
            "estimated_ram_bytes": self.estimated_ram_bytes,
            "estimated_vram_bytes": self.estimated_vram_bytes,
            "available_ram_bytes": self.available_ram_bytes,
            "available_vram_bytes": self.available_vram_bytes,
            "is_restart": self.is_restart,
            "timestamp": self.timestamp,
            "summary": self.summary,
        }


@dataclass
class QueueEntry:
    instance_id: str
    requested_at: float = field(default_factory=time.time)
    priority: str = "normal"
    reason: str = ""
    spec: Any = None
    runtime_override: Any = None
    caps: Any = None
    attempts: int = 0
    max_retries: int = 3
    next_attempt_at: float = 0.0
    is_restart: bool = False
    last_decision: Any = None

    def to_summary(self, position: int | None = None) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "position": position,
            "priority": self.priority,
            "requested_at": self.requested_at,
            "waiting_s": max(0.0, time.time() - self.requested_at),
            "reason": self.reason,
            "attempts": self.attempts,
            "max_retries": self.max_retries,
            "next_attempt_at": self.next_attempt_at,
            "is_restart": self.is_restart,
            "decision": self.last_decision.to_dict() if self.last_decision is not None else None,
        }


@dataclass
class IdleUnloadAction:
    instance_id: str
    reason: str
    idle_for_s: float
    mode: str
    priority: str = "normal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "reason": self.reason,
            "idle_for_s": self.idle_for_s,
            "mode": self.mode,
            "priority": self.priority,
        }


def _config_params(spec: Any, runtime_override: Any = None) -> dict[str, Any]:
    def get(name: str, default: Any = None) -> Any:
        if runtime_override is not None:
            value = getattr(runtime_override, name, None)
            if value is not None:
                return value
        if spec is not None:
            value = getattr(spec, name, default)
            if value is not None:
                return value
        return default

    model_path = ""
    if runtime_override is not None:
        model_path = str(getattr(runtime_override, "model_path", "") or "")
    if not model_path and spec is not None:
        model_path = str(getattr(spec, "model_path", "") or "")
    model_name = ""
    if runtime_override is not None:
        model_name = str(getattr(runtime_override, "model_name", "") or "")
    if not model_name and spec is not None:
        model_name = str(getattr(spec, "model_name", "") or "")
    return {
        "model_path": model_path,
        "model_name": model_name,
        "context_size": int(get("context_size", 8192) or 8192),
        "gpu_layers": int(get("gpu_layers", 0) or 0),
        "threads": int(get("threads", 0) or 0),
        "parallel": int(get("parallel", 1) or 1),
        "batch_size": int(get("batch_size", 2048) or 2048),
        "ubatch_size": int(get("ubatch_size", 512) or 512),
        "flash_attn": str(get("flash_attn", "auto") or "auto"),
        "extra_args": str(get("extra_args", "") or ""),
    }


class ResourceScheduler:
    """Pure admission/queue/idle decisions plus persistence for policies."""

    def __init__(
        self,
        *,
        repo: Any | None = None,
        policy: GlobalResourcePolicy | None = None,
        scheduler_policy: SchedulerPolicy | None = None,
        idle_policy: IdleUnloadPolicy | None = None,
        state_provider: Callable[[], ResourceState] | None = None,
        budget_provider: Callable[[str], InstanceBudget | None] | None = None,
        spec_provider: Callable[[str], Any | None] | None = None,
        report_builder: Callable[..., PreLaunchReport] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.repo = repo
        self._lock = threading.RLock()
        self._clock = clock or time.time
        self._policy = policy or self._load("load_global_policy", GlobalResourcePolicy)
        self._scheduler_policy = scheduler_policy or self._load(
            "load_scheduler_policy", SchedulerPolicy
        )
        self._idle_policy = idle_policy or self._load("load_idle_policy", IdleUnloadPolicy)
        self._state_provider = state_provider
        self._budget_provider = budget_provider
        self._spec_provider = spec_provider
        self._report_builder = report_builder
        self._queue: dict[str, QueueEntry] = {}
        self._decisions: dict[str, AdmissionDecision] = {}

    def _load(self, method: str, cls: type) -> Any:
        if self.repo is not None:
            try:
                fn = getattr(self.repo, method, None)
                if callable(fn):
                    return fn()
            except Exception as exc:
                log.debug("Could not load %s from repository: %s", method, exc)
        return cls()

    # ================================================================== configuration

    @property
    def policy(self) -> GlobalResourcePolicy:
        with self._lock:
            return self._policy

    @property
    def scheduler_policy(self) -> SchedulerPolicy:
        with self._lock:
            return self._scheduler_policy

    @property
    def idle_policy(self) -> IdleUnloadPolicy:
        with self._lock:
            return self._idle_policy

    def set_policy(self, policy: GlobalResourcePolicy, *, persist: bool = True) -> None:
        with self._lock:
            self._policy = policy
        if persist and self.repo is not None:
            try:
                self.repo.save_global_policy(policy)
            except Exception as exc:
                log.warning("Could not persist global resource policy: %s", exc)

    def set_scheduler_policy(self, policy: SchedulerPolicy, *, persist: bool = True) -> None:
        with self._lock:
            self._scheduler_policy = policy
        if persist and self.repo is not None:
            try:
                self.repo.save_scheduler_policy(policy)
            except Exception as exc:
                log.warning("Could not persist scheduler policy: %s", exc)

    def set_idle_policy(self, policy: IdleUnloadPolicy, *, persist: bool = True) -> None:
        with self._lock:
            self._idle_policy = policy
        if persist and self.repo is not None:
            try:
                self.repo.save_idle_policy(policy)
            except Exception as exc:
                log.warning("Could not persist idle unload policy: %s", exc)

    def set_state_provider(self, provider: Callable[[], ResourceState] | None) -> None:
        with self._lock:
            self._state_provider = provider

    def set_budget_provider(
        self, provider: Callable[[str], InstanceBudget | None] | None
    ) -> None:
        with self._lock:
            self._budget_provider = provider

    def set_spec_provider(self, provider: Callable[[str], Any | None] | None) -> None:
        with self._lock:
            self._spec_provider = provider

    def set_report_builder(self, builder: Callable[..., PreLaunchReport] | None) -> None:
        with self._lock:
            self._report_builder = builder

    def _current_state(self, state: ResourceState | None = None) -> ResourceState:
        if state is not None:
            return state
        provider = self._state_provider
        if provider is not None:
            try:
                value = provider()
                if isinstance(value, ResourceState):
                    return value
            except Exception as exc:
                log.debug("Resource state provider failed: %s", exc)
        return _default_state()

    def _budget_for(self, instance_id: str) -> InstanceBudget | None:
        provider = self._budget_provider
        if provider is not None:
            try:
                budget = provider(instance_id)
                if isinstance(budget, InstanceBudget):
                    return budget
            except Exception as exc:
                log.debug("Budget provider failed: %s", exc)
        if self.repo is not None:
            try:
                return self.repo.get_budget(instance_id)
            except Exception:
                return None
        return None

    # ================================================================== reports / admission

    def build_report(
        self,
        instance_id: str,
        spec: Any,
        *,
        runtime_override: Any = None,
        state: ResourceState | None = None,
        budget: InstanceBudget | None = None,
    ) -> PreLaunchReport:
        state = self._current_state(state)
        policy = self.policy
        budget = budget if budget is not None else self._budget_for(instance_id)
        params = _config_params(spec, runtime_override)
        builder = self._report_builder
        if builder is not None:
            try:
                return builder(
                    instance_id=instance_id,
                    params=params,
                    state=state,
                    budget=budget,
                    policy=policy,
                    spec=spec,
                    runtime=runtime_override,
                )
            except Exception as exc:
                log.debug("Custom report builder failed, using default estimator: %s", exc)
        return build_prelaunch_report(
            params,
            instance_id=instance_id,
            available_ram_bytes=state.ram_available_bytes,
            total_ram_bytes=state.ram_total_bytes,
            available_vram_bytes=state.vram_available_bytes if state.gpu_available else None,
            total_vram_bytes=state.vram_total_bytes if state.gpu_available else None,
            gpu_available=bool(state.gpu_available),
            gpu_name=state.gpu_name,
            budget=budget,
            reserved_ram_bytes=policy.reserved_free_ram_bytes,
            reserved_vram_bytes=policy.reserved_free_vram_bytes,
            safety_margin_percent=policy.default_safety_margin_percent,
        )

    def estimate(
        self,
        instance_id: str,
        spec: Any,
        *,
        runtime_override: Any = None,
        state: ResourceState | None = None,
    ) -> PreLaunchReport:
        """Public pre-launch report (used by the UI) without changing config."""
        return self.build_report(
            instance_id, spec, runtime_override=runtime_override, state=state
        )

    def evaluate_launch(
        self,
        instance_id: str,
        spec: Any,
        *,
        runtime_override: Any = None,
        caps: Any = None,
        state: ResourceState | None = None,
        is_restart: bool = False,
        now: float | None = None,
    ) -> AdmissionDecision:
        state = self._current_state(state)
        policy = self.policy
        sched = self.scheduler_policy
        budget = self._budget_for(instance_id)
        priority = budget.priority if budget is not None else "normal"
        report = self.build_report(
            instance_id, spec, runtime_override=runtime_override, state=state, budget=budget
        )
        now = float(now if now is not None else self._clock())
        warnings: list[str] = []
        for item in report.warnings:
            text = str(item or "").strip()
            if text and text not in warnings:
                warnings.append(text)
        for evaluation in report.budget_evaluations:
            if evaluation.violated and evaluation.message:
                # Soft budgets are advisory at admission time.
                if evaluation.message not in warnings:
                    warnings.append(f"Soft budget: {evaluation.message}")
        if is_restart:
            # Restarts run the same checks; the message is kept for clarity.
            pass

        decision = AdmissionDecision(
            instance_id=instance_id,
            report=report,
            priority=priority,
            estimated_ram_bytes=int(report.estimated_ram_required_bytes or 0),
            estimated_vram_bytes=int(report.estimated_vram_required_bytes or 0),
            available_ram_bytes=state.ram_available_bytes,
            available_vram_bytes=state.vram_available_bytes,
            is_restart=is_restart,
            timestamp=now,
        )

        if not policy.enforce_admission or not sched.enabled:
            decision.outcome = "accepted_with_warning" if warnings else "accepted"
            decision.warnings = warnings
            decision.reasons.append(
                "Admission enforcement is disabled." if not policy.enforce_admission
                else "Scheduler is disabled; launch allowed without admission checks."
            )
            self._remember(decision)
            return decision

        hard_reasons: list[str] = []
        queue_reasons: list[str] = []

        # ---- verification requirement --------------------------------------
        if policy.require_verified_estimate and not report.metadata_available:
            hard_reasons.append(
                "Verified GGUF metadata is required by policy, but the estimate is "
                f"unverified ({report.insufficient_metadata_reason or 'metadata unavailable'})."
            )

        # ---- active instance cap -------------------------------------------
        if policy.max_active_instances > 0:
            queued_ahead = sum(
                1 for iid in self._queue if iid != instance_id
            )
            if state.active_instances + queued_ahead >= policy.max_active_instances:
                queue_reasons.append(
                    f"Maximum active instances ({policy.max_active_instances}) reached "
                    f"({state.active_instances} active)."
                )

        # ---- RAM ------------------------------------------------------------
        if report.fits_ram is False:
            usable_total_ram = None
            if state.ram_total_bytes:
                usable_total_ram = max(0, state.ram_total_bytes - policy.reserved_free_ram_bytes)
            needed = int(report.estimated_ram_required_bytes or 0)
            if usable_total_ram is not None and needed > usable_total_ram:
                hard_reasons.append(
                    f"Estimated RAM need ({needed / (1024 * 1024):.0f} MiB) exceeds total usable "
                    f"system memory ({usable_total_ram / (1024 * 1024):.0f} MiB)."
                )
            else:
                queue_reasons.append(
                    f"Insufficient available system memory: estimated need "
                    f"{needed / (1024 * 1024):.0f} MiB, available "
                    f"{(state.ram_available_bytes or 0) / (1024 * 1024):.0f} MiB."
                )

        # ---- VRAM -----------------------------------------------------------
        if report.fits_vram is False:
            usable_total_vram = None
            if state.vram_total_bytes:
                usable_total_vram = max(
                    0, state.vram_total_bytes - policy.reserved_free_vram_bytes
                )
            needed = int(report.estimated_vram_required_bytes or 0)
            if usable_total_vram is not None and needed > usable_total_vram:
                hard_reasons.append(
                    f"Estimated VRAM need ({needed / (1024 * 1024):.0f} MiB) exceeds total usable "
                    f"VRAM ({usable_total_vram / (1024 * 1024):.0f} MiB); reduce GPU offload, "
                    "context or choose a smaller quantization."
                )
            else:
                queue_reasons.append(
                    f"Insufficient available VRAM: estimated need "
                    f"{needed / (1024 * 1024):.0f} MiB, available "
                    f"{(state.vram_available_bytes or 0) / (1024 * 1024):.0f} MiB."
                )
        elif int(report.estimated_vram_required_bytes or 0) > 0 and not state.gpu_available:
            warnings.append(
                "GPU telemetry is unavailable; VRAM fit could not be verified "
                "(launch is allowed with a warning)."
            )

        decision.warnings = self._dedupe(warnings)
        if hard_reasons:
            decision.outcome = "rejected"
            decision.reasons = hard_reasons
            self._remember(decision)
            return decision
        if queue_reasons:
            if policy.allow_queue and sched.enabled:
                with self._lock:
                    others = sum(1 for iid in self._queue if iid != instance_id)
                    if others >= sched.max_queue_size:
                        decision.outcome = "rejected"
                        decision.reasons = [
                            *queue_reasons,
                            f"Scheduler queue is full ({sched.max_queue_size} entries).",
                        ]
                        self._remember(decision)
                        return decision
                decision.outcome = "queued"
                decision.reasons = queue_reasons
                self._remember(decision)
                return decision
            decision.outcome = "rejected"
            decision.reasons = [
                *queue_reasons,
                "Queueing is disabled by the scheduler policy.",
            ]
            self._remember(decision)
            return decision

        decision.outcome = "accepted_with_warning" if decision.warnings else "accepted"
        if not decision.reasons:
            decision.reasons = [
                f"Estimated RAM {decision.estimated_ram_bytes / (1024 * 1024):.0f} MiB and "
                f"VRAM {decision.estimated_vram_bytes / (1024 * 1024):.0f} MiB fit available "
                "resources."
            ]
        self._remember(decision)
        return decision

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in items:
            text = str(item or "").strip()
            if text and text not in seen:
                seen.add(text)
                result.append(text)
        return result

    def _remember(self, decision: AdmissionDecision) -> None:
        with self._lock:
            self._decisions[decision.instance_id] = decision

    def last_decision(self, instance_id: str) -> AdmissionDecision | None:
        with self._lock:
            return self._decisions.get(instance_id)

    def decisions(self) -> dict[str, AdmissionDecision]:
        with self._lock:
            return dict(self._decisions)

    # ================================================================== queue

    def enqueue(self, entry: QueueEntry) -> QueueEntry:
        with self._lock:
            existing = self._queue.get(entry.instance_id)
            if existing is not None:
                entry.attempts = max(entry.attempts, existing.attempts)
                entry.max_retries = existing.max_retries
                entry.requested_at = existing.requested_at
            entry.priority = coerce_priority(entry.priority)
            if entry.last_decision is not None:
                entry.reason = entry.last_decision.summary or entry.reason
            entry.last_decision = entry.last_decision or self._decisions.get(entry.instance_id)
            entry.max_retries = max(0, int(entry.max_retries or self.scheduler_policy.max_retries))
            self._queue[entry.instance_id] = entry
        return entry

    def _sorted_locked(self) -> list[QueueEntry]:
        return sorted(
            self._queue.values(),
            key=lambda e: (priority_rank(e.priority), e.requested_at, e.instance_id),
        )

    def queue_entries(self) -> list[QueueEntry]:
        with self._lock:
            return self._sorted_locked()

    def queue_summaries(self) -> list[dict[str, Any]]:
        with self._lock:
            entries = self._sorted_locked()
            return [entry.to_summary(position=idx + 1) for idx, entry in enumerate(entries)]

    def queue_size(self) -> int:
        with self._lock:
            return len(self._queue)

    def is_queued(self, instance_id: str) -> bool:
        with self._lock:
            return instance_id in self._queue

    def queue_position(self, instance_id: str) -> int | None:
        with self._lock:
            for idx, entry in enumerate(self._sorted_locked()):
                if entry.instance_id == instance_id:
                    return idx + 1
        return None

    def get_entry(self, instance_id: str) -> QueueEntry | None:
        with self._lock:
            return self._queue.get(instance_id)

    def pop(self, instance_id: str) -> QueueEntry | None:
        with self._lock:
            return self._queue.pop(instance_id, None)

    def cancel(self, instance_id: str) -> bool:
        with self._lock:
            return self._queue.pop(instance_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._queue.clear()

    def retry_entry(
        self, instance_id: str, reason: str, *, now: float | None = None, delay_s: float | None = None
    ) -> QueueEntry | None:
        """Record a failed queue-triggered launch with bounded retries."""
        now = float(now if now is not None else self._clock())
        sched = self.scheduler_policy
        with self._lock:
            entry = self._queue.get(instance_id)
            if entry is None:
                return None
            entry.attempts += 1
            max_retries = min(int(entry.max_retries or sched.max_retries), int(sched.max_retries))
            entry.max_retries = max_retries
            entry.reason = reason
            if entry.attempts > max_retries:
                self._queue.pop(instance_id, None)
                return None
            delay = sched.retry_delay_s if delay_s is None else float(delay_s)
            entry.next_attempt_at = now + max(0.0, delay) * entry.attempts
            return entry

    def reevaluate_queue(
        self, *, now: float | None = None, state: ResourceState | None = None
    ) -> list[tuple[QueueEntry, AdmissionDecision]]:
        """Re-evaluate due queue entries. Returns entries whose outcome changed.

        Accepted entries stay queued until the orchestrator pops them; rejected
        entries are returned so the orchestrator can fail/remove them. Entries
        still ``queued`` are updated in place and not returned.
        """
        now = float(now if now is not None else self._clock())
        with self._lock:
            entries = self._sorted_locked()
        current_state = self._current_state(state)
        changed: list[tuple[QueueEntry, AdmissionDecision]] = []
        for entry in entries:
            if entry.next_attempt_at and now < entry.next_attempt_at:
                continue
            spec = entry.spec
            provider = self._spec_provider
            if provider is not None:
                try:
                    live_spec = provider(entry.instance_id)
                    if live_spec is not None:
                        spec = live_spec
                except Exception:
                    pass
            if spec is None:
                continue
            decision = self.evaluate_launch(
                entry.instance_id,
                spec,
                runtime_override=entry.runtime_override,
                caps=entry.caps,
                state=current_state,
                is_restart=entry.is_restart,
                now=now,
            )
            with self._lock:
                queued_entry = self._queue.get(entry.instance_id)
                if queued_entry is None:
                    continue
                queued_entry.last_decision = decision
                queued_entry.reason = decision.summary or queued_entry.reason
                if decision.outcome == "queued":
                    continue
                changed.append((queued_entry, decision))
        return changed

    # ================================================================== idle unload

    def evaluate_idle_unload(
        self,
        records: list[Any],
        *,
        now: float | None = None,
        state: ResourceState | None = None,
        active_by_instance: dict[str, int] | None = None,
        global_active_requests: int | None = None,
        cpu_by_instance: dict[str, float | None] | None = None,
        memory_by_instance: dict[str, int | None] | None = None,
        queue_waiting: bool | None = None,
        thresholds: AlertThresholds | None = None,
    ) -> list[IdleUnloadAction]:
        policy = self.idle_policy
        if not policy.enabled:
            return []
        now = float(now if now is not None else self._clock())
        state = self._current_state(state)
        waiting = bool(self._queue) if queue_waiting is None else bool(queue_waiting)
        global_policy = self.policy
        pressure = False
        ram_pct = state.ram_used_percent
        vram_pct = state.vram_used_percent
        if ram_pct is not None and ram_pct >= global_policy.max_ram_utilization_percent:
            pressure = True
        if vram_pct is not None and vram_pct >= global_policy.max_vram_utilization_percent:
            pressure = True
        if (
            state.ram_available_bytes is not None
            and state.ram_available_bytes < global_policy.reserved_free_ram_bytes
        ):
            pressure = True
        if (
            state.vram_available_bytes is not None
            and state.vram_available_bytes < global_policy.reserved_free_vram_bytes
        ):
            pressure = True
        if thresholds is not None:
            if ram_pct is not None and ram_pct >= thresholds.ram_high_percent:
                pressure = True
            if vram_pct is not None and vram_pct >= thresholds.vram_high_percent:
                pressure = True

        if policy.mode == "when_resources_needed" and not (waiting or pressure):
            return []

        actions: list[IdleUnloadAction] = []
        live_statuses = ("ready", "running", "idle")
        for record in records:
            iid = str(getattr(record, "instance_id", "") or "")
            if not iid:
                continue
            status_obj = getattr(record, "status", "")
            status = str(getattr(status_obj, "value", status_obj) or "").lower()
            if status not in live_statuses:
                continue
            budget = self._budget_for(iid)
            priority = budget.priority if budget is not None else "normal"
            if policy.is_protected(iid, is_primary=bool(getattr(record, "is_primary", False))):
                continue
            if budget is not None and budget.protected:
                continue
            if priority == "critical":
                # Critical instances are never auto-unloaded by the idle policy.
                continue

            # ---- never unload during active inference ----------------------
            if active_by_instance is not None:
                if int(active_by_instance.get(iid, 0) or 0) > 0:
                    continue
                real_activity_known = True
            elif global_active_requests is not None:
                if int(global_active_requests or 0) > 0:
                    # Attribution unknown: conservatively assume this instance
                    # could be serving the active request.
                    continue
                real_activity_known = False
            else:
                real_activity_known = False

            last = getattr(record, "last_activity_at", None) or getattr(record, "started_at", None)
            if last is None:
                continue
            idle_for = now - float(last)
            if idle_for < policy.idle_seconds:
                continue
            if idle_for < policy.active_guard_seconds and not real_activity_known:
                continue

            cpu = None
            if cpu_by_instance is not None:
                cpu = cpu_by_instance.get(iid)
            cpu_recent = cpu is not None and float(cpu) > policy.active_cpu_percent
            if not real_activity_known:
                # Conservative fallback without per-instance request tracking:
                # require the idle lifecycle state and negligible recent CPU.
                if status != "idle":
                    continue
                if cpu_recent:
                    continue
            else:
                # Even with request tracking, never unload a busy process.
                if cpu_recent and status != "idle":
                    continue

            if policy.mode == "idle_timeout":
                reason = f"Idle for {idle_for:.0f}s (policy idle_timeout, limit {policy.idle_seconds:.0f}s)."
            else:
                why = []
                if waiting:
                    why.append("queued launch is waiting")
                if pressure:
                    why.append("resource pressure detected")
                reason = (
                    f"Idle for {idle_for:.0f}s and {' and '.join(why) or 'resources needed'} "
                    "(policy when_resources_needed)."
                )
            actions.append(
                IdleUnloadAction(
                    instance_id=iid,
                    reason=reason,
                    idle_for_s=idle_for,
                    mode=policy.mode,
                    priority=priority,
                )
            )
        return actions

    # ================================================================== inspection

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            entries = self._sorted_locked()
            queue = [entry.to_summary(position=idx + 1) for idx, entry in enumerate(entries)]
            decisions = {iid: d.to_dict() for iid, d in self._decisions.items()}
        return {
            "policy": self.policy.to_dict(),
            "scheduler_policy": self.scheduler_policy.to_dict(),
            "idle_policy": self.idle_policy.to_dict(),
            "queue": queue,
            "queue_size": len(queue),
            "decisions": decisions,
        }


__all__ = [
    "AdmissionDecision",
    "IdleUnloadAction",
    "QueueEntry",
    "ResourceScheduler",
    "ResourceState",
]
