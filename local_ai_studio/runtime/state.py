"""Lifecycle state machine for managed runtime instances.

The runtime layer owns a richer state set than the legacy single-server
manager. Every transition goes through :func:`validate_transition` so invalid
states (for example ``STOPPED -> RUNNING`` without real health) are rejected.
"""

from __future__ import annotations

from enum import Enum


class InstanceStatus(str, Enum):
    STOPPED = "stopped"
    QUEUED = "queued"
    STARTING = "starting"
    LOADING = "loading"
    READY = "ready"
    RUNNING = "running"
    IDLE = "idle"
    STOPPING = "stopping"
    FAILED = "failed"
    UNKNOWN = "unknown"


ACTIVE_STATUSES = frozenset(
    {
        InstanceStatus.STARTING,
        InstanceStatus.LOADING,
        InstanceStatus.READY,
        InstanceStatus.RUNNING,
        InstanceStatus.IDLE,
        InstanceStatus.STOPPING,
    }
)
LIVE_STATUSES = frozenset(
    {
        InstanceStatus.READY,
        InstanceStatus.RUNNING,
        InstanceStatus.IDLE,
    }
)
STARTABLE_STATUSES = frozenset({InstanceStatus.STOPPED, InstanceStatus.FAILED})
STOPPABLE_STATUSES = frozenset(
    {
        InstanceStatus.QUEUED,
        InstanceStatus.STARTING,
        InstanceStatus.LOADING,
        InstanceStatus.READY,
        InstanceStatus.RUNNING,
        InstanceStatus.IDLE,
        InstanceStatus.UNKNOWN,
    }
)


ALLOWED_TRANSITIONS: dict[InstanceStatus, frozenset[InstanceStatus]] = {
    InstanceStatus.STOPPED: frozenset(
        {
            InstanceStatus.QUEUED,
            InstanceStatus.STARTING,
            InstanceStatus.UNKNOWN,
            InstanceStatus.FAILED,
        }
    ),
    InstanceStatus.QUEUED: frozenset(
        {InstanceStatus.STARTING, InstanceStatus.STOPPED, InstanceStatus.FAILED}
    ),
    InstanceStatus.STARTING: frozenset(
        {InstanceStatus.LOADING, InstanceStatus.READY, InstanceStatus.STOPPING, InstanceStatus.FAILED}
    ),
    InstanceStatus.LOADING: frozenset(
        {InstanceStatus.READY, InstanceStatus.STOPPING, InstanceStatus.FAILED}
    ),
    InstanceStatus.READY: frozenset(
        {
            InstanceStatus.RUNNING,
            InstanceStatus.IDLE,
            InstanceStatus.STOPPING,
            InstanceStatus.FAILED,
        }
    ),
    InstanceStatus.RUNNING: frozenset(
        {
            InstanceStatus.READY,
            InstanceStatus.IDLE,
            InstanceStatus.STOPPING,
            InstanceStatus.FAILED,
        }
    ),
    InstanceStatus.IDLE: frozenset(
        {
            InstanceStatus.RUNNING,
            InstanceStatus.READY,
            InstanceStatus.STOPPING,
            InstanceStatus.FAILED,
        }
    ),
    InstanceStatus.STOPPING: frozenset({InstanceStatus.STOPPED, InstanceStatus.FAILED}),
    InstanceStatus.FAILED: frozenset(
        {
            InstanceStatus.QUEUED,
            InstanceStatus.STARTING,
            InstanceStatus.STOPPED,
            InstanceStatus.UNKNOWN,
        }
    ),
    InstanceStatus.UNKNOWN: frozenset(
        {InstanceStatus.STOPPING, InstanceStatus.STOPPED, InstanceStatus.FAILED}
    ),
}


STATUS_LABELS: dict[InstanceStatus, str] = {
    InstanceStatus.STOPPED: "Stopped",
    InstanceStatus.QUEUED: "Queued",
    InstanceStatus.STARTING: "Starting",
    InstanceStatus.LOADING: "Loading model",
    InstanceStatus.READY: "Ready",
    InstanceStatus.RUNNING: "Running",
    InstanceStatus.IDLE: "Idle",
    InstanceStatus.STOPPING: "Stopping",
    InstanceStatus.FAILED: "Failed",
    InstanceStatus.UNKNOWN: "Unknown",
}

STATUS_TONES: dict[InstanceStatus, str] = {
    InstanceStatus.STOPPED: "neutral",
    InstanceStatus.QUEUED: "warning",
    InstanceStatus.STARTING: "warning",
    InstanceStatus.LOADING: "warning",
    InstanceStatus.READY: "info",
    InstanceStatus.RUNNING: "success",
    InstanceStatus.IDLE: "info",
    InstanceStatus.STOPPING: "warning",
    InstanceStatus.FAILED: "danger",
    InstanceStatus.UNKNOWN: "warning",
}


class InvalidTransitionError(ValueError):
    """Raised when a caller tries to move an instance through an illegal state change."""

    def __init__(self, current: InstanceStatus, target: InstanceStatus) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Invalid runtime instance transition: {current.value} -> {target.value}"
        )


def coerce_status(value: "InstanceStatus | str") -> InstanceStatus:
    if isinstance(value, InstanceStatus):
        return value
    text = str(value or "").strip().lower()
    for status in InstanceStatus:
        if status.value == text:
            return status
    return InstanceStatus.UNKNOWN


def can_transition(current: "InstanceStatus | str", target: "InstanceStatus | str") -> bool:
    src = coerce_status(current)
    dst = coerce_status(target)
    if src == dst:
        return True
    return dst in ALLOWED_TRANSITIONS.get(src, frozenset())


def validate_transition(current: "InstanceStatus | str", target: "InstanceStatus | str") -> InstanceStatus:
    src = coerce_status(current)
    dst = coerce_status(target)
    if src == dst:
        return dst
    if dst not in ALLOWED_TRANSITIONS.get(src, frozenset()):
        raise InvalidTransitionError(src, dst)
    return dst


def status_label(status: "InstanceStatus | str") -> str:
    return STATUS_LABELS.get(coerce_status(status), str(status).title())


def status_tone(status: "InstanceStatus | str") -> str:
    return STATUS_TONES.get(coerce_status(status), "neutral")


def is_active(status: "InstanceStatus | str") -> bool:
    return coerce_status(status) in ACTIVE_STATUSES


__all__ = [
    "ACTIVE_STATUSES",
    "ALLOWED_TRANSITIONS",
    "InstanceStatus",
    "InvalidTransitionError",
    "LIVE_STATUSES",
    "STARTABLE_STATUSES",
    "STATUS_LABELS",
    "STATUS_TONES",
    "STOPPABLE_STATUSES",
    "can_transition",
    "coerce_status",
    "is_active",
    "status_label",
    "status_tone",
    "validate_transition",
]
