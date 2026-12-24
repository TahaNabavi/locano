"""Multi-model runtime layer: orchestrator, adapters, ports, processes, logs, health."""

from .adapter import (
    LlamaCppRuntimeAdapter,
    OpenAICompatibleRuntimeAdapter,
    RuntimeAdapter,
    RuntimeAdapterRegistry,
)
from .budgets import (
    AlertThresholds,
    BudgetEvaluation,
    BudgetEvaluator,
    GlobalResourcePolicy,
    IdleUnloadPolicy,
    InstanceBudget,
    MonitoringSettings,
    SchedulerPolicy,
)
from .health import HealthMonitor
from .logs import RuntimeLogManager
from .models import InstanceRecord, InstanceSpec
from .orchestrator import PRIMARY_INSTANCE_ID, RuntimeOrchestrator
from .persistence import ResourceRepository, RuntimeInstanceRepository
from .ports import PortManager
from .process import ProcessManager, is_pid_alive, verify_process_ownership
from .scheduler import (
    AdmissionDecision,
    IdleUnloadAction,
    QueueEntry,
    ResourceScheduler,
    ResourceState,
)
from .state import (
    ALLOWED_TRANSITIONS,
    InstanceStatus,
    InvalidTransitionError,
    can_transition,
    coerce_status,
    is_active,
    status_label,
    status_tone,
    validate_transition,
)

__all__ = [
    "ALLOWED_TRANSITIONS",
    "AdmissionDecision",
    "AlertThresholds",
    "BudgetEvaluation",
    "BudgetEvaluator",
    "GlobalResourcePolicy",
    "HealthMonitor",
    "IdleUnloadAction",
    "IdleUnloadPolicy",
    "InstanceBudget",
    "InstanceRecord",
    "InstanceSpec",
    "InstanceStatus",
    "InvalidTransitionError",
    "LlamaCppRuntimeAdapter",
    "MonitoringSettings",
    "OpenAICompatibleRuntimeAdapter",
    "PRIMARY_INSTANCE_ID",
    "PortManager",
    "ProcessManager",
    "QueueEntry",
    "ResourceRepository",
    "ResourceScheduler",
    "ResourceState",
    "RuntimeAdapter",
    "RuntimeAdapterRegistry",
    "RuntimeInstanceRepository",
    "RuntimeLogManager",
    "RuntimeOrchestrator",
    "SchedulerPolicy",
    "can_transition",
    "coerce_status",
    "is_active",
    "is_pid_alive",
    "status_label",
    "status_tone",
    "validate_transition",
    "verify_process_ownership",
]
