"""Neural Studio: architecture inspection, live inference visualization and instrumentation.

This package keeps all backend-independent data models, protocols and helpers in one place
so the UI can reason about a model without knowing which backend produced the data.

The guiding principle is *technical honesty*: nothing is ever fabricated. Fields that the
backend does not expose stay ``None`` or empty, and capability detection reports what is
actually available so the UI can render honest "unsupported/unavailable" states instead of
derived placeholders.
"""

from __future__ import annotations

from .types import (
    ArchitectureMetadata,
    AttentionData,
    ActivationData,
    InferenceEvent,
    InferenceLifecycle,
    InferenceMetrics,
    MoERoutingData,
    RequestStart,
    TokenEvent,
    TensorComponent,
    CapabilityFlags,
    StreamChannel,
)
from .capability import CapabilityProbe, CapabilityReport
from .architecture import ArchitectureBuilder, RuntimeTelemetryMerger
from .events import InferenceEventHub, InferenceObserver
from .metrics import TelemetrySnapshot

log = __import__("logging").getLogger(__name__)

__all__ = [
    "ArchitectureMetadata",
    "AttentionData",
    "ActivationData",
    "InferenceEvent",
    "InferenceLifecycle",
    "InferenceMetrics",
    "MoERoutingData",
    "RequestStart",
    "TokenEvent",
    "TensorComponent",
    "CapabilityFlags",
    "StreamChannel",
    "CapabilityProbe",
    "CapabilityReport",
    "ArchitectureBuilder",
    "RuntimeTelemetryMerger",
    "InferenceEventHub",
    "InferenceObserver",
    "TelemetrySnapshot",
]
