"""Backend adapters for Neural Studio.

Each adapter translates backend-specific primitives into the backend-independent
types in ``neural.types``. The llama.cpp adapter merges GGUF metadata (from disk)
with live server capabilities and inference events.
"""

from __future__ import annotations

from typing import Any

from ...gguf.reader import GgufInfo
from ..architecture import ArchitectureBuilder
from ..capability import NeuralStudioCapabilities
from ..events import InferenceEventHub, InferenceObserver
from ..types import ArchitectureMetadata
from ..capability import NeuralStudioCapabilities, CapabilityReport


class LlamaCppAdapter:
    """Adapts llama.cpp (GGUF on disk + HTTP server) to Neural Studio types."""

    def __init__(
        self,
        gguf_info: GgufInfo | None,
        hub: InferenceEventHub | None = None,
        base_url: str | None = None,
    ) -> None:
        self.gguf_info = gguf_info
        self.hub = hub
        self.base_url = base_url

    def build_architecture(self) -> ArchitectureMetadata:
        if self.gguf_info is None:
            from ..types import ArchitectureMetadata
            return ArchitectureMetadata(note="No GGUF info available; model not loaded or not a GGUF.")
        builder = ArchitectureBuilder(self.gguf_info)
        return builder.build()

    def detect_capabilities(self, timeout: float = 8.0) -> CapabilityReport:
        caps = NeuralStudioCapabilities(gguf_info=self.gguf_info, base_url=self.base_url)
        caps.merge_gguf()
        if self.base_url:
            return caps.probe_backend(timeout=timeout)
        return caps.report()

    def observer_for(self, kind: str, model: str) -> InferenceObserver | None:
        if self.hub is None:
            return None
        return InferenceObserver(self.hub, kind=kind, model=model)

    def runtime_merger(self, architecture: ArchitectureMetadata | None = None) -> Any:
        from ..neural.architecture import RuntimeTelemetryMerger
        arch = architecture or self.build_architecture()
        return RuntimeTelemetryMerger(arch)
