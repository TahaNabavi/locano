"""Runtime adapter contract and built-in adapters.

A runtime adapter describes how one backend family is launched/inspected. The
orchestrator never imports a concrete backend directly; it asks the registry for
an adapter by ``backend_id``. llama.cpp is implemented fully (process-managed
and capability-gated). An OpenAI-compatible adapter implements the contract for
already-running external endpoints (Ollama, vLLM, LM Studio, etc.) but is not
launched as a managed process; future process adapters can be registered without
changes to the orchestrator or UI.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..backends.base import BackendAdapter, BackendCapabilities, BuildResult, LogEvent, RuntimeConfig
from ..backends.llama_cpp import LlamaCppBackend
from ..core.errors import BackendError
from ..services.server import HealthResult, _default_probe_health, _default_probe_info
from .models import InstanceSpec

log = logging.getLogger(__name__)


class RuntimeAdapter(ABC):
    """Contract for a runtime family managed by the orchestrator."""

    backend_id: str = ""
    display_name: str = ""
    description: str = ""
    supports_process_management: bool = False

    health_path: str = "/health"
    models_path: str = "/v1/models"
    props_path: str = "/props"
    chat_path: str = "/v1/chat/completions"

    # ---- configuration / capabilities --------------------------------------------
    @abstractmethod
    def validate_spec(self, spec: InstanceSpec) -> None:
        """Validate spec specifics for this backend (raise BackendError)."""

    @abstractmethod
    def probe(self, executable: str, timeout: float = 30.0) -> BackendCapabilities:
        """Detect version and supported CLI options for an executable."""

    @abstractmethod
    def build_runtime(self, spec: InstanceSpec) -> RuntimeConfig:
        """Return the RuntimeConfig used to launch/query this instance."""

    @abstractmethod
    def build_launch(
        self, runtime: RuntimeConfig, caps: BackendCapabilities
    ) -> tuple[list[str], BuildResult]:
        """Return the full command line and build warnings."""

    @abstractmethod
    def parse_log_line(self, line: str) -> LogEvent | None:
        """Classify one line of process output."""

    # ---- probes -------------------------------------------------------------------
    def probe_health(self, base_url: str, timeout: float = 2.0) -> HealthResult:
        return _default_probe_health(base_url.rstrip("/") + self.health_path, timeout)

    def probe_info(self, base_url: str, timeout: float = 3.0) -> dict[str, Any]:
        return _default_probe_info(base_url.rstrip("/"), timeout)


class LlamaCppRuntimeAdapter(RuntimeAdapter):
    backend_id = "llama_cpp"
    display_name = "llama.cpp (llama-server)"
    description = "Managed local llama-server process with an OpenAI-compatible HTTP API."
    supports_process_management = True

    def __init__(self, backend: BackendAdapter | None = None) -> None:
        self.backend: BackendAdapter = backend or LlamaCppBackend()

    def validate_spec(self, spec: InstanceSpec) -> None:
        if (spec.backend_id or "llama_cpp") != self.backend_id:
            raise BackendError(f"Adapter {self.backend_id} cannot run backend {spec.backend_id!r}.")

    def probe(self, executable: str, timeout: float = 30.0) -> BackendCapabilities:
        return self.backend.probe(executable, timeout)

    def build_runtime(self, spec: InstanceSpec) -> RuntimeConfig:
        return spec.runtime_config()

    def build_launch(
        self, runtime: RuntimeConfig, caps: BackendCapabilities
    ) -> tuple[list[str], BuildResult]:
        if not caps.ok:
            raise BackendError(
                "The inference backend has not been validated. Configure it in Settings -> Inference."
            )
        result = self.backend.build_server_args(runtime, caps)
        return [caps.executable, *result.args], result

    def parse_log_line(self, line: str) -> LogEvent | None:
        return self.backend.parse_log_line(line)


class OpenAICompatibleRuntimeAdapter(RuntimeAdapter):
    """Contract implementation for already-running OpenAI-compatible endpoints.

    It validates an endpoint over HTTP and reads ``/v1/models`` / ``/health``.
    Process launch is intentionally not implemented because external servers
    (Ollama, vLLM, LM Studio) are owned outside the orchestrator; the registry
    advertises this capability clearly instead of pretending to manage them.
    """

    backend_id = "external_openai"
    display_name = "OpenAI-compatible endpoint (external)"
    description = "Already-running OpenAI-compatible server (Ollama, vLLM, LM Studio, ...)."
    supports_process_management = False

    def validate_spec(self, spec: InstanceSpec) -> None:
        if not spec.host:
            raise BackendError("Host is required for an external endpoint.")

    def probe(self, executable: str, timeout: float = 5.0) -> BackendCapabilities:
        # External endpoints are probed over HTTP, not via a CLI executable.
        caps = BackendCapabilities(
            backend_id=self.backend_id,
            executable=executable,
            probed_at=time.time(),
        )
        caps.error = "External endpoints are validated over HTTP, not through a CLI executable."
        return caps

    def build_runtime(self, spec: InstanceSpec) -> RuntimeConfig:
        return spec.runtime_config()

    def build_launch(
        self, runtime: RuntimeConfig, caps: BackendCapabilities
    ) -> tuple[list[str], BuildResult]:
        raise BackendError(
            "External OpenAI-compatible endpoints are not launched by the orchestrator."
        )

    def parse_log_line(self, line: str) -> LogEvent | None:
        return None


class RuntimeAdapterRegistry:
    def __init__(self, *, backend: BackendAdapter | None = None, include_external: bool = True) -> None:
        self._adapters: dict[str, RuntimeAdapter] = {}
        if backend is not None:
            self.register(LlamaCppRuntimeAdapter(backend))
        else:
            self.register(LlamaCppRuntimeAdapter(LlamaCppBackend()))
        if include_external:
            self.register(OpenAICompatibleRuntimeAdapter())

    def register(self, adapter: RuntimeAdapter) -> None:
        if not adapter.backend_id:
            raise ValueError("Runtime adapter must define backend_id")
        self._adapters[adapter.backend_id] = adapter

    def get(self, backend_id: str) -> RuntimeAdapter:
        key = str(backend_id or "llama_cpp")
        adapter = self._adapters.get(key)
        if adapter is None:
            raise BackendError(f"Unknown runtime backend: {key}")
        return adapter

    def has(self, backend_id: str) -> bool:
        return str(backend_id or "llama_cpp") in self._adapters

    def available(self, *, managed_only: bool = False) -> list[RuntimeAdapter]:
        adapters = list(self._adapters.values())
        if managed_only:
            adapters = [item for item in adapters if item.supports_process_management]
        return adapters


__all__ = [
    "LlamaCppRuntimeAdapter",
    "OpenAICompatibleRuntimeAdapter",
    "RuntimeAdapter",
    "RuntimeAdapterRegistry",
]
