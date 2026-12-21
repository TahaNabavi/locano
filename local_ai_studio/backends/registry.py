"""Backend registry.

Only adapters that are actually implemented are registered. To add a local
engine, implement ``BackendAdapter`` and add it to ``_BACKENDS``; nothing else
in the application imports a concrete backend class directly.
"""

from __future__ import annotations

from .base import BackendAdapter, BackendCapabilities, BuildResult, LogEvent, RuntimeConfig
from .llama_cpp import (
    LlamaCppBackend,
    load_cached_capabilities,
    save_cached_capabilities,
)

_BACKENDS: dict[str, BackendAdapter] = {
    "llama_cpp": LlamaCppBackend(),
}

DEFAULT_BACKEND_ID = "llama_cpp"


def get_backend(backend_id: str = DEFAULT_BACKEND_ID) -> BackendAdapter:
    try:
        return _BACKENDS[backend_id]
    except KeyError as exc:
        raise KeyError(f"Unknown inference backend: {backend_id}") from exc


def available_backends() -> list[BackendAdapter]:
    return list(_BACKENDS.values())


__all__ = [
    "BackendAdapter",
    "BackendCapabilities",
    "BuildResult",
    "DEFAULT_BACKEND_ID",
    "LogEvent",
    "RuntimeConfig",
    "available_backends",
    "get_backend",
    "load_cached_capabilities",
    "save_cached_capabilities",
]
