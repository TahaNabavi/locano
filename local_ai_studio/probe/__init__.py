"""Locano Probe integration layer.

Wires the native GGML probe (named-pipe IPC) into the Neural Studio runtime.
Capture is opt-in: no tensor data is captured unless the user explicitly enables it.
"""

from __future__ import annotations

__all__ = []

try:  # pragma: no cover - manager requires Windows + PySide6
    from .manager import ProbeIntegrationManager  # noqa: F401
except Exception:  # pragma: no cover - optional integration layer
    ProbeIntegrationManager = None  # type: ignore[assignment]
