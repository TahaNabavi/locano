"""Runtime telemetry snapshot types and helpers.

This module is intentionally small: it re-exports the canonical
:class:`TelemetrySnapshot` defined in :mod:`local_ai_studio.neural.types` and
adds helpers for converting system / server samples into Neural Studio-ready
snapshots. Keeping it separate avoids import cycles between ``types`` and the
event hub.
"""

from __future__ import annotations

from .types import TelemetrySnapshot

__all__ = ["TelemetrySnapshot"]


def snapshot_from_system_sample(sample: Any) -> TelemetrySnapshot:
    """Convert a :class:`~services.system.SystemSample` into a TelemetrySnapshot."""
    available: dict[str, bool] = {}
    cpu = None
    ram = None
    ram_total = None
    gpu = None
    vram = None
    vram_total = None
    gpu_temp = None
    server_rss = None

    try:
        cpu = float(getattr(sample, "cpu_percent", None) or 0.0)
        available["cpu_percent"] = True
    except (TypeError, ValueError):
        available["cpu_percent"] = False

    try:
        ram = int(getattr(sample, "ram_bytes", None) or 0)
        available["ram_bytes"] = True
    except (TypeError, ValueError):
        available["ram_bytes"] = False

    try:
        ram_total = int(getattr(sample, "ram_total_bytes", None) or 0)
        available["ram_total_bytes"] = True
    except (TypeError, ValueError):
        available["ram_total_bytes"] = False

    try:
        gpu = float(getattr(sample, "gpu_percent", None) or 0.0)
        available["gpu_percent"] = True
    except (TypeError, ValueError):
        available["gpu_percent"] = False

    try:
        vram = int(getattr(sample, "vram_bytes", None) or 0)
        available["vram_bytes"] = True
    except (TypeError, ValueError):
        available["vram_bytes"] = False

    try:
        vram_total = int(getattr(sample, "vram_total_bytes", None) or 0)
        available["vram_total_bytes"] = True
    except (TypeError, ValueError):
        available["vram_total_bytes"] = False

    try:
        gpu_temp = float(getattr(sample, "gpu_temp_c", None))
        available["gpu_temp_c"] = True
    except (TypeError, ValueError):
        available["gpu_temp_c"] = False

    try:
        server_rss = int(getattr(sample, "server_rss_bytes", None) or 0)
        available["server_rss_bytes"] = True
    except (TypeError, ValueError):
        available["server_rss_bytes"] = False

    return TelemetrySnapshot(
        cpu_percent=cpu,
        ram_bytes=ram,
        ram_total_bytes=ram_total,
        gpu_percent=gpu,
        vram_bytes=vram,
        vram_total_bytes=vram_total,
        gpu_temp_c=gpu_temp,
        server_rss_bytes=server_rss,
        available=available,
    )
