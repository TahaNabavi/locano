"""Vendor-agnostic GPU telemetry provider contract.

The existing ``GpuReader`` (NVML preferred, ``nvidia-smi`` fallback) remains
the low-level NVIDIA reader used by the Performance page. This module wraps it
in a provider interface so the resource monitoring engine never hard-depends
on NVIDIA: additional vendors can register a provider, and when no provider is
available every unsupported metric is explicitly reported as unavailable.

Per-process GPU memory is only reported when the driver actually exposes
process-level data (NVML running-process queries or ``nvidia-smi`` compute
apps). System-wide GPU utilization is never attributed to an individual
process or model.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .system import GpuInfo, GpuReader, GpuReading

log = logging.getLogger(__name__)


@dataclass
class GpuCapabilities:
    available: bool = False
    vendor: str = ""
    provider: str = ""
    backend: str = ""
    device_names: list[str] = field(default_factory=list)
    device_count: int = 0
    total_vram: int = 0
    driver: str = ""
    supports_utilization: bool = False
    supports_temperature: bool = False
    supports_power: bool = False
    supports_vram: bool = False
    supports_per_process_memory: bool = False
    per_process_reason: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "vendor": self.vendor,
            "provider": self.provider,
            "backend": self.backend,
            "device_names": list(self.device_names),
            "device_count": self.device_count,
            "total_vram": self.total_vram,
            "driver": self.driver,
            "supports_utilization": self.supports_utilization,
            "supports_temperature": self.supports_temperature,
            "supports_power": self.supports_power,
            "supports_vram": self.supports_vram,
            "supports_per_process_memory": self.supports_per_process_memory,
            "per_process_reason": self.per_process_reason,
            "reason": self.reason,
        }


@dataclass
class GpuProviderReading:
    available: bool = False
    util: float | None = None
    temp: float | None = None
    power_w: float | None = None
    vram_used: int | None = None
    vram_total: int | None = None
    reason: str = ""


@dataclass
class GpuProcessMemory:
    supported: bool = False
    reason: str = ""
    method: str = ""
    by_pid: dict[int, int] = field(default_factory=dict)
    queried_at: float = 0.0

    def bytes_for(self, pids: list[int]) -> int | None:
        if not self.supported:
            return None
        total = 0
        seen: set[int] = set()
        for pid in pids:
            try:
                ipid = int(pid)
            except (TypeError, ValueError):
                continue
            if ipid in seen:
                continue
            seen.add(ipid)
            total += int(self.by_pid.get(ipid, 0) or 0)
        return total


class GpuProvider:
    """Contract implemented by vendor-specific telemetry providers."""

    vendor: str = ""
    provider_name: str = ""

    def initialize(self) -> GpuCapabilities:  # pragma: no cover - interface
        raise NotImplementedError

    def read(self) -> GpuProviderReading:  # pragma: no cover - interface
        raise NotImplementedError

    def read_power(self) -> float | None:
        """Return total GPU power draw in watts when supported, else ``None``."""
        return None

    def per_process_memory(self) -> GpuProcessMemory:  # pragma: no cover - interface
        return GpuProcessMemory(supported=False, reason="Per-process GPU memory is not supported by this provider.")

    def shutdown(self) -> None:
        return None


class UnavailableGpuProvider(GpuProvider):
    """Provider used when no GPU telemetry source is available."""

    def __init__(self, reason: str = "No supported GPU telemetry provider available") -> None:
        self.vendor = "unknown"
        self.provider_name = "unavailable"
        self.reason = str(reason or "GPU telemetry unavailable")
        self._caps = GpuCapabilities(
            available=False,
            vendor="",
            provider=self.provider_name,
            reason=self.reason,
            per_process_reason=self.reason,
        )

    def initialize(self) -> GpuCapabilities:
        return self._caps

    def read(self) -> GpuProviderReading:
        return GpuProviderReading(available=False, reason=self.reason)

    def per_process_memory(self) -> GpuProcessMemory:
        return GpuProcessMemory(supported=False, reason=self.reason)


class NvidiaGpuProvider(GpuProvider):
    """NVIDIA telemetry built on the existing NVML / nvidia-smi reader."""

    vendor = "NVIDIA"
    provider_name = "nvidia"

    def __init__(self, reader: GpuReader | None = None, *, enabled: bool = True) -> None:
        self.reader = reader or GpuReader(enabled=enabled)
        self._lock = threading.Lock()
        self._initialized = False
        self._caps = GpuCapabilities(vendor=self.vendor, provider=self.provider_name)
        self._power_last_ts = 0.0
        self._power_last: float | None = None
        self._power_min_interval_s = 2.0

    def set_min_query_interval(self, seconds: float) -> None:
        self._power_min_interval_s = max(0.0, float(seconds))

    def initialize(self) -> GpuCapabilities:
        with self._lock:
            if self._initialized:
                return self._caps
            self._initialized = True
            info = self.reader.initialize()
            mode = str(getattr(self.reader, "_mode", "none") or "none")
            nvml = getattr(self.reader, "_nvml", None)
            power_supported = bool(
                info.available
                and mode == "nvml"
                and nvml is not None
                and hasattr(nvml, "nvmlDeviceGetPowerUsage")
            )
            per_process_supported = bool(info.available and mode in ("nvml", "smi"))
            per_process_reason = "" if per_process_supported else (
                info.reason or "Per-process GPU memory requires NVML or nvidia-smi"
            )
            self._caps = GpuCapabilities(
                available=bool(info.available),
                vendor=self.vendor,
                provider=self.provider_name,
                backend=str(info.backend or mode),
                device_names=[str(info.name)] if info.name else [],
                device_count=int(info.count or 0),
                total_vram=int(info.total_vram or 0),
                driver=str(info.driver or ""),
                supports_utilization=bool(info.available),
                supports_temperature=bool(info.available),
                supports_power=power_supported,
                supports_vram=bool(info.available),
                supports_per_process_memory=per_process_supported,
                per_process_reason=per_process_reason,
                reason=str(info.reason or ""),
            )
            return self._caps

    @property
    def info(self) -> GpuInfo:
        return self.reader.info

    def read(self) -> GpuProviderReading:
        info = self.reader.initialize()
        if not info.available:
            return GpuProviderReading(available=False, reason=info.reason)
        reading: GpuReading = self.reader.read()
        power = self._read_power()
        return GpuProviderReading(
            available=True,
            util=reading.util,
            temp=reading.temp,
            power_w=power,
            vram_used=reading.vram_used,
            vram_total=reading.vram_total,
            reason="",
        )

    # ---- optional power -------------------------------------------------------

    def read_power(self) -> float | None:
        return self._read_power()

    def _read_power(self) -> float | None:
        caps = self.initialize()
        if not caps.supports_power:
            return None
        now = time.monotonic()
        with self._lock:
            if self._power_last_ts and now - self._power_last_ts < self._power_min_interval_s:
                return self._power_last
        nvml = getattr(self.reader, "_nvml", None)
        handles = list(getattr(self.reader, "_handles", []) or [])
        if nvml is None or not handles:
            return None
        total_mw = 0.0
        found = False
        try:
            for handle in handles:
                try:
                    milliwatts = float(nvml.nvmlDeviceGetPowerUsage(handle))
                    if milliwatts > 0:
                        total_mw += milliwatts
                        found = True
                except Exception:
                    continue
        except Exception as exc:
            log.debug("GPU power query failed: %s", exc)
            found = False
        value = (total_mw / 1000.0) if found else None
        with self._lock:
            self._power_last_ts = now
            self._power_last = value
        return value

    # ---- per-process GPU memory ----------------------------------------------

    def per_process_memory(self) -> GpuProcessMemory:
        info = self.reader.initialize()
        now = time.time()
        if not info.available:
            return GpuProcessMemory(
                supported=False, reason=info.reason or "GPU unavailable", queried_at=now
            )
        mode = str(getattr(self.reader, "_mode", "none") or "none")
        if mode == "nvml":
            result = self._per_process_nvml()
            if result.supported:
                return result
            log.debug("NVML per-process query unavailable: %s", result.reason)
        if mode in ("nvml", "smi"):
            return self._per_process_smi()
        return GpuProcessMemory(
            supported=False,
            reason="The GPU backend does not expose process-level memory usage.",
            queried_at=now,
        )

    def _per_process_nvml(self) -> GpuProcessMemory:
        nvml = getattr(self.reader, "_nvml", None)
        handles = list(getattr(self.reader, "_handles", []) or [])
        now = time.time()
        if nvml is None or not handles:
            return GpuProcessMemory(supported=False, reason="NVML handles unavailable", queried_at=now)
        by_pid: dict[int, int] = {}
        queried_any = False
        total_limit = int(self.reader.info.total_vram or 0) * 2
        try:
            for handle in handles:
                for fn_name in (
                    "nvmlDeviceGetComputeRunningProcesses",
                    "nvmlDeviceGetGraphicsRunningProcesses",
                ):
                    fn = getattr(nvml, fn_name, None)
                    if fn is None:
                        continue
                    try:
                        entries = fn(handle)
                    except Exception:
                        continue
                    queried_any = True
                    for entry in entries or []:
                        pid = int(getattr(entry, "pid", 0) or 0)
                        used = getattr(entry, "usedGpuMemory", None)
                        if pid <= 0 or used is None:
                            continue
                        used_int = int(used)
                        if used_int < 0 or (total_limit and used_int > total_limit):
                            continue
                        by_pid[pid] = by_pid.get(pid, 0) + used_int
        except Exception as exc:
            return GpuProcessMemory(
                supported=False, reason=f"NVML process query failed: {exc}", queried_at=now
            )
        if not queried_any:
            return GpuProcessMemory(
                supported=False,
                reason="This NVML binding exposes no process-level GPU memory queries.",
                queried_at=now,
            )
        return GpuProcessMemory(
            supported=True, method="NVML", by_pid=by_pid, queried_at=now
        )

    def _per_process_smi(self) -> GpuProcessMemory:
        now = time.time()
        exe = getattr(self.reader, "_smi_exe", "") or shutil.which("nvidia-smi") or "nvidia-smi"
        try:
            proc = subprocess.run(
                [
                    exe,
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            if proc.returncode != 0:
                return GpuProcessMemory(
                    supported=False,
                    reason=(proc.stderr.strip() or f"nvidia-smi exited with {proc.returncode}"),
                    queried_at=now,
                )
            by_pid: dict[int, int] = {}
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = [part.strip() for part in line.split(",")]
                if len(parts) < 2:
                    continue
                try:
                    pid = int(float(parts[0]))
                    used_mb = float(parts[1])
                except ValueError:
                    continue
                if pid > 0 and used_mb >= 0:
                    by_pid[pid] = by_pid.get(pid, 0) + int(used_mb * 1024 * 1024)
            return GpuProcessMemory(
                supported=True, method="nvidia-smi", by_pid=by_pid, queried_at=now
            )
        except Exception as exc:
            return GpuProcessMemory(
                supported=False, reason=f"nvidia-smi process query failed: {exc}", queried_at=now
            )

    def shutdown(self) -> None:
        try:
            self.reader.shutdown()
        except Exception:
            pass


class GpuProviderRegistry:
    """Ordered registry of provider factories (extensible for AMD/Intel)."""

    def __init__(self) -> None:
        self._factories: list[tuple[str, Callable[..., GpuProvider]]] = []

    def register(self, name: str, factory: Callable[..., GpuProvider]) -> None:
        self._factories = [(n, f) for n, f in self._factories if n != name]
        self._factories.append((name, factory))

    def names(self) -> list[str]:
        return [name for name, _ in self._factories]

    def resolve(
        self,
        *,
        enabled: bool = True,
        reader: GpuReader | None = None,
    ) -> GpuProvider:
        if not enabled:
            return UnavailableGpuProvider("GPU monitoring is disabled")
        reason = ""
        for name, factory in self._factories:
            try:
                provider = factory(enabled=enabled, reader=reader)
                caps = provider.initialize()
                if caps.available:
                    return provider
                try:
                    provider.shutdown()
                except Exception:
                    pass
                reason = caps.reason
            except Exception as exc:
                reason = f"{name} provider failed: {exc}"
                log.debug("GPU provider %s failed: %s", name, exc)
        return UnavailableGpuProvider(
            reason or "No supported GPU telemetry provider found (NVIDIA checked; "
            "AMD/Intel providers are not implemented)"
        )


def default_gpu_provider_registry() -> GpuProviderRegistry:
    registry = GpuProviderRegistry()
    registry.register(
        "nvidia",
        lambda *, enabled=True, reader=None: NvidiaGpuProvider(reader, enabled=enabled),
    )
    return registry


def default_gpu_provider(*, enabled: bool = True, reader: GpuReader | None = None) -> GpuProvider:
    return default_gpu_provider_registry().resolve(enabled=enabled, reader=reader)


__all__ = [
    "GpuCapabilities",
    "GpuProcessMemory",
    "GpuProvider",
    "GpuProviderReading",
    "GpuProviderRegistry",
    "NvidiaGpuProvider",
    "UnavailableGpuProvider",
    "default_gpu_provider",
    "default_gpu_provider_registry",
]
