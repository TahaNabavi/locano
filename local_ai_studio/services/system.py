"""Real performance metrics: CPU/RAM via psutil, GPU via NVML (nvidia-smi fallback),
plus a tracker for live inference throughput."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import psutil
from PySide6.QtCore import QObject, QTimer, Signal

log = logging.getLogger(__name__)


@dataclass
class GpuInfo:
    available: bool = False
    name: str = ""
    count: int = 0
    total_vram: int = 0
    driver: str = ""
    backend: str = ""
    reason: str = ""


@dataclass
class GpuReading:
    util: float | None = None
    temp: float | None = None
    vram_used: int | None = None
    vram_total: int | None = None


@dataclass
class SystemSample:
    ts: float = 0.0
    cpu_percent: float = 0.0
    ram_used: int = 0
    ram_total: int = 0
    ram_percent: float = 0.0
    gpu_available: bool = False
    gpu_util: float | None = None
    gpu_temp: float | None = None
    vram_used: int | None = None
    vram_total: int | None = None
    vram_percent: float | None = None
    server_rss: int | None = None
    gen_tps: float | None = None
    active_requests: int = 0
    gpu_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_csv_row(self) -> list[str]:
        def num(value: float | None, digits: int = 2) -> str:
            return "" if value is None else f"{value:.{digits}f}"

        def integer(value: int | None) -> str:
            return "" if value is None else str(int(value))

        return [
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.ts)) + f".{int((self.ts % 1) * 1000):03d}",
            num(self.cpu_percent, 1),
            integer(self.ram_used),
            integer(self.ram_total),
            num(self.ram_percent, 1),
            num(self.gpu_util, 1),
            num(self.gpu_temp, 1),
            integer(self.vram_used),
            integer(self.vram_total),
            num(self.vram_percent, 1),
            integer(self.server_rss),
            num(self.gen_tps, 2),
            integer(self.active_requests),
        ]

    @staticmethod
    def from_db_row(row: dict[str, Any]) -> "SystemSample":
        ts = float(row.get("ts") or 0.0)
        ram_used = row.get("ram_used")
        ram_total = row.get("ram_total")
        ram_pct = (ram_used / ram_total * 100.0) if ram_used and ram_total else 0.0
        vram_used = row.get("vram_used")
        vram_total = row.get("vram_total")
        vram_pct = (vram_used / vram_total * 100.0) if vram_used is not None and vram_total else None
        return SystemSample(
            ts=ts,
            cpu_percent=float(row.get("cpu") or 0.0),
            ram_used=int(ram_used or 0),
            ram_total=int(ram_total or 0),
            ram_percent=ram_pct,
            gpu_available=row.get("gpu_util") is not None or row.get("vram_total") is not None,
            gpu_util=row.get("gpu_util"),
            gpu_temp=row.get("gpu_temp"),
            vram_used=vram_used,
            vram_total=vram_total,
            vram_percent=vram_pct,
            server_rss=row.get("server_rss"),
            gen_tps=row.get("gen_tps"),
            active_requests=int(row.get("active_requests") or 0),
        )


CSV_HEADER = [
    "timestamp", "cpu_percent", "ram_used_bytes", "ram_total_bytes", "ram_percent",
    "gpu_util_percent", "gpu_temp_c", "vram_used_bytes", "vram_total_bytes",
    "vram_percent", "server_rss_bytes", "gen_tokens_per_sec", "active_requests",
]


class GpuReader:
    """Reads NVIDIA GPU telemetry. Prefers NVML; falls back to nvidia-smi."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.info = GpuInfo()
        self._nvml: Any = None
        self._handles: list[Any] = []
        self._mode = "none"
        self._initialized = False
        self._lock = threading.Lock()

    def initialize(self) -> GpuInfo:
        with self._lock:
            if self._initialized:
                return self.info
            self._initialized = True
            if not self.enabled:
                self.info = GpuInfo(available=False, reason="GPU monitoring is disabled in Settings → Performance")
                return self.info
            if self._try_nvml():
                return self.info
            if self._try_nvidia_smi():
                return self.info
            if not self.info.reason:
                self.info = GpuInfo(available=False, reason="No NVIDIA GPU or driver detected")
            return self.info

    def _try_nvml(self) -> bool:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            count = int(pynvml.nvmlDeviceGetCount())
            if count <= 0:
                self.info = GpuInfo(available=False, reason="NVML found no NVIDIA devices")
                return False
            handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
            name = _decode(pynvml.nvmlDeviceGetName(handles[0]))
            total = 0
            for handle in handles:
                total += int(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
            driver = _decode(pynvml.nvmlSystemGetDriverVersion())
            self._nvml = pynvml
            self._handles = handles
            self._mode = "nvml"
            display = name if count == 1 else f"{name} (+{count - 1} more)"
            self.info = GpuInfo(
                available=True, name=display, count=count, total_vram=total,
                driver=driver, backend="NVML",
            )
            return True
        except Exception as exc:
            log.info("NVML unavailable: %s", exc)
            self._nvml = None
            return False

    def _try_nvidia_smi(self) -> bool:
        exe = shutil.which("nvidia-smi")
        if not exe:
            self.info = GpuInfo(available=False, reason="No NVIDIA GPU or driver detected")
            return False
        try:
            proc = subprocess.run(
                [
                    exe, "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or f"exit code {proc.returncode}")
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError("no GPU rows returned")
            total = 0
            name = ""
            driver = ""
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                if not name:
                    name = parts[0]
                    driver = parts[2]
                total += int(float(parts[1]) * 1024 * 1024)
            count = len(lines)
            self._mode = "smi"
            self._smi_exe = exe  # type: ignore[attr-defined]
            display = name if count == 1 else f"{name} (+{count - 1} more)"
            self.info = GpuInfo(
                available=True, name=display, count=count, total_vram=total,
                driver=driver, backend="nvidia-smi",
            )
            return True
        except Exception as exc:
            log.info("nvidia-smi unavailable: %s", exc)
            self.info = GpuInfo(available=False, reason="No NVIDIA GPU or driver detected")
            return False

    def read(self) -> GpuReading:
        if not self._initialized:
            self.initialize()
        if not self.info.available:
            return GpuReading()
        if self._mode == "nvml":
            return self._read_nvml()
        if self._mode == "smi":
            return self._read_smi()
        return GpuReading()

    def _read_nvml(self) -> GpuReading:
        pynvml = self._nvml
        util_values: list[float] = []
        temps: list[float] = []
        used = 0
        total = 0
        try:
            for handle in self._handles:
                try:
                    util_values.append(float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu))
                except Exception:
                    pass
                try:
                    temps.append(float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)))
                except Exception:
                    pass
                try:
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    used += int(mem.used)
                    total += int(mem.total)
                except Exception:
                    pass
        except Exception as exc:
            log.debug("NVML read failed: %s", exc)
        return GpuReading(
            util=(sum(util_values) / len(util_values)) if util_values else None,
            temp=max(temps) if temps else None,
            vram_used=used if total else None,
            vram_total=total if total else None,
        )

    def _read_smi(self) -> GpuReading:
        exe = getattr(self, "_smi_exe", "nvidia-smi")
        try:
            proc = subprocess.run(
                [
                    exe, "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            if proc.returncode != 0:
                return GpuReading()
            utils: list[float] = []
            temps: list[float] = []
            used = 0
            total = 0
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                try:
                    utils.append(float(parts[0]))
                except ValueError:
                    pass
                try:
                    temps.append(float(parts[1]))
                except ValueError:
                    pass
                try:
                    used += int(float(parts[2]) * 1024 * 1024)
                    total += int(float(parts[3]) * 1024 * 1024)
                except ValueError:
                    pass
            return GpuReading(
                util=(sum(utils) / len(utils)) if utils else None,
                temp=max(temps) if temps else None,
                vram_used=used if total else None,
                vram_total=total if total else None,
            )
        except Exception:
            return GpuReading()

    def shutdown(self) -> None:
        if self._mode == "nvml" and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        self._nvml = None
        self._handles = []


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


class SystemSampler:
    """Blocking sampler; call ``initialize`` once on the monitoring thread."""

    def __init__(self, monitor_gpu: bool = True) -> None:
        self.gpu = GpuReader(enabled=monitor_gpu)
        self._primed = False
        self.cpu_count = psutil.cpu_count(logical=True) or 1
        self.cpu_physical = psutil.cpu_count(logical=False) or self.cpu_count
        try:
            self.cpu_freq_mhz = psutil.cpu_freq().max or 0.0
        except Exception:
            self.cpu_freq_mhz = 0.0
        self._last_proc: psutil.Process | None = None
        self._last_pid: int | None = None

    def initialize(self) -> GpuInfo:
        if not self._primed:
            psutil.cpu_percent(interval=None)
            self._primed = True
        return self.gpu.initialize()

    def sample(
        self,
        *,
        server_pid: int | None = None,
        gen_tps: float | None = None,
        active_requests: int = 0,
    ) -> SystemSample:
        if not self._primed:
            self.initialize()
        cpu = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        gpu = self.gpu.read()
        rss: int | None = None
        if server_pid:
            try:
                if self._last_pid != server_pid or self._last_proc is None:
                    self._last_proc = psutil.Process(server_pid)
                    self._last_pid = server_pid
                rss = int(self._last_proc.memory_info().rss)
            except (psutil.Error, OSError):
                rss = None
        vram_percent = None
        if gpu.vram_used is not None and gpu.vram_total:
            vram_percent = gpu.vram_used / gpu.vram_total * 100.0
        return SystemSample(
            ts=time.time(),
            cpu_percent=cpu,
            ram_used=int(vm.used),
            ram_total=int(vm.total),
            ram_percent=float(vm.percent),
            gpu_available=self.gpu.info.available,
            gpu_util=gpu.util,
            gpu_temp=gpu.temp,
            vram_used=gpu.vram_used,
            vram_total=gpu.vram_total,
            vram_percent=vram_percent,
            server_rss=rss,
            gen_tps=gen_tps,
            active_requests=active_requests,
            gpu_reason=self.gpu.info.reason,
        )

    def free_vram(self) -> tuple[int | None, int | None]:
        """(free_bytes, total_bytes) or (None, None) if GPU is unavailable."""
        if not self.gpu.info.available:
            return None, None
        reading = self.gpu.read()
        if reading.vram_used is None or not reading.vram_total:
            return None, None
        return max(0, reading.vram_total - reading.vram_used), reading.vram_total

    def shutdown(self) -> None:
        self.gpu.shutdown()


class InferenceTracker(QObject):
    """Tracks live generation speed and the most recent inference results."""

    activity_changed = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._active: dict[int, dict[str, Any]] = {}
        self._next_id = 1
        self._recent_chunks: deque[tuple[float, int]] = deque(maxlen=400)
        self._live_tps = 0.0
        self._last_emit = 0.0
        self._history: deque[dict[str, Any]] = deque(maxlen=40)
        self._last_result: dict[str, Any] | None = None
        self._last_prompt_tps: float | None = None
        self._instance_resolver: Any = None
        self._activity_handler: Any = None

    def set_instance_resolver(self, resolver: Any) -> None:
        """Optional callback ``resolver(kind, model) -> instance_id``."""
        self._instance_resolver = resolver

    def set_activity_handler(self, handler: Any) -> None:
        """Optional callback ``handler(event, instance_id, model)`` on start/finish."""
        self._activity_handler = handler

    def _notify_activity(self, event: str, instance_id: str, model: str) -> None:
        handler = self._activity_handler
        if handler is None:
            return
        try:
            handler(event, instance_id, model)
        except Exception:
            pass

    def request_started(self, kind: str, model: str, instance_id: str | None = None) -> int:
        resolved = str(instance_id or "")
        if not resolved and self._instance_resolver is not None:
            try:
                resolved = str(self._instance_resolver(kind, model) or "")
            except Exception:
                resolved = ""
        with self._lock:
            handle = self._next_id
            self._next_id += 1
            self._active[handle] = {
                "kind": kind,
                "model": model,
                "instance_id": resolved,
                "started": time.time(),
                "chunks": 0,
            }
            snapshot = self._snapshot_locked()
        self.activity_changed.emit(snapshot)
        self._notify_activity("started", resolved, model)
        return handle

    def request_chunk(self, handle: int, count: int = 1) -> None:
        now = time.time()
        emit = False
        with self._lock:
            entry = self._active.get(handle)
            if entry is None:
                return
            entry["chunks"] += count
            self._recent_chunks.append((now, count))
            tps = self._compute_live_tps(now)
            self._live_tps = tps
            if now - self._last_emit >= 0.12:
                self._last_emit = now
                emit = True
            snapshot = self._snapshot_locked()
        if emit:
            self.activity_changed.emit(snapshot)

    def request_finished(self, handle: int, result: Any) -> None:
        now = time.time()
        with self._lock:
            entry = self._active.pop(handle, None) or {
                "kind": "chat", "model": "", "instance_id": "", "started": now, "chunks": 0
            }
            record = {
                "ts": now,
                "kind": entry["kind"],
                "model": entry["model"],
                "completion_tokens": getattr(result, "completion_tokens", None),
                "prompt_tokens": getattr(result, "prompt_tokens", None),
                "tps": getattr(result, "tps", None),
                "prompt_tps": getattr(result, "prompt_tps", None),
                "duration_s": getattr(result, "duration_s", 0.0),
                "ttft_s": getattr(result, "ttft_s", None),
                "cancelled": bool(getattr(result, "cancelled", False)),
                "error": getattr(result, "error", "") or "",
                "estimated": bool(getattr(result, "tokens_estimated", False)),
            }
            self._history.appendleft(record)
            self._last_result = record
            if record["prompt_tps"]:
                self._last_prompt_tps = record["prompt_tps"]
            # Decay live speed immediately when nothing else is running.
            if not self._active:
                self._live_tps = 0.0
                self._recent_chunks.clear()
            snapshot = self._snapshot_locked()
        self.activity_changed.emit(snapshot)
        self._notify_activity(
            "finished", str(entry.get("instance_id") or ""), str(entry.get("model") or "")
        )

    def _compute_live_tps(self, now: float, window_s: float = 1.5) -> float:
        cutoff = now - window_s
        while self._recent_chunks and self._recent_chunks[0][0] < cutoff:
            self._recent_chunks.popleft()
        if not self._recent_chunks:
            return 0.0
        total = sum(n for _, n in self._recent_chunks)
        span = max(0.25, min(window_s, now - self._recent_chunks[0][0]))
        return total / span

    def _snapshot_locked(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        by_instance: dict[str, int] = {}
        unattributed = 0
        for entry in self._active.values():
            kinds[entry["kind"]] = kinds.get(entry["kind"], 0) + 1
            iid = str(entry.get("instance_id") or "")
            if iid:
                by_instance[iid] = by_instance.get(iid, 0) + 1
            else:
                unattributed += 1
        return {
            "active": len(self._active),
            "kinds": kinds,
            "by_instance": by_instance,
            "unattributed": unattributed,
            "live_tps": self._live_tps,
            "last_result": self._last_result,
            "last_prompt_tps": self._last_prompt_tps,
            "history": list(self._history),
        }

    def active_by_instance(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for entry in self._active.values():
                iid = str(entry.get("instance_id") or "")
                if iid:
                    counts[iid] = counts.get(iid, 0) + 1
            return counts

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    @property
    def live_tps(self) -> float:
        with self._lock:
            return self._live_tps if self._active else 0.0


class SystemMonitor(QObject):
    """Polls ``SystemSampler`` on a background thread and keeps bounded history."""

    sample_ready = Signal(object)
    gpu_info_ready = Signal(object)

    def __init__(
        self,
        interval_s: float = 1.0,
        retention_s: float = 1800.0,
        monitor_gpu: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._interval = max(0.5, float(interval_s))
        self._retention_s = max(60.0, float(retention_s))
        max_samples = int(self._retention_s / self._interval) + 8
        self.history: deque[SystemSample] = deque(maxlen=max(600, max_samples))
        self.sampler = SystemSampler(monitor_gpu=monitor_gpu)
        self.tracker = InferenceTracker(self)
        self._lock = threading.Lock()
        self._paused = False
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._pid_provider: Any = None
        self._last_sample: SystemSample | None = None
        self.gpu_info: GpuInfo = GpuInfo(available=False, reason="Not initialised")

    def set_pid_provider(self, provider: Any) -> None:
        self._pid_provider = provider

    def start(self, emit_initial: bool = True) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="system-monitor", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            info = self.sampler.initialize()
            self.gpu_info = info
            self.gpu_info_ready.emit(info)
        except Exception as exc:
            log.warning("Monitor initialisation failed: %s", exc)
            self.gpu_info = GpuInfo(available=False, reason=f"Monitor initialisation failed: {exc}")
            self.gpu_info_ready.emit(self.gpu_info)
        next_tick = time.monotonic()
        while not self._stop.is_set():
            if self._paused:
                self._stop.wait(0.15)
                next_tick = time.monotonic()
                continue
            pid = None
            if callable(self._pid_provider):
                try:
                    pid = self._pid_provider()
                except Exception:
                    pid = None
            try:
                activity = self.tracker.snapshot()
                active = int(activity["active"])
                gen_tps = float(activity["live_tps"]) if active else None
                sample = self.sampler.sample(
                    server_pid=pid,
                    gen_tps=gen_tps,
                    active_requests=active,
                )
            except Exception as exc:
                log.warning("System sample failed: %s", exc)
                sample = None
            if sample is not None:
                with self._lock:
                    self.history.append(sample)
                    self._last_sample = sample
                self.sample_ready.emit(sample)
            next_tick += self._interval
            delay = next_tick - time.monotonic()
            if delay < 0:
                next_tick = time.monotonic()
                delay = 0.02
            self._stop.wait(min(delay, 0.25)) if delay > 0.25 else self._stop.wait(delay)

    def _trim_history(self) -> None:
        if not self.history:
            return
        cutoff = time.time() - self._retention_s
        while self.history and self.history[0].ts < cutoff:
            self.history.popleft()

    def set_interval(self, interval_s: float) -> None:
        with self._lock:
            self._interval = max(0.5, float(interval_s))
            target = int(self._retention_s / self._interval) + 8
            new_history: deque[SystemSample] = deque(list(self.history)[-target:], maxlen=max(600, target))
            self.history = new_history

    def set_retention(self, retention_s: float) -> None:
        with self._lock:
            self._retention_s = max(60.0, float(retention_s))

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    @property
    def paused(self) -> bool:
        return self._paused

    def latest(self) -> SystemSample | None:
        with self._lock:
            return self._last_sample

    def samples(self, window_s: float | None = None) -> list[SystemSample]:
        self._trim_history()
        with self._lock:
            data = list(self.history)
        if window_s is not None:
            cutoff = time.time() - window_s
            data = [s for s in data if s.ts >= cutoff]
        return data

    def free_vram(self) -> tuple[int | None, int | None]:
        try:
            return self.sampler.free_vram()
        except Exception:
            return None, None

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        try:
            self.sampler.shutdown()
        except Exception:
            pass
