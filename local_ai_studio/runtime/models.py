"""Data models for managed runtime instances and their configuration."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any

from ..backends.base import RuntimeConfig
from .state import ACTIVE_STATUSES, InstanceStatus, coerce_status, is_active


GENERATION_FIELDS = (
    "context_size",
    "gpu_layers",
    "threads",
    "parallel",
    "batch_size",
    "ubatch_size",
    "flash_attn",
    "extra_args",
    "startup_timeout_s",
)


@dataclass
class InstanceSpec:
    """Stable configuration of one managed inference instance."""

    model_path: str
    instance_id: str = ""
    model_id: str = ""
    model_name: str = ""
    backend_id: str = "llama_cpp"
    executable: str = ""
    host: str = "127.0.0.1"
    port: int = 8080
    port_auto: bool = False
    context_size: int = 8192
    gpu_layers: int = 99
    threads: int = 0
    parallel: int = 1
    batch_size: int = 2048
    ubatch_size: int = 512
    flash_attn: str = "auto"
    extra_args: str = ""
    startup_timeout_s: int = 180

    @property
    def generation_config(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in GENERATION_FIELDS}

    @classmethod
    def from_generation_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        return {name: config[name] for name in GENERATION_FIELDS if name in config}

    def validate(self, *, require_model: bool = True) -> None:
        """Raise ``ValueError`` with a user-facing message for invalid fields."""
        self.model_path = str(self.model_path or "").strip().strip('"')
        self.model_name = str(self.model_name or "").strip()
        self.backend_id = str(self.backend_id or "llama_cpp").strip() or "llama_cpp"
        self.executable = str(self.executable or "").strip().strip('"')
        self.host = str(self.host or "127.0.0.1").strip()
        self.extra_args = str(self.extra_args or "").strip()
        self.flash_attn = str(self.flash_attn or "auto").strip().lower()

        if require_model and not self.model_path:
            raise ValueError("Choose a model file for this instance.")
        if not self.host:
            raise ValueError("Host cannot be empty.")
        if any(ch.isspace() for ch in self.host) or "/" in self.host:
            raise ValueError("Host must be an IP address such as 127.0.0.1 or localhost.")
        port = int(self.port)
        if not (0 <= port <= 65535):
            raise ValueError("Port must be between 1 and 65535.")
        if not self.port_auto and port < 1:
            raise ValueError("Port must be between 1 and 65535.")
        if int(self.context_size) < 512 or int(self.context_size) > 1_048_576:
            raise ValueError("Context size must be between 512 and 1,048,576 tokens.")
        if int(self.gpu_layers) < 0:
            raise ValueError("GPU layers cannot be negative.")
        if int(self.threads) < 0:
            raise ValueError("CPU threads cannot be negative.")
        if int(self.parallel) < 1 or int(self.parallel) > 64:
            raise ValueError("Parallel slots must be between 1 and 64.")
        if int(self.batch_size) < 32:
            raise ValueError("Batch size must be at least 32.")
        if int(self.ubatch_size) < 16:
            raise ValueError("Micro-batch size must be at least 16.")
        if int(self.ubatch_size) > int(self.batch_size):
            raise ValueError("Micro-batch (ubatch) size cannot exceed batch size.")
        if self.flash_attn not in ("auto", "on", "off"):
            raise ValueError("Flash attention must be auto, on or off.")
        if "\n" in self.extra_args or "\r" in self.extra_args or "\x00" in self.extra_args:
            raise ValueError("Extra arguments must be a single line.")
        if int(self.startup_timeout_s) < 5 or int(self.startup_timeout_s) > 3600:
            raise ValueError("Startup timeout must be between 5 and 3600 seconds.")

    def runtime_config(self) -> RuntimeConfig:
        return RuntimeConfig(
            model_path=self.model_path,
            model_name=self.model_name or self.model_id or "local-model",
            host=self.host,
            port=int(self.port),
            context_size=int(self.context_size),
            gpu_layers=int(self.gpu_layers),
            threads=int(self.threads),
            parallel=int(self.parallel),
            batch_size=int(self.batch_size),
            ubatch_size=int(self.ubatch_size),
            flash_attn=self.flash_attn,
            extra_args=self.extra_args,
            startup_timeout_s=int(self.startup_timeout_s),
        )

    def copy(self) -> "InstanceSpec":
        return dataclasses.replace(self)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class InstanceRecord:
    """Live record of one runtime instance (configuration + observed state)."""

    instance_id: str
    spec: InstanceSpec
    status: InstanceStatus = InstanceStatus.STOPPED
    pid: int | None = None
    started_at: float | None = None
    last_activity_at: float | None = None
    health_ok: bool | None = None
    health_detail: str = ""
    health_checked_at: float = 0.0
    health_latency_ms: float | None = None
    last_error: str = ""
    status_detail: str = ""
    exit_code: int | None = None
    launch_args: list[str] = field(default_factory=list)
    runtime: RuntimeConfig | None = None
    server_model_id: str = ""
    server_n_ctx: int | None = None
    server_slots: int | None = None
    gpu_backend: str = ""
    gpu_device: str = ""
    gpu_layers: int | None = None
    gpu_total_layers: int | None = None
    gpu_confirmed: bool = False
    listening_url: str = ""
    backend_version: str = ""
    startup_warnings: list[str] = field(default_factory=list)
    expose_warning: bool = False
    owned_process: bool = False
    is_primary: bool = False
    active_requests: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def status_enum(self) -> InstanceStatus:
        return coerce_status(self.status)

    @property
    def is_active(self) -> bool:
        return is_active(self.status)

    @property
    def is_live(self) -> bool:
        return self.status_enum in (
            InstanceStatus.READY,
            InstanceStatus.RUNNING,
            InstanceStatus.IDLE,
        )

    @property
    def health_status(self) -> str:
        if self.status_enum in (InstanceStatus.STOPPED, InstanceStatus.FAILED):
            return "unknown"
        if self.health_ok is True:
            return "healthy"
        if self.health_ok is False:
            return "unhealthy"
        return "unknown"

    @property
    def api_endpoint(self) -> str:
        if self.runtime is not None:
            return self.runtime.base_url
        port = int(self.spec.port or 0)
        host = self.spec.host
        if host in ("0.0.0.0", ""):
            host = "127.0.0.1"
        elif host == "::":
            host = "::1"
        if ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{port}" if port else ""

    @property
    def connect_host(self) -> str:
        if self.runtime is not None:
            return self.runtime.connect_host
        host = self.spec.host
        if host in ("0.0.0.0", ""):
            return "127.0.0.1"
        if host == "::":
            return "::1"
        return host

    @property
    def public_endpoint(self) -> str:
        if self.runtime is not None:
            return self.runtime.public_url
        port = int(self.spec.port or 0)
        host = self.spec.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{port}" if port else ""

    @property
    def log_ref(self) -> str:
        return f"runtime:{self.instance_id}"

    @property
    def uptime_s(self) -> float:
        if self.started_at and self.status_enum in (
            InstanceStatus.READY,
            InstanceStatus.RUNNING,
            InstanceStatus.IDLE,
            InstanceStatus.LOADING,
            InstanceStatus.STARTING,
        ):
            return max(0.0, time.time() - self.started_at)
        return 0.0

    @property
    def effective_parallel_slots(self) -> int:
        if self.server_slots:
            return int(self.server_slots)
        if self.runtime is not None:
            return int(self.runtime.parallel)
        return int(self.spec.parallel)

    @property
    def effective_context_size(self) -> int:
        if self.server_n_ctx:
            return int(self.server_n_ctx)
        if self.runtime is not None:
            return int(self.runtime.context_size)
        return int(self.spec.context_size)

    def set_status(self, status: InstanceStatus | str) -> InstanceStatus:
        self.status = coerce_status(status)
        self.updated_at = time.time()
        return self.status

    def snapshot(self) -> "InstanceRecord":
        runtime = dataclasses.replace(self.runtime) if self.runtime is not None else None
        return dataclasses.replace(
            self,
            spec=self.spec.copy(),
            runtime=runtime,
            launch_args=list(self.launch_args),
            startup_warnings=list(self.startup_warnings),
        )

    def to_summary(self) -> dict[str, Any]:
        snapshot = self.snapshot()
        return {
            "instance_id": snapshot.instance_id,
            "model_id": snapshot.spec.model_id,
            "model_name": snapshot.spec.model_name,
            "model_path": snapshot.spec.model_path,
            "backend_id": snapshot.spec.backend_id,
            "status": snapshot.status_enum.value,
            "pid": snapshot.pid,
            "port": int(snapshot.spec.port),
            "host": snapshot.spec.host,
            "api_endpoint": snapshot.api_endpoint,
            "started_at": snapshot.started_at,
            "last_activity_at": snapshot.last_activity_at,
            "health_status": snapshot.health_status,
            "health_ok": snapshot.health_ok,
            "health_detail": snapshot.health_detail,
            "parallel_slots": snapshot.effective_parallel_slots,
            "context_size": snapshot.effective_context_size,
            "last_error": snapshot.last_error,
            "is_primary": snapshot.is_primary,
        }


def make_runtime(spec: InstanceSpec) -> RuntimeConfig:
    return spec.runtime_config()


__all__ = [
    "ACTIVE_STATUSES",
    "GENERATION_FIELDS",
    "InstanceRecord",
    "InstanceSpec",
    "make_runtime",
]
