"""Inference backend abstraction.

A *backend adapter* knows how to validate/launch a local inference server and
how to interpret its console output. Everything above this layer (ServerManager,
chat client, pages) talks only to this interface, so adding another local
engine (for example an Ollama process adapter) means implementing the adapter
and registering it — no UI changes.

Remote, already-running OpenAI-compatible endpoints (LM Studio, Ollama, vLLM)
do not need a process adapter at all: the ``InferenceClient`` used by chat and
playground only depends on an OpenAI-compatible base URL and an optional API
key, so support for them can be layered on by resolving the endpoint in
``RuntimeConfig`` instead of spawning a process.
"""

from __future__ import annotations

import dataclasses
import shlex
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BackendCapabilities:
    backend_id: str = ""
    executable: str = ""
    ok: bool = False
    version: str = ""
    flags: set[str] = field(default_factory=set)
    help_text: str = ""
    error: str = ""
    probed_at: float = 0.0

    def supports(self, *names: str) -> bool:
        return any(name in self.flags for name in names)

    def cache_key(self) -> str:
        return f"{self.executable}|{self.version}|{len(self.flags)}|{self.probed_at:.0f}"


@dataclass
class RuntimeConfig:
    model_path: str
    model_name: str = ""
    host: str = "127.0.0.1"
    port: int = 8080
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
    def connect_host(self) -> str:
        if self.host in ("0.0.0.0", ""):
            return "127.0.0.1"
        if self.host == "::":
            return "::1"
        return self.host

    @property
    def display_host(self) -> str:
        return f"[{self.host}]" if ":" in self.host else self.host

    @property
    def base_url(self) -> str:
        host = f"[{self.connect_host}]" if ":" in self.connect_host else self.connect_host
        return f"http://{host}:{self.port}"

    @property
    def public_url(self) -> str:
        return f"http://{self.display_host}:{self.port}"

    @property
    def binds_beyond_loopback(self) -> bool:
        return self.host not in ("127.0.0.1", "::1", "localhost")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class BuildResult:
    args: list[str]
    warnings: list[str] = field(default_factory=list)

    @property
    def command_preview(self) -> str:
        return " ".join(shlex.quote(a) for a in self.args)


@dataclass
class LogEvent:
    kind: str  # info | warning | error | gpu | gpu_offload | listening
    message: str
    data: dict[str, Any] = field(default_factory=dict)


class BackendAdapter(ABC):
    id: str = ""
    display_name: str = ""
    description: str = ""
    #: Names of runtime fields this backend can honour when the build supports them.
    managed_fields: tuple[str, ...] = ()

    @abstractmethod
    def discover_executable(self) -> str | None:
        """Return a likely install path for this backend's server binary."""

    @abstractmethod
    def validate_executable(self, path: str) -> tuple[bool, str]:
        """Cheap validation of a path (exists, is a file, is executable)."""

    @abstractmethod
    def probe(self, executable: str, timeout: float = 30.0) -> BackendCapabilities:
        """Query the executable for version and supported command-line flags."""

    @abstractmethod
    def build_server_args(
        self, runtime: RuntimeConfig, caps: BackendCapabilities
    ) -> BuildResult:
        """Build argv (without the executable) or raise ``BackendError``."""

    @abstractmethod
    def parse_log_line(self, line: str) -> LogEvent | None:
        """Classify one line of server output. Returns None for plain noise."""

    # OpenAI-compatible endpoint paths exposed by the backend.
    health_path: str = "/health"
    models_path: str = "/v1/models"
    chat_path: str = "/v1/chat/completions"
    completions_path: str = "/v1/completions"
    props_path: str = "/props"
    tokenize_path: str = "/tokenize"

    def describe(self, caps: BackendCapabilities) -> str:
        if caps.ok:
            return f"{self.display_name} · {caps.version or 'unknown version'}"
        return f"{self.display_name} · not validated"
