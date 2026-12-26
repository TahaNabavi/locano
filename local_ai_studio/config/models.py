"""Validated application settings (Pydantic v2).

The on-disk format is a single JSON document. Anything that fails validation
falls back to the default for that field and is reported in ``load_warnings``
so a corrupt or hand-edited file never prevents the app from starting.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant running locally on the user's machine. "
    "Answer clearly. When you show code, use fenced code blocks with a language tag."
)

ACCENTS = {
    "cyan": "#22D3EE",
    "teal": "#2DD4BF",
    "blue": "#5B9BFF",
    "amber": "#F2B65A",
    "rose": "#F472B6",
}

# Accent names from earlier releases that are upgraded to the new design default.
_LEGACY_ACCENTS = {"violet": "cyan"}

THEMES = {"dark": "Graphite", "midnight": "Obsidian"}

LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"]


def _common_model_dirs() -> list[str]:
    candidates: list[str] = []
    if str(Path.home().drive).upper() == "C:":
        candidates.append(r"C:\AI\models")
    candidates.append(str(Path.home() / ".lmstudio" / "models"))
    candidates.append(str(Path.home() / "models"))
    existing = [c for c in candidates if Path(c).is_dir()]
    return existing[:2] if existing else candidates[:1]


class AppearanceSettings(BaseModel):
    theme: Literal["dark", "midnight"] = "dark"
    accent: Literal["cyan", "teal", "blue", "amber", "rose", "violet"] = "cyan"
    ui_scale: float = Field(default=1.0, ge=0.8, le=1.5)

    @field_validator("ui_scale")
    @classmethod
    def _round_scale(cls, v: float) -> float:
        return round(v, 2)


class StartupSettings(BaseModel):
    launch_on_startup: bool = False
    start_minimized: bool = False
    minimize_to_tray: bool = True
    close_to_tray: bool = False
    keep_server_on_exit: bool = False
    default_page: Literal[
        "overview", "models", "chat", "playground", "server", "runtime", "performance", "neural"
    ] = "overview"


class GeneralSettings(BaseModel):
    appearance: AppearanceSettings = Field(default_factory=AppearanceSettings)
    startup: StartupSettings = Field(default_factory=StartupSettings)
    first_run_complete: bool = False


class ModelSettings(BaseModel):
    directories: list[str] = Field(default_factory=_common_model_dirs)
    download_directory: str = Field(
        default_factory=lambda: str(Path.home() / "LocalAIModels")
    )
    auto_scan_on_startup: bool = True

    @field_validator("directories")
    @classmethod
    def _clean_dirs(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for raw in value:
            text = str(raw).strip().strip('"')
            if not text:
                continue
            try:
                norm = str(Path(text).expanduser())
            except (OSError, ValueError):
                continue
            key = norm.lower().replace("/", "\\") if "\\" in norm else norm.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(norm)
        return cleaned

    @field_validator("download_directory")
    @classmethod
    def _clean_download_dir(cls, value: str) -> str:
        text = str(value).strip().strip('"')
        if not text:
            return str(Path.home() / "LocalAIModels")
        return str(Path(text).expanduser())


class InferenceSettings(BaseModel):
    backend: Literal["llama_cpp"] = "llama_cpp"
    server_executable: str = ""
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    context_size: int = Field(default=8192, ge=512, le=262144)
    gpu_layers: int = Field(default=99, ge=0, le=512)
    cpu_threads: int = Field(default=0, ge=0, le=256)
    parallel_slots: int = Field(default=1, ge=1, le=16)
    batch_size: int = Field(default=2048, ge=32, le=65536)
    ubatch_size: int = Field(default=512, ge=16, le=32768)
    flash_attn: Literal["auto", "on", "off"] = "auto"
    startup_timeout_s: int = Field(default=180, ge=10, le=1800)
    extra_args: str = ""

    @field_validator("server_executable")
    @classmethod
    def _clean_exe(cls, value: str) -> str:
        return str(value).strip().strip('"')

    @field_validator("host")
    @classmethod
    def _validate_host(cls, value: str) -> str:
        host = value.strip()
        if not host:
            raise ValueError("Host cannot be empty")
        if host.lower() == "localhost":
            return "127.0.0.1"
        try:
            ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError("Host must be an IP address such as 127.0.0.1") from exc
        return host

    @field_validator("extra_args")
    @classmethod
    def _validate_extra_args(cls, value: str) -> str:
        text = value.strip()
        if "\n" in text or "\r" in text or "\x00" in text:
            raise ValueError("Extra arguments must be a single line")
        return text

    @field_validator("ubatch_size")
    @classmethod
    def _ubatch_positive(cls, v: int) -> int:
        return v

    @model_validator(mode="after")
    def _check_batch_relation(self) -> "InferenceSettings":
        if self.ubatch_size > self.batch_size:
            raise ValueError("Micro-batch (ubatch) size cannot exceed batch size")
        return self

    @property
    def binds_beyond_loopback(self) -> bool:
        try:
            return not ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            return True


def _default_interval() -> float:
    return 1.0


class PerformanceSettings(BaseModel):
    refresh_interval_s: float = Field(default_factory=_default_interval, ge=0.5, le=5.0)
    chart_window_s: int = Field(default=300, ge=60, le=1800)
    retention_minutes: int = Field(default=30, ge=5, le=120)
    monitor_gpu: bool = True

    @field_validator("refresh_interval_s")
    @classmethod
    def _round_interval(cls, v: float) -> float:
        return round(v, 1)


class ChatSettings(BaseModel):
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT
    default_preset_id: str = "balanced"
    markdown_enabled: bool = True
    stream_responses: bool = True
    persist_conversations: bool = True

    @field_validator("default_system_prompt")
    @classmethod
    def _limit_prompt(cls, v: str) -> str:
        if len(v) > 32000:
            raise ValueError("System prompt is too long (max 32000 characters)")
        return v


class ProbeSettings(BaseModel):
    """Native Locano Probe / tensor capture settings.

    Capture is opt-in: ``enabled`` defaults to ``False`` so no tensor data is
    captured or sent over the named pipe unless the user explicitly turns it on.
    """

    enabled: bool = False
    capture_cpu: bool = True
    capture_cuda: bool = True
    max_tensor_bytes: int = Field(default=4096, ge=0, le=4096)
    max_pending_events: int = Field(default=1000, ge=1, le=10000)
    max_tensors_per_second: int = Field(default=0, ge=0, le=1_000_000)

    @field_validator("max_tensor_bytes")
    @classmethod
    def _validate_max_tensor_bytes(cls, v: int) -> int:
        # 0 means metadata-only capture (no payload bytes); 1..4096 truncates
        # each payload to that many bytes (native maximum is 4096).
        if v < 0 or v > 4096:
            raise ValueError("max_tensor_bytes must be 0..4096")
        return v


class AdvancedSettings(BaseModel):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class AppSettings(BaseModel):
    schema_version: int = 1
    general: GeneralSettings = Field(default_factory=GeneralSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    inference: InferenceSettings = Field(default_factory=InferenceSettings)
    chat: ChatSettings = Field(default_factory=ChatSettings)
    performance: PerformanceSettings = Field(default_factory=PerformanceSettings)
    advanced: AdvancedSettings = Field(default_factory=AdvancedSettings)
    probe: ProbeSettings = Field(default_factory=ProbeSettings)

    @property
    def accent_hex(self) -> str:
        return ACCENTS.get(self.general.appearance.accent, ACCENTS["cyan"])


FLAG_LIKE = re.compile(r"^--?[A-Za-z0-9][A-Za-z0-9-]*$")


def default_settings() -> AppSettings:
    return AppSettings()
