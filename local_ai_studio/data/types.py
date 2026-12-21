"""Shared data types: generation parameters, conversations, messages, presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GenerationParams(BaseModel):
    """Sampling parameters supported by llama.cpp's OpenAI-compatible API."""

    model_config = ConfigDict(extra="ignore")

    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=1000)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    max_tokens: int = Field(default=1024, ge=-1, le=32768)
    seed: int = Field(default=-1, ge=-1, le=2147483647)
    stop: list[str] = Field(default_factory=list, max_length=16)

    @field_validator("stop")
    @classmethod
    def _clean_stop(cls, value: list[str]) -> list[str]:
        out: list[str] = []
        for item in value:
            text = str(item)
            if text and len(text) <= 256 and text not in out:
                out.append(text)
        return out[:16]

    def to_request_fields(self) -> dict[str, Any]:
        """Fields understood by llama.cpp's /v1/chat/completions and /v1/completions."""
        fields: dict[str, Any] = {
            "temperature": round(self.temperature, 4),
            "top_p": round(self.top_p, 4),
            "top_k": self.top_k,
            "min_p": round(self.min_p, 4),
            "repeat_penalty": round(self.repeat_penalty, 4),
        }
        if self.max_tokens >= 0:
            fields["max_tokens"] = self.max_tokens
        if self.seed >= 0:
            fields["seed"] = self.seed
        if self.stop:
            fields["stop"] = list(self.stop)
        return fields

    def summary(self) -> str:
        parts = [
            f"temp {self.temperature:g}",
            f"top_p {self.top_p:g}",
            f"top_k {self.top_k}",
        ]
        if self.min_p > 0:
            parts.append(f"min_p {self.min_p:g}")
        parts.append(f"repeat {self.repeat_penalty:g}")
        parts.append("max " + ("unlimited" if self.max_tokens < 0 else str(self.max_tokens)))
        return " · ".join(parts)


BUILTIN_PRESETS: list[dict[str, Any]] = [
    {
        "id": "balanced",
        "name": "Balanced",
        "description": "A general-purpose starting point for everyday questions and drafting.",
        "params": GenerationParams(
            temperature=0.7, top_p=0.95, top_k=40, min_p=0.05, repeat_penalty=1.1, max_tokens=1024
        ),
        "sort_order": 10,
    },
    {
        "id": "creative",
        "name": "Creative",
        "description": "More sampling variety for brainstorming, stories and rephrasing.",
        "params": GenerationParams(
            temperature=0.95, top_p=0.98, top_k=80, min_p=0.05, repeat_penalty=1.05, max_tokens=1024
        ),
        "sort_order": 20,
    },
    {
        "id": "precise",
        "name": "Precise",
        "description": "Low temperature for short, focused, repeatable answers.",
        "params": GenerationParams(
            temperature=0.2, top_p=0.9, top_k=20, min_p=0.0, repeat_penalty=1.1, max_tokens=768
        ),
        "sort_order": 30,
    },
    {
        "id": "coding",
        "name": "Coding",
        "description": "Low temperature with a longer output budget for code and explanations.",
        "params": GenerationParams(
            temperature=0.2, top_p=0.95, top_k=40, min_p=0.05, repeat_penalty=1.05, max_tokens=2048
        ),
        "sort_order": 40,
    },
    {
        "id": "reasoning",
        "name": "Step-by-step",
        "description": "Moderate temperature and extra output room for worked explanations. Does not guarantee better answers.",
        "params": GenerationParams(
            temperature=0.6, top_p=0.95, top_k=40, min_p=0.05, repeat_penalty=1.05, max_tokens=2048
        ),
        "sort_order": 50,
    },
]


@dataclass
class Conversation:
    id: str
    title: str = "New chat"
    model: str = ""
    system_prompt: str = ""
    preset_id: str = ""
    params: GenerationParams = field(default_factory=GenerationParams)
    created_at: float = 0.0
    updated_at: float = 0.0
    message_count: int = 0
    preview: str = ""


@dataclass
class Message:
    id: str
    conversation_id: str
    role: Literal["system", "user", "assistant"]
    content: str
    model: str = ""
    preset_id: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    seq: int = 0


@dataclass
class Preset:
    id: str
    name: str
    description: str
    params: GenerationParams
    is_builtin: bool = False
    sort_order: int = 100
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class DownloadRecord:
    id: str
    repo_id: str
    filename: str
    url: str
    dest_path: str
    size: int = 0
    downloaded: int = 0
    sha256: str = ""
    status: str = "queued"
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0

    @property
    def display_name(self) -> str:
        from pathlib import PurePosixPath

        return PurePosixPath(self.filename).name

    @property
    def part_path(self) -> str:
        return self.dest_path + ".part"
