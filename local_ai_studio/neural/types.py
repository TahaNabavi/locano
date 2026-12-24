"""Backend-independent data types for Neural Studio.

Every type here is a plain, JSON-serialisable dataclass or Protocol so that
backends (llama.cpp, future ONNX/MLX/etc.) can all speak the same language and
the UI never depends on a concrete backend implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# Evidence kind
# ---------------------------------------------------------------------------

EvidenceKind = Literal["structural", "inferred", "runtime", "unsupported"]


def evidence(kind: EvidenceKind, note: str = "", *, source: str = "") -> dict[str, Any]:
    """Build a small dict marking a value's provenance.

    ``structural``   - read straight from real model bytes (GGUF tensors / metadata).
    ``inferred``     - derived from metadata + naming conventions, not measured.
    ``runtime``      - observed from a live inference event / telemetry sample.
    ``unsupported``  - the backend cannot produce this; UI must not invent a value.
    """
    result: dict[str, Any] = {"kind": kind, "note": note}
    if source:
        result["source"] = source
    return result


# ---------------------------------------------------------------------------
# Capability flags
# ---------------------------------------------------------------------------


@dataclass
class CapabilityFlags:
    """What a backend can actually do, as detected at runtime.

    All flags default to ``False`` / ``None`` (unavailable). A backend adapter
    sets them only after real probes (``/props``, ``/tokenize``, logprobs probe,
    etc.).
    """

    backend_id: str = "unknown"
    version: str | None = None
    # Architecture metadata from GGUF / /props
    architecture_metadata: bool = False
    tensor_layout: bool = False
    # Inference lifecycle
    stream_events: bool = False
    request_started: bool = False
    request_finished: bool = False
    # Token observation
    token_ids: bool = False  # /tokenize + per-token IDs from stream
    prompt_token_count: bool = False  # /tokenize count
    # Log-probs
    logprobs: bool = False
    top_logprobs: bool = False
    # Attention / activations / instrumentation
    attention_matrices: bool = False
    hidden_states: bool = False
    layer_outputs: bool = False
    moe_routing: bool = False
    expert_utilization: bool = False
    # System telemetry
    cpu_ram: bool = False
    gpu_vram: bool = False


# ---------------------------------------------------------------------------
# Architecture metadata
# ---------------------------------------------------------------------------


@dataclass
class TensorComponent:
    """One structural component of the model (embedding, attention block, FFN, ...)."""

    role: str  # embedding | attn_q | attn_k | attn_v | attn_output | ffn_gate | ffn_up | ffn_down | moe_router | moe_expert_ffn | output | output_norm | other | ...
    layer: int | None = None  # None for global components (embedding/output)
    is_moe: bool = False
    label: str = ""  # human-readable component name, e.g. "Attention Q"
    # Real tensor evidence (GGML dims when known)
    tensor_names: list[str] = field(default_factory=list)
    shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # Per-tensor descriptors from GGUF (name, shape, dtype, quantization, elements).
    tensor_details: list[dict[str, Any]] = field(default_factory=list)
    # Derived parameter count = sum of elements of the component's tensors.
    param_count: int | None = None
    # Derived hints (clearly marked)
    hint_dim: int | None = None  # e.g. embedding length inferred from token_embd shape
    hint_heads: int | None = None
    hint_kv_heads: int | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    # Explicit provenance: where the component and its attributes come from.
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def display_label(self) -> str:
        if self.label:
            return self.label
        return self.role.replace("_", " ").title()

    @property
    def key(self) -> tuple[str, int | None]:
        return (self.role, self.layer)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "layer": self.layer,
            "is_moe": self.is_moe,
            "label": self.label,
            "tensor_names": list(self.tensor_names),
            "shapes": {k: list(v) for k, v in self.shapes.items()},
            "tensor_details": [dict(t) for t in self.tensor_details],
            "param_count": self.param_count,
            "hint_dim": self.hint_dim,
            "hint_heads": self.hint_heads,
            "hint_kv_heads": self.hint_kv_heads,
            "evidence": dict(self.evidence),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Any) -> TensorComponent:
        if not isinstance(data, dict):
            return cls(role="other")
        shapes = {}
        if isinstance(data.get("shapes"), dict):
            for k, v in data["shapes"].items():
                if isinstance(v, list):
                    shapes[str(k)] = tuple(int(x) for x in v if isinstance(x, (int, float)))
        details = [
            dict(t) for t in data.get("tensor_details", [])
            if isinstance(t, dict)
        ] if isinstance(data.get("tensor_details"), list) else []
        return cls(
            role=str(data.get("role", "other")),
            layer=data.get("layer"),
            is_moe=bool(data.get("is_moe")),
            label=str(data.get("label") or ""),
            tensor_names=[str(x) for x in data.get("tensor_names", []) if isinstance(x, str)],
            shapes=shapes,
            tensor_details=details,
            param_count=data.get("param_count"),
            hint_dim=data.get("hint_dim"),
            hint_heads=data.get("hint_heads"),
            hint_kv_heads=data.get("hint_kv_heads"),
            evidence=data.get("evidence") if isinstance(data.get("evidence"), dict) else {},
            provenance=data.get("provenance") if isinstance(data.get("provenance"), dict) else {},
        )


@dataclass
class ArchitectureMetadata:
    """Full structural description of a loaded model, from real bytes where available."""

    architecture: str = ""  # e.g. "qwen2", "llama", "qwen3moe"
    arch_label: str = ""  # e.g. "Qwen2 MoE"
    model_name: str = ""  # human model name (GGUF general.name / file display name)
    model_path: str = ""
    file_size: int | None = None
    param_count: int | None = None
    param_label: str | None = None
    param_source: str = ""  # "weight tensor" | "metadata" | ""
    quant_label: str | None = None
    quant_source: str = ""  # "filename" | "metadata" | ""
    context_length: int | None = None
    embedding_length: int | None = None
    feed_forward_length: int | None = None
    feed_forward_lengths: list[int] = field(default_factory=list)
    block_count: int | None = None
    head_count: int | None = None
    head_count_kv: list[int] = field(default_factory=list)
    key_length: int | None = None
    value_length: int | None = None
    rope_dimension_count: int | None = None
    rope_freq_base: float | None = None
    sliding_window: int | None = None
    vocab_size: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None
    expert_shared_count: int | None = None
    tokenizer_model: str = ""
    has_chat_template: bool = False
    gguf_version: int | None = None
    file_type: int | None = None
    tensor_count: int | None = None
    tensor_layout: dict[str, Any] = field(default_factory=dict)
    components: list[TensorComponent] = field(default_factory=list)
    # Evidence provenance per field group
    source: dict[str, EvidenceKind] = field(default_factory=dict)
    # Rich provenance per field: {"kind", "source", "detail"} where source is
    # "GGUF metadata", "weight tensor", "derived calculation" or "runtime".
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)
    note: str = ""

    def field_provenance(self, field_name: str) -> dict[str, Any]:
        prov = self.provenance.get(field_name)
        if isinstance(prov, dict):
            return prov
        kind = self.source.get(field_name, "")
        if kind == "structural":
            return {"kind": "structural", "source": "GGUF metadata", "detail": ""}
        if kind == "inferred":
            return {"kind": "inferred", "source": "derived calculation", "detail": ""}
        if kind == "runtime":
            return {"kind": "runtime", "source": "runtime observation", "detail": ""}
        return {"kind": kind or "unsupported", "source": "unavailable", "detail": ""}

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "arch_label": self.arch_label,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "file_size": self.file_size,
            "param_count": self.param_count,
            "param_label": self.param_label,
            "param_source": self.param_source,
            "quant_label": self.quant_label,
            "quant_source": self.quant_source,
            "context_length": self.context_length,
            "embedding_length": self.embedding_length,
            "feed_forward_length": self.feed_forward_length,
            "feed_forward_lengths": list(self.feed_forward_lengths),
            "block_count": self.block_count,
            "head_count": self.head_count,
            "head_count_kv": list(self.head_count_kv),
            "key_length": self.key_length,
            "value_length": self.value_length,
            "rope_dimension_count": self.rope_dimension_count,
            "rope_freq_base": self.rope_freq_base,
            "sliding_window": self.sliding_window,
            "vocab_size": self.vocab_size,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "expert_shared_count": self.expert_shared_count,
            "tokenizer_model": self.tokenizer_model,
            "has_chat_template": self.has_chat_template,
            "gguf_version": self.gguf_version,
            "file_type": self.file_type,
            "tensor_count": self.tensor_count,
            "tensor_layout": dict(self.tensor_layout),
            "components": [c.to_dict() for c in self.components],
            "source": dict(self.source),
            "provenance": {k: dict(v) for k, v in self.provenance.items() if isinstance(v, dict)},
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Any) -> ArchitectureMetadata:
        if not isinstance(data, dict):
            return cls()
        components = [
            TensorComponent.from_dict(c)
            for c in data.get("components", [])
            if isinstance(c, dict)
        ]
        return cls(
            architecture=str(data.get("architecture", "")),
            arch_label=str(data.get("arch_label", "")),
            model_name=str(data.get("model_name") or ""),
            model_path=str(data.get("model_path") or ""),
            file_size=data.get("file_size"),
            param_count=data.get("param_count"),
            param_label=str(data.get("param_label") or ""),
            param_source=str(data.get("param_source") or ""),
            quant_label=str(data.get("quant_label") or ""),
            quant_source=str(data.get("quant_source") or ""),
            context_length=data.get("context_length"),
            embedding_length=data.get("embedding_length"),
            feed_forward_length=data.get("feed_forward_length"),
            feed_forward_lengths=[int(x) for x in data.get("feed_forward_lengths", []) if isinstance(x, (int, float)) and not isinstance(x, bool)],
            block_count=data.get("block_count"),
            head_count=data.get("head_count"),
            head_count_kv=[int(x) for x in data.get("head_count_kv", []) if isinstance(x, (int, float)) and not isinstance(x, bool)],
            key_length=data.get("key_length"),
            value_length=data.get("value_length"),
            rope_dimension_count=data.get("rope_dimension_count"),
            rope_freq_base=data.get("rope_freq_base"),
            sliding_window=data.get("sliding_window"),
            vocab_size=data.get("vocab_size"),
            expert_count=data.get("expert_count"),
            expert_used_count=data.get("expert_used_count"),
            expert_shared_count=data.get("expert_shared_count"),
            tokenizer_model=str(data.get("tokenizer_model") or ""),
            has_chat_template=bool(data.get("has_chat_template")),
            gguf_version=data.get("gguf_version"),
            file_type=data.get("file_type"),
            tensor_count=data.get("tensor_count"),
            tensor_layout=data.get("tensor_layout") if isinstance(data.get("tensor_layout"), dict) else {},
            components=components,
            source=data.get("source") if isinstance(data.get("source"), dict) else {},
            provenance=data.get("provenance") if isinstance(data.get("provenance"), dict) else {},
            note=str(data.get("note") or ""),
        )

    @property
    def is_moe(self) -> bool:
        return bool(self.expert_count and self.expert_count > 1)

    @property
    def has_tensor_evidence(self) -> bool:
        return bool(self.tensor_layout and self.tensor_layout.get("collected_tensors", 0) > 0)


# ---------------------------------------------------------------------------
# Inference lifecycle events
# ---------------------------------------------------------------------------


@dataclass
class RequestStart:
    """Emitted when a generation request begins (prefill stage)."""

    request_id: str
    kind: str  # chat | playground | completion | neural-inspect
    model: str
    mode: str  # chat | completion
    prompt_text: str
    params: dict[str, Any] = field(default_factory=dict)
    logprobs_requested: bool = False
    prompt_tokens: int | None = None  # only if /tokenize succeeded
    timestamp: float = field(default_factory=lambda: __import__("time").time())


@dataclass
class TokenEvent:
    """One observed token: generated during decode, or prompt during prefill."""

    request_id: str
    index: int  # generation order within this request
    token: str
    token_id: int | None = None  # only when backend exposes IDs
    logprob: float | None = None  # only when backend exposes logprobs
    top_logprobs: list[dict[str, Any]] = field(default_factory=list)
    is_prompt: bool = False  # True for prefill tokens, False for generated
    is_special: bool = False
    boundary: bool = False  # word/subword boundary hint (derived, not measured)
    timestamp: float = field(default_factory=lambda: __import__("time").time())
    latency_from_start_s: float | None = None


@dataclass
class InferenceEvent:
    """Union-shaped event bus payload. ``type`` discriminates."""

    type: Literal[
        "request_started", "stream_event", "request_finished",
        "token", "token_ids", "logprobs", "timings", "usage", "error", "done",
    ]
    request_id: str = ""
    kind: str = ""
    model: str = ""
    # Text deltas (streaming)
    text: str = ""
    finish_reason: str = ""
    # Token observation
    tokens: list[TokenEvent] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    logprob_entries: list[dict[str, Any]] = field(default_factory=list)
    # Telemetry
    metrics: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    data: Any = None


@runtime_checkable
class InferenceLifecycle(Protocol):
    """Protocol backends implement to feed Neural Studio from real inference.

    The observer methods are called from the runner's worker thread; implementors
    must not block and must not raise (the runner swallows observer exceptions).
    """

    def on_request_started(self, start: RequestStart) -> None: ...  # noqa: D401
    def on_stream_event(self, request_id: str, event: Any) -> None: ...  # noqa: D401
    def on_request_finished(self, request_id: str, result: Any) -> None: ...  # noqa: D401


# ---------------------------------------------------------------------------
# Metrics / telemetry
# ---------------------------------------------------------------------------


@dataclass
class InferenceMetrics:
    """Per-request performance metrics, observed from real timing/usage events."""

    timestamp: float = field(default_factory=lambda: __import__("time").time())
    request_id: str = ""
    kind: str = ""
    model: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    ttft_s: float | None = None  # time to first token (prefill -> first decode)
    prompt_tps: float | None = None  # prefill throughput
    decode_tps: float | None = None  # generation throughput
    duration_s: float | None = None
    finish_reason: str = ""
    cancelled: bool = False
    tokens_estimated: bool = False
    source: EvidenceKind = "runtime"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TelemetrySnapshot:
    """Point-in-time system + server telemetry (CPU/RAM/GPU/VRAM)."""

    timestamp: float = field(default_factory=lambda: __import__("time").time())
    cpu_percent: float | None = None
    ram_bytes: int | None = None
    ram_total_bytes: int | None = None
    gpu_percent: float | None = None
    vram_bytes: int | None = None
    vram_total_bytes: int | None = None
    gpu_temp_c: float | None = None
    server_rss_bytes: int | None = None
    available: dict[str, bool] = field(default_factory=dict)  # what was actually readable

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "cpu_percent": self.cpu_percent,
            "ram_bytes": self.ram_bytes,
            "ram_total_bytes": self.ram_total_bytes,
            "gpu_percent": self.gpu_percent,
            "vram_bytes": self.vram_bytes,
            "vram_total_bytes": self.vram_total_bytes,
            "gpu_temp_c": self.gpu_temp_c,
            "server_rss_bytes": self.server_rss_bytes,
            "available": dict(self.available),
        }


# ---------------------------------------------------------------------------
# Attention data
# ---------------------------------------------------------------------------


@dataclass
class AttentionData:
    """A single real attention matrix (or a statement that it is unavailable)."""

    request_id: str = ""
    layer: int | None = None
    head: int | None = None
    num_heads: int | None = None
    seq_len: int | None = None
    # The matrix is intentionally *not* stored here in full for large models;
    # backends pass a reference/summary and the UI requests slices on demand.
    matrix_ref: str | None = None  # opaque handle the backend can resolve
    row_sums: list[float] = field(default_factory=list)  # cheap sanity summary
    max_value: float | None = None
    # Evidence
    available: bool = False
    reason: str = ""  # e.g. "llama.cpp standard HTTP API does not expose attention"
    source: EvidenceKind = "unsupported"

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "layer": self.layer,
            "head": self.head,
            "num_heads": self.num_heads,
            "seq_len": self.seq_len,
            "matrix_ref": self.matrix_ref,
            "row_sums": list(self.row_sums),
            "max_value": self.max_value,
            "available": self.available,
            "reason": self.reason,
            "source": self.source,
        }


# ---------------------------------------------------------------------------
# Activation / internal-state data
# ---------------------------------------------------------------------------


@dataclass
class ActivationData:
    """One hidden-state / layer-output snapshot (real, or unavailable)."""

    request_id: str = ""
    layer: int | None = None
    component: str = ""  # attn_output | ffn_output | residual | embedding | ...
    shape: tuple[int, ...] = field(default_factory=tuple)
    dtype: str = ""
    # Values are never fabricatted; backends provide a reference + statistics only.
    ref: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)  # mean/std/min/max when available
    available: bool = False
    reason: str = ""
    source: EvidenceKind = "unsupported"

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "layer": self.layer,
            "component": self.component,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "ref": self.ref,
            "stats": dict(self.stats),
            "available": self.available,
            "reason": self.reason,
            "source": self.source,
        }


# ---------------------------------------------------------------------------
# MoE routing data
# ---------------------------------------------------------------------------


@dataclass
class MoERoutingData:
    """Per-layer MoE routing observation, static architecture separate from runtime."""

    layer: int
    num_experts: int
    num_active: int  # experts selected per token (top-k)
    selected_experts: list[int] = field(default_factory=list)  # for one token/sample
    routing_weights: list[float] = field(default_factory=list)
    # Aggregate utilization across many tokens (runtime)
    expert_selection_counts: dict[int, int] = field(default_factory=dict)
    tokens_routed: int = 0
    available: bool = False
    reason: str = ""
    source: EvidenceKind = "structural"  # counts are structural; utilization is runtime

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "num_experts": self.num_experts,
            "num_active": self.num_active,
            "selected_experts": list(self.selected_experts),
            "routing_weights": list(self.routing_weights),
            "expert_selection_counts": {str(k): v for k, v in self.expert_selection_counts.items()},
            "tokens_routed": self.tokens_routed,
            "available": self.available,
            "reason": self.reason,
            "source": self.source,
        }


# ---------------------------------------------------------------------------
# Stream channel discriminator
# ---------------------------------------------------------------------------


class StreamChannel(Enum):
    TEXT = "text"
    REASONING = "reasoning"
    TOKEN_IDS = "token_ids"
    LOGPROBS = "logprobs"
