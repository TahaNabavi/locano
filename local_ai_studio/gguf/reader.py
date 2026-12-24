"""GGUF reader with no third-party dependencies.

Parses the header, metadata key/value pairs and tensor descriptors of a GGUF
v2/v3 file. It never trusts lengths from the file blindly: every count is
checked against a sanity limit and against the actual file size, so a corrupt
or hostile file produces a ``ModelFileError`` instead of a hang or huge
allocation.
"""

from __future__ import annotations

import io
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from ..core.errors import ModelFileError

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

MAX_STRING_BYTES = 64 * 1024 * 1024
MAX_KEY_BYTES = 4096
MAX_ARRAY_COUNT = 64_000_000
MAX_DIMS = 8
# Tensor descriptors are kept in memory for architecture visualization. This
# comfortably covers dense and large MoE models while bounding memory for
# pathological files.
MAX_COLLECTED_TENSORS = 50_000

# GGUF value types
_T_UINT8, _T_INT8, _T_UINT16, _T_INT16 = 0, 1, 2, 3
_T_UINT32, _T_INT32, _T_FLOAT32, _T_BOOL = 4, 5, 6, 7
_T_STRING, _T_ARRAY, _T_UINT64, _T_INT64, _T_FLOAT64 = 8, 9, 10, 11, 12

_SCALAR_STRUCTS = {
    _T_UINT8: ("B", 1),
    _T_INT8: ("b", 1),
    _T_UINT16: ("H", 2),
    _T_INT16: ("h", 2),
    _T_UINT32: ("I", 4),
    _T_INT32: ("i", 4),
    _T_FLOAT32: ("f", 4),
    _T_BOOL: ("?", 1),
    _T_UINT64: ("Q", 8),
    _T_INT64: ("q", 8),
    _T_FLOAT64: ("d", 8),
}

# llama.cpp `llama_ftype` enum -> human label (quantization mix used at save time).
FILE_TYPE_LABELS = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4_MOE",
}

# llama.cpp `ggml_type` enum -> storage / quantization label.
GGML_TYPE_LABELS = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
}

_QUANTIZED_TYPE_PREFIXES = ("Q", "IQ", "TQ", "MXFP4")


def ggml_type_label(ggml_type: int | None) -> str:
    """Human-readable label for a GGML tensor type id (``unknown`` if absent)."""
    if ggml_type is None:
        return "unknown"
    return GGML_TYPE_LABELS.get(int(ggml_type), f"GGML_TYPE_{int(ggml_type)}")


def is_quantized_type_label(label: str) -> bool:
    upper = (label or "").upper()
    return upper.startswith(_QUANTIZED_TYPE_PREFIXES)


ARCHITECTURE_LABELS = {
    "llama": "Llama",
    "qwen2": "Qwen2",
    "qwen3": "Qwen3",
    "qwen3moe": "Qwen3 MoE",
    "qwen2moe": "Qwen2 MoE",
    "qwen2vl": "Qwen2-VL",
    "mistral": "Mistral",
    "mixtral": "Mixtral",
    "gemma": "Gemma",
    "gemma2": "Gemma 2",
    "gemma3": "Gemma 3",
    "phi2": "Phi-2",
    "phi3": "Phi-3",
    "phimoe": "Phi-MoE",
    "deepseek2": "DeepSeek-V2/V3",
    "deepseek": "DeepSeek",
    "command-r": "Command R",
    "command-r-plus": "Command R+",
    "falcon": "Falcon",
    "mamba": "Mamba",
    "rwkv": "RWKV",
    "gpt2": "GPT-2",
    "gptneox": "GPT-NeoX",
    "starcoder": "StarCoder",
    "starcoder2": "StarCoder2",
    "internlm2": "InternLM2",
    "glm4": "GLM-4",
    "minicpm3": "MiniCPM3",
    "olmoe": "OLMoE",
    "granite": "Granite",
    "exaone": "EXAONE",
    "smollm": "SmolLM",
}

_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"IQ\d+(?:_[A-Z0-9]+)+"
    r"|Q\d+(?:_K(?:_[SML])?|_\d+_\d+|_[01]|_K)"
    r"|TQ\d+_\d+"
    r"|MXFP4(?:_MOE)?"
    r"|BF16|FP16|F16|FP32|F32"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Keys whose values are large and not useful to keep in memory.
_SKIP_VALUE_KEYS = {
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.padding_token_id",
}
_INTERESTING_SUFFIXES = (
    ".context_length",
    ".embedding_length",
    ".block_count",
    ".feed_forward_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.layer_norm_rms_epsilon",
    ".attention.sliding_window",
    ".rope.freq_base",
    ".rope.dimension_count",
    ".expert_count",
    ".expert_used_count",
    ".expert_shared_count",
    ".vocab_size",
)
_INTERESTING_EXACT = {
    "general.architecture",
    "general.name",
    "general.basename",
    "general.size_label",
    "general.file_type",
    "general.quantization_version",
    "general.alignment",
    "general.version",
    "general.license",
    "general.organization",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.chat_template",
    "split.no",
    "split.count",
    "split.tensors.count",
}


@dataclass(frozen=True)
class TensorInfo:
    """Descriptor of one GGUF tensor (name, GGML dimensions and storage type)."""

    name: str
    dims: tuple[int, ...] = ()
    ggml_type: int | None = None

    @property
    def type_label(self) -> str:
        return ggml_type_label(self.ggml_type)

    @property
    def dtype(self) -> str:
        return self.type_label

    @property
    def quantization(self) -> str:
        label = self.type_label
        if label == "unknown":
            return "unknown"
        if is_quantized_type_label(label):
            return label
        return f"unquantized ({label})"

    @property
    def elements(self) -> int:
        total = 1
        for dim in self.dims:
            total *= int(dim)
        return total


@dataclass
class TensorLayout:
    """Compact, JSON-serialisable summary of tensor names grouped by role/layer.

    This is derived only from real tensor descriptors in the GGUF file. It is
    used by Neural Studio to draw structural components and to distinguish
    tensor-backed evidence from metadata-derived inference.
    """

    roles: dict[str, int] = field(default_factory=dict)
    layer_roles: dict[int, list[str]] = field(default_factory=dict)
    moe_layers: list[int] = field(default_factory=list)
    layer_count: int = 0
    total_tensors: int = 0
    collected_tensors: int = 0
    truncated: bool = False

    @property
    def has_evidence(self) -> bool:
        return self.collected_tensors > 0 and bool(self.roles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "roles": dict(self.roles),
            "layer_roles": {str(k): list(v) for k, v in self.layer_roles.items()},
            "moe_layers": list(self.moe_layers),
            "layer_count": self.layer_count,
            "total_tensors": self.total_tensors,
            "collected_tensors": self.collected_tensors,
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(cls, data: Any) -> TensorLayout:
        if not isinstance(data, dict):
            return cls()
        roles_raw = data.get("roles")
        roles = {
            str(k): int(v) for k, v in roles_raw.items()
            if isinstance(k, str) and isinstance(v, (int, float))
        } if isinstance(roles_raw, dict) else {}
        layer_roles: dict[int, list[str]] = {}
        layer_raw = data.get("layer_roles")
        if isinstance(layer_raw, dict):
            for key, value in layer_raw.items():
                try:
                    index = int(key)
                except (TypeError, ValueError):
                    continue
                if isinstance(value, list):
                    layer_roles[index] = [str(r) for r in value]
        moe_raw = data.get("moe_layers")
        moe_layers = sorted({int(x) for x in moe_raw if isinstance(x, (int, float)) and not isinstance(x, bool)}) if isinstance(moe_raw, list) else []
        return cls(
            roles=roles,
            layer_roles=layer_roles,
            moe_layers=moe_layers,
            layer_count=_safe_int(data.get("layer_count")) or 0,
            total_tensors=_safe_int(data.get("total_tensors")) or 0,
            collected_tensors=_safe_int(data.get("collected_tensors")) or 0,
            truncated=bool(data.get("truncated")),
        )


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


_BLK_TENSOR_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def classify_tensor(name: str) -> tuple[str, int | None, bool]:
    """Map a GGUF tensor name to ``(role, layer_index, is_moe_tensor)``.

    Only naming conventions are used. Unknown tensors fall back to ``other``
    rather than being guessed into a component.
    """
    raw = name.strip()
    match = _BLK_TENSOR_RE.match(raw)
    layer = int(match.group(1)) if match else None
    body = match.group(2) if match else raw
    lower = body.lower()
    if lower.endswith(".weight"):
        lower = lower[:-7]
    if layer is None:
        if lower in ("token_embd", "token_embedding", "tok_embeddings", "word_embeddings"):
            return "embedding", None, False
        if lower in ("output", "lm_head", "output.weight") or lower.startswith("output."):
            return "output", None, False
        if lower in ("output_norm", "norm", "final_norm", "ln_f"):
            return "output_norm", None, False
        if lower.startswith("rope") or lower.startswith("pos_embd"):
            return "position", None, False
        return "other", None, False

    is_moe = (
        "ffn_gate_inp" in lower
        or "ffn_router" in lower
        or "ffn_gate_tid" in lower
        or "_exps" in lower
        or lower.endswith("exps")
        or "expert" in lower
    )
    if ("ffn_gate_inp" in lower or "ffn_router" in lower or "ffn_gate_tid" in lower) \
            and "_exps" not in lower and not lower.endswith("exps"):
        return "moe_router", layer, True
    if "attn_q_norm" in lower:
        return "attn_q_norm", layer, False
    if "attn_k_norm" in lower:
        return "attn_k_norm", layer, False
    if lower.startswith("attn_q") or lower.startswith("attn_query"):
        return "attn_q", layer, False
    if lower.startswith("attn_k") or lower.startswith("attn_key"):
        return "attn_k", layer, False
    if lower.startswith("attn_v") or lower.startswith("attn_value"):
        return "attn_v", layer, False
    if lower.startswith("attn_output") or lower in ("attn_o", "attn_out"):
        return "attn_output", layer, False
    if "post_attention_norm" in lower or "post_attn_norm" in lower:
        return "post_attn_norm", layer, False
    if "attn_norm" in lower or lower in ("ln_1", "attention_norm"):
        return "attn_norm", layer, False
    if "ffn_norm" in lower or "post_ffw_norm" in lower or "post_ffn_norm" in lower or lower in ("ln_2", "ffn_norm"):
        return "ffn_norm", layer, False
    if is_moe:
        return "moe_expert_ffn", layer, True
    if "ffn_gate_up" in lower or lower.startswith("ffn_gate"):
        return "ffn_gate", layer, False
    if lower.startswith("ffn_up"):
        return "ffn_up", layer, False
    if lower.startswith("ffn_down"):
        return "ffn_down", layer, False
    if any(token in lower for token in ("ssm", "time_mix", "conv1d", "mamba")):
        return "ssm", layer, False
    return "other", layer, False


def summarize_tensor_layout(
    tensors: list[TensorInfo],
    *,
    total_tensors: int | None = None,
    truncated: bool = False,
) -> TensorLayout:
    layout = TensorLayout(
        total_tensors=int(total_tensors if total_tensors is not None else len(tensors)),
        collected_tensors=len(tensors),
        truncated=truncated,
    )
    layers: dict[int, list[str]] = {}
    moe_layers: set[int] = set()
    for tensor in tensors:
        role, layer, is_moe = classify_tensor(tensor.name)
        layout.roles[role] = layout.roles.get(role, 0) + 1
        if layer is not None:
            bucket = layers.setdefault(layer, [])
            if role not in bucket:
                bucket.append(role)
            if is_moe:
                moe_layers.add(layer)
    layout.layer_roles = {index: layers[index] for index in sorted(layers)}
    layout.moe_layers = sorted(moe_layers)
    layout.layer_count = len(layers)
    return layout


@dataclass
class GgufInfo:
    path: str
    file_size: int
    gguf_version: int = 0
    tensor_count: int = 0
    metadata_count: int = 0
    architecture: str = ""
    arch_label: str = ""
    name: str = ""
    basename: str = ""
    size_label: str = ""
    file_type: int | None = None
    quant_label: str = ""
    quant_source: str = ""
    context_length: int | None = None
    embedding_length: int | None = None
    block_count: int | None = None
    feed_forward_length: int | None = None
    feed_forward_lengths: list[int] = field(default_factory=list)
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
    split_no: int | None = None
    split_count: int | None = None
    tensor_params: int | None = None
    parsed_ok: bool = False
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    tensor_layout: TensorLayout = field(default_factory=TensorLayout)

    @property
    def layers_editable(self) -> int:
        return self.block_count or 0

    @property
    def params_label(self) -> str:
        if self.tensor_params and self.tensor_params > 0:
            return format_params(self.tensor_params)
        return params_label_from_text(self.size_label) or params_label_from_text(self.basename)

    @property
    def params_billions(self) -> float | None:
        if self.tensor_params and self.tensor_params > 0:
            return self.tensor_params / 1e9
        label = self.params_label
        if not label:
            return None
        try:
            return float(label.rstrip("BM")) * (0.001 if label.endswith("M") else 1.0)
        except ValueError:
            return None

    @property
    def is_split(self) -> bool:
        return bool(self.split_count and self.split_count > 1)

    @property
    def is_split_continuation(self) -> bool:
        return bool(self.split_no and self.split_no > 0)


@dataclass
class VramEstimate:
    total_bytes: float
    weights_bytes: float
    kv_cache_bytes: float
    overhead_bytes: float
    offload_fraction: float
    context_size: int
    gpu_layers: int
    is_estimate: bool = True


def format_params(count: int) -> str:
    if count <= 0:
        return ""
    billions = count / 1e9
    if billions >= 1:
        return f"{billions:.2f}B"
    return f"{count / 1e6:.0f}M"


def params_label_from_text(text: str) -> str:
    if not text:
        return ""
    match = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*([BM])(?![A-Za-z])", text, re.IGNORECASE)
    if not match:
        return ""
    value = match.group(1)
    unit = match.group(2).upper()
    try:
        num = float(value)
    except ValueError:
        return ""
    return f"{num:g}{unit}"


def detect_quantization(filename: str, file_type: int | None = None) -> tuple[str, str]:
    """Return ``(label, source)``. Filename evidence wins over file_type."""
    stem = Path(filename).stem
    if file_type is not None and file_type in FILE_TYPE_LABELS and "_" in stem:
        pass
    matches = _QUANT_RE.findall(stem)
    if matches:
        label = matches[-1].upper()
        label = {"FP16": "F16", "FP32": "F32"}.get(label, label)
        return label, "filename"
    if file_type is not None and file_type in FILE_TYPE_LABELS:
        return FILE_TYPE_LABELS[file_type], "metadata"
    return "", ""


class _Cursor:
    """Bounds-checked reader over a buffered file object."""

    def __init__(self, handle: BinaryIO, file_size: int) -> None:
        self.h = handle
        self.file_size = file_size

    def tell(self) -> int:
        return self.h.tell()

    def remaining(self) -> int:
        return self.file_size - self.h.tell()

    def read_exact(self, n: int) -> bytes:
        if n < 0:
            raise ModelFileError("Negative read length in GGUF data")
        if self.h.tell() + n > self.file_size:
            raise ModelFileError("GGUF file is truncated or has an invalid length field")
        data = self.h.read(n)
        if data is None or len(data) != n:
            raise ModelFileError("GGUF file ended unexpectedly")
        return data

    def unpack(self, fmt: str, size: int) -> Any:
        return struct.unpack("<" + fmt, self.read_exact(size))[0]

    def skip(self, n: int) -> None:
        if n < 0 or self.h.tell() + n > self.file_size:
            raise ModelFileError("GGUF file is truncated (bad skip length)")
        self.h.seek(n, os.SEEK_CUR)

    def read_string(self, max_bytes: int = MAX_STRING_BYTES, keep: bool = True) -> str:
        length = self.unpack("Q", 8)
        if length > max_bytes:
            raise ModelFileError(f"GGUF string is unreasonably large ({length} bytes)")
        if self.h.tell() + length > self.file_size:
            raise ModelFileError("GGUF string extends past end of file")
        if not keep:
            self.skip(length)
            return ""
        return self.read_exact(length).decode("utf-8", errors="replace")

    def read_value(self, value_type: int, keep: bool = True) -> Any:
        scalar = _SCALAR_STRUCTS.get(value_type)
        if scalar is not None:
            fmt, size = scalar
            if not keep:
                self.skip(size)
                return None
            return self.unpack(fmt, size)
        if value_type == _T_STRING:
            return self.read_string(keep=keep)
        if value_type == _T_ARRAY:
            elem_type = self.unpack("I", 4)
            count = self.unpack("Q", 8)
            if count > MAX_ARRAY_COUNT:
                raise ModelFileError(f"GGUF array is unreasonably large ({count} items)")
            if elem_type == _T_STRING:
                if not keep:
                    for _ in range(count):
                        self.read_string(keep=False)
                    return None
                result: list[str] = []
                for _ in range(count):
                    result.append(self.read_string(max_bytes=MAX_STRING_BYTES, keep=True))
                return result
            if elem_type == _T_ARRAY:
                if not keep:
                    for _ in range(count):
                        self.read_value(_T_ARRAY, keep=False)
                    return None
                return [self.read_value(_T_ARRAY, keep=True) for _ in range(count)]
            scalar = _SCALAR_STRUCTS.get(elem_type)
            if scalar is None:
                raise ModelFileError(f"Unknown GGUF array element type {elem_type}")
            fmt, size = scalar
            total = size * count
            if self.h.tell() + total > self.file_size:
                raise ModelFileError("GGUF array extends past end of file")
            if count > 100_000:
                # Large numeric arrays (scores, token types) are never needed.
                if not keep:
                    self.skip(total)
                    return None
                if elem_type in (_T_FLOAT32, _T_INT32, _T_UINT32):
                    self.skip(total)
                    return None
            if not keep:
                self.skip(total)
                return None
            raw = self.read_exact(total)
            return list(struct.unpack("<" + fmt * count, raw))
        raise ModelFileError(f"Unknown GGUF value type {value_type}")


def parse_gguf(path: str | os.PathLike[str], with_tensors: bool = True) -> GgufInfo:
    """Parse a GGUF file. Raises ``ModelFileError`` for unreadable/invalid files."""
    file_path = Path(path)
    try:
        stat = file_path.stat()
        file_size = stat.st_size
    except OSError as exc:
        raise ModelFileError(f"Cannot access model file: {exc}") from exc
    if file_size < 24:
        raise ModelFileError("File is too small to be a GGUF model")

    info = GgufInfo(path=str(file_path), file_size=file_size)
    try:
        with open(file_path, "rb") as raw_handle:
            handle = io.BufferedReader(raw_handle, buffer_size=1024 * 1024)
            cur = _Cursor(handle, file_size)
            magic = cur.read_exact(4)
            if magic != GGUF_MAGIC:
                raise ModelFileError("Not a GGUF file (bad magic bytes)")
            version = cur.unpack("I", 4)
            info.gguf_version = version
            if version == 1:
                raise ModelFileError("GGUF v1 files are not supported (re-quantize or use v2/v3)")
            if version not in SUPPORTED_VERSIONS:
                raise ModelFileError(f"Unsupported GGUF version {version}")
            info.tensor_count = cur.unpack("Q", 8)
            info.metadata_count = cur.unpack("Q", 8)
            if info.tensor_count > 5_000_000 or info.metadata_count > 500_000:
                raise ModelFileError("GGUF header counts are implausible")

            kv: dict[str, Any] = {}
            for _ in range(info.metadata_count):
                key = cur.read_string(max_bytes=MAX_KEY_BYTES)
                value_type = cur.unpack("I", 4)
                keep = (
                    key in _INTERESTING_EXACT
                    or key.endswith(_INTERESTING_SUFFIXES)
                    or key == "tokenizer.chat_template"
                )
                if key == "tokenizer.chat_template":
                    value = cur.read_string(max_bytes=MAX_STRING_BYTES, keep=True)
                    info.has_chat_template = bool(value)
                    kv["tokenizer.chat_template.present"] = bool(value)
                    continue
                if key in _SKIP_VALUE_KEYS:
                    cur.read_value(value_type, keep=False)
                    continue
                value = cur.read_value(value_type, keep=keep)
                if keep:
                    if isinstance(value, str) and len(value) > 2000:
                        value = value[:2000]
                    kv[key] = value

            _apply_metadata(info, kv)

            tensors: list[TensorInfo] = []
            collect_tensors = with_tensors and info.tensor_count <= 200_000
            if collect_tensors:
                total_params = 0
                truncated = False
                for _ in range(info.tensor_count):
                    keep_name = len(tensors) < MAX_COLLECTED_TENSORS
                    name = cur.read_string(max_bytes=MAX_KEY_BYTES, keep=keep_name)  # tensor name
                    n_dims = cur.unpack("I", 4)
                    if n_dims > MAX_DIMS:
                        raise ModelFileError("GGUF tensor has an invalid dimension count")
                    elements = 1
                    dims: list[int] = []
                    for _d in range(n_dims):
                        dim = cur.unpack("Q", 8)
                        dims.append(int(dim))
                        elements *= dim
                    ggml_type = int(cur.unpack("I", 4))  # ggml type
                    cur.unpack("Q", 8)  # offset
                    if elements < 0 or elements > 10**15:
                        raise ModelFileError("GGUF tensor dimensions are implausible")
                    total_params += elements
                    if keep_name:
                        tensors.append(TensorInfo(name=name, dims=tuple(dims), ggml_type=ggml_type))
                    else:
                        truncated = True
                if total_params > 0:
                    info.tensor_params = total_params
                info.tensors = tensors
                info.tensor_layout = summarize_tensor_layout(
                    tensors,
                    total_tensors=info.tensor_count,
                    truncated=truncated or len(tensors) < info.tensor_count,
                )

        info.parsed_ok = True
    except ModelFileError:
        raise
    except (OSError, struct.error, MemoryError, OverflowError, UnicodeError) as exc:
        raise ModelFileError(f"Failed to parse GGUF: {exc}") from exc
    return info


def _apply_metadata(info: GgufInfo, kv: dict[str, Any]) -> None:
    info.metadata = dict(kv)
    arch = str(kv.get("general.architecture", "") or "")
    info.architecture = arch
    info.arch_label = ARCHITECTURE_LABELS.get(arch, arch.capitalize() if arch else "")
    info.name = str(kv.get("general.name", "") or "")
    info.basename = str(kv.get("general.basename", "") or "")
    info.size_label = str(kv.get("general.size_label", "") or "")
    raw_type = kv.get("general.file_type")
    if isinstance(raw_type, int):
        info.file_type = raw_type

    prefix = f"{arch}." if arch else ""
    info.context_length = _as_int(_first(kv, prefix + "context_length", "context_length"))
    info.embedding_length = _as_int(_first(kv, prefix + "embedding_length", "embedding_length"))
    info.block_count = _as_int(_first(kv, prefix + "block_count", "block_count"))
    ffn_raw = _first(kv, prefix + "feed_forward_length", "feed_forward_length")
    if isinstance(ffn_raw, list):
        info.feed_forward_lengths = [int(x) for x in ffn_raw if isinstance(x, (int, float)) and not isinstance(x, bool)]
        info.feed_forward_length = info.feed_forward_lengths[0] if info.feed_forward_lengths else None
    else:
        info.feed_forward_length = _as_int(ffn_raw)
        info.feed_forward_lengths = [info.feed_forward_length] if info.feed_forward_length else []
    info.head_count = _as_int(_first(kv, prefix + "attention.head_count", "attention.head_count"))
    hkv = _first(kv, prefix + "attention.head_count_kv", "attention.head_count_kv")
    if isinstance(hkv, list):
        info.head_count_kv = [int(x) for x in hkv if isinstance(x, (int, float))]
    elif isinstance(hkv, int):
        info.head_count_kv = [hkv]
    info.key_length = _as_int(_first(kv, prefix + "attention.key_length", "attention.key_length"))
    info.value_length = _as_int(
        _first(kv, prefix + "attention.value_length", "attention.value_length")
    )
    info.rope_dimension_count = _as_int(
        _first(kv, prefix + "rope.dimension_count", "rope.dimension_count")
    )
    info.rope_freq_base = _as_float(_first(kv, prefix + "rope.freq_base", "rope.freq_base"))
    info.sliding_window = _as_int(
        _first(kv, prefix + "attention.sliding_window", "attention.sliding_window")
    )
    info.vocab_size = _as_int(_first(kv, prefix + "vocab_size", "vocab_size"))
    info.expert_count = _as_int(_first(kv, prefix + "expert_count", "expert_count"))
    info.expert_used_count = _as_int(_first(kv, prefix + "expert_used_count", "expert_used_count"))
    info.expert_shared_count = _as_int(_first(kv, prefix + "expert_shared_count", "expert_shared_count"))
    info.tokenizer_model = str(kv.get("tokenizer.ggml.model", "") or "")
    info.split_no = _as_int(kv.get("split.no"))
    info.split_count = _as_int(kv.get("split.count"))

    quant, source = detect_quantization(info.path, info.file_type)
    info.quant_label = quant
    info.quant_source = source


def _first(kv: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in kv and kv[key] is not None:
            return kv[key]
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def kv_cache_bytes(
    info: GgufInfo,
    context_size: int,
    kv_type: str = "f16",
    layers: int | None = None,
) -> float:
    """Estimated KV cache size for ``context_size`` tokens.

    f16 assumes 2 bytes per element. Quantized KV cache types are approximated
    using llama.cpp block sizes (q8_0 ~1.0625 B/elem, q4_0 ~0.5625 B/elem).
    """
    bytes_per_elem = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}.get(kv_type, 2.0)
    if not info.block_count or not info.head_count:
        return 0.0
    head_dim_key = info.key_length or (info.embedding_length // info.head_count)
    head_dim_val = info.value_length or head_dim_key
    if not head_dim_key or not head_dim_val:
        return 0.0
    n_layers = layers if layers is not None else info.block_count
    n_layers = max(0, min(n_layers, info.block_count))
    kv_heads = info.head_count_kv or [info.head_count]
    total_per_layer_tokens = 0.0
    for layer in range(n_layers):
        heads = kv_heads[min(layer, len(kv_heads) - 1)] if kv_heads else info.head_count
        total_per_layer_tokens += heads * (head_dim_key + head_dim_val)
    return total_per_layer_tokens * max(0, context_size) * bytes_per_elem


def estimate_vram(
    info: GgufInfo,
    model_bytes: int,
    gpu_layers: int,
    context_size: int,
    kv_type: str = "f16",
) -> VramEstimate:
    """Rough VRAM estimate: weights on GPU + KV cache + CUDA/compute overhead.

    This is an estimate to guide offloading choices, not a guarantee. llama.cpp
    also allocates compute buffers whose size depends on batch size and model.
    """
    blocks = info.block_count or 0
    if blocks > 0:
        offload = max(0.0, min(1.0, gpu_layers / blocks))
        if gpu_layers >= blocks:
            offload = 1.0
    else:
        offload = 1.0 if gpu_layers > 0 else 0.0
    vram_layers = int(round(blocks * offload)) if blocks else 0
    weights = model_bytes * offload
    kv = kv_cache_bytes(info, context_size, kv_type, layers=vram_layers or None)
    overhead = 0.0
    if offload > 0:
        # CUDA context + compute buffers. Scales mildly with offloaded weights.
        overhead = (256 * 1024 * 1024) + min(512 * 1024 * 1024, model_bytes * 0.08)
    total = weights + kv + overhead
    return VramEstimate(
        total_bytes=total,
        weights_bytes=weights,
        kv_cache_bytes=kv,
        overhead_bytes=overhead,
        offload_fraction=offload,
        context_size=context_size,
        gpu_layers=gpu_layers,
    )


def human_bytes(value: float | int | None, decimals: int = 1) -> str:
    if value is None:
        return "—"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.{decimals}f} {unit}"
        size /= 1024
    return f"{size:.{decimals}f} TB"
