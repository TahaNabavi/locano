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
    ".rope.freq_base",
    ".rope.dimension_count",
    ".expert_count",
    ".expert_used_count",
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
    head_count: int | None = None
    head_count_kv: list[int] = field(default_factory=list)
    key_length: int | None = None
    value_length: int | None = None
    rope_dimension_count: int | None = None
    vocab_size: int | None = None
    expert_count: int | None = None
    tokenizer_model: str = ""
    has_chat_template: bool = False
    split_no: int | None = None
    split_count: int | None = None
    tensor_params: int | None = None
    parsed_ok: bool = False
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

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

            if with_tensors and info.tensor_count <= 200_000:
                total_params = 0
                for _ in range(info.tensor_count):
                    cur.read_string(max_bytes=MAX_KEY_BYTES, keep=False)  # tensor name
                    n_dims = cur.unpack("I", 4)
                    if n_dims > MAX_DIMS:
                        raise ModelFileError("GGUF tensor has an invalid dimension count")
                    elements = 1
                    for _d in range(n_dims):
                        dim = cur.unpack("Q", 8)
                        elements *= dim
                    cur.unpack("I", 4)  # ggml type
                    cur.unpack("Q", 8)  # offset
                    if elements < 0 or elements > 10**15:
                        raise ModelFileError("GGUF tensor dimensions are implausible")
                    total_params += elements
                if total_params > 0:
                    info.tensor_params = total_params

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
    info.feed_forward_length = _as_int(
        _first(kv, prefix + "feed_forward_length", "feed_forward_length")
    )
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
    info.vocab_size = _as_int(_first(kv, prefix + "vocab_size", "vocab_size"))
    info.expert_count = _as_int(_first(kv, prefix + "expert_count", "expert_count"))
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
