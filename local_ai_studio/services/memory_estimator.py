"""GGUF-based memory estimation and pre-launch resource reports.

Estimates are approximate by design. They use real GGUF metadata (architecture,
layer count, per-layer KV head counts, key/value dimensions, sliding window,
quantization/file size) and the configured runtime parameters (context, batch,
micro-batch/ubatch, GPU layers, KV cache type). Nothing here changes runtime
settings automatically: the pre-launch report only compares the estimate with
available resources and budgets and proposes recommendations.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..gguf.reader import GgufInfo, parse_gguf
from ..runtime.budgets import BudgetEvaluation, BudgetEvaluator, InstanceBudget

log = logging.getLogger(__name__)

MIB = 1024 * 1024

# Bytes per KV element for common llama.cpp cache types. Quantized formats use
# block sizes (q8_0 = 34 bytes / 32 elements, q4_0 = 18 / 32, etc.).
KV_CACHE_BYTES_PER_ELEMENT: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

KV_CACHE_ALIASES = {
    "auto": "f16",
    "fp16": "f16",
    "half": "f16",
    "fp32": "f32",
    "float32": "f32",
    "q8": "q8_0",
    "q4": "q4_0",
}

_KV_TYPE_RE = re.compile(r"(?:--cache-type-k|-ctk)\s+([A-Za-z0-9_]+)")

_parse_lock = threading.Lock()
_parse_cache: dict[str, tuple[float, int, GgufInfo]] = {}
_MAX_CACHE = 32


def normalize_kv_cache_type(value: Any) -> tuple[str, bool]:
    """Return ``(normalized_type, recognized)``."""
    raw = str(value or "f16").strip().lower()
    raw = KV_CACHE_ALIASES.get(raw, raw)
    if raw in KV_CACHE_BYTES_PER_ELEMENT:
        return raw, True
    return "f16", False


def kv_type_from_extra_args(extra_args: str) -> str | None:
    match = _KV_TYPE_RE.search(str(extra_args or ""))
    if match:
        return match.group(1)
    return None


def inspect_gguf(model_path: str | os.PathLike[str], *, use_cache: bool = True) -> tuple[GgufInfo | None, str]:
    """Parse real GGUF metadata, with a small mtime/size-keyed cache.

    Returns ``(info, error)``. Invalid or non-GGUF files produce an explicit
    error instead of fabricated metadata.
    """
    path = Path(str(model_path)).expanduser()
    if not str(model_path or "").strip():
        return None, "No model file path was provided."
    if not path.is_file():
        return None, f"Model file not found: {path}"
    try:
        stat = path.stat()
    except OSError as exc:
        return None, f"Could not stat model file: {exc}"
    key = os.path.normcase(os.path.abspath(str(path)))
    if use_cache:
        with _parse_lock:
            cached = _parse_cache.get(key)
            if cached is not None and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
                info = cached[2]
                return (info, "" if info.parsed_ok else (info.error or "GGUF metadata could not be parsed"))
    try:
        info = parse_gguf(path, with_tensors=True)
    except Exception as exc:
        return None, f"GGUF metadata could not be parsed: {exc}"
    if use_cache:
        with _parse_lock:
            _parse_cache[key] = (stat.st_mtime, stat.st_size, info)
            if len(_parse_cache) > _MAX_CACHE:
                oldest = min(_parse_cache, key=lambda k: _parse_cache[k][0])
                _parse_cache.pop(oldest, None)
    if not info.parsed_ok:
        return info, info.error or "GGUF metadata is incomplete."
    return info, ""


@dataclass
class MemoryEstimate:
    model_path: str = ""
    model_name: str = ""
    is_estimate: bool = True
    metadata_available: bool = False
    metadata_source: str = ""
    insufficient_metadata_reason: str = ""
    architecture: str = ""
    quantization: str = ""
    layer_count: int = 0
    layers_offloaded: int = 0
    offload_fraction: float = 0.0
    all_layers_gpu: bool = False
    context_size: int = 0
    batch_size: int = 0
    ubatch_size: int = 0
    parallel: int = 1
    flash_attn: str = "auto"
    kv_cache_type: str = "f16"
    kv_cache_recognized: bool = True
    weights_total_bytes: int = 0
    weights_gpu_bytes: int = 0
    weights_cpu_bytes: int = 0
    kv_cache_total_bytes: int = 0
    kv_cache_gpu_bytes: int = 0
    kv_cache_cpu_bytes: int = 0
    compute_buffer_gpu_bytes: int = 0
    compute_buffer_cpu_bytes: int = 0
    runtime_overhead_gpu_bytes: int = 0
    runtime_overhead_cpu_bytes: int = 0
    safety_margin_percent: float = 0.0
    uncertainty_margin_bytes: int = 0
    estimated_vram_bytes: int = 0  # required VRAM including margin
    estimated_ram_bytes: int = 0  # required CPU/system RAM including margin
    estimated_total_bytes: int = 0
    vram_base_bytes: int = 0
    ram_base_bytes: int = 0
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence: str = "medium"  # low | medium | high

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "model_name": self.model_name,
            "is_estimate": self.is_estimate,
            "metadata_available": self.metadata_available,
            "metadata_source": self.metadata_source,
            "insufficient_metadata_reason": self.insufficient_metadata_reason,
            "architecture": self.architecture,
            "quantization": self.quantization,
            "layer_count": self.layer_count,
            "layers_offloaded": self.layers_offloaded,
            "offload_fraction": self.offload_fraction,
            "all_layers_gpu": self.all_layers_gpu,
            "context_size": self.context_size,
            "batch_size": self.batch_size,
            "ubatch_size": self.ubatch_size,
            "parallel": self.parallel,
            "flash_attn": self.flash_attn,
            "kv_cache_type": self.kv_cache_type,
            "kv_cache_recognized": self.kv_cache_recognized,
            "weights_total_bytes": self.weights_total_bytes,
            "weights_gpu_bytes": self.weights_gpu_bytes,
            "weights_cpu_bytes": self.weights_cpu_bytes,
            "kv_cache_total_bytes": self.kv_cache_total_bytes,
            "kv_cache_gpu_bytes": self.kv_cache_gpu_bytes,
            "kv_cache_cpu_bytes": self.kv_cache_cpu_bytes,
            "compute_buffer_gpu_bytes": self.compute_buffer_gpu_bytes,
            "compute_buffer_cpu_bytes": self.compute_buffer_cpu_bytes,
            "runtime_overhead_gpu_bytes": self.runtime_overhead_gpu_bytes,
            "runtime_overhead_cpu_bytes": self.runtime_overhead_cpu_bytes,
            "safety_margin_percent": self.safety_margin_percent,
            "uncertainty_margin_bytes": self.uncertainty_margin_bytes,
            "estimated_vram_bytes": self.estimated_vram_bytes,
            "estimated_ram_bytes": self.estimated_ram_bytes,
            "estimated_total_bytes": self.estimated_total_bytes,
            "vram_base_bytes": self.vram_base_bytes,
            "ram_base_bytes": self.ram_base_bytes,
            "assumptions": list(self.assumptions),
            "warnings": list(self.warnings),
            "confidence": self.confidence,
            "approximate": True,
        }


def _kv_head_count(info: GgufInfo, layer: int) -> int:
    heads = info.head_count or 0
    kv_heads = [h for h in (info.head_count_kv or []) if h is not None]
    if not kv_heads:
        return max(1, heads)
    if len(kv_heads) == 1:
        value = kv_heads[0]
    else:
        value = kv_heads[min(layer, len(kv_heads) - 1)]
    if value <= 0:
        return max(1, heads)
    return int(value)


def _mla_rank(info: GgufInfo) -> int | None:
    """Detect compressed-latent (MLA-style) KV metadata when present."""
    candidates = (
        f"{info.architecture}.attention.kv_lora_rank",
        "attention.kv_lora_rank",
        "kv_lora_rank",
    )
    for key in candidates:
        value = info.metadata.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return int(value)
    return None


def architecture_kv_cache_bytes(
    info: GgufInfo,
    context_size: int,
    kv_type: str = "f16",
    *,
    layers: int | None = None,
    notes: list[str] | None = None,
) -> int:
    """Architecture-aware KV cache estimate.

    Accounts for per-layer KV head counts (GQA/MQA), explicit key/value head
    dimensions, sliding-window attention, and compressed-latent (MLA-style)
    metadata when present. Returns 0 when required metadata is missing.
    """
    notes = notes if notes is not None else []
    blocks = int(info.block_count or 0)
    if blocks <= 0:
        return 0
    n_layers = blocks if layers is None else max(0, min(int(layers), blocks))
    if n_layers <= 0 or context_size <= 0:
        return 0
    normalized, recognized = normalize_kv_cache_type(kv_type)
    bytes_per_element = KV_CACHE_BYTES_PER_ELEMENT[normalized]
    if not recognized:
        notes.append(
            f"Unknown KV cache type '{kv_type}'; assumed f16 (2 bytes per element)."
        )

    mla_rank = _mla_rank(info)
    if mla_rank is not None:
        rope = int(info.rope_dimension_count or 0)
        dims_per_layer = float(mla_rank + (rope if rope > 0 else 64))
        layer_bytes = dims_per_layer * bytes_per_element * max(0, int(context_size))
        notes.append(
            f"{info.architecture or 'Model'} uses compressed-latent KV metadata "
            f"(rank {mla_rank}); KV cache is estimated from that compressed dimension."
        )
        return int(math.ceil(layer_bytes * n_layers))

    if not info.head_count or not info.embedding_length:
        return 0
    head_dim = int(info.embedding_length) // max(1, int(info.head_count))
    key_dim = int(info.key_length or head_dim or info.rope_dimension_count or 0)
    value_dim = int(info.value_length or (info.embedding_length // max(1, int(info.head_count))))
    if key_dim <= 0 or value_dim <= 0:
        return 0

    sliding = int(info.sliding_window or 0)
    tokens_all = max(0, int(context_size))
    tokens_sliding = min(tokens_all, sliding) if sliding > 0 else tokens_all
    if sliding > 0:
        notes.append(
            f"Sliding-window attention metadata ({sliding} tokens) reduces KV tokens per layer."
        )

    total = 0.0
    for layer in range(n_layers):
        kv_heads = _kv_head_count(info, layer)
        layer_tokens = tokens_sliding if (sliding > 0 and layer % 2 == 0) else tokens_all if sliding > 0 else tokens_all
        # Hybrid sliding-window models (e.g. Gemma 2 style) often alternate local
        # and global layers; using half local is more accurate than applying the
        # window to every layer or ignoring it. If only one layer exists, all local.
        if sliding > 0 and n_layers == 1:
            layer_tokens = tokens_sliding
        per_token = kv_heads * (key_dim + value_dim)
        total += per_token * layer_tokens * bytes_per_element
    return int(math.ceil(total))


def _split_parallel_context(context_size: int, parallel: int) -> tuple[int, str]:
    # llama.cpp's n_ctx is the total KV context shared by parallel slots.
    return max(1, int(context_size)), "context_size is treated as the total KV context shared across parallel slots"


def estimate_memory(
    model_path: str | os.PathLike[str],
    *,
    context_size: int = 8192,
    gpu_layers: int = 99,
    batch_size: int = 2048,
    ubatch_size: int = 512,
    parallel: int = 1,
    kv_cache_type: str = "f16",
    flash_attn: str = "auto",
    safety_margin_percent: float = 12.0,
    model_name: str = "",
    info: GgufInfo | None = None,
    metadata_error: str = "",
) -> MemoryEstimate:
    """Estimate VRAM/RAM requirements for one model configuration."""
    path = str(model_path or "")
    est = MemoryEstimate(
        model_path=path,
        model_name=model_name or (Path(path).stem if path else "model"),
        context_size=max(0, int(context_size)),
        batch_size=max(32, int(batch_size or 2048)),
        ubatch_size=max(16, int(ubatch_size or 512)),
        parallel=max(1, int(parallel or 1)),
        flash_attn=str(flash_attn or "auto"),
        safety_margin_percent=max(0.0, min(50.0, float(safety_margin_percent or 0.0))),
    )
    normalized_kv, recognized = normalize_kv_cache_type(kv_cache_type)
    est.kv_cache_type = normalized_kv
    est.kv_cache_recognized = recognized
    notes = est.assumptions
    warnings = est.warnings

    if info is None and not metadata_error:
        info, metadata_error = inspect_gguf(path)
    if info is not None:
        info_ok = bool(info.parsed_ok) and bool(
            info.block_count or info.embedding_length or info.head_count or info.tensor_count
        )
    else:
        info_ok = False

    if not info_ok:
        est.metadata_available = False
        est.metadata_source = "unavailable"
        est.insufficient_metadata_reason = metadata_error or (
            info.error if info is not None and info.error else
            "GGUF metadata is missing layer, head or embedding information."
        )
        est.confidence = "low"
        warnings.append(
            "GGUF metadata is unavailable or incomplete, so KV cache and exact quantized "
            "weight sizes cannot be determined. The estimate is a low-confidence fallback "
            f"based on file size only ({est.insufficient_metadata_reason})."
        )
        try:
            file_size = Path(path).stat().st_size if path and Path(path).is_file() else 0
        except OSError:
            file_size = 0
        est.weights_total_bytes = int(file_size)
        if gpu_layers > 0 and file_size > 0:
            est.layers_offloaded = int(gpu_layers)
            est.offload_fraction = 1.0
            est.all_layers_gpu = True
            est.weights_gpu_bytes = int(file_size)
            est.weights_cpu_bytes = 0
            est.compute_buffer_gpu_bytes = 128 * MIB
            est.runtime_overhead_gpu_bytes = 256 * MIB
            est.runtime_overhead_cpu_bytes = 64 * MIB
        else:
            est.weights_cpu_bytes = int(file_size)
            est.compute_buffer_cpu_bytes = 64 * MIB
            est.runtime_overhead_cpu_bytes = 64 * MIB
        est.vram_base_bytes = (
            est.weights_gpu_bytes
            + est.compute_buffer_gpu_bytes
            + est.runtime_overhead_gpu_bytes
        )
        est.ram_base_bytes = (
            est.weights_cpu_bytes
            + est.compute_buffer_cpu_bytes
            + est.runtime_overhead_cpu_bytes
        )
    else:
        assert info is not None
        est.metadata_available = True
        est.metadata_source = "gguf"
        est.architecture = str(info.architecture or "")
        est.quantization = str(info.quant_label or "")
        est.layer_count = int(info.block_count or 0)
        embedding = int(info.embedding_length or 0)
        blocks = int(info.block_count or 0)
        head_count = int(info.head_count or 0)
        vocab = int(info.vocab_size or 0)
        requested_layers = max(0, int(gpu_layers or 0))
        if blocks > 0:
            offloaded = min(blocks, requested_layers)
            if requested_layers >= blocks:
                offloaded = blocks
            offload_fraction = offloaded / blocks
            all_gpu = offloaded >= blocks
        else:
            offloaded = 1 if requested_layers > 0 else 0
            offload_fraction = 1.0 if requested_layers > 0 else 0.0
            all_gpu = requested_layers > 0
            warnings.append(
                "Layer count is missing from the GGUF metadata; offload is approximated as all-or-nothing."
            )
        est.layers_offloaded = int(offloaded)
        est.offload_fraction = float(offload_fraction)
        est.all_layers_gpu = bool(all_gpu)

        weights_total = int(info.file_size or 0)
        if weights_total <= 0:
            try:
                weights_total = int(Path(path).stat().st_size)
            except OSError:
                weights_total = 0
        if info.is_split:
            warnings.append(
                f"This is a split model (part {int(info.split_no or 0) + 1} of {info.split_count}); "
                "weights are estimated from the file size of the selected shard only."
            )
        est.weights_total_bytes = weights_total
        if all_gpu:
            est.weights_gpu_bytes = weights_total
            est.weights_cpu_bytes = 0
        elif offload_fraction <= 0:
            est.weights_gpu_bytes = 0
            est.weights_cpu_bytes = weights_total
        else:
            est.weights_gpu_bytes = int(math.ceil(weights_total * offload_fraction))
            est.weights_cpu_bytes = max(0, weights_total - est.weights_gpu_bytes)
            notes.append(
                "Partial GPU offload splits weights and KV cache proportionally by layer count; "
                "non-repeating tensors (embeddings/output) may differ from this split."
            )

        kv_layers = blocks if blocks > 0 else 0
        kv_gpu_layers = int(round(kv_layers * offload_fraction)) if kv_layers else 0
        if all_gpu:
            kv_gpu_layers = kv_layers
        kv_total = architecture_kv_cache_bytes(
            info,
            est.context_size,
            normalized_kv,
            layers=kv_layers,
            notes=notes,
        )
        if kv_total <= 0 and kv_layers > 0:
            warnings.append(
                "KV cache could not be sized from GGUF attention metadata "
                "(missing head count/length); KV usage is omitted from the estimate."
            )
        est.kv_cache_total_bytes = kv_total
        if kv_layers > 0:
            est.kv_cache_gpu_bytes = int(math.ceil(kv_total * (kv_gpu_layers / kv_layers)))
        else:
            est.kv_cache_gpu_bytes = kv_total if all_gpu else 0
        est.kv_cache_cpu_bytes = max(0, kv_total - est.kv_cache_gpu_bytes)
        notes.append(
            f"KV cache uses {normalized_kv} bytes/element, per-layer KV head counts "
            f"(GQA/MQA aware) and context {est.context_size:,}; "
            + _split_parallel_context(est.context_size, est.parallel)[1]
            + "."
        )

        # Compute buffers scale with micro-batch/batch and hidden size. These
        # are rough llama.cpp compute-graph estimates, not exact allocations.
        emb = max(256, embedding)
        ub = est.ubatch_size
        b = est.batch_size
        heads = max(1, head_count)
        activation = ub * emb * 4 * 5  # f32 residual/norm/FFN scratch
        attn_scores = ub * heads * 4 * 2
        logits = min(b, 2048) * max(vocab or 32000, 1024) * 4 * 0.12
        flash_factor = 1.15 if est.flash_attn == "off" else 1.0
        gpu_compute = 0
        cpu_compute = 0
        if offload_fraction > 0:
            gpu_compute = int(
                max(96 * MIB, (activation + attn_scores) * flash_factor * max(0.35, min(1.0, offload_fraction)))
                + logits * 0.5
            )
        if offload_fraction < 1.0:
            share = 1.0 - max(0.0, min(1.0, offload_fraction))
            cpu_compute = int(max(48 * MIB, (activation * 0.55 + attn_scores * 0.35) * share) + logits * 0.5 * share)
        if all_gpu:
            # Host-side CPU buffers are still needed for tokenization/output.
            cpu_compute += 32 * MIB
        est.compute_buffer_gpu_bytes = gpu_compute
        est.compute_buffer_cpu_bytes = cpu_compute
        notes.append(
            f"Compute buffers scale with ubatch {est.ubatch_size}, batch {est.batch_size}, "
            f"embedding {embedding}, heads {head_count}, vocab {vocab or 'unknown'} and flash attention "
            f"'{est.flash_attn}'; they are approximate."
        )

        # Backend/runtime overhead: CUDA context + graph scratch on GPU, process
        # and thread overhead on CPU.
        if offload_fraction > 0:
            est.runtime_overhead_gpu_bytes = 256 * MIB + int(weights_total * 0.02)
            est.runtime_overhead_cpu_bytes = 96 * MIB + int(weights_total * 0.01)
        else:
            est.runtime_overhead_gpu_bytes = 0
            est.runtime_overhead_cpu_bytes = 96 * MIB + int(weights_total * 0.01)
        if est.architecture:
            notes.append(f"Architecture metadata: {est.architecture}.")
        est.confidence = "medium" if kv_total > 0 and blocks > 0 else "low"

    est.vram_base_bytes = int(
        est.weights_gpu_bytes
        + est.kv_cache_gpu_bytes
        + est.compute_buffer_gpu_bytes
        + est.runtime_overhead_gpu_bytes
    )
    est.ram_base_bytes = int(
        est.weights_cpu_bytes
        + est.kv_cache_cpu_bytes
        + est.compute_buffer_cpu_bytes
        + est.runtime_overhead_cpu_bytes
    )
    margin_fraction = est.safety_margin_percent / 100.0
    est.estimated_vram_bytes = int(math.ceil(est.vram_base_bytes * (1.0 + margin_fraction))) if est.vram_base_bytes else 0
    est.estimated_ram_bytes = int(math.ceil(est.ram_base_bytes * (1.0 + margin_fraction))) if est.ram_base_bytes else 0
    est.uncertainty_margin_bytes = (
        (est.estimated_vram_bytes - est.vram_base_bytes)
        + (est.estimated_ram_bytes - est.ram_base_bytes)
    )
    est.estimated_total_bytes = est.estimated_vram_bytes + est.estimated_ram_bytes
    if est.safety_margin_percent > 0:
        notes.append(
            f"An uncertainty/safety margin of {est.safety_margin_percent:.1f}% is added to both VRAM and RAM estimates."
        )
    notes.append("All numbers are approximate planning estimates, not hard reservations.")
    return est


@dataclass
class PreLaunchReport:
    generated_at: float = field(default_factory=time.time)
    instance_id: str = ""
    model_path: str = ""
    model_name: str = ""
    estimate: MemoryEstimate = field(default_factory=MemoryEstimate)
    available_ram_bytes: int | None = None
    total_ram_bytes: int | None = None
    available_vram_bytes: int | None = None
    total_vram_bytes: int | None = None
    reserved_ram_bytes: int = 0
    reserved_vram_bytes: int = 0
    estimated_ram_required_bytes: int = 0
    estimated_vram_required_bytes: int = 0
    fits_ram: bool | None = None
    fits_vram: bool | None = None
    offload_fraction: float = 0.0
    kv_cache_bytes: int = 0
    budget_evaluations: list[BudgetEvaluation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    metadata_available: bool = False
    insufficient_metadata_reason: str = ""
    gpu_available: bool = False
    gpu_name: str = ""
    approximate: bool = True

    @property
    def budget_compatible(self) -> bool:
        return not any(item.violated for item in self.budget_evaluations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "instance_id": self.instance_id,
            "model_path": self.model_path,
            "model_name": self.model_name,
            "estimate": self.estimate.to_dict(),
            "available_ram_bytes": self.available_ram_bytes,
            "total_ram_bytes": self.total_ram_bytes,
            "available_vram_bytes": self.available_vram_bytes,
            "total_vram_bytes": self.total_vram_bytes,
            "reserved_ram_bytes": self.reserved_ram_bytes,
            "reserved_vram_bytes": self.reserved_vram_bytes,
            "estimated_ram_required_bytes": self.estimated_ram_required_bytes,
            "estimated_vram_required_bytes": self.estimated_vram_required_bytes,
            "fits_ram": self.fits_ram,
            "fits_vram": self.fits_vram,
            "offload_fraction": self.offload_fraction,
            "kv_cache_bytes": self.kv_cache_bytes,
            "budget_evaluations": [item.to_dict() for item in self.budget_evaluations],
            "budget_compatible": self.budget_compatible,
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
            "metadata_available": self.metadata_available,
            "insufficient_metadata_reason": self.insufficient_metadata_reason,
            "gpu_available": self.gpu_available,
            "gpu_name": self.gpu_name,
            "approximate": True,
        }


def _format_bytes(value: float | int | None) -> str:
    if value is None:
        return "unavailable"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(size) < 1024 or unit == "TiB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.2f} TiB"


def _suggestions_for_report(
    report: PreLaunchReport,
    params: dict[str, Any],
    budget: InstanceBudget | None,
) -> list[str]:
    recs: list[str] = []
    est = report.estimate
    if report.fits_vram is False:
        recs.append(
            "Reduce context size or batch/ubatch size so the KV cache and compute buffers fit in available VRAM."
        )
        if est.kv_cache_type == "f16":
            recs.append("Use a smaller KV cache type (for example q8_0 or q4_0) if the backend supports it.")
        if est.offload_fraction > 0:
            recs.append("Reduce GPU layers (offload) to move part of the model back to system RAM.")
        recs.append("Choose a smaller quantization or unload an idle model before launching.")
    if report.fits_ram is False:
        recs.append(
            "Reduce context size/offload or unload an idle instance to free system memory before launching."
        )
        recs.append("Choose a smaller quantization for CPU-resident weights.")
    if not report.metadata_available:
        recs.append(
            "Verify the model file is a real GGUF with complete attention metadata; "
            "the current estimate is only a low-confidence file-size fallback."
        )
    if est.kv_cache_type != "f16" and est.kv_cache_recognized and est.kv_cache_total_bytes:
        recs.append(
            f"KV cache type '{est.kv_cache_type}' is accounted for in the estimate; "
            "ensure the backend launch flags actually apply it (the app will report unsupported flags)."
        )
    if (params.get("gpu_layers") or 0) > 0 and not report.gpu_available:
        recs.append(
            "GPU telemetry is unavailable: VRAM fit could not be verified. Confirm the GPU backend or lower GPU layers."
        )
    for evaluation in report.budget_evaluations:
        if evaluation.violated and evaluation.suggestion:
            recs.append(evaluation.suggestion)
    if budget is not None and budget.soft_vram_bytes and est.estimated_vram_bytes > budget.soft_vram_bytes:
        recs.append(
            "The soft VRAM budget would be exceeded; VRAM is not hard-capped, adjust the budget or offload/context."
        )
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for item in recs:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def build_prelaunch_report(
    spec_or_runtime: Any,
    *,
    instance_id: str = "",
    available_ram_bytes: int | None = None,
    total_ram_bytes: int | None = None,
    available_vram_bytes: int | None = None,
    total_vram_bytes: int | None = None,
    gpu_available: bool = False,
    gpu_name: str = "",
    budget: InstanceBudget | None = None,
    reserved_ram_bytes: int = 0,
    reserved_vram_bytes: int = 0,
    safety_margin_percent: float = 12.0,
    kv_cache_type: str | None = None,
) -> PreLaunchReport:
    """Build a pre-launch memory/resource report without modifying config."""
    def get(name: str, default: Any = None) -> Any:
        if isinstance(spec_or_runtime, dict):
            return spec_or_runtime.get(name, default)
        return getattr(spec_or_runtime, name, default)

    model_path = str(get("model_path", "") or "")
    model_name = str(get("model_name", "") or Path(model_path).stem)
    context_size = int(get("context_size", 8192) or 8192)
    gpu_layers = int(get("gpu_layers", 0) or 0)
    threads = int(get("threads", 0) or 0)
    parallel = int(get("parallel", 1) or 1)
    batch_size = int(get("batch_size", 2048) or 2048)
    ubatch_size = int(get("ubatch_size", 512) or 512)
    flash_attn = str(get("flash_attn", "auto") or "auto")
    extra_args = str(get("extra_args", "") or "")
    if kv_cache_type is None:
        kv_cache_type = get("kv_cache_type", None) or kv_type_from_extra_args(extra_args) or "f16"

    info, metadata_error = inspect_gguf(model_path)
    estimate = estimate_memory(
        model_path,
        context_size=context_size,
        gpu_layers=gpu_layers,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        parallel=parallel,
        kv_cache_type=str(kv_cache_type),
        flash_attn=flash_attn,
        safety_margin_percent=safety_margin_percent,
        model_name=model_name,
        info=info,
        metadata_error=metadata_error,
    )
    report = PreLaunchReport(
        instance_id=str(instance_id or get("instance_id", "") or ""),
        model_path=model_path,
        model_name=model_name,
        estimate=estimate,
        available_ram_bytes=available_ram_bytes,
        total_ram_bytes=total_ram_bytes,
        available_vram_bytes=available_vram_bytes,
        total_vram_bytes=total_vram_bytes,
        reserved_ram_bytes=max(0, int(reserved_ram_bytes or 0)),
        reserved_vram_bytes=max(0, int(reserved_vram_bytes or 0)),
        estimated_ram_required_bytes=estimate.estimated_ram_bytes,
        estimated_vram_required_bytes=estimate.estimated_vram_bytes,
        offload_fraction=estimate.offload_fraction,
        kv_cache_bytes=estimate.kv_cache_total_bytes,
        metadata_available=estimate.metadata_available,
        insufficient_metadata_reason=estimate.insufficient_metadata_reason,
        gpu_available=bool(gpu_available),
        gpu_name=str(gpu_name or ""),
        warnings=list(estimate.warnings),
    )
    if available_ram_bytes is not None:
        effective_ram = max(0, int(available_ram_bytes) - int(reserved_ram_bytes or 0))
        report.fits_ram = estimate.estimated_ram_bytes <= effective_ram
        if not report.fits_ram:
            report.warnings.append(
                f"Estimated RAM need {_format_bytes(estimate.estimated_ram_bytes)} (incl. margin) exceeds "
                f"available usable RAM {_format_bytes(effective_ram)} after reserving "
                f"{_format_bytes(reserved_ram_bytes)}."
            )
    else:
        report.fits_ram = None
        report.warnings.append("Available system RAM is unknown; RAM fit could not be verified.")

    if available_vram_bytes is not None and total_vram_bytes:
        effective_vram = max(0, int(available_vram_bytes) - int(reserved_vram_bytes or 0))
        if gpu_layers <= 0:
            report.fits_vram = True
        else:
            report.fits_vram = estimate.estimated_vram_bytes <= effective_vram
            if not report.fits_vram:
                report.warnings.append(
                    f"Estimated VRAM need {_format_bytes(estimate.estimated_vram_bytes)} (incl. margin) exceeds "
                    f"available usable VRAM {_format_bytes(effective_vram)} after reserving "
                    f"{_format_bytes(reserved_vram_bytes)}."
                )
    else:
        report.fits_vram = None if gpu_layers > 0 else True
        if gpu_layers > 0:
            report.warnings.append(
                "GPU telemetry is unavailable or no GPU was detected; VRAM fit could not be verified."
            )

    if budget is not None:
        report.budget_evaluations = BudgetEvaluator.evaluate(
            budget,
            context_size=context_size,
            cpu_threads=threads,
            gpu_layers=gpu_layers,
            available_system_ram_bytes=available_ram_bytes,
            configured_vram_estimate_bytes=estimate.estimated_vram_bytes,
        )
    report.recommendations = _suggestions_for_report(
        report,
        {
            "gpu_layers": gpu_layers,
            "context_size": context_size,
            "batch_size": batch_size,
            "ubatch_size": ubatch_size,
        },
        budget,
    )
    return report


__all__ = [
    "KV_CACHE_BYTES_PER_ELEMENT",
    "MemoryEstimate",
    "PreLaunchReport",
    "architecture_kv_cache_bytes",
    "build_prelaunch_report",
    "estimate_memory",
    "inspect_gguf",
    "kv_type_from_extra_args",
    "normalize_kv_cache_type",
]
