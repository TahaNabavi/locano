"""GGUF-based architecture builder and runtime telemetry merger.

Builds :class:`~neural.types.ArchitectureMetadata` from a parsed GGUF file
(:class:`~gguf.reader.GgufInfo`) and its real tensor layout, so Neural Studio can
draw structural components that are backed by actual model bytes rather than
guesses. Also merges live runtime telemetry into a static architecture snapshot.

Every overview field and component carries explicit provenance:

* ``GGUF metadata``      - key/value pair stored in the GGUF header.
* ``weight tensor``      - derived from real GGUF tensor descriptors
                           (names, GGML dims, storage/quantization type).
* ``derived calculation`` - computed from the above (e.g. parameter sum).
* ``runtime observation`` - observed from live inference / probe telemetry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..gguf.reader import GgufInfo, TensorInfo, TensorLayout, classify_tensor
from .types import (
    ArchitectureMetadata,
    EvidenceKind,
    TensorComponent,
    evidence,
)


def _int(v: Any) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    return None


def _float(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _prov(kind: EvidenceKind, source: str, detail: str = "") -> dict[str, Any]:
    """Build a provenance record: kind + human source + optional detail."""
    return {"kind": kind, "source": source, "detail": detail}


def _fmt_num(value: int | float | None) -> str:
    if value is None:
        return "missing"
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value)


class ArchitectureBuilder:
    """Builds :class:`ArchitectureMetadata` from GGUF info + tensor layout."""

    # Map GGUF tensor roles to human-readable component labels for the graph.
    _ROLE_LABEL = {
        "embedding": "Token Embedding",
        "output": "Output / LM Head",
        "output_norm": "Final Norm",
        "position": "Position Embeddings",
        "attn_q": "Attention Q",
        "attn_k": "Attention K",
        "attn_v": "Attention V",
        "attn_output": "Attention Output",
        "attn_norm": "Attention Norm",
        "attn_q_norm": "Attention Q Norm",
        "attn_k_norm": "Attention K Norm",
        "post_attn_norm": "Post-Attention Norm",
        "ffn_gate": "FFN Gate",
        "ffn_up": "FFN Up",
        "ffn_down": "FFN Down",
        "ffn_norm": "FFN Norm",
        "moe_router": "MoE Router",
        "moe_expert_ffn": "MoE Expert FFN",
        "ssm": "SSM / Mixer",
        "other": "Other",
    }

    def __init__(self, gguf_info: GgufInfo) -> None:
        self.info = gguf_info
        # Index real tensors by (role, layer) so the graph uses actual names/shapes.
        self._tensor_index: dict[tuple[str, int | None], list[TensorInfo]] = {}
        for t in gguf_info.tensors or []:
            role, layer, _is_moe = classify_tensor(t.name)
            self._tensor_index.setdefault((role, layer), []).append(t)

    # ---- tensor helpers ---------------------------------------------------

    @staticmethod
    def _tensor_descriptor(t: TensorInfo) -> dict[str, Any]:
        return {
            "name": t.name,
            "shape": list(t.dims),
            "dtype": t.dtype,
            "quantization": t.quantization,
            "ggml_type": t.ggml_type,
            "type_label": t.type_label,
            "elements": t.elements,
        }

    def _derive_vocab_size(self) -> tuple[int | None, dict[str, Any] | None]:
        """Derive vocab size from embedding/output tensor dims when metadata omits it."""
        info = self.info
        for role, label in (("embedding", "embedding"), ("output", "output")):
            for t in self._tensor_index.get((role, None), []):
                if len(t.dims) >= 2:
                    vocab = int(t.dims[-1])
                    return vocab, _prov(
                        "structural",
                        "weight tensor",
                        f"derived from {t.name} dims {tuple(t.dims)} (GGUF metadata has no vocab_size key)",
                    )
        return None, None

    def _tensor_param_total(self) -> int | None:
        tensors = self.info.tensors or []
        if not tensors:
            return None
        total = 0
        for t in tensors:
            total += t.elements
        return total if total > 0 else None

    # ---- build ------------------------------------------------------------

    def build(self) -> ArchitectureMetadata:
        info = self.info
        layout: TensorLayout = info.tensor_layout or TensorLayout()
        tensors = info.tensors or []

        vocab_size = info.vocab_size
        vocab_prov: dict[str, Any] | None = None
        if vocab_size is None:
            vocab_size, vocab_prov = self._derive_vocab_size()

        tensor_total = info.tensor_params or self._tensor_param_total()
        param_source = ""
        if tensor_total:
            param_source = "weight tensor" if tensors else "GGUF metadata"

        model_name = (
            info.name
            or info.basename
            or (Path(info.path).stem if info.path else "")
        )
        meta = ArchitectureMetadata(
            architecture=info.architecture or "",
            arch_label=info.arch_label or "",
            model_name=model_name,
            model_path=info.path or "",
            file_size=info.file_size or None,
            param_count=tensor_total,
            param_label=info.params_label or "",
            param_source=param_source,
            quant_label=info.quant_label or "",
            quant_source=info.quant_source or "",
            context_length=info.context_length,
            embedding_length=info.embedding_length,
            feed_forward_length=info.feed_forward_length,
            feed_forward_lengths=list(info.feed_forward_lengths),
            block_count=info.block_count,
            head_count=info.head_count,
            head_count_kv=list(info.head_count_kv),
            key_length=info.key_length,
            value_length=info.value_length,
            rope_dimension_count=info.rope_dimension_count,
            rope_freq_base=info.rope_freq_base,
            sliding_window=info.sliding_window,
            vocab_size=vocab_size,
            expert_count=info.expert_count,
            expert_used_count=info.expert_used_count,
            expert_shared_count=info.expert_shared_count,
            tokenizer_model=info.tokenizer_model,
            has_chat_template=info.has_chat_template,
            gguf_version=info.gguf_version,
            file_type=info.file_type,
            tensor_count=info.tensor_count,
            tensor_layout=layout.to_dict(),
            source={},
        )

        # Provenance: which fields come from real GGUF metadata vs inferred/tensors.
        src: dict[str, EvidenceKind] = {}
        prov: dict[str, dict[str, Any]] = {}
        metadata_fields = (
            "architecture", "arch_label", "model_name", "context_length",
            "embedding_length", "feed_forward_length", "block_count",
            "head_count", "head_count_kv", "key_length", "value_length",
            "rope_dimension_count", "rope_freq_base", "sliding_window",
            "vocab_size", "expert_count", "expert_used_count",
            "expert_shared_count", "tokenizer_model", "has_chat_template",
            "gguf_version", "file_type",
        )
        for field_name in metadata_fields:
            value = getattr(meta, field_name, None)
            if field_name == "vocab_size" and vocab_prov is not None:
                src[field_name] = "structural"
                prov[field_name] = vocab_prov
                continue
            if value not in (None, "", []):
                src[field_name] = "structural"
                prov[field_name] = _prov(
                    "structural", "GGUF metadata", f"{field_name}={_fmt_num(value)}"
                )
            else:
                src[field_name] = "unsupported"
                prov[field_name] = _prov("unsupported", "unavailable", "not present in GGUF metadata")

        if meta.quant_label:
            quant_kind: EvidenceKind = "structural" if info.quant_source == "metadata" else "inferred"
            quant_src_label = "GGUF metadata" if info.quant_source == "metadata" else (
                "derived calculation" if info.quant_source == "filename" else "GGUF metadata"
            )
            src["quant_label"] = quant_kind
            prov["quant_label"] = _prov(
                quant_kind,
                quant_src_label,
                f"{meta.quant_label} (from {info.quant_source or 'GGUF'})",
            )
        else:
            src["quant_label"] = "unsupported"
            prov["quant_label"] = _prov("unsupported", "unavailable", "no quantization evidence")

        src["tensor_layout"] = "structural" if layout.has_evidence else "unsupported"
        prov["tensor_layout"] = _prov(
            "structural" if layout.has_evidence else "unsupported",
            "weight tensor" if layout.has_evidence else "unavailable",
            f"{layout.collected_tensors} tensor descriptor(s) collected of {layout.total_tensors}",
        )
        src["tensor_count"] = "structural" if info.tensor_count else "unsupported"
        prov["tensor_count"] = _prov(
            "structural" if info.tensor_count else "unsupported",
            "GGUF metadata" if info.tensor_count else "unavailable",
            f"tensor_count={_fmt_num(info.tensor_count)}",
        )
        if tensor_total:
            src["param_count"] = "structural"
            prov["param_count"] = _prov(
                "structural",
                "weight tensor" if tensors else "GGUF metadata",
                f"{_fmt_num(tensor_total)} elements summed across {len(tensors) or info.tensor_count} tensor(s)",
            )
        else:
            src["param_count"] = "unsupported"
            prov["param_count"] = _prov("unsupported", "unavailable", "no tensor parameter count")
        if model_name:
            src["model_name"] = "structural"
            prov["model_name"] = _prov("structural", "GGUF metadata", f"name={model_name}")
        src["model_path"] = "structural" if info.path else "unsupported"
        prov["model_path"] = _prov("structural", "GGUF metadata", info.path or "no path")
        meta.source = src
        meta.provenance = prov

        # Build components from real tensor layout.
        components = self._build_components(layout, info)
        meta.components = components

        if info.error:
            meta.note = f"GGUF parse reported: {info.error}"
        elif not layout.has_evidence:
            meta.note = "Tensor descriptors were not collected (file too large or tensors disabled); architecture is metadata-only."
        return meta

    def _component_for(
        self,
        role: str,
        layer: int | None,
        tensors: list[TensorInfo],
        info: GgufInfo,
        *,
        is_moe: bool,
        note: str,
    ) -> TensorComponent:
        names = [t.name for t in tensors][:50]
        shapes = {t.name: t.dims for t in tensors}
        details = [self._tensor_descriptor(t) for t in tensors]
        param_count = sum(t.elements for t in tensors) if tensors else None
        label = self._ROLE_LABEL.get(role, role.replace("_", " ").title())
        hints = {
            "classification": "tensor naming convention (blk.<layer>.<role>)",
            "gguf_metadata": (
                f"block_count={info.block_count}, embedding_length={info.embedding_length}, "
                f"head_count={info.head_count}, head_count_kv={list(info.head_count_kv)}"
            ),
        }
        component_prov = {
            "kind": "weight_tensor",
            "source": "weight tensor",
            "detail": f"{len(tensors)} GGUF tensor descriptor(s) in file",
            "metadata": hints,
        }
        return TensorComponent(
            role=role,
            layer=layer,
            is_moe=is_moe,
            label=label,
            tensor_names=names,
            shapes=shapes,
            tensor_details=details,
            param_count=param_count,
            hint_dim=self._infer_dim_for_role(role, info, shapes),
            hint_heads=info.head_count if layer is not None else None,
            hint_kv_heads=(
                info.head_count_kv[layer] if (
                    layer is not None and layer < len(info.head_count_kv)
                ) else (info.head_count_kv[0] if (layer is not None and info.head_count_kv) else None)
            ),
            evidence=evidence("structural", note, source="weight tensor"),
            provenance=component_prov,
        )

    def _build_components(self, layout: TensorLayout, info: GgufInfo) -> list[TensorComponent]:
        components: list[TensorComponent] = []

        # Global (non-layer) components first.
        global_roles = ["embedding", "output", "output_norm", "position"]
        for role in global_roles:
            count = layout.roles.get(role, 0)
            if count:
                tensors = self._tensor_index.get((role, None), [])
                components.append(self._component_for(
                    role, None, tensors, info, is_moe=False,
                    note=f"{count} tensor(s) in GGUF",
                ))

        # Per-layer components, aggregated per layer index.
        for layer_index in sorted(layout.layer_roles):
            roles = layout.layer_roles[layer_index]
            moe_layers = set(layout.moe_layers)
            is_moe_layer = layer_index in moe_layers
            for role in roles:
                tensors = self._tensor_index.get((role, layer_index), [])
                components.append(self._component_for(
                    role, layer_index, tensors, info,
                    is_moe=is_moe_layer and "moe" in role,
                    note=f"layer {layer_index} tensor(s) in GGUF",
                ))

        return components

    def _infer_dim_for_role(
        self, role: str, info: GgufInfo, shapes: dict[str, tuple[int, ...]]
    ) -> int | None:
        """Return a hinted dimension from real tensor shapes when available."""
        for dims in shapes.values():
            if dims:
                # For embedding/output the vocab dim is usually dims[-1]; keep the
                # historical convention (last dim) used by existing tests.
                return int(dims[-1])
        # Fall back to metadata (clearly inferred, not measured).
        if role == "embedding" and info.embedding_length:
            return info.embedding_length
        if role in ("attn_q", "attn_k", "attn_v", "attn_output") and info.embedding_length:
            return info.embedding_length
        return None


class RuntimeTelemetryMerger:
    """Merges live runtime telemetry into a static :class:`ArchitectureMetadata`.

    Keeps structural and runtime evidence clearly separated so the UI can render
    different visual treatments (e.g. solid colour for structural, pulsing for
    runtime).
    """

    def __init__(self, architecture: ArchitectureMetadata) -> None:
        self.architecture = architecture
        self.layer_telemetry: dict[int, dict[str, Any]] = {}
        self.moe_routing: dict[int, Any] = {}
        self.attention: dict[str, Any] = {}
        self.activations: dict[str, Any] = {}

    def update_layer_telemetry(self, layer: int, metrics: dict[str, Any]) -> None:
        self.layer_telemetry[layer] = {
            **metrics,
            "source": "runtime",
            "updated_at": __import__("time").time(),
        }

    def update_moe_routing(self, layer: int, routing: Any) -> None:
        self.moe_routing[layer] = {
            **(routing.to_dict() if hasattr(routing, "to_dict") else dict(routing)),
            "source": "runtime",
            "updated_at": __import__("time").time(),
        }

    def merged_snapshot(self) -> dict[str, Any]:
        """Return architecture + runtime telemetry as one JSON-serialisable dict."""
        base = self.architecture.to_dict()
        base["runtime"] = {
            "layer_telemetry": {str(k): v for k, v in self.layer_telemetry.items()},
            "moe_routing": {str(k): v for k, v in self.moe_routing.items()},
            "attention": dict(self.attention),
            "activations": dict(self.activations),
        }
        return base
