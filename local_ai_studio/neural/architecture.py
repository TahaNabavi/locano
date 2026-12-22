"""GGUF-based architecture builder and runtime telemetry merger.

Builds :class:`~neural.types.ArchitectureMetadata` from a parsed GGUF file
(:class:`~gguf.reader.GgufInfo`) and its real tensor layout, so Neural Studio can
draw structural components that are backed by actual model bytes rather than
guesses. Also merges live runtime telemetry into a static architecture snapshot.
"""

from __future__ import annotations

from dataclasses import asdict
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


class ArchitectureBuilder:
    """Builds :class:`ArchitectureMetadata` from GGUF info + tensor layout."""

    # Map GGUF tensor roles to human-readable component roles for the graph.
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

    def build(self) -> ArchitectureMetadata:
        info = self.info
        layout: TensorLayout = info.tensor_layout or TensorLayout()

        meta = ArchitectureMetadata(
            architecture=info.architecture or "",
            arch_label=info.arch_label or "",
            param_count=info.tensor_params,
            param_label=info.params_label or "",
            quant_label=info.quant_label or "",
            context_length=info.context_length,
            embedding_length=info.embedding_length,
            block_count=info.block_count,
            head_count=info.head_count,
            head_count_kv=list(info.head_count_kv),
            key_length=info.key_length,
            value_length=info.value_length,
            rope_dimension_count=info.rope_dimension_count,
            rope_freq_base=info.rope_freq_base,
            sliding_window=info.sliding_window,
            vocab_size=info.vocab_size,
            expert_count=info.expert_count,
            expert_used_count=info.expert_used_count,
            expert_shared_count=info.expert_shared_count,
            tokenizer_model=info.tokenizer_model,
            has_chat_template=info.has_chat_template,
            gguf_version=info.gguf_version,
            tensor_count=info.tensor_count,
            tensor_layout=layout.to_dict(),
            source={},
        )

        # Provenance: which fields come from real GGUF metadata vs inferred.
        src: dict[str, EvidenceKind] = {}
        for field_name in (
            "architecture", "arch_label", "context_length", "embedding_length",
            "block_count", "head_count", "head_count_kv", "key_length",
            "value_length", "rope_dimension_count", "sliding_window",
            "vocab_size", "expert_count", "expert_used_count", "expert_shared_count",
            "tokenizer_model", "has_chat_template", "gguf_version",
        ):
            src[field_name] = "structural" if getattr(info, field_name, None) not in (None, "", []) else "unsupported"
        src["tensor_layout"] = "structural" if layout.has_evidence else "unsupported"
        src["param_count"] = "structural" if info.tensor_params else "unsupported"
        meta.source = src

        # Build components from real tensor layout.
        components = self._build_components(layout, info)
        meta.components = components

        if info.error:
            meta.note = f"GGUF parse reported: {info.error}"
        elif not layout.has_evidence:
            meta.note = "Tensor descriptors were not collected (file too large or tensors disabled); architecture is metadata-only."
        return meta

    def _build_components(self, layout: TensorLayout, info: GgufInfo) -> list[TensorComponent]:
        components: list[TensorComponent] = []

        # Global (non-layer) components first.
        global_roles = ["embedding", "output", "output_norm", "position"]
        for role in global_roles:
            count = layout.roles.get(role, 0)
            if count:
                tensors = self._tensor_index.get((role, None), [])
                names = [t.name for t in tensors][:50]
                shapes = {t.name: t.dims for t in tensors}
                comp = TensorComponent(
                    role=role, layer=None, is_moe=False,
                    tensor_names=names, shapes=shapes,
                    hint_dim=self._infer_dim_for_role(role, info, shapes),
                    evidence=evidence("structural", f"{count} tensor(s) in GGUF"),
                )
                components.append(comp)

        # Per-layer components, aggregated per layer index.
        for layer_index in sorted(layout.layer_roles):
            roles = layout.layer_roles[layer_index]
            is_moe_layer = layer_index in set(layout.moe_layers)
            for role in roles:
                tensors = self._tensor_index.get((role, layer_index), [])
                names = [t.name for t in tensors][:50]
                shapes = {t.name: t.dims for t in tensors}
                comp = TensorComponent(
                    role=role, layer=layer_index,
                    is_moe=is_moe_layer and "moe" in role,
                    tensor_names=names, shapes=shapes,
                    hint_dim=self._infer_dim_for_role(role, info, shapes),
                    hint_heads=info.head_count,
                    hint_kv_heads=(info.head_count_kv[layer_index]
                                   if layer_index < len(info.head_count_kv) else None),
                    evidence=evidence("structural", f"layer {layer_index} tensor(s) in GGUF"),
                )
                components.append(comp)

        return components

    def _infer_dim_for_role(
        self, role: str, info: GgufInfo, shapes: dict[str, tuple[int, ...]]
    ) -> int | None:
        """Return a hinted dimension from real tensor shapes when available."""
        for dims in shapes.values():
            if dims:
                # For embedding/output the vocab dim is usually dims[0]; for
                # attention/FFN the model dim is dims[1] (square) or dims[0].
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
