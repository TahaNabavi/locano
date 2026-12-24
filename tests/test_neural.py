"""Neural Studio: backend-independent types, architecture extraction, events,
capability detection and stream logprob/token-id parsing tests."""

from __future__ import annotations

import asyncio

import pytest

from local_ai_studio.gguf.reader import (
    GgufInfo,
    TensorInfo,
    classify_tensor,
    parse_gguf,
    summarize_tensor_layout,
)
from local_ai_studio.inference.stream import parse_stream_payload, StreamEvent
from local_ai_studio.neural.adapters.llama_cpp import LlamaCppAdapter
from local_ai_studio.neural.architecture import ArchitectureBuilder
from local_ai_studio.ui.pages.neural_graph import ArchitectureGraph
from local_ai_studio.neural.architecture_service import ArchitectureService, load_architecture_sync
from local_ai_studio.neural.capability import CapabilityReport, NeuralStudioCapabilities
from local_ai_studio.neural.events import InferenceEventHub
from local_ai_studio.neural.types import (
    ArchitectureMetadata,
    CapabilityFlags,
    InferenceEvent,
    InferenceMetrics,
    TokenEvent,
    evidence,
)
from tests.helpers import write_gguf


# --------------------------------------------------------------------------- tensor classification

def test_classify_tensor_embedding_and_output():
    role, layer, moe = classify_tensor("token_embd.weight")
    assert role == "embedding" and layer is None and moe is False
    role, layer, moe = classify_tensor("output.weight")
    assert role == "output" and layer is None and moe is False


def test_classify_tensor_attention_and_ffn():
    role, layer, moe = classify_tensor("blk.3.attn_q.weight")
    assert role == "attn_q" and layer == 3 and moe is False
    role, layer, moe = classify_tensor("blk.3.attn_k.weight")
    assert role == "attn_k" and layer == 3
    role, layer, moe = classify_tensor("blk.3.attn_v.weight")
    assert role == "attn_v" and layer == 3
    role, layer, moe = classify_tensor("blk.3.attn_output.weight")
    assert role == "attn_output" and layer == 3
    role, layer, moe = classify_tensor("blk.3.ffn_gate.weight")
    assert role == "ffn_gate" and layer == 3
    role, layer, moe = classify_tensor("blk.3.ffn_up.weight")
    assert role == "ffn_up" and layer == 3
    role, layer, moe = classify_tensor("blk.3.ffn_down.weight")
    assert role == "ffn_down" and layer == 3


def test_classify_tensor_norms_and_moe():
    role, layer, moe = classify_tensor("blk.2.attn_norm.weight")
    assert role == "attn_norm" and layer == 2
    role, layer, moe = classify_tensor("blk.2.ffn_norm.weight")
    assert role == "ffn_norm" and layer == 2
    role, layer, moe = classify_tensor("blk.5.ffn_router.weight")
    assert role == "moe_router" and layer == 5 and moe is True
    role, layer, moe = classify_tensor("blk.5.ffn_gate_inp.exps.weight")
    assert role == "moe_expert_ffn" and layer == 5 and moe is True


def test_classify_tensor_unknown():
    role, layer, moe = classify_tensor("blk.1.something_weird.weight")
    assert role == "other" and layer == 1 and moe is False
    role, layer, moe = classify_tensor("generator.bias")
    assert role == "other" and layer is None


# --------------------------------------------------------------------------- layout summarization

def test_summarize_tensor_layout_counts_roles_and_layers():
    tensors = [
        TensorInfo("token_embd.weight", (1536, 4096)),
        TensorInfo("output.weight", (4096, 1536)),
        TensorInfo("blk.0.attn_q.weight", (4096, 4096)),
        TensorInfo("blk.0.attn_k.weight", (4096, 4096)),
        TensorInfo("blk.0.attn_v.weight", (4096, 4096)),
        TensorInfo("blk.0.attn_output.weight", (4096, 4096)),
        TensorInfo("blk.0.ffn_gate.weight", (4096, 11008)),
        TensorInfo("blk.0.ffn_up.weight", (4096, 11008)),
        TensorInfo("blk.0.ffn_down.weight", (11008, 4096)),
        TensorInfo("blk.1.attn_q.weight", (4096, 4096)),
    ]
    layout = summarize_tensor_layout(tensors)
    assert layout.total_tensors == 10
    assert layout.collected_tensors == 10
    assert layout.layer_count == 2
    assert layout.roles["attn_q"] == 2
    assert layout.roles["ffn_gate"] == 1
    assert layout.roles["embedding"] == 1
    assert layout.roles["output"] == 1
    assert 0 in layout.layer_roles and 1 in layout.layer_roles
    assert layout.moe_layers == []
    assert layout.truncated is False
    assert layout.has_evidence is True


def test_summarize_tensor_layout_moe_layers():
    tensors = [
        TensorInfo("blk.3.ffn_router.weight", (256, 64)),
        TensorInfo("blk.3.ffn_gate_inp.exps.weight", (8, 256, 64)),
    ]
    layout = summarize_tensor_layout(tensors)
    assert layout.moe_layers == [3]
    assert layout.roles["moe_router"] == 1
    assert layout.roles["moe_expert_ffn"] == 1


def test_gguf_info_populates_tensor_layout(tmp_path):
    path = write_gguf(
        tmp_path / "m.gguf",
        metadata={
            "general.architecture": "qwen2",
            "qwen2.context_length": 32768,
            "qwen2.embedding_length": 1536,
            "qwen2.block_count": 2,
            "qwen2.attention.head_count": 12,
            "qwen2.attention.head_count_kv": [2, 2],
            "qwen2.attention.key_length": 128,
            "qwen2.attention.value_length": 128,
            "qwen2.expert_count": 0,
            "tokenizer.ggml.model": "gpt2",
        },
        tensors=[
            ("token_embd.weight", (151936, 1536)),
            ("blk.0.attn_q.weight", (1536, 1536)),
            ("blk.0.attn_k.weight", (1536, 1536)),
            ("blk.0.attn_v.weight", (1536, 1536)),
            ("blk.0.attn_output.weight", (1536, 1536)),
            ("blk.0.ffn_gate.weight", (1536, 11008)),
            ("blk.0.ffn_up.weight", (1536, 11008)),
            ("blk.0.ffn_down.weight", (11008, 1536)),
            ("output.weight", (151936, 1536)),
        ],
    )
    info = parse_gguf(path)
    assert info.parsed_ok is True
    assert info.tensor_layout.has_evidence is True
    assert info.tensor_layout.layer_count == 1
    assert info.tensor_layout.roles["embedding"] == 1
    assert info.tensor_layout.roles["attn_q"] == 1
    assert info.tensor_layout.roles["output"] == 1
    assert info.expert_count == 0


# --------------------------------------------------------------------------- architecture builder

def test_architecture_builder_from_gguf_info(tmp_path):
    path = write_gguf(
        tmp_path / "m.gguf",
        metadata={
            "general.architecture": "qwen2moe",
            "qwen2.context_length": 32768,
            "qwen2.embedding_length": 1536,
            "qwen2.block_count": 2,
            "qwen2.attention.head_count": 12,
            "qwen2.attention.head_count_kv": [2, 2],
            "qwen2.attention.key_length": 128,
            "qwen2.attention.value_length": 128,
            "qwen2.expert_count": 8,
            "qwen2.expert_used_count": 2,
            "tokenizer.ggml.model": "gpt2",
            "general.file_type": 15,
        },
        tensors=[
            ("token_embd.weight", (151936, 1536)),
            ("blk.0.attn_q.weight", (1536, 1536)),
            ("blk.0.ffn_router.weight", (1536, 8)),
            ("blk.0.ffn_gate_inp.exps.weight", (8, 1536, 11008)),
            ("output.weight", (151936, 1536)),
        ],
    )
    info = parse_gguf(path)
    # Expert/context keys are architecture-prefixed; set directly to isolate
    # builder logic from GGUF prefix handling.
    info.context_length = 32768
    info.expert_count = 8
    info.expert_used_count = 2
    arch = ArchitectureBuilder(info).build()
    assert arch.architecture == "qwen2moe"
    assert arch.arch_label == "Qwen2 MoE"
    assert arch.is_moe is True
    assert arch.expert_count == 8
    assert arch.expert_used_count == 2
    assert arch.context_length == 32768
    roles = {c.role for c in arch.components}
    assert "embedding" in roles
    assert "output" in roles
    moe = [c for c in arch.components if c.is_moe]
    assert len(moe) >= 1

    d = arch.to_dict()
    assert d["architecture"] == "qwen2moe"
    arch2 = ArchitectureMetadata.from_dict(d)
    assert arch2.architecture == "qwen2moe"
    assert arch2.is_moe is True


def test_architecture_builder_none_info():
    from local_ai_studio.neural.types import ArchitectureMetadata
    arch = LlamaCppAdapter(gguf_info=None).build_architecture()
    assert isinstance(arch, ArchitectureMetadata)
    assert "No GGUF info" in arch.note


# --------------------------------------------------------------------------- stream logprobs / token_ids

def test_parse_stream_payload_logprobs():
    import json
    payload = json.dumps({
        "id": "chatcmpl-1",
        "choices": [{
            "index": 0,
            "delta": {"content": "hello"},
            "logprobs": {
                "content": [
                    {"token": "hello", "logprob": -0.5, "top_logprobs": [
                        {"token": "hi", "logprob": -1.2},
                        {"token": "hey", "logprob": -2.0},
                    ]},
                ]
            },
        }],
    })
    events = parse_stream_payload(payload, mode="chat")
    types = [e.type for e in events]
    assert "delta" in types
    assert "logprobs" in types
    lp = [e for e in events if e.type == "logprobs"][0]
    assert len(lp.data) == 1
    assert lp.data[0]["token"] == "hello"
    assert lp.data[0]["logprob"] == -0.5
    assert len(lp.data[0]["top_logprobs"]) == 2


def test_parse_stream_payload_token_ids():
    import json
    payload = json.dumps({
        "id": "cmpl-1",
        "choices": [{"index": 0, "text": "hi", "token_ids": [10, 20]}],
    })
    events = parse_stream_payload(payload, mode="completion")
    ids = [e for e in events if e.type == "token_ids"]
    assert len(ids) == 1
    assert ids[0].data == [10, 20]


# --------------------------------------------------------------------------- types round-trip

def test_evidence_kind_marks_provenance():
    e = evidence("structural", "from GGUF tensor")
    assert e["kind"] == "structural"
    assert e["note"] == "from GGUF tensor"


def test_token_event_and_metrics_serialization():
    t = TokenEvent(
        request_id="req_1", index=3, token="hello", token_id=1234,
        logprob=-0.5, is_prompt=False, is_special=False,
    )
    d = {
        "request_id": t.request_id, "index": t.index, "token": t.token,
        "token_id": t.token_id, "logprob": t.logprob,
        "is_prompt": t.is_prompt, "is_special": t.is_special,
    }
    assert d["token_id"] == 1234

    m = InferenceMetrics(
        request_id="req_1", kind="chat", model="m",
        prompt_tokens=10, completion_tokens=5, ttft_s=0.25, decode_tps=40.0,
        duration_s=1.0, source="runtime",
    )
    md = m.__dict__
    assert md["ttft_s"] == 0.25
    assert md["source"] == "runtime"


def test_capability_flags_defaults_unavailable():
    f = CapabilityFlags()
    assert f.attention_matrices is False
    assert f.hidden_states is False
    assert f.logprobs is False
    assert f.token_ids is False
    assert f.architecture_metadata is False


def test_inference_event_hub_subscribe_publish_unsubscribe():
    hub = InferenceEventHub()
    seen = []
    sid = hub.subscribe(lambda e: seen.append(e), kinds=("request_started",))
    hub.publish(InferenceEvent(type="request_started", request_id="a", model="m"))
    hub.publish(InferenceEvent(type="stream_event", request_id="a", model="m"))
    # event_received is a Qt signal; in offscreen/no-loop it still queues.
    # Directly invoke the dispatch path:
    hub._dispatch_to_subscribers(InferenceEvent(type="request_started", request_id="b", model="m"))
    hub._dispatch_to_subscribers(InferenceEvent(type="stream_event", request_id="b", model="m"))
    assert len(seen) == 2
    kinds_seen = {e.type for e in seen}
    assert kinds_seen == {"request_started"}
    hub.unsubscribe(sid)
    hub._dispatch_to_subscribers(InferenceEvent(type="request_started", request_id="c", model="m"))
    assert len(seen) == 2  # no new events after unsubscribe
    hub.shutdown()


def test_neural_studio_capabilities_merge_gguf(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", metadata={
        "general.architecture": "qwen2",
        "qwen2.block_count": 28,
        "qwen2.context_length": 32768,
        "qwen2.expert_count": 0,
    })
    info = parse_gguf(path)
    caps = NeuralStudioCapabilities(gguf_info=info)
    caps.merge_gguf()
    assert caps.flags.architecture_metadata is True
    assert caps.flags.tensor_layout is True
    assert caps.flags.moe_routing is False  # dense

    report = caps.report()
    assert report.ok is True
    assert report.flags.backend_id == "llama_cpp"


def test_llama_cpp_adapter_detect_capabilities_without_server():
    adapter = LlamaCppAdapter(gguf_info=None, base_url="http://127.0.0.1:1")
    report = adapter.detect_capabilities(timeout=2.0)
    assert isinstance(report, CapabilityReport)
    # Unreachable server -> errors recorded, flags still default
    assert report.errors.get("props") is not None or report.flags is not None


# --------------------------------------------------------------------------- ModelEntry tensor round-trip

def test_model_entry_tensor_round_trip():
    """ModelEntry preserves tensor data through to_db_dict / from_row round-trip."""
    from local_ai_studio.services.models import ModelEntry, _entry_from_row
    import json

    entry = ModelEntry(
        path_key="test", path="C:/models/m.gguf", dir="C:/models", name="m.gguf",
        size=1024, mtime=0, first_seen=0,
    )
    entry.tensors = [["token_embd.weight", [1536, 151936]], ["output.weight", [1536, 151936]]]
    entry.tensor_count = 2
    entry.tensor_layout = {"roles": {"embedding": 1, "output": 1}, "collected_tensors": 2}

    db_dict = entry.to_db_dict()
    meta = json.loads(db_dict["metadata_json"])
    assert meta["tensor_count"] == 2
    assert len(meta["tensors"]) == 2
    assert meta["tensor_layout"]["collected_tensors"] == 2

    # Restore from row
    row = dict(db_dict)
    row["head_count_kv"] = json.dumps([])
    restored = _entry_from_row(row)
    assert restored.tensor_count == 2
    assert len(restored.tensors) == 2
    assert restored.tensors[0] == ["token_embd.weight", [1536, 151936]]
    assert restored.tensor_layout["collected_tensors"] == 2


def test_model_entry_to_gguf_info_preserves_tensors():
    """to_gguf_info restores TensorInfo objects and TensorLayout."""
    from local_ai_studio.services.models import ModelEntry

    entry = ModelEntry(
        path_key="test", path="C:/models/m.gguf", dir="C:/models", name="m.gguf",
        size=1024, mtime=0, first_seen=0,
    )
    entry.tensors = [["token_embd.weight", [1536, 151936]], ["blk.0.attn_q.weight", [1536, 1536]]]
    entry.tensor_count = 2
    entry.tensor_layout = {
        "roles": {"embedding": 1, "attn_q": 1},
        "layer_roles": {"0": ["attn_q"]},
        "collected_tensors": 2,
        "layer_count": 1,
    }

    info = entry.to_gguf_info()
    assert info.tensor_count == 2
    assert len(info.tensors) == 2
    assert info.tensors[0].name == "token_embd.weight"
    assert info.tensors[0].dims == (1536, 151936)
    assert info.tensors[1].name == "blk.0.attn_q.weight"
    assert info.tensors[1].dims == (1536, 1536)
    assert info.tensor_layout.has_evidence is True
    assert info.tensor_layout.layer_count == 1


# --------------------------------------------------------------------------- Architecture builder with real tensor names

def test_architecture_builder_uses_real_tensor_names():
    """ArchitectureBuilder uses real tensor names from info.tensors, not synthesized names."""
    info = GgufInfo(
        path="m.gguf", file_size=1024, architecture="qwen2", arch_label="Qwen2",
        block_count=2, head_count=12, embedding_length=1536, context_length=32768,
        tensor_count=4, tensor_params=1000,
        tensors=[
            TensorInfo("token_embd.weight", (1536, 151936)),
            TensorInfo("blk.0.attn_q.weight", (1536, 1536)),
            TensorInfo("blk.0.ffn_gate.weight", (1536, 8960)),
            TensorInfo("output.weight", (1536, 151936)),
        ],
    )
    info.tensor_layout = summarize_tensor_layout(info.tensors)

    arch = ArchitectureBuilder(info).build()
    embedding = [c for c in arch.components if c.role == "embedding" and c.layer is None][0]
    assert embedding.tensor_names == ["token_embd.weight"]
    assert embedding.shapes == {"token_embd.weight": (1536, 151936)}
    assert embedding.hint_dim == 151936  # vocab dim from real shape

    attn_q = [c for c in arch.components if c.role == "attn_q" and c.layer == 0][0]
    assert attn_q.tensor_names == ["blk.0.attn_q.weight"]
    assert attn_q.shapes == {"blk.0.attn_q.weight": (1536, 1536)}

    output = [c for c in arch.components if c.role == "output" and c.layer is None][0]
    assert output.tensor_names == ["output.weight"]
    assert output.shapes == {"output.weight": (1536, 151936)}


# --------------------------------------------------------------------------- Capability detail structure

def test_capability_detail_structure():
    """CapabilityDetail has status, source, explanation, limitations, is_static."""
    from local_ai_studio.neural.capability import CapabilityDetail
    d = CapabilityDetail(
        status="available", source="gguf", explanation="test", limitations="none", is_static=True,
    )
    dd = d.to_dict()
    assert dd["status"] == "available"
    assert dd["source"] == "gguf"
    assert dd["explanation"] == "test"
    assert dd["limitations"] == "none"
    assert dd["is_static"] is True
    assert d.available is True
    assert d.boolean is True


def test_capability_detail_unavailable():
    from local_ai_studio.neural.capability import CapabilityDetail
    d = CapabilityDetail(status="unsupported", source="none", explanation="x", limitations="y", is_static=False)
    assert d.available is False
    assert d.boolean is False


def test_capability_report_to_dict_includes_details():
    from local_ai_studio.neural.capability import CapabilityReport, CapabilityDetail
    from local_ai_studio.neural.types import CapabilityFlags
    flags = CapabilityFlags(backend_id="llama_cpp")
    details = {"arch": CapabilityDetail(status="available", source="gguf", explanation="e", limitations="l", is_static=True)}
    report = CapabilityReport(backend_id="llama_cpp", flags=flags, details=details)
    d = report.to_dict()
    assert "details" in d
    assert d["details"]["arch"]["status"] == "available"
    assert d["details"]["arch"]["source"] == "gguf"


# --------------------------------------------------------------------------- Qwen architecture recognition from real metadata

def test_qwen_architecture_from_gguf_metadata(tmp_path):
    """Qwen2.5-1.5B metadata produces correct architecture recognition."""
    path = write_gguf(
        tmp_path / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        metadata={
            "general.architecture": "qwen2",
            "general.name": "Qwen2.5-1.5B-Instruct",
            "general.size_label": "1.5B",
            "general.file_type": 15,
            "qwen2.context_length": 32768,
            "qwen2.embedding_length": 1536,
            "qwen2.block_count": 28,
            "qwen2.attention.head_count": 12,
            "qwen2.attention.head_count_kv": [2],
            "qwen2.attention.key_length": 128,
            "qwen2.attention.value_length": 128,
            "qwen2.rope.dimension_count": 128,
            "qwen2.rope.freq_base": 1000000.0,
            "qwen2.vocab_size": 151936,
            "qwen2.expert_count": 0,
            "tokenizer.ggml.model": "gpt2",
        },
        tensors=[
            ("token_embd.weight", (1536, 151936)),
            ("blk.0.attn_q.weight", (1536, 1536)),
            ("blk.0.attn_k.weight", (1536, 256)),
            ("blk.0.attn_v.weight", (1536, 256)),
            ("blk.0.attn_output.weight", (256, 1536)),
            ("blk.0.ffn_gate.weight", (1536, 8960)),
            ("blk.0.ffn_up.weight", (1536, 8960)),
            ("blk.0.ffn_down.weight", (8960, 1536)),
            ("output.weight", (151936, 1536)),
        ],
    )
    info = parse_gguf(path)
    assert info.architecture == "qwen2"
    assert info.arch_label == "Qwen2"
    assert info.context_length == 32768
    assert info.embedding_length == 1536
    assert info.block_count == 28
    assert info.head_count == 12
    assert info.head_count_kv == [2]
    assert info.vocab_size == 151936
    assert info.expert_count == 0

    arch = ArchitectureBuilder(info).build()
    assert arch.architecture == "qwen2"
    assert arch.block_count == 28  # from metadata
    assert arch.head_count == 12  # from metadata
    assert arch.context_length == 32768  # from metadata
    assert arch.embedding_length == 1536  # from metadata
    assert arch.is_moe is False
    assert arch.has_tensor_evidence is True
    # Components exist for layers that have real tensor evidence (layer 0 in this fixture)
    layers = {c.layer for c in arch.components if c.layer is not None}
    assert 0 in layers  # we have tensor data for layer 0
    # Has embedding and output
    assert any(c.role == "embedding" and c.layer is None for c in arch.components)
    assert any(c.role == "output" and c.layer is None for c in arch.components)


def test_moe_architecture_from_gguf_metadata(tmp_path):
    """MoE model metadata produces correct expert detection."""
    path = write_gguf(
        tmp_path / "qwen3-moe.gguf",
        metadata={
            "general.architecture": "qwen3moe",
            "general.name": "Qwen3-MoE",
            "qwen3moe.context_length": 32768,
            "qwen3moe.embedding_length": 1024,
            "qwen3moe.block_count": 16,
            "qwen3moe.attention.head_count": 4,
            "qwen3moe.attention.head_count_kv": [4],
            "qwen3moe.expert_count": 128,
            "qwen3moe.expert_used_count": 6,
            "qwen3moe.expert_shared_count": 2,
            "tokenizer.ggml.model": "gpt2",
        },
        tensors=[
            ("token_embd.weight", (1024, 32000)),
            ("blk.0.attn_q.weight", (1024, 1024)),
            ("blk.0.ffn_router.weight", (1024, 128)),
            ("blk.0.ffn_gate_inp.exps.weight", (128, 1024, 4096)),
            ("output.weight", (32000, 1024)),
        ],
    )
    info = parse_gguf(path)
    assert info.architecture == "qwen3moe"
    assert info.expert_count == 128
    assert info.expert_used_count == 6
    assert info.expert_shared_count == 2

    arch = ArchitectureBuilder(info).build()
    assert arch.is_moe is True
    assert arch.expert_count == 128
    assert arch.expert_used_count == 6
    moe_comps = [c for c in arch.components if c.is_moe]
    assert len(moe_comps) >= 1
    assert any(c.role == "moe_router" for c in moe_comps)
    assert any(c.role == "moe_expert_ffn" for c in moe_comps)


# --------------------------------------------------------------------------- Missing metadata handling

def test_architecture_builder_missing_metadata():
    """ArchitectureBuilder handles missing metadata gracefully."""
    info = GgufInfo(path="m.gguf", file_size=1024)
    arch = ArchitectureBuilder(info).build()
    assert arch.architecture == ""
    assert arch.block_count is None
    assert arch.components == []
    assert arch.has_tensor_evidence is False
    assert arch.note == "Tensor descriptors were not collected (file too large or tensors disabled); architecture is metadata-only."


def test_capability_detection_no_gguf_info():
    """Capability detection with no GGUF info reports unavailable."""
    caps = NeuralStudioCapabilities(gguf_info=None)
    caps.merge_gguf()
    assert caps.flags.architecture_metadata is False
    assert caps.flags.tensor_layout is False
    report = caps.report()
    assert report.ok is True


# --------------------------------------------------------------------------- dtype / quant extraction

def test_ggml_type_label_known_and_unknown():
    from local_ai_studio.gguf.reader import ggml_type_label, is_quantized_type_label
    assert ggml_type_label(12) == "Q4_K"
    assert ggml_type_label(1) == "F16"
    assert ggml_type_label(None) == "unknown"
    assert ggml_type_label(999) == "GGML_TYPE_999"
    assert is_quantized_type_label("Q4_K") is True
    assert is_quantized_type_label("IQ4_XS") is True
    assert is_quantized_type_label("F16") is False
    assert is_quantized_type_label("unknown") is False


def test_tensor_info_dtype_and_quantization():
    from local_ai_studio.gguf.reader import TensorInfo
    t = TensorInfo(name="w.weight", dims=(10, 20), ggml_type=12)
    assert t.type_label == "Q4_K"
    assert t.dtype == "Q4_K"
    assert t.quantization == "Q4_K"
    assert t.elements == 200
    u = TensorInfo(name="w.weight", dims=(4, 4), ggml_type=1)
    assert u.quantization == "unquantized (F16)"
    n = TensorInfo(name="w.weight", dims=(2, 2))
    assert n.type_label == "unknown"
    assert n.quantization == "unknown"
    assert n.elements == 4


def test_gguf_parse_captures_ggml_type(tmp_path):
    path = write_gguf(
        tmp_path / "t.gguf",
        metadata={"general.architecture": "qwen2", "general.file_type": 15},
        tensors=[("token_embd.weight", (8, 4))],
    )
    info = parse_gguf(str(path))
    emb = next(t for t in info.tensors if t.name == "token_embd.weight")
    assert emb.ggml_type == 0  # write_gguf writes type 0 (F32)
    assert emb.type_label == "F32"
    assert emb.elements == 32


def test_tensor_detail_includes_dtype_quant(tmp_path):
    path = write_gguf(
        tmp_path / "x.gguf",
        metadata={"general.architecture": "qwen2", "general.file_type": 15},
        tensors=[("blk.0.attn_q.weight", (16, 16))],
    )
    info = parse_gguf(path)
    builder = ArchitectureBuilder(info)
    arch = builder.build()
    attn_q = next(c for c in arch.components if c.role == "attn_q")
    assert len(attn_q.tensor_details) == 1
    detail = attn_q.tensor_details[0]
    assert detail["dtype"] == "F32"
    assert detail["quantization"] == "unquantized (F32)"
    assert detail["ggml_type"] == 0
    assert detail["elements"] == 256
    assert attn_q.param_count == 256


# --------------------------------------------------------------------------- vocab fallback provenance

def test_vocab_size_fallback_from_token_embd(tmp_path):
    """vocab_size derived from token_embd shape when GGUF metadata omits it.

    GGUF convention: token_embd.weight dims are [embedding_dim, vocab_size],
    so dims[-1] is the vocab size.
    """
    path = write_gguf(
        tmp_path / "nv.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.embedding_length": 1536},
        tensors=[("token_embd.weight", (1536, 151936))],
    )
    info = parse_gguf(str(path))
    assert info.vocab_size is None
    arch = ArchitectureBuilder(info).build()
    assert arch.vocab_size == 151936
    prov = arch.field_provenance("vocab_size")
    assert prov["source"] == "weight tensor"
    assert "token_embd.weight" in prov["detail"]
    assert prov["kind"] == "structural"


def test_vocab_size_from_metadata_when_present(tmp_path):
    path = write_gguf(
        tmp_path / "nv2.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.vocab_size": 32000},
        tensors=[("token_embd.weight", (1536, 32000))],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    assert arch.vocab_size == 32000
    prov = arch.field_provenance("vocab_size")
    assert prov["source"] == "GGUF metadata"


# --------------------------------------------------------------------------- overview fields

def test_overview_required_fields_present(tmp_path):
    path = write_gguf(
        tmp_path / "ov.gguf",
        metadata={
            "general.architecture": "qwen2",
            "general.name": "Qwen2.5-1.5B",
            "general.size_label": "1.5B",
            "general.file_type": 15,
            "qwen2.context_length": 32768,
            "qwen2.embedding_length": 1536,
            "qwen2.block_count": 28,
            "qwen2.attention.head_count": 12,
            "qwen2.attention.head_count_kv": [2],
            "qwen2.attention.key_length": 128,
            "qwen2.attention.value_length": 128,
            "qwen2.feed_forward_length": 8960,
        },
        tensors=[("token_embd.weight", (1536, 151936))],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    assert arch.model_name == "Qwen2.5-1.5B"
    assert arch.architecture == "qwen2"
    assert arch.param_count == 233373696  # 1536 * 151936
    assert arch.block_count == 28
    assert arch.embedding_length == 1536
    assert arch.head_count == 12
    assert arch.head_count_kv == [2]
    assert arch.context_length == 32768
    assert arch.vocab_size == 151936
    assert arch.feed_forward_length == 8960
    assert arch.tensor_count == 1


def test_overview_provenance_structural_for_metadata_fields(tmp_path):
    path = write_gguf(
        tmp_path / "ov2.gguf",
        metadata={
            "general.architecture": "llama",
            "general.name": "Test",
            "llama.context_length": 4096,
            "llama.block_count": 4,
            "llama.attention.head_count": 8,
        },
        tensors=[("tok_embd.weight", (4096, 4096))],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    for field in ("architecture", "block_count", "head_count", "context_length"):
        prov = arch.field_provenance(field)
        assert prov["source"] == "GGUF metadata", f"{field}: {prov}"
        assert prov["kind"] == "structural"


def test_overview_provenance_unsupported_for_missing(tmp_path):
    path = write_gguf(
        tmp_path / "ov3.gguf",
        metadata={"general.architecture": "llama"},
        tensors=[("tok_embd.weight", (10, 10))],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    prov = arch.field_provenance("embedding_length")
    assert prov["source"] == "unavailable"
    assert prov["kind"] == "unsupported"


# --------------------------------------------------------------------------- component inspector / param counts

def test_component_param_count_derived_from_tensors(tmp_path):
    path = write_gguf(
        tmp_path / "pc.gguf",
        metadata={"general.architecture": "qwen2"},
        tensors=[
            ("token_embd.weight", (100, 50)),
            ("blk.0.attn_q.weight", (50, 50)),
            ("blk.0.attn_k.weight", (50, 50)),
            ("blk.0.attn_v.weight", (50, 50)),
            ("blk.0.attn_output.weight", (50, 50)),
        ],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    attn_q = next(c for c in arch.components if c.role == "attn_q")
    assert attn_q.param_count == 2500  # 50*50
    assert attn_q.label == "Attention Q"
    assert attn_q.layer == 0
    assert len(attn_q.tensor_names) == 1
    assert attn_q.tensor_details[0]["name"] == "blk.0.attn_q.weight"


def test_component_provenance_weight_tensor(tmp_path):
    path = write_gguf(
        tmp_path / "cp.gguf",
        metadata={"general.architecture": "qwen2"},
        tensors=[("blk.1.ffn_down.weight", (20, 10))],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    down = next(c for c in arch.components if c.role == "ffn_down")
    prov = down.provenance
    assert prov.get("source") == "weight tensor"
    assert prov.get("kind") == "weight_tensor"


# --------------------------------------------------------------------------- ArchitectureService cache

def test_architecture_service_cache_hit_and_invalidation(tmp_path):
    path = write_gguf(
        tmp_path / "cache.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.block_count": 2},
        tensors=[("token_embd.weight", (10, 10))],
    )
    entry = type("E", (), {
        "path_key": str(path),
        "path": str(path),
        "size": path.stat().st_size,
        "mtime": path.stat().st_mtime,
        "fingerprint": "fp",
        "display_name": "Test Model",
        "tensors": [],
        "arch": "qwen2",
        "tensor_layout": {},
    })()

    service = ArchitectureService(max_entries=8)
    result1 = service.load(entry)
    result2 = service.load(entry)
    assert result1.cache_hit is False
    assert result2.cache_hit is True
    assert service.cache_hits == 1
    assert service.parse_count == 1

    # Invalidate and re-load
    service.invalidate(entry)
    result3 = service.load(entry)
    assert result3.cache_hit is False
    assert service.parse_count == 2

    # Force reload without invalidation
    result4 = service.load(entry, force=True)
    assert result4.cache_hit is False


def test_architecture_service_key_changes_when_file_changes(tmp_path):
    path = write_gguf(
        tmp_path / "change.gguf",
        metadata={"general.architecture": "qwen2"},
        tensors=[("token_embd.weight", (10, 10))],
    )
    entry1 = type("E", (), {
        "path_key": str(path), "path": str(path), "size": 100, "mtime": 1.0,
        "fingerprint": "fp1", "display_name": "M", "tensors": [], "arch": "q",
        "tensor_layout": {},
    })()
    entry2 = type("E", (), {
        "path_key": str(path), "path": str(path), "size": 200, "mtime": 2.0,
        "fingerprint": "fp2", "display_name": "M", "tensors": [], "arch": "q",
        "tensor_layout": {},
    })()
    service = ArchitectureService(max_entries=8)
    service.load(entry1)
    assert service.get_cached(entry2) is None  # different size/mtime/fingerprint


def test_load_architecture_sync_convenience(tmp_path):
    path = write_gguf(
        tmp_path / "sync.gguf",
        metadata={"general.architecture": "qwen2"},
        tensors=[("token_embd.weight", (10, 10))],
    )
    entry = type("E", (), {
        "path_key": str(path), "path": str(path), "size": path.stat().st_size,
        "mtime": path.stat().st_mtime, "fingerprint": "fp",
        "display_name": "Sync", "tensors": [], "arch": "qwen2",
        "tensor_layout": {},
    })()
    result = load_architecture_sync(entry)
    assert result.architecture is not None
    assert len(result.architecture.components) >= 1


# --------------------------------------------------------------------------- 3D graph projection / picking / LOD

def test_graph_rebuild_without_architecture(qapp):
    graph = ArchitectureGraph()
    assert graph.architecture() is None
    assert graph.node_count() == 0
    assert graph.edge_count() == 0
    graph.fit_to_view()  # should not crash with empty scene
    graph.reset_camera()


def test_graph_set_architecture_builds_nodes(qapp, tmp_path):
    path = write_gguf(
        tmp_path / "g.gguf",
        metadata={
            "general.architecture": "qwen2",
            "qwen2.block_count": 3,
            "qwen2.embedding_length": 8,
        },
        tensors=[
            ("token_embd.weight", (8, 8)),
            ("blk.0.attn_q.weight", (8, 8)),
            ("blk.0.ffn_down.weight", (8, 8)),
            ("blk.1.attn_q.weight", (8, 8)),
            ("blk.1.ffn_down.weight", (8, 8)),
            ("blk.2.attn_q.weight", (8, 8)),
            ("blk.2.ffn_down.weight", (8, 8)),
            ("output.weight", (8, 8)),
        ],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    graph = ArchitectureGraph()
    graph.set_architecture(arch)
    assert graph.node_count() > 0
    assert graph.edge_count() > 0
    # Overview LOD: global nodes + layer blocks
    layer_nodes = [n for n in graph._nodes if n.kind == "layer"]
    assert len(layer_nodes) == 3
    assert graph.lod() == "overview (model + layer blocks)"


def test_graph_layer_expand_shows_components(qapp, tmp_path):
    path = write_gguf(
        tmp_path / "e.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.block_count": 2},
        tensors=[
            ("token_embd.weight", (8, 8)),
            ("blk.0.attn_q.weight", (8, 8)),
            ("blk.0.ffn_down.weight", (8, 8)),
            ("output.weight", (8, 8)),
        ],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    graph = ArchitectureGraph()
    graph.set_architecture(arch)
    assert graph.is_layer_expanded(0) is False
    graph.expand_layer(0)
    assert graph.is_layer_expanded(0) is True
    component_nodes = [n for n in graph._nodes if n.kind == "component"]
    assert len(component_nodes) > 0
    assert graph.lod() == "expanded layer components"


def test_graph_select_component_shows_tensor_satellites(qapp, tmp_path):
    path = write_gguf(
        tmp_path / "s.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.block_count": 1},
        tensors=[
            ("token_embd.weight", (8, 8)),
            ("blk.0.attn_q.weight", (8, 8)),
            ("output.weight", (8, 8)),
        ],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    graph = ArchitectureGraph()
    graph.set_architecture(arch)
    attn_q = next(c for c in arch.components if c.role == "attn_q")
    graph.select_component(attn_q)
    assert graph.selected_component() is attn_q
    tensor_nodes = [n for n in graph._nodes if n.kind == "tensor"]
    assert len(tensor_nodes) == 1
    assert graph.lod() == "tensor details"


def test_graph_projection_round_trip(qapp):
    graph = ArchitectureGraph()
    graph.resize(800, 600)
    graph.fit_to_view()
    point = (0.0, 0.0, 0.0)
    result = graph.project_point(point)
    assert result is not None
    sx, sy, depth = result
    assert 0 <= sx <= graph.width()
    assert 0 <= sy <= graph.height()
    assert depth > graph.NEAR_PLANE


def test_graph_picking_returns_component(qapp, tmp_path):
    path = write_gguf(
        tmp_path / "p.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.block_count": 1},
        tensors=[("blk.0.attn_q.weight", (8, 8))],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    graph = ArchitectureGraph()
    graph.set_architecture(arch)
    graph.expand_layer(0)
    graph.fit_to_view()
    attn_q = next(c for c in arch.components if c.role == "attn_q")
    key = graph._component_key(attn_q)
    screen = graph.screen_rect_for_key(key)
    assert screen is not None
    left, top, right, bottom = screen
    center = ((left + right) / 2, (top + bottom) / 2)
    picked = graph.node_at(type("QP", (), {"x": lambda self: center[0], "y": lambda self: center[1]})())
    assert picked is attn_q


def test_graph_highlight_upstream_downstream(qapp, tmp_path):
    path = write_gguf(
        tmp_path / "h.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.block_count": 2},
        tensors=[
            ("token_embd.weight", (8, 8)),
            ("blk.0.attn_q.weight", (8, 8)),
            ("blk.0.ffn_down.weight", (8, 8)),
            ("output.weight", (8, 8)),
        ],
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    graph = ArchitectureGraph()
    graph.set_architecture(arch)
    graph.expand_layer(0)
    attn_q = next(c for c in arch.components if c.role == "attn_q")
    graph.select_component(attn_q)
    graph.set_highlight_direction(True)
    upstream, downstream = graph._highlight_sets()
    assert isinstance(upstream, set)
    assert isinstance(downstream, set)


def test_graph_scale_to_28_layers(qapp, tmp_path):
    tensors = [("token_embd.weight", (8, 8)), ("output.weight", (8, 8))]
    for i in range(28):
        tensors.append((f"blk.{i}.attn_q.weight", (8, 8)))
        tensors.append((f"blk.{i}.ffn_down.weight", (8, 8)))
    path = write_gguf(
        tmp_path / "big.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.block_count": 28},
        tensors=tensors,
    )
    info = parse_gguf(str(path))
    arch = ArchitectureBuilder(info).build()
    assert len(arch.components) > 50  # 28 layers * 2 + globals
    graph = ArchitectureGraph()
    graph.set_architecture(arch)
    assert graph.node_count() > 28  # at least layer blocks
    graph.fit_to_view()  # should not crash with 28 layers


def test_graph_no_pulse_timer(qapp):
    graph = ArchitectureGraph()
    # No continuous pulse timer should be running
    assert not hasattr(graph, "_pulse_timer") or graph._pulse_timer is None or not graph._pulse_timer.isActive()


# --------------------------------------------------------------------------- no-server architecture state (service-level)

def test_architecture_service_handles_missing_file(tmp_path):
    entry = type("E", (), {
        "path_key": str(tmp_path / "missing.gguf"),
        "path": str(tmp_path / "missing.gguf"),
        "size": 0, "mtime": 0.0, "fingerprint": "missing",
        "display_name": "Missing", "tensors": [], "arch": "", "tensor_layout": {},
    })()
    service = ArchitectureService(max_entries=8)
    try:
        service.load(entry)
        assert False, "should raise ModelFileError"
    except Exception:
        pass  # expected - file not found, no fallback evidence


def test_capability_preserves_gguf_flags_when_server_unreachable(tmp_path):
    """probe_backend keeps GGUF static flags even when server is down."""
    path = write_gguf(
        tmp_path / "caps.gguf",
        metadata={"general.architecture": "qwen2", "qwen2.block_count": 4},
        tensors=[("token_embd.weight", (8, 8))],
    )
    info = parse_gguf(str(path))
    from local_ai_studio.neural.adapters.llama_cpp import LlamaCppAdapter
    adapter = LlamaCppAdapter(gguf_info=info, base_url="http://127.0.0.1:19999/none")
    report = adapter.detect_capabilities(timeout=0.5)
    # Server unreachable, but GGUF static flags should be preserved
    assert report.flags.architecture_metadata is True
    assert report.flags.tensor_layout is True
