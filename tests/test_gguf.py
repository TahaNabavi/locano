"""GGUF parsing, quantization detection and VRAM estimation tests."""

from __future__ import annotations

import struct

import pytest

from local_ai_studio.core.errors import ModelFileError
from local_ai_studio.gguf.reader import (
    GgufInfo,
    detect_quantization,
    estimate_vram,
    format_params,
    kv_cache_bytes,
    params_label_from_text,
    parse_gguf,
)
from tests.helpers import T_ARRAY, T_UINT32, write_gguf


def test_parse_gguf_metadata(tmp_path):
    path = write_gguf(
        tmp_path / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        chat_template="{{ messages }}",
    )
    info = parse_gguf(path)

    assert info.parsed_ok is True
    assert info.gguf_version == 3
    assert info.architecture == "qwen2"
    assert info.arch_label == "Qwen2"
    assert info.context_length == 32768
    assert info.embedding_length == 1536
    assert info.block_count == 28
    assert info.head_count == 12
    assert info.head_count_kv == [2, 2, 2, 2]
    assert info.key_length == 128
    assert info.value_length == 128
    assert info.file_type == 15
    assert info.quant_label == "Q4_K_M"
    assert info.quant_source == "filename"
    assert info.has_chat_template is True
    assert info.tokenizer_model == "gpt2"
    assert info.tensor_params == 151936 * 1536 + 1536 * 1536
    assert info.params_label.endswith("M")


def test_parse_gguf_version_two(tmp_path):
    path = write_gguf(tmp_path / "tiny.gguf", version=2, chat_template="")
    info = parse_gguf(path)
    assert info.gguf_version == 2
    assert info.parsed_ok


def test_quantization_falls_back_to_metadata(tmp_path):
    path = write_gguf(tmp_path / "model.gguf", metadata={
        "general.architecture": "llama",
        "general.file_type": 15,
        "llama.context_length": 4096,
    })
    info = parse_gguf(path)
    assert info.quant_label == "Q4_K_M"
    assert info.quant_source == "metadata"


def test_split_metadata(tmp_path):
    path = write_gguf(tmp_path / "model-00001-of-00003.gguf", metadata={
        "general.architecture": "llama",
        "split.no": 0,
        "split.count": 3,
    })
    info = parse_gguf(path)
    assert info.split_no == 0
    assert info.split_count == 3
    assert info.is_split is True
    assert info.is_split_continuation is False


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("qwen2.5-1.5b-instruct-q4_k_m.gguf", ("Q4_K_M", "filename")),
        ("model-IQ3_XS.gguf", ("IQ3_XS", "filename")),
        ("model-fp16.gguf", ("F16", "filename")),
        ("model.Q8_0.gguf", ("Q8_0", "filename")),
        ("plain.gguf", ("", "")),
    ],
)
def test_detect_quantization(filename: str, expected: tuple[str, str]):
    assert detect_quantization(filename) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("qwen2.5-1.5b-instruct", "1.5B"),
        ("llama-7B-chat", "7B"),
        ("tiny-350m", "350M"),
        ("no-size-here", ""),
        ("2024-model", ""),
    ],
)
def test_params_label_from_text(text: str, expected: str):
    assert params_label_from_text(text) == expected


@pytest.mark.parametrize(
    ("count", "expected"),
    [(0, ""), (350_000_000, "350M"), (1_500_000_000, "1.50B")],
)
def test_format_params(count: int, expected: str):
    assert format_params(count) == expected


def test_bad_magic(tmp_path):
    path = write_gguf(tmp_path / "bad.gguf", magic=b"NOPE")
    with pytest.raises(ModelFileError, match="magic"):
        parse_gguf(path)


def test_truncated_file(tmp_path):
    path = tmp_path / "truncated.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<I", 3))
    with pytest.raises(ModelFileError):
        parse_gguf(path)


def test_too_small_file(tmp_path):
    path = tmp_path / "small.gguf"
    path.write_bytes(b"GGUF")
    with pytest.raises(ModelFileError, match="too small"):
        parse_gguf(path)


def test_unsupported_version(tmp_path):
    path = write_gguf(tmp_path / "v9.gguf", version=9)
    with pytest.raises(ModelFileError, match="Unsupported GGUF version"):
        parse_gguf(path)


def test_version_one_rejected(tmp_path):
    path = write_gguf(tmp_path / "v1.gguf", version=1)
    with pytest.raises(ModelFileError, match="v1"):
        parse_gguf(path)


def test_implausible_array_count_is_rejected(tmp_path):
    path = tmp_path / "hostile.gguf"
    key = b"evil"
    payload = bytearray()
    payload += b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
    payload += struct.pack("<Q", len(key)) + key
    payload += struct.pack("<I", T_ARRAY)
    payload += struct.pack("<I", T_UINT32)
    payload += struct.pack("<Q", 1_000_000_000)
    payload += b"\0" * 32
    path.write_bytes(bytes(payload))
    with pytest.raises(ModelFileError, match="unreasonably large"):
        parse_gguf(path)


def test_missing_file():
    with pytest.raises(ModelFileError, match="Cannot access"):
        parse_gguf("C:/definitely/not/here.gguf")


def _info(**overrides) -> GgufInfo:
    values = dict(
        path="m.gguf",
        file_size=1024,
        gguf_version=3,
        architecture="llama",
        block_count=28,
        head_count=12,
        head_count_kv=[2] * 28,
        key_length=128,
        value_length=128,
        embedding_length=1536,
    )
    values.update(overrides)
    return GgufInfo(**values)


def test_kv_cache_scales_with_context_and_layers():
    info = _info()
    small = kv_cache_bytes(info, 2048)
    large = kv_cache_bytes(info, 8192)
    assert large == pytest.approx(small * 4)
    half = kv_cache_bytes(info, 8192, layers=14)
    assert half == pytest.approx(large / 2)


def test_estimate_vram_full_and_partial_offload():
    info = _info()
    model_bytes = 1_000_000_000
    full = estimate_vram(info, model_bytes, 99, 4096)
    assert full.offload_fraction == 1.0
    assert full.weights_bytes == model_bytes
    assert full.kv_cache_bytes > 0
    assert full.overhead_bytes > 0
    assert full.total_bytes > full.weights_bytes
    assert full.is_estimate is True

    partial = estimate_vram(info, model_bytes, 14, 4096)
    assert 0 < partial.offload_fraction < 1
    assert partial.weights_bytes == pytest.approx(model_bytes * 14 / 28)
    assert partial.kv_cache_bytes < full.kv_cache_bytes


def test_estimate_vram_without_block_count():
    info = _info(block_count=None)
    estimate = estimate_vram(info, 500_000_000, 99, 4096)
    assert estimate.offload_fraction == 1.0
    assert estimate.kv_cache_bytes == 0
