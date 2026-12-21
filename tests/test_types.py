"""Generation parameters, presets and shared data types."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from local_ai_studio.data.types import (
    BUILTIN_PRESETS,
    DownloadRecord,
    GenerationParams,
)


def test_generation_params_defaults_and_request_fields():
    params = GenerationParams()
    assert params.temperature == 0.7
    assert params.top_p == 0.95
    fields = params.to_request_fields()
    assert fields == {
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 40,
        "min_p": 0.05,
        "repeat_penalty": 1.1,
        "max_tokens": 1024,
    }


def test_generation_params_omit_unlimited_and_unset_seed():
    fields = GenerationParams(max_tokens=-1, seed=-1).to_request_fields()
    assert "max_tokens" not in fields
    assert "seed" not in fields


def test_generation_params_include_seed_stop_and_rounding():
    params = GenerationParams(
        temperature=0.123456,
        top_p=0.99999,
        min_p=0.0,
        seed=42,
        stop=["</s>", "</s>", "", "x" * 300, "END"],
    )
    assert params.stop == ["</s>", "END"]
    fields = params.to_request_fields()
    assert fields["temperature"] == 0.1235
    assert fields["top_p"] == 1.0
    assert fields["min_p"] == 0.0
    assert fields["seed"] == 42
    assert fields["stop"] == ["</s>", "END"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", -0.1),
        ("temperature", 2.1),
        ("top_p", 1.5),
        ("top_k", -1),
        ("min_p", 2.0),
        ("repeat_penalty", 0.4),
        ("max_tokens", -2),
        ("seed", -2),
    ],
)
def test_generation_params_validate_ranges(field: str, value):
    with pytest.raises(ValidationError):
        GenerationParams(**{field: value})


def test_generation_params_ignore_extra_fields():
    params = GenerationParams.model_validate({"temperature": 0.5, "unknown": 123})
    assert params.temperature == 0.5
    assert params.to_request_fields()["temperature"] == 0.5


def test_generation_params_roundtrip():
    params = GenerationParams(temperature=0.3, max_tokens=256, seed=7, stop=["\n\n"])
    restored = GenerationParams.model_validate(params.model_dump())
    assert restored == params


def test_summary_describes_sampling():
    text = GenerationParams(temperature=0.2, top_p=0.9, top_k=20, min_p=0.0, repeat_penalty=1.1, max_tokens=-1).summary()
    assert text == "temp 0.2 · top_p 0.9 · top_k 20 · repeat 1.1 · max unlimited"
    text = GenerationParams(temperature=0.7, top_p=0.95, top_k=40, min_p=0.05, repeat_penalty=1.1, max_tokens=1024).summary()
    assert "min_p 0.05" in text
    assert text.endswith("max 1024")


def test_builtin_presets_are_complete_and_unique():
    ids = [preset["id"] for preset in BUILTIN_PRESETS]
    assert ids == ["balanced", "creative", "precise", "coding", "reasoning"]
    assert len(set(ids)) == len(ids)
    for preset in BUILTIN_PRESETS:
        assert preset["name"]
        assert preset["description"]
        assert isinstance(preset["params"], GenerationParams)
        assert preset["sort_order"] > 0
    names = {preset["id"]: preset["name"] for preset in BUILTIN_PRESETS}
    assert names["reasoning"] == "Step-by-step"
    assert "guarantee" in BUILTIN_PRESETS[-1]["description"].lower()


def test_download_record_properties():
    record = DownloadRecord(
        id="d1",
        repo_id="owner/model",
        filename="subdir/model-q4_k_m.gguf",
        url="https://huggingface.co/owner/model/resolve/main/subdir/model-q4_k_m.gguf",
        dest_path="C:\\models\\model-q4_k_m.gguf",
    )
    assert record.display_name == "model-q4_k_m.gguf"
    assert record.part_path == "C:\\models\\model-q4_k_m.gguf.part"
    assert record.status == "queued"
