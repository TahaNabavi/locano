"""Model library scanning, validation, dedupe and runtime recommendations."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from local_ai_studio.data.repositories import ModelFileRepo, UsageRepo
from local_ai_studio.services.models import (
    ModelLibraryService,
    make_path_key,
    quick_fingerprint,
)
from tests.helpers import write_gguf


@pytest.fixture()
def service(db) -> ModelLibraryService:
    return ModelLibraryService(ModelFileRepo(db), UsageRepo(db))


@pytest.fixture()
def library(tmp_path: Path) -> Path:
    root = tmp_path / "models"
    write_gguf(root / "qwen" / "tiny-qwen2.5-1.5b-instruct-q4_k_m.gguf")
    write_gguf(root / "llama" / "other-7b-q8_0.gguf", metadata={
        "general.architecture": "llama",
        "llama.context_length": 8192,
        "llama.embedding_length": 4096,
        "llama.block_count": 32,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
        "llama.attention.key_length": 128,
        "llama.attention.value_length": 128,
    })
    (root / "notes.txt").write_text("not a model")
    (root / ".hidden").mkdir()
    write_gguf(root / ".hidden" / "ignored.gguf")
    (root / "node_modules").mkdir()
    write_gguf(root / "node_modules" / "ignored.gguf")
    return root


def test_scan_discovers_models_recursively(service: ModelLibraryService, library: Path):
    snapshot = service.scan([str(library)])

    assert len(snapshot.models) == 2
    assert snapshot.loadable_count == 2
    assert snapshot.parsed_count == 2
    assert snapshot.cached_count == 0
    assert snapshot.missing_dirs == []
    assert snapshot.inaccessible == []
    assert snapshot.scanned_dirs == [str(library)]
    assert snapshot.scanned_at > 0
    assert snapshot.duplicate_groups == 0

    names = {entry.name for entry in snapshot.models}
    assert names == {
        "tiny-qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "other-7b-q8_0.gguf",
    }
    qwen = next(e for e in snapshot.models if e.name.startswith("tiny"))
    assert qwen.arch == "qwen2"
    assert qwen.arch_label == "Qwen2"
    assert qwen.quant == "Q4_K_M"
    assert qwen.context_length == 32768
    assert qwen.size_text
    assert qwen.context_text == "32,768"
    assert qwen.display_name == "tiny-qwen2.5-1.5b-instruct-q4_k_m"
    assert qwen.to_gguf_info().architecture == "qwen2"
    assert snapshot.find(qwen.path_key) is qwen


def test_scan_uses_cache_on_second_run(service: ModelLibraryService, library: Path):
    first = service.scan([str(library)])
    second = service.scan([str(library)])
    assert first.parsed_count == 2
    assert second.parsed_count == 0
    assert second.cached_count == 2
    assert {e.path_key for e in second.models} == {e.path_key for e in first.models}


def test_scan_detects_duplicates(service: ModelLibraryService, library: Path, tmp_path: Path):
    source = library / "qwen" / "tiny-qwen2.5-1.5b-instruct-q4_k_m.gguf"
    shutil.copy2(source, library / "llama" / "copy-of-tiny.gguf")
    snapshot = service.scan([str(library)])
    assert snapshot.duplicate_groups == 1
    duplicates = [entry for entry in snapshot.models if entry.is_duplicate]
    assert len(duplicates) == 2
    assert all(entry.duplicate_paths for entry in duplicates)
    assert snapshot.total_size == sum(e.size for e in snapshot.models if not e.is_duplicate)


def test_scan_reports_missing_files_and_dirs(
    service: ModelLibraryService, library: Path, tmp_path: Path
):
    snapshot = service.scan([str(library)])
    removed = snapshot.models[0]
    Path(removed.path).unlink()

    second = service.scan([str(library), str(tmp_path / "does-not-exist")])
    assert [entry.path_key for entry in second.missing] == [removed.path_key]
    assert second.missing[0].missing is True
    assert second.missing[0].valid is False
    assert str(tmp_path / "does-not-exist") in second.missing_dirs

    service.ignore_missing(removed.path_key)
    third = service.scan([str(library)])
    assert third.missing == []


def test_scan_reports_non_directory_path(service: ModelLibraryService, tmp_path: Path):
    file_path = tmp_path / "file.gguf"
    file_path.write_bytes(b"GGUF")
    snapshot = service.scan([str(file_path)])
    assert snapshot.inaccessible
    assert "not a folder" in snapshot.inaccessible[0]


def test_scan_handles_corrupt_gguf(service: ModelLibraryService, tmp_path: Path):
    root = tmp_path / "models"
    root.mkdir()
    bad = root / "broken-Q4_K_M.gguf"
    bad.write_text("this is not a gguf file at all")
    snapshot = service.scan([str(root)])
    assert len(snapshot.models) == 1
    entry = snapshot.models[0]
    assert entry.parse_error
    assert entry.is_loadable is False
    assert entry.valid is False
    assert entry.quant == "Q4_K_M"  # filename hint still useful


def test_validate_valid_and_invalid(service: ModelLibraryService, library: Path, tmp_path: Path):
    good = library / "qwen" / "tiny-qwen2.5-1.5b-instruct-q4_k_m.gguf"
    result = service.validate(str(good))
    assert result.ok is True
    assert result.loadable is True
    assert "Valid GGUF file" in result.message
    assert result.info is not None

    assert service.validate(str(tmp_path / "missing.gguf")).ok is False
    assert service.validate(str(tmp_path)).ok is False

    bad = tmp_path / "bad.gguf"
    bad.write_text("nope")
    assert service.validate(str(bad)).ok is False


def test_validate_split_model(service: ModelLibraryService, tmp_path: Path):
    first = write_gguf(
        tmp_path / "split-00001-of-00002.gguf",
        metadata={"general.architecture": "llama", "split.no": 0, "split.count": 2},
    )
    result = service.validate(str(first))
    assert result.ok is False
    assert "missing" in result.message

    write_gguf(
        tmp_path / "split-00002-of-00002.gguf",
        metadata={"general.architecture": "llama", "split.no": 1, "split.count": 2},
    )
    result = service.validate(str(first))
    assert result.ok is True
    assert result.loadable is True

    continuation = service.validate(str(tmp_path / "split-00002-of-00002.gguf"))
    assert continuation.ok is True
    assert continuation.loadable is False
    assert "shard 2 of 2" in continuation.message


def test_recommendation_fits_and_does_not_fit(service: ModelLibraryService, library: Path):
    snapshot = service.scan([str(library)])
    entry = next(e for e in snapshot.models if e.arch == "qwen2")

    fits = service.recommend(entry, free_vram=4 * 1024**3, vram_total=6 * 1024**3)
    assert fits.context_size == 8192
    assert fits.gpu_layers == 99
    assert fits.fits_vram is True
    assert any("fit in VRAM" in note for note in fits.notes)
    assert fits.estimated_vram.total_bytes > 0

    tight = service.recommend(entry, free_vram=1024, vram_total=6 * 1024**3)
    assert tight.fits_vram is False
    assert tight.warnings
    assert "exceeds available VRAM" in tight.warnings[0]

    unknown = service.recommend(entry)
    assert unknown.fits_vram is None
    assert any("could not be read" in note for note in unknown.notes)


def test_recommendation_without_block_count(service: ModelLibraryService, library: Path):
    snapshot = service.scan([str(library)])
    entry = snapshot.models[0]
    entry.block_count = None
    recommendation = service.recommend(entry, free_vram=8 * 1024**3, vram_total=8 * 1024**3)
    assert any("Layer count is not present" in note for note in recommendation.notes)


def test_mark_loaded_updates_usage(service: ModelLibraryService, library: Path):
    snapshot = service.scan([str(library)])
    entry = snapshot.models[0]
    service.mark_loaded(entry.path_key, entry.path, entry.display_name)
    usage = service.usage.recent()
    assert usage[0]["path_key"] == entry.path_key
    assert usage[0]["display_name"] == entry.display_name


def test_path_keys_and_fingerprints(library: Path, tmp_path: Path):
    path = library / "qwen" / "tiny-qwen2.5-1.5b-instruct-q4_k_m.gguf"
    assert make_path_key(path) == make_path_key(str(path).upper())
    fingerprint = quick_fingerprint(path)
    assert len(fingerprint) == 32
    assert quick_fingerprint(path) == fingerprint

    other = tmp_path / "other.gguf"
    other.write_bytes(path.read_bytes() + b"x")
    assert quick_fingerprint(other) != fingerprint
