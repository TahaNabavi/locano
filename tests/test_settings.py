"""Settings model and persistence tests."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from local_ai_studio.config.models import (
    ACCENTS,
    DEFAULT_SYSTEM_PROMPT,
    AppSettings,
    default_settings,
)
from local_ai_studio.config.store import SettingsStore


def test_defaults_are_valid_and_complete():
    settings = default_settings()
    assert settings.schema_version == 1
    assert settings.inference.backend == "llama_cpp"
    assert settings.inference.host == "127.0.0.1"
    assert 1 <= settings.inference.port <= 65535
    assert settings.chat.default_system_prompt == DEFAULT_SYSTEM_PROMPT
    assert settings.general.appearance.accent in ACCENTS
    assert settings.accent_hex == ACCENTS[settings.general.appearance.accent]
    assert settings.performance.monitor_gpu is True


@pytest.mark.parametrize(
    ("host", "expected"),
    [("127.0.0.1", False), ("::1", False), ("0.0.0.0", True), ("192.168.1.5", True)],
)
def test_binds_beyond_loopback(host: str, expected: bool):
    settings = AppSettings()
    settings.inference.host = host
    assert settings.inference.binds_beyond_loopback is expected


def test_host_validation_normalises_localhost():
    settings = AppSettings.model_validate({"inference": {"host": "localhost"}})
    assert settings.inference.host == "127.0.0.1"


def test_invalid_host_rejected():
    with pytest.raises(ValidationError):
        AppSettings.model_validate({"inference": {"host": "not an ip"}})


def test_ubatch_larger_than_batch_rejected():
    with pytest.raises(ValidationError):
        AppSettings.model_validate({"inference": {"batch_size": 256, "ubatch_size": 512}})


def test_extra_args_must_be_single_line():
    with pytest.raises(ValidationError):
        AppSettings.model_validate({"inference": {"extra_args": "--foo\n--bar"}})


def test_model_directories_are_cleaned_and_deduplicated():
    settings = AppSettings.model_validate(
        {"models": {"directories": ["  C:\\Models  ", "C:\\Models", "", '"D:\\AI"']}}
    )
    assert settings.models.directories == ["C:\\Models", "D:\\AI"]


def test_store_defaults_when_file_missing(store: SettingsStore):
    loaded = store.load()
    assert loaded == default_settings()
    assert store.load_warnings == []
    assert not store.path.exists()


def test_store_save_load_roundtrip(store: SettingsStore):
    store.settings.inference.context_size = 4096
    store.settings.general.appearance.theme = "midnight"
    store.settings.chat.default_system_prompt = "Be brief."
    store.save()

    fresh = SettingsStore(store.path)
    loaded = fresh.load()
    assert loaded.inference.context_size == 4096
    assert loaded.general.appearance.theme == "midnight"
    assert loaded.chat.default_system_prompt == "Be brief."
    assert fresh.load_warnings == []


def test_store_update_persists(store: SettingsStore):
    def mutate(settings: AppSettings) -> None:
        settings.inference.port = 9123
        settings.performance.refresh_interval_s = 2.0

    updated = store.update(mutate)
    assert updated.inference.port == 9123
    assert json.loads(store.path.read_text(encoding="utf-8"))["inference"]["port"] == 9123


def test_store_update_rejects_invalid_change_and_keeps_state(store: SettingsStore):
    store.settings.inference.port = 8081
    with pytest.raises(ValidationError):
        store.update(lambda settings: setattr(settings.inference, "port", 0))
    assert store.settings.inference.port == 8081


def test_store_reset(store: SettingsStore):
    store.update(lambda settings: setattr(settings.inference, "port", 9999))
    reset = store.reset()
    assert reset.inference.port == 8080
    assert SettingsStore(store.path).load().inference.port == 8080


def test_store_invalid_json_falls_back_to_defaults(store: SettingsStore):
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text("{not json", encoding="utf-8")
    loaded = store.load()
    assert loaded == default_settings()
    assert any("unreadable" in warning.lower() for warning in store.load_warnings)


def test_store_repairs_invalid_fields_individually(store: SettingsStore):
    raw = {
        "general": {"appearance": {"theme": "midnight", "accent": "teal"}},
        "inference": {
            "port": 99999,
            "context_size": 4096,
            "ubatch_size": 4096,
        },
        "performance": {"refresh_interval_s": 99},
    }
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = store.load()

    # Valid values survive, invalid ones fall back to their defaults.
    assert loaded.general.appearance.theme == "midnight"
    assert loaded.general.appearance.accent == "teal"
    assert loaded.inference.context_size == 4096
    assert loaded.inference.port == 8080
    assert loaded.inference.ubatch_size == 512
    assert loaded.performance.refresh_interval_s == 1.0
    assert store.load_warnings


def test_store_save_is_atomic_and_leaves_no_temp_files(store: SettingsStore):
    store.save()
    leftovers = list(store.path.parent.glob(".settings-*.tmp"))
    assert leftovers == []
    assert store.path.exists()


def test_store_ignores_non_object_root(store: SettingsStore):
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text("[1, 2, 3]", encoding="utf-8")
    assert store.load() == default_settings()
    assert store.load_warnings
