"""AppContext lifecycle, settings application, tokens and folder management."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_ai_studio.config.store import SettingsStore
from local_ai_studio.controller import HF_TOKEN_KEY, AppContext
from local_ai_studio.data.database import Database
from local_ai_studio.data.secrets import SecretStore


@pytest.fixture()
def ctx(tmp_path: Path, qapp):
    store = SettingsStore(tmp_path / "settings.json")
    store.load()
    db = Database(tmp_path / "studio.db")
    secrets = SecretStore(tmp_path / "secrets.dat")
    context = AppContext(store, db, secrets)
    yield context
    try:
        context.shutdown()
    except Exception:
        pass


def test_update_settings_persists_and_emits(ctx, tmp_path: Path):
    changed: list[object] = []
    themes: list[bool] = []
    ctx.settings_changed.connect(changed.append)
    ctx.theme_changed.connect(lambda: themes.append(True))

    ok, error = ctx.update_settings(
        lambda s: (
            setattr(s.inference, "context_size", 4096),
            setattr(s.general.appearance, "accent", "teal"),
        )
    )
    assert (ok, error) == (True, "")
    assert ctx.settings.inference.context_size == 4096
    assert changed and themes == [True]

    reloaded = SettingsStore(tmp_path / "settings.json").load()
    assert reloaded.inference.context_size == 4096
    assert reloaded.general.appearance.accent == "teal"


def test_update_settings_rejects_invalid_without_changing_state(ctx):
    changed: list[object] = []
    ctx.settings_changed.connect(changed.append)

    ok, error = ctx.update_settings(lambda s: setattr(s.inference, "port", 70000))
    assert ok is False
    assert "Port" in error
    assert ctx.settings.inference.port == 8080
    assert changed == []
    assert SettingsStore(ctx.store.path).load().inference.port == 8080


def test_reset_settings_restores_defaults_and_keeps_wizard_complete(ctx):
    ok, _ = ctx.update_settings(lambda s: setattr(s.inference, "context_size", 2048))
    assert ok
    ctx.reset_settings()
    assert ctx.settings.inference.context_size == 8192
    assert ctx.settings.general.first_run_complete is True
    assert SettingsStore(ctx.store.path).load().general.first_run_complete is True


def test_hf_token_validation_storage_and_removal(ctx):
    assert ctx.has_hf_token() is False
    with pytest.raises(ValueError, match="empty"):
        ctx.set_hf_token("   ")
    with pytest.raises(ValueError, match="does not look"):
        ctx.set_hf_token("has space")
    with pytest.raises(ValueError, match="does not look"):
        ctx.set_hf_token("x" * 513)

    ctx.set_hf_token("  hf_valid_token_123  ")
    assert ctx.has_hf_token() is True
    assert ctx.secrets.get_secret(HF_TOKEN_KEY) == "hf_valid_token_123"
    assert ctx.settings.model_dump_json().find("hf_valid_token_123") == -1

    fresh = SecretStore(ctx.secrets.path)
    assert fresh.get_secret(HF_TOKEN_KEY) == "hf_valid_token_123"

    ctx.clear_hf_token()
    assert ctx.has_hf_token() is False
    assert SecretStore(ctx.secrets.path).get_secret(HF_TOKEN_KEY) is None


def test_add_and_remove_model_directory(ctx, tmp_path: Path):
    models = tmp_path / "models"
    models.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x")

    assert ctx.add_model_directory("") == (False, "Choose a folder first.")
    ok, message = ctx.add_model_directory(str(tmp_path / "missing"))
    assert ok is False and "does not exist" in message
    ok, message = ctx.add_model_directory(str(not_a_dir))
    assert ok is False and "not a folder" in message

    ctx.update_settings(lambda s: setattr(s.models, "directories", []))
    ok, message = ctx.add_model_directory(str(models))
    assert ok is True and "Added" in message
    assert [Path(d) for d in ctx.settings.models.directories] == [models]

    ok, message = ctx.add_model_directory(str(models))
    assert ok is False and "already" in message
    assert len(ctx.settings.models.directories) == 1

    ok, _ = ctx.add_model_directory(str(other))
    assert ok is True
    assert len(ctx.settings.models.directories) == 2

    ctx.remove_model_directory(str(models))
    assert [Path(d) for d in ctx.settings.models.directories] == [other]
    stored = SettingsStore(ctx.store.path).load()
    assert [Path(d) for d in stored.models.directories] == [other]


def test_runtime_helpers_clamp_context_to_model_and_apply_settings(ctx, tmp_path: Path):
    from local_ai_studio.services.models import ModelEntry

    entry = ModelEntry(
        path_key="k",
        path=str(tmp_path / "m.gguf"),
        dir=str(tmp_path),
        name="m.gguf",
        size=10,
        mtime=1.0,
        context_length=4096,
    )
    ctx.update_settings(
        lambda s: (
            setattr(s.inference, "context_size", 16384),
            setattr(s.inference, "port", 9099),
            setattr(s.inference, "gpu_layers", 12),
            setattr(s.inference, "cpu_threads", 6),
            setattr(s.inference, "parallel_slots", 2),
        )
    )
    runtime = ctx.runtime_for(entry)
    assert runtime.context_size == 4096  # clamped to the model's context
    assert runtime.port == 9099
    assert runtime.gpu_layers == 12
    assert runtime.threads == 6
    assert runtime.parallel == 2
    assert runtime.base_url == "http://127.0.0.1:9099"
    assert ctx.preview_runtime().port == 9099
    assert ctx.api_base() == "http://127.0.0.1:9099"
    assert ctx.active_model_id() == ""


def test_shutdown_is_idempotent(ctx):
    ctx.shutdown()
    ctx.shutdown()
    # Database is closed; further queries fail but shutdown itself must stay safe.
    with pytest.raises(Exception):
        ctx.db.query("SELECT 1")
