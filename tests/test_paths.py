"""Data locations, portable mode and path-safety helpers."""

from __future__ import annotations

from pathlib import Path

from local_ai_studio import ORG_NAME
from local_ai_studio.paths import (
    cache_dir,
    data_dir,
    database_file,
    is_subpath,
    logs_dir,
    reset_path_cache,
    resource_path,
    secrets_file,
    settings_file,
)


def test_isolated_home_layout(isolated_home: Path):
    assert data_dir() == isolated_home
    assert settings_file() == isolated_home / "settings.json"
    assert database_file() == isolated_home / "studio.db"
    assert secrets_file() == isolated_home / "secrets.dat"
    assert logs_dir() == isolated_home / "logs"
    assert logs_dir().is_dir()
    assert cache_dir() == isolated_home / "cache"
    assert cache_dir().is_dir()


def test_reset_path_cache_picks_up_new_home(tmp_path: Path, monkeypatch):
    first = tmp_path / "first"
    second = tmp_path / "second"
    monkeypatch.setenv("LOCAL_AI_STUDIO_HOME", str(first))
    reset_path_cache()
    try:
        assert data_dir() == first
        monkeypatch.setenv("LOCAL_AI_STUDIO_HOME", str(second))
        assert data_dir() == first  # still cached
        reset_path_cache()
        assert data_dir() == second
        assert second.is_dir()
    finally:
        reset_path_cache()


def test_portable_mode_uses_environment_root(tmp_path: Path, monkeypatch):
    portable = tmp_path / "portable"
    portable.mkdir()
    monkeypatch.delenv("LOCAL_AI_STUDIO_HOME", raising=False)
    monkeypatch.setenv("LOCAL_AI_STUDIO_PORTABLE", str(portable))
    reset_path_cache()
    try:
        assert data_dir() == portable / "data"
        assert data_dir().is_dir()
    finally:
        reset_path_cache()


def test_default_home_uses_appdata_when_not_overridden(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("LOCAL_AI_STUDIO_HOME", raising=False)
    monkeypatch.delenv("LOCAL_AI_STUDIO_PORTABLE", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    reset_path_cache()
    try:
        assert data_dir() == tmp_path / ORG_NAME
    finally:
        reset_path_cache()


def test_is_subpath_blocks_traversal(tmp_path: Path):
    parent = tmp_path / "models"
    child = parent / "sub" / "model.gguf"
    child.parent.mkdir(parents=True)
    child.write_bytes(b"x")
    assert is_subpath(child, parent) is True
    assert is_subpath(parent / "sub" / ".." / "sub" / "model.gguf", parent) is True

    outside = tmp_path / "outside.gguf"
    outside.write_bytes(b"x")
    assert is_subpath(outside, parent) is False
    assert is_subpath(parent / ".." / "outside.gguf", parent) is False


def test_extended_length_prefixes_are_normalised(tmp_path: Path, monkeypatch):
    from local_ai_studio.paths import _strip_extended_prefix

    assert _strip_extended_prefix(r"\\?\C:\models\a.gguf") == r"C:\models\a.gguf"
    assert _strip_extended_prefix(r"\\?\UNC\server\share\a.gguf") == r"\\server\share\a.gguf"
    assert _strip_extended_prefix(r"\\.\C:\models") == r"C:\models"
    assert _strip_extended_prefix(r"C:\models") == r"C:\models"

    # Simulate Windows resolve() racing with directory creation: child comes
    # back extended-length, parent comes back plain. Both must still match.
    parent = tmp_path / "downloads"
    child = parent / "owner" / "model.gguf"

    real_resolve = Path.resolve

    def fake_resolve(self, *args, **kwargs):
        text = str(real_resolve(self, *args, **kwargs))
        if self == child:
            return Path("\\\\?\\" + text)
        return Path(text)

    monkeypatch.setattr(Path, "resolve", fake_resolve, raising=True)
    from local_ai_studio.paths import is_subpath

    assert is_subpath(child, parent) is True
    assert str(child.resolve()).startswith("\\\\?\\")


def test_resource_path_finds_project_files_and_tolerates_missing():
    existing = resource_path("local_ai_studio", "__init__.py")
    assert existing.is_file()
    missing = resource_path("does", "not", "exist.txt")
    assert missing.name == "exist.txt"
