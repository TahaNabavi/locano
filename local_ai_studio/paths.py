"""Application data locations and path safety helpers.

All writable state lives under a single data directory:

* ``%APPDATA%/LocalAIStudio`` on Windows (internal data-directory name)
* ``~/.local/share/LocalAIStudio`` elsewhere
* ``<home>`` when ``LOCAL_AI_STUDIO_HOME`` is set (tests, isolated profiles)
* ``<exe dir>/data`` in portable mode (``portable.flag`` next to the executable)
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from . import ORG_NAME


def _portable_root() -> Path | None:
    env = os.environ.get("LOCAL_AI_STUDIO_PORTABLE")
    if env:
        return Path(env).expanduser()
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
        if (base / "portable.flag").exists():
            return base
    return None


@lru_cache(maxsize=1)
def data_dir() -> Path:
    override = os.environ.get("LOCAL_AI_STUDIO_HOME")
    if override:
        path = Path(override).expanduser()
    else:
        portable = _portable_root()
        if portable is not None:
            path = portable / "data"
        elif os.name == "nt":
            base = os.environ.get("APPDATA") or str(Path.home())
            path = Path(base) / ORG_NAME
        elif sys.platform == "darwin":
            path = Path.home() / "Library" / "Application Support" / ORG_NAME
        else:
            base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
            path = Path(base) / ORG_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    path = data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir() -> Path:
    path = data_dir() / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_file() -> Path:
    return data_dir() / "settings.json"


def database_file() -> Path:
    return data_dir() / "studio.db"


def secrets_file() -> Path:
    return data_dir() / "secrets.dat"


def resource_path(*parts: str) -> Path:
    """Locate a bundled resource both in development and in a frozen build."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = Path(getattr(sys, "_MEIPASS"))
        candidate = base.joinpath(*parts)
        if candidate.exists():
            return candidate
    project_root = Path(__file__).resolve().parent.parent
    return project_root.joinpath(*parts)


def reset_path_cache() -> None:
    data_dir.cache_clear()


def which_executable(name: str) -> str | None:
    import shutil

    return shutil.which(name)


def _strip_extended_prefix(text: str) -> str:
    """Normalise Win32 extended-length prefixes so comparisons see one form.

    ``Path.resolve()`` may hand back ``\\\\?\\C:\\...`` (or ``\\\\?\\UNC\\...``)
    when called while a directory is being created on another thread, while the
    same path a moment later resolves to plain ``C:\\...``. Both name the same
    location, so strip the prefix and convert UNC back to its usual form.
    """
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    if text.startswith("\\\\?\\") or text.startswith("\\\\.\\"):
        return text[4:]
    return text


def _canonical_path(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    text = os.path.abspath(str(resolved))
    if os.name == "nt":
        text = _strip_extended_prefix(text)
    return text


def is_subpath(child: Path, parent: Path) -> bool:
    """True when ``child`` resolves inside ``parent`` (defeats ../ traversal)."""
    child_text = _canonical_path(child)
    parent_text = _canonical_path(parent)
    child_norm = os.path.normcase(child_text)
    parent_norm = os.path.normcase(parent_text)
    try:
        Path(child_norm).relative_to(Path(parent_norm))
        return True
    except ValueError:
        pass
    try:
        return os.path.commonpath([child_norm, parent_norm]) == parent_norm
    except ValueError:
        return False
