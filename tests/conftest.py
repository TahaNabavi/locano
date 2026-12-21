"""Shared pytest fixtures.

The suite is fully isolated from the real application data: every test gets a
temporary ``LOCAL_AI_STUDIO_HOME`` and the path cache is reset around it. Qt runs
with the offscreen platform plugin so the services that use ``QObject`` can be
exercised on a build machine without a display.
"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Must be set before PySide6 is imported anywhere in the test session.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_SESSION_HOME = Path(tempfile.gettempdir()) / "opencode" / f"studio-tests-{uuid.uuid4().hex[:8]}"
_SESSION_HOME.mkdir(parents=True, exist_ok=True)
os.environ["LOCAL_AI_STUDIO_HOME"] = str(_SESSION_HOME)

from local_ai_studio.paths import reset_path_cache  # noqa: E402

reset_path_cache()


@pytest.fixture(scope="session")
def qapp():
    """One QApplication for the whole session (offscreen)."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(["pytest"])
    app.setQuitOnLastWindowClosed(False)
    yield app


@pytest.fixture()
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the application data directory at a fresh temporary folder."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCAL_AI_STUDIO_HOME", str(home))
    reset_path_cache()
    yield home
    reset_path_cache()


@pytest.fixture()
def db(tmp_path: Path):
    from local_ai_studio.data.database import Database

    database = Database(tmp_path / "studio.db")
    try:
        yield database
    finally:
        database.close()


@pytest.fixture()
def store(tmp_path: Path):
    from local_ai_studio.config.store import SettingsStore

    return SettingsStore(tmp_path / "settings.json")
