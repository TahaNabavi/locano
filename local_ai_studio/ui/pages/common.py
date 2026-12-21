"""Shared helpers for pages."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QWidget

from ...controller import AppContext
from ...services.models import ModelEntry
from ..widgets import Pill, set_prop

STATE_TEXT = {
    "stopped": "Stopped",
    "starting": "Starting…",
    "running": "Running",
    "stopping": "Stopping…",
    "error": "Error",
}
STATE_TONE = {
    "stopped": "neutral",
    "starting": "warning",
    "running": "success",
    "stopping": "warning",
    "error": "danger",
}


def apply_state_pill(pill: Pill, state: str, prefix: str = "Server") -> None:
    pill.set(f"{prefix} · {STATE_TEXT.get(state, state.title())}", STATE_TONE.get(state, "neutral"))


def fmt_tps(value: float | None) -> str:
    if value is None:
        return "—"
    if value >= 100:
        return f"{value:.0f} tok/s"
    return f"{value:.1f} tok/s"


def fmt_num(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if digits <= 0:
        return f"{int(round(number)):,}{suffix}"
    return f"{number:,.{digits}f}{suffix}"


def safe_load_model(ctx: AppContext, entry: ModelEntry, parent: QWidget | None = None) -> bool:
    """Load (or switch to) a model, reporting any synchronous error as a toast."""
    try:
        if ctx.server.is_active():
            if ctx.loaded_entry is not None and ctx.loaded_entry.path_key == entry.path_key:
                ctx.notify(f"{entry.display_name} is already loaded.", "info")
                return True
            ctx.switch_model(entry)
        else:
            ctx.load_model(entry)
        return True
    except Exception as exc:
        ctx.notify(str(exc), "error")
        return False


def pick_directory(parent: QWidget | None, title: str, start: str = "") -> str:
    directory = QFileDialog.getExistingDirectory(parent, title, start or "")
    return directory or ""


def open_path(path: str) -> None:
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices

    QDesktopServices.openUrl(QUrl.fromLocalFile(path))


def ensure_parent_dir(path: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target
