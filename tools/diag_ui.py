"""Diagnostic: boot the app in smoke mode and inspect widget states."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QApplication, QPushButton

    app = QApplication(sys.argv)
    app.setApplicationName("Locano AI Studio")
    app.setOrganizationName("LocalAIStudio")
    from local_ai_studio.config.store import SettingsStore
    from local_ai_studio.controller import AppContext
    from local_ai_studio.data.database import Database
    from local_ai_studio.data.secrets import SecretStore
    from local_ai_studio.core.logging_setup import setup_logging
    from local_ai_studio.ui.main_window import MainWindow
    from local_ai_studio.ui.theme import make_stylesheet, set_active_theme

    setup_logging("INFO")
    store = SettingsStore()
    store.load()
    ctx = AppContext(store, Database(), SecretStore(), parent=app)
    ap = store.settings.general.appearance
    set_active_theme(ap.theme, ap.accent)
    app.setStyleSheet(make_stylesheet(ap.theme, ap.accent, ap.ui_scale))
    ctx.monitor.start(emit_initial=True)
    window = MainWindow(ctx)
    window.resize(1400, 900)
    window.show()

    def pump(sec: float) -> None:
        end = time.monotonic() + sec
        while time.monotonic() < end:
            app.processEvents(QEventLoop.AllEvents, 25)
            time.sleep(0.01)

    pump(1.0)
    ctx.scan_library()
    pump(3.0)
    window.navigate("models")
    pump(0.5)
    print("server state:", ctx.server.state)
    print("snapshot:", len(ctx.snapshot.models), ctx.snapshot.loadable_count)
    for e in ctx.snapshot.models:
        print("entry:", e.name, "valid", e.valid, "loadable", e.is_loadable, "missing", e.missing, "err", e.parse_error)
    for btn in window.pages["models"].findChildren(QPushButton):
        if btn.text() in ("Load model", "Switch to this model", "Open chat", "Unload"):
            print("button:", btn.text(), "enabled", btn.isEnabled(), "visible", btn.isVisible(), "props", btn.property("variant"), btn.property("size"), "size", btn.size(), "pos", btn.mapTo(window, btn.rect().topLeft()), "ss", repr(btn.styleSheet()[:80]), "focus", btn.hasFocus())
    out = Path(os.environ.get("DIAG_OUT", str(Path(tempfile.gettempdir()) / "locano-diag")))
    out.mkdir(parents=True, exist_ok=True)
    window.grab().save(str(out / "models.png"))
    window.quit_app()
    pump(0.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
