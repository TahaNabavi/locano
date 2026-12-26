"""Application entry point for Locano AI Studio.

Run with ``python -m local_ai_studio`` (or ``python run.py``). The module keeps
startup logic small: load settings, configure logging, build the context
(services + SQLite + encrypted secrets), show the first-run wizard if needed,
then open the main window. A hidden ``--smoke-test`` mode renders every page
offscreen and exits with a status code, which is used by CI and packaging checks.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from . import APP_NAME, ORG_NAME, VERSION

log = logging.getLogger("local_ai_studio.app")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="local_ai_studio", description=f"{APP_NAME} {VERSION}")
    parser.add_argument("--version", action="store_true", help="Print the version and exit")
    parser.add_argument(
        "--minimized", action="store_true", help="Start hidden in the notification area (tray)"
    )
    parser.add_argument(
        "--smoke-test", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument("--smoke-out", default="", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _print_line(text: str) -> None:
    stream = sys.stdout
    if stream is None:
        return
    try:
        stream.write(text + "\n")
        stream.flush()
    except Exception:
        pass


def _sync_autostart(settings: Any) -> None:
    """Keep the Windows Run entry consistent with the saved setting."""
    try:
        from .services import autostart

        if sys.platform != "win32":
            return
        wanted = bool(settings.general.startup.launch_on_startup)
        current = autostart.is_enabled()
        if wanted:
            autostart.apply(True, bool(settings.general.startup.start_minimized))
        elif current:
            autostart.apply(False)
    except Exception as exc:  # pragma: no cover - registry edge cases
        log.warning("Could not synchronise launch-on-startup entry: %s", exc)


def _pump(app: Any, seconds: float) -> None:
    from PySide6.QtCore import QEventLoop

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents(QEventLoop.AllEvents, 25)
        time.sleep(0.01)


def _wait_until(app: Any, predicate: Any, timeout: float) -> bool:
    from PySide6.QtCore import QEventLoop

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents(QEventLoop.AllEvents, 25)
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents(QEventLoop.AllEvents, 25)
    return bool(predicate())


def create_context(
    app: Any,
    *,
    sync_autostart_registry: bool = True,
    progress: Any = None,
) -> tuple[Any, Any, Any, Any]:
    """Open storage, logging, services and monitoring; returns (store, ctx, db, secrets).

    Shared by the real entry point and the end-to-end verification scripts.
    ``progress`` (optional) is called as ``progress(stage_key, detail)`` at the
    real start of each initialization step so the splash reflects actual work.
    Raises on storage errors so the caller can show a fatal message box.
    """
    from .config.store import SettingsStore
    from .controller import AppContext
    from .core.logging_setup import set_log_level, setup_logging
    from .data.database import Database
    from .data.secrets import SecretStore
    from .ui.theme import make_stylesheet, set_active_theme

    def step(key: str, detail: str = "") -> None:
        if progress is not None:
            try:
                progress(key, detail)
            except Exception:
                log.debug("Progress callback failed", exc_info=True)

    step("settings", "Loading settings and workspace profile")
    setup_logging("INFO")
    store = SettingsStore()
    store.load()
    set_log_level(store.settings.advanced.log_level)
    for warning in store.load_warnings:
        log.warning("Settings: %s", warning)

    step("database", "Opening local SQLite history database")
    db = Database()
    step("secrets", "Opening encrypted credential store")
    secrets = SecretStore()
    ctx = AppContext(store, db, secrets, parent=app)

    # Theme before any window is created so the wizard and main window share it.
    step("theme", "Applying interface theme")
    try:
        appearance = store.settings.general.appearance
        set_active_theme(appearance.theme, appearance.accent)
        app.setStyleSheet(make_stylesheet(appearance.theme, appearance.accent, appearance.ui_scale))
    except Exception:
        log.exception("Could not apply initial theme")

    if sync_autostart_registry:
        _sync_autostart(store.settings)

    step("monitor", "Starting hardware telemetry monitor")
    try:
        ctx.monitor.start(emit_initial=True)
    except Exception:
        log.exception("Could not start the system monitor")

    # Detect llama-server early (uses cache when available, otherwise probes in background).
    step("backend", "Probing llama-server capabilities")
    try:
        ctx.probe_backend(None, force=False)
    except Exception:
        log.exception("Backend detection failed")
    return store, ctx, db, secrets


def _run_smoke(app: Any, ctx: Any, window: Any, out_dir: str) -> int:
    """Render every page offscreen and report errors. Returns a process exit code."""
    out = Path(out_dir).expanduser() if out_dir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    notes: list[str] = []
    saved_hook = sys.excepthook

    def hook(exc_type: Any, exc: Any, tb: Any) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        failures.append(f"Unhandled exception: {text.strip()}")
        _print_line(text)

    sys.excepthook = hook
    try:
        window.resize(1400, 900)
        window.show()
        _pump(app, 0.4)

        # Startup loading screen, rendered with real stage names in an in-progress state.
        try:
            from .ui.splash import SplashScreen

            splash = SplashScreen()
            for stage_key, stage_detail in (
                ("settings", "Loading settings and workspace profile"),
                ("database", "Opening local SQLite history database"),
                ("secrets", "Opening encrypted credential store"),
                ("theme", "Applying interface theme"),
                ("monitor", "Starting hardware telemetry monitor"),
                ("backend", "Probing llama-server capabilities"),
            ):
                splash.begin(stage_key, stage_detail)
            splash.show()
            splash.center()
            _pump(app, 0.2)
            if out is not None:
                pix = splash.grab()
                pix.save(str(out / "page-splash.png"))
                notes.append(f"page splash: {pix.width()}x{pix.height()} rendered")
            splash.close()
            splash.deleteLater()
            _pump(app, 0.1)
        except Exception:
            failures.append(f"splash: {traceback.format_exc()}")

        # Backend validation and library scan run on worker threads.
        if not ctx.backend_checking and ctx.capabilities is None:
            ctx.probe_backend(None, force=False)
        _wait_until(app, lambda: not ctx.backend_checking and ctx.capabilities is not None, 45.0)
        caps = ctx.capabilities
        if caps is None:
            notes.append("backend: not checked")
        elif caps.ok:
            notes.append(f"backend: ok version={caps.version!r} flags={len(caps.flags)}")
        else:
            notes.append(f"backend: unavailable ({caps.error})")

        if ctx.settings.models.auto_scan_on_startup and ctx.settings.models.directories:
            if not ctx.snapshot.scanned_at and not ctx._scanning:
                ctx.scan_library()
            _wait_until(app, lambda: not ctx._scanning and bool(ctx.snapshot.scanned_at), 90.0)
        snap = ctx.snapshot
        notes.append(
            f"library: models={len(snap.models)} loadable={snap.loadable_count} "
            f"dirs={len(ctx.settings.models.directories)} scanned={bool(snap.scanned_at)}"
        )

        pages = ["overview", "models", "chat", "playground", "server", "runtime", "performance", "neural", "settings"]
        for page_id in pages:
            try:
                window.navigate(page_id)
                _pump(app, 0.45)
                if window.stack.currentWidget() is not window.pages[page_id]:
                    failures.append(f"page {page_id}: not the current page after navigate()")
                if not window.pages[page_id].isVisible():
                    failures.append(f"page {page_id}: widget is not visible")
                if out is not None:
                    pix = window.grab()
                    if not pix.save(str(out / f"page-{page_id}.png")):
                        failures.append(f"page {page_id}: screenshot could not be saved")
                    notes.append(f"page {page_id}: {pix.width()}x{pix.height()} rendered")
            except Exception:
                failures.append(f"page {page_id}: {traceback.format_exc()}")

        # Settings categories (each is a stacked sub-page).
        try:
            window.navigate("settings", "inference")
            _pump(app, 0.35)
            if out is not None:
                window.grab().save(str(out / "page-settings-inference.png"))
            window.navigate("settings", "folders")
            _pump(app, 0.25)
            if out is not None:
                window.grab().save(str(out / "page-settings-folders.png"))
        except Exception:
            failures.append(f"settings category: {traceback.format_exc()}")

        # Models page downloads tab.
        try:
            window.navigate("models")
            _pump(app, 0.3)
            models_page = window.pages["models"]
            tabs = getattr(models_page, "tabs", None)
            if tabs is not None and tabs.count() > 1:
                tabs.setCurrentIndex(1)
                _pump(app, 0.4)
                if out is not None:
                    window.grab().save(str(out / "page-models-downloads.png"))
                tabs.setCurrentIndex(0)
        except Exception:
            failures.append(f"downloads tab: {traceback.format_exc()}")

        # Theme switching: midnight + a different accent, then back to the saved theme.
        try:
            original = ctx.settings.general.appearance
            saved_theme, saved_accent = original.theme, original.accent
            other_theme = "midnight" if saved_theme == "dark" else "dark"
            other_accent = "teal" if saved_accent != "teal" else "cyan"
            window.navigate("overview")
            ok, err = ctx.update_settings(
                lambda s: (
                    setattr(s.general.appearance, "theme", other_theme),
                    setattr(s.general.appearance, "accent", other_accent),
                )
            )
            if not ok:
                failures.append(f"theme switch rejected: {err}")
            _pump(app, 0.5)
            if out is not None:
                window.grab().save(str(out / "page-overview-alt-theme.png"))
            ctx.update_settings(
                lambda s: (
                    setattr(s.general.appearance, "theme", saved_theme),
                    setattr(s.general.appearance, "accent", saved_accent),
                )
            )
            _pump(app, 0.4)
            notes.append("theme switch: ok")
        except Exception:
            failures.append(f"theme switch: {traceback.format_exc()}")

        # Chat page: creating a new chat from the context signal must not raise.
        try:
            window.navigate("overview")
            ctx.request_new_chat()
            _pump(app, 0.3)
            if window.stack.currentWidget() is not window.pages["chat"]:
                failures.append("new chat signal did not navigate to the Chat page")
        except Exception:
            failures.append(f"new chat: {traceback.format_exc()}")
    finally:
        sys.excepthook = saved_hook

    try:
        window.quit_app()
        _pump(app, 0.6)
    except Exception:
        failures.append(f"shutdown: {traceback.format_exc()}")

    report = [f"{APP_NAME} smoke test", f"version: {VERSION}", f"data dir: {ctx.db.path.parent}"]
    report += [f"note: {n}" for n in notes]
    report += [f"FAIL: {f}" for f in failures]
    report.append("RESULT: " + ("PASS" if not failures else f"FAIL ({len(failures)} problem(s))"))
    text = "\n".join(report)
    _print_line(text)
    if out is not None:
        try:
            (out / "smoke-report.txt").write_text(text + "\n", encoding="utf-8")
        except OSError:
            pass
    return 0 if not failures else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.version:
        _print_line(f"{APP_NAME} {VERSION}")
        return 0

    if args.smoke_test:
        # Do not force the offscreen platform on Windows: its font database can render
        # text incorrectly. On headless machines set QT_QPA_PLATFORM=offscreen yourself.
        log.info("Smoke test starting")

    try:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QDialog, QMessageBox
    except Exception as exc:  # pragma: no cover - broken install
        detail = traceback.format_exc()
        _print_line(f"{APP_NAME} could not load its Qt runtime: {exc}")
        try:
            from .paths import logs_dir

            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(logs_dir() / "startup-error.log", "a", encoding="utf-8") as handle:
                handle.write(f"[{stamp}] Could not load the Qt runtime:\n{detail}\n")
        except Exception:
            pass
        return 2

    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0]])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)

    from .ui.icons import app_icon

    try:
        app.setWindowIcon(app_icon())
    except Exception:
        log.exception("Could not build the application icon")

    # ---- startup loading screen (driven by real initialization stages) ---------------
    splash = None
    if not args.smoke_test and not args.minimized:
        try:
            from PySide6.QtCore import QEventLoop
            from .ui.splash import SplashScreen

            splash = SplashScreen()
            splash.begin("settings")
            splash.show()
            app.processEvents(QEventLoop.ExcludeUserInputEvents)
        except Exception:
            log.exception("Could not show the startup screen")
            splash = None

    def _on_stage(key: str, detail: str = "") -> None:
        if splash is None:
            return
        try:
            from PySide6.QtCore import QEventLoop

            splash.begin(key, detail)
            app.processEvents(QEventLoop.ExcludeUserInputEvents)
        except Exception:
            log.debug("Splash update failed", exc_info=True)

    try:
        store, ctx, db, _secrets = create_context(
            app, sync_autostart_registry=not args.smoke_test, progress=_on_stage
        )
    except Exception as exc:
        log.exception("Could not initialise application storage")
        if splash is not None:
            splash.fail("settings" if not splash.isVisible() else "window", "Startup failed")
            app.processEvents()
            splash.close()
            splash = None
        if not args.smoke_test:
            box = QMessageBox(QMessageBox.Critical, APP_NAME, f"{APP_NAME} could not start:\n\n{exc}")
            box.setDetailedText(traceback.format_exc())
            box.exec()
        else:
            _print_line(f"SMOKE_FAIL storage: {exc}\n{traceback.format_exc()}")
        return 1

    if splash is not None and getattr(ctx, "backend_checking", False):
        splash.set_note("backend", "BACKGROUND")

    start_minimized = bool(args.minimized or store.settings.general.startup.start_minimized)

    # ---- first-run wizard --------------------------------------------------------------
    if not args.smoke_test and not store.settings.general.first_run_complete:
        from .ui.wizard import FirstRunWizard

        if splash is not None:
            splash.close()
            splash = None
        wizard = FirstRunWizard(ctx)
        ctx.theme_changed.connect(wizard.on_theme_changed)
        try:
            accepted = wizard.exec() == QDialog.Accepted
        finally:
            try:
                ctx.theme_changed.disconnect(wizard.on_theme_changed)
            except Exception:
                pass
            wizard.deleteLater()
        if not accepted:
            log.info("First-run setup was cancelled; quitting")
            ctx.shutdown()
            _close_storage(db)
            return 0

    from .ui.main_window import MainWindow

    _on_stage("window", "Building workspace pages")
    try:
        window = MainWindow(ctx, start_minimized=start_minimized)
    except Exception as exc:
        log.exception("Could not create the main window")
        if splash is not None:
            splash.close()
            splash = None
        if not args.smoke_test:
            QMessageBox.critical(None, APP_NAME, f"{APP_NAME} could not open its window:\n\n{exc}")
        else:
            _print_line(f"SMOKE_FAIL window: {exc}\n{traceback.format_exc()}")
        ctx.shutdown()
        _close_storage(db)
        return 1
    if splash is not None:
        try:
            splash.finish_all()
            app.processEvents()
        except Exception:
            pass
        splash.close()
        splash = None

    if args.smoke_test:
        return _run_smoke(app, ctx, window, args.smoke_out)

    # Scan the library on startup when enabled (pages show an empty state until then).
    if (
        store.settings.models.auto_scan_on_startup
        and store.settings.models.directories
        and not ctx.snapshot.scanned_at
        and not ctx._scanning
    ):
        from PySide6.QtCore import QTimer

        QTimer.singleShot(120, ctx.scan_library)

    if start_minimized and window.isVisible():
        # No usable tray: avoid starting invisibly with no way to restore the window.
        window.show_window()

    code = app.exec()
    try:
        ctx.flush_metrics()
    except Exception:
        pass
    _close_storage(db)
    log.info("Exited %s with code %s (logs: %s)", APP_NAME, code, _logs_dir())
    return int(code)


def _logs_dir() -> str:
    from .paths import logs_dir

    return str(logs_dir())


def _close_storage(db: Any) -> None:
    try:
        db.close()
    except Exception:
        pass


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
