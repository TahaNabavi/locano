"""End-to-end UI integration check against the real llama.cpp backend and model.

Boots the real application object graph (storage, services, MainWindow, pages)
inside an isolated data directory and drives the pages the way a user would:

  scan library -> load the real Qwen GGUF on the GPU -> chat streaming through
  ChatPage -> persisted conversation/messages -> Playground chat + raw
  completion runs -> Performance samples + persisted metrics session ->
  settings change -> shutdown -> fresh context re-reads everything from disk.

Usage (PowerShell):
    .venv\\Scripts\\python.exe tools\\ui_integration_check.py [--home DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pump(app: Any, seconds: float) -> None:
    from PySide6.QtCore import QEventLoop

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents(QEventLoop.AllEvents, 25)
        time.sleep(0.01)


def wait_for(app: Any, cond: Callable[[], bool], timeout: float, what: str) -> None:
    from PySide6.QtCore import QEventLoop

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents(QEventLoop.AllEvents, 25)
        if cond():
            return
        time.sleep(0.02)
    raise TimeoutError(f"Timed out after {timeout:.0f}s waiting for: {what}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--offscreen", action="store_true")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    home = Path(args.home) if args.home else Path(tempfile.gettempdir()) / "opencode" / "studio-integration"
    out = Path(args.out) if args.out else home.parent / (home.name + "-out")
    if home.exists():
        shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["LOCAL_AI_STUDIO_HOME"] = str(home)
    if args.offscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QApplication

    from local_ai_studio import APP_NAME, ORG_NAME, VERSION
    from local_ai_studio.app import create_context
    from local_ai_studio.paths import reset_path_cache

    reset_path_cache()
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)

    lines: list[str] = []
    failures: list[str] = []

    def note(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    def check(cond: bool, label: str, detail: str = "") -> None:
        if cond:
            note(f"PASS {label}" + (f" ({detail})" if detail else ""))
        else:
            failures.append(label + (f": {detail}" if detail else ""))
            note(f"FAIL {label}" + (f" ({detail})" if detail else ""))

    from local_ai_studio.ui.main_window import MainWindow
    from local_ai_studio.ui.theme import make_stylesheet

    import atexit

    holder: dict[str, Any] = {}

    def _emergency_cleanup() -> None:
        active = holder.get("ctx")
        if active is not None:
            try:
                active.shutdown()
            except Exception:
                pass

    atexit.register(_emergency_cleanup)
    store, ctx, db, secrets = create_context(app, sync_autostart_registry=False)
    holder["ctx"] = ctx
    appearance = store.settings.general.appearance
    app.setStyleSheet(make_stylesheet(appearance.theme, appearance.accent, appearance.ui_scale))

    # Use an isolated free port so a running studio instance is never disturbed.
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        test_port = probe.getsockname()[1]
    ok, err = ctx.update_settings(lambda s: setattr(s.inference, "port", test_port))
    if not ok:
        raise RuntimeError(f"could not set isolated port: {err}")
    note(f"using isolated test port {test_port}")

    # ---- 1. backend probe + library scan -----------------------------------------
    wait_for(app, lambda: ctx.capabilities is not None and not ctx.backend_checking, 60, "backend probe")
    caps = ctx.capabilities
    check(bool(caps and caps.ok), "backend validated", f"{caps.version if caps else ''}; flags={len(caps.flags) if caps else 0}")

    ctx.scan_library()
    wait_for(app, lambda: (not ctx._scanning) and bool(ctx.snapshot.scanned_at), 90, "library scan")
    snap = ctx.snapshot
    entries = [e for e in snap.models if e.is_loadable]
    check(len(entries) >= 1, "library found loadable GGUF", f"models={len(snap.models)} loadable={len(entries)}")
    if not entries:
        raise SystemExit(2)
    entry = next((e for e in entries if "qwen2.5-1.5b" in e.name.lower()), entries[0])
    note(f"model: {entry.display_name} size={entry.size} ctx={entry.context_length} arch={entry.arch_label} quant={entry.quant}")

    # ---- 2. window + model load --------------------------------------------------
    window = MainWindow(ctx)
    window.resize(1400, 900)
    window.show()
    pump(app, 0.6)
    window.navigate("models")
    pump(app, 0.3)
    window.grab().save(str(out / "01-models-loaded-list.png"))

    ctx.load_model(entry)
    try:
        wait_for(app, lambda: ctx.server.state in ("running", "error"), 120, "server start")
    except TimeoutError:
        pass
    facts = ctx.server.facts
    check(facts.state == "running", "server running", f"state={facts.state} pid={facts.pid} err={facts.last_error}")
    if facts.state != "running":
        note("server logs:\n" + "\n".join(f"[{l.get('level')}] {l.get('text')}" for l in ctx.server.logs[-25:]))
        raise SystemExit(3)
    check(ctx.loaded_entry is not None and ctx.loaded_entry.path_key == entry.path_key, "model recorded as loaded", ctx.loaded_entry.display_name if ctx.loaded_entry else "")
    log_text = "\n".join(str(l.get("text", "")) for l in ctx.server.logs)
    check("CUDA0" in log_text or "cuda" in log_text.lower(), "GPU/CUDA confirmed in startup logs")
    offload_lines = [str(l.get("text", "")) for l in ctx.server.logs if "offloaded" in str(l.get("text", "")).lower() or "layers" in str(l.get("text", "")).lower()]
    port = facts.runtime.port if facts.runtime else None
    note(f"server facts: pid={facts.pid} port={port} n_ctx={facts.server_n_ctx} slots={facts.server_slots} url={facts.public_base} gpu={facts.gpu_backend}/{facts.gpu_device} layers={facts.gpu_layers}/{facts.gpu_total_layers} confirmed={facts.gpu_confirmed}")
    check(bool(facts.gpu_confirmed), "GPU offload confirmed from server logs", f"layers={facts.gpu_layers}/{facts.gpu_total_layers}")
    for l in offload_lines[:3]:
        note(f"log: {l[:160]}")

    health: dict[str, Any] = {}
    ctx.server.check_health(lambda result: health.update(ok=bool(getattr(result, "ok", False)), detail=str(getattr(result, "detail", ""))))
    wait_for(app, lambda: "ok" in health, 20, "health check")
    check(bool(health.get("ok")), "health check ok", health.get("detail", ""))
    check(ctx.active_model_id() != "", "active model id", ctx.active_model_id())

    window.navigate("models")
    pump(app, 0.5)
    window.grab().save(str(out / "02-models-loaded.png"))
    window.navigate("server")
    pump(app, 0.5)
    window.grab().save(str(out / "03-server-running.png"))

    # ---- 3. chat through the real ChatPage ---------------------------------------
    window.navigate("chat")
    pump(app, 0.4)
    chat = window.chat_page
    chat.new_chat()
    pump(app, 0.2)
    chat.params_panel.temperature.set_value(0.2)
    chat.params_panel.max_tokens.set_value(96)
    chat.params_panel.seed.setValue(1234)
    pump(app, 0.15)
    params_now = chat.params_panel.params()
    note(f"chat params before send: temp={params_now.temperature} max_tokens={params_now.max_tokens} seed={params_now.seed}")
    chat.system_edit.setPlainText("You are a terse test assistant. Answer briefly.")
    chat.composer.set_plain("In one short sentence, what is a GGUF file?")
    pump(app, 0.15)
    t0 = time.monotonic()
    chat._send()
    check(chat._generating, "chat generation started")
    wait_for(app, lambda: not chat._generating, 150, "chat reply")
    pump(app, 0.5)
    elapsed = time.monotonic() - t0
    msgs = chat._messages
    assistant = [m for m in msgs if m.role == "assistant"]
    check(len(assistant) == 1 and len(assistant[0].content.strip()) > 0, "assistant reply streamed", f"{elapsed:.1f}s")
    if assistant:
        note(f"assistant text: {assistant[0].content.strip()[:200]!r}")
        stats = assistant[0].stats or {}
        note(f"assistant stats: {stats}")
        check(bool(stats.get("completion_tokens")), "completion tokens recorded", str(stats.get("completion_tokens")))
        check(bool(stats.get("finish_reason")), "finish reason recorded", str(stats.get("finish_reason")))
    conv_id = chat._conv.id if chat._conv else ""
    check(bool(conv_id) and not conv_id.startswith("ephemeral_"), "conversation persisted", conv_id)
    stored = ctx.conversations.messages(conv_id) if conv_id else []
    check(len(stored) == 2 and stored[-1].role == "assistant" and stored[-1].content == assistant[0].content, "messages persisted in SQLite", f"count={len(stored)}")
    if stored:
        check(stored[-1].stats.get("completion_tokens") == (assistant[0].stats or {}).get("completion_tokens"), "assistant stats persisted")
    conv_row = ctx.conversations.get(conv_id) if conv_id else None
    if conv_row is not None:
        check(abs(conv_row.params.temperature - 0.2) < 1e-6 and conv_row.params.max_tokens == 96 and conv_row.params.seed == 1234, "per-conversation params persisted", conv_row.params.summary())
        note(f"conversation title: {conv_row.title!r} model={conv_row.model!r}")
    window.grab().save(str(out / "04-chat-reply.png"))

    # second turn: streaming request honours changed params (max_tokens -> 24)
    chat.params_panel.max_tokens.set_value(24)
    pump(app, 0.15)
    chat.composer.set_plain("Now list three colours, comma separated.")
    pump(app, 0.1)
    chat._send()
    wait_for(app, lambda: not chat._generating, 150, "chat reply 2")
    pump(app, 0.4)
    msgs2 = chat._messages
    a2 = [m for m in msgs2 if m.role == "assistant"]
    check(len(msgs2) == 4 and len(a2) == 2 and bool(a2[-1].content.strip()), "second turn streamed", f"messages={len(msgs2)}")
    if len(a2) == 2:
        note(f"second reply: {a2[-1].content.strip()[:160]!r} stats={a2[-1].stats}")
        ct = (a2[-1].stats or {}).get("completion_tokens")
        check(ct is not None and int(ct) <= 24, "max_tokens=24 respected by server", f"completion_tokens={ct}")
    conv_row2 = ctx.conversations.get(conv_id) if conv_id else None
    if conv_row2 is not None:
        check(conv_row2.params.max_tokens == 24 and conv_row2.message_count == 4, "updated params + count persisted", f"count={conv_row2.message_count}")
    stored2 = ctx.conversations.messages(conv_id) if conv_id else []
    check(len(stored2) == 4, "4 messages persisted after second turn", f"count={len(stored2)}")
    window.grab().save(str(out / "05-chat-two-turns.png"))

    # ---- 4. Playground: chat completion + raw completion -------------------------
    window.navigate("playground")
    pump(app, 0.4)
    pg = window.pages["playground"]
    pg.params_panel.temperature.set_value(0.1)
    pg.params_panel.max_tokens.set_value(64)
    pg.system_edit.setPlainText("You answer in exactly one short sentence.")
    pg.prompt_edit.setPlainText("Name the planet closest to the Sun.")
    pump(app, 0.15)
    pg._run()
    wait_for(app, lambda: not pg._generating, 150, "playground chat run")
    pump(app, 0.4)
    check(len(pg._history) == 1, "playground chat history entry", str(len(pg._history)))
    if pg._history:
        h = pg._history[-1]
        note(f"playground chat: text={str(h.get('text') or h.get('output') or '')[:160]!r} finish={h.get('finish_reason') or h.get('stats', {}).get('finish_reason')} keys={sorted(h.keys())}")
        check(bool(str(h.get("text", "")).strip()), "playground chat produced text")
        req = ctx.client().build_payload(mode="chat", model=ctx.active_model_id(), params=pg.params_panel.params(), messages=[{"role": "system", "content": "You answer in exactly one short sentence."}, {"role": "user", "content": "Name the planet closest to the Sun."}])
        check(req.get("max_tokens") == 64 and abs(req.get("temperature", 0) - 0.1) < 1e-6, "playground request payload carries params", f"max_tokens={req.get('max_tokens')} temperature={req.get('temperature')}")
    window.grab().save(str(out / "06-playground-chat.png"))

    pg._set_mode("completion", announce=False)
    pg.prompt_edit.setPlainText("The capital of France is")
    pump(app, 0.15)
    pg._run()
    wait_for(app, lambda: not pg._generating, 150, "playground raw completion")
    pump(app, 0.4)
    check(len(pg._history) == 2, "playground completion history entry", str(len(pg._history)))
    if len(pg._history) >= 2:
        h = pg._history[0]
        note(f"playground completion: mode={h.get('mode')} text={str(h.get('text') or '')[:160]!r} error={h.get('error')!r}")
        check(h.get("mode") == "completion" and bool(str(h.get("text", "")).strip()), "raw completion produced text")
    window.grab().save(str(out / "07-playground-completion.png"))

    # ---- 5. Performance samples + persisted metrics session ----------------------
    wait_for(app, lambda: len(ctx.monitor.samples(300.0)) >= 5, 30, "system samples")
    pump(app, 0.5)
    samples = ctx.monitor.samples(300.0)
    last = samples[-1]
    note(f"sample: cpu={last.cpu_percent:.1f}% ram={last.ram_percent:.1f}% gpu={last.gpu_util} temp={last.gpu_temp} vram={last.vram_used} server_rss={last.server_rss}")
    check(last.cpu_percent is not None and last.ram_percent is not None, "CPU/RAM metrics real")
    check(any(s.gpu_util is not None for s in samples), "GPU metric present when active", f"gpu={last.gpu_util} vram={last.vram_used}/{last.vram_total}")
    check(any(s.server_rss for s in samples), "server RSS sampled", str(last.server_rss))
    ctx.flush_metrics()
    window.navigate("performance")
    pump(app, 0.8)
    perf = window.pages["performance"]
    window.grab().save(str(out / "08-performance.png"))
    sess = ctx.metrics.list_sessions(5)
    check(any(s["session_id"] == ctx.metric_session_id for s in sess), "metrics session listed", f"sessions={len(sess)} samples={sess[0]['samples'] if sess else 0}")
    rows = ctx.metrics.fetch_session(ctx.metric_session_id)
    check(len(rows) >= 3, "metrics samples persisted to SQLite", f"rows={len(rows)}")

    # ---- 6. Overview + theme style already applied --------------------------------
    window.navigate("overview")
    pump(app, 0.5)
    window.grab().save(str(out / "09-overview-running.png"))

    # ---- 7. settings change + shutdown -------------------------------------------
    ok, err = ctx.update_settings(
        lambda s: (
            setattr(s.chat, "default_system_prompt", "You are a terse test assistant. Answer briefly."),
            setattr(s.general.appearance, "accent", "teal"),
        )
    )
    check(ok, "settings update accepted", err)
    pump(app, 0.4)
    window.grab().save(str(out / "10-overview-teal.png"))

    window.quit_app()
    pump(app, 1.0)
    check(ctx.server.state in ("stopped", "error"), "server stopped on exit", ctx.server.state)

    # ---- 8. fresh context re-reads persisted state --------------------------------
    store2, ctx2, db2, _secrets2 = create_context(app, sync_autostart_registry=False)
    holder["ctx"] = ctx2
    pump(app, 0.3)
    check(store2.settings.chat.default_system_prompt == "You are a terse test assistant. Answer briefly.", "settings persisted across restart (chat prompt)")
    check(store2.settings.general.appearance.accent == "teal", "settings persisted across restart (accent)", store2.settings.general.appearance.accent)
    convs = ctx2.conversations.list()
    check(len(convs) == 1 and convs[0].id == conv_id, "conversation persisted across restart", f"count={len(convs)}")
    if convs:
        reread = ctx2.conversations.messages(convs[0].id)
        check(len(reread) == 4 and reread[0].role == "user" and reread[-1].role == "assistant", "messages persisted across restart", f"count={len(reread)}")
    sessions2 = ctx2.metrics.list_sessions(5)
    check(len(sessions2) >= 1, "metrics session persisted across restart", f"sessions={len(sessions2)}")
    preset_names = [p.name for p in ctx2.presets_repo.list()]
    check({"Balanced", "Creative", "Precise", "Coding", "Step-by-step"} <= set(preset_names), "built-in presets present", ", ".join(preset_names))
    ctx2.shutdown()
    pump(app, 0.5)

    report = "\n".join(lines + ["", f"RESULT: {'PASS' if not failures else 'FAIL'}"] + [f"  failed: {f}" for f in failures])
    (out / "integration-report.txt").write_text(report, encoding="utf-8")
    print("RESULT:", "PASS" if not failures else "FAIL")
    for f in failures:
        print("  failed:", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(4)
