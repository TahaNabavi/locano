"""Developer end-to-end check: scan library, start real llama-server, stream a reply, stop.

Run with:  .venv\\Scripts\\python.exe tools\\e2e_backend_check.py
Uses an isolated data directory so it never touches the user's real profile.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TEMP_HOME = tempfile.mkdtemp(prefix="las-e2e-")
os.environ["LOCAL_AI_STUDIO_HOME"] = TEMP_HOME

from PySide6.QtCore import QCoreApplication  # noqa: E402

from local_ai_studio.backends.base import RuntimeConfig  # noqa: E402
from local_ai_studio.backends.llama_cpp import LlamaCppBackend  # noqa: E402
from local_ai_studio.data.database import Database  # noqa: E402
from local_ai_studio.data.repositories import (  # noqa: E402
    ConversationRepo, ModelFileRepo, PresetRepo, UsageRepo,
)
from local_ai_studio.data.types import GenerationParams  # noqa: E402
from local_ai_studio.inference.runner import StreamRunner, build_messages  # noqa: E402
from local_ai_studio.services.models import ModelLibraryService  # noqa: E402
from local_ai_studio.services.server import ServerManager  # noqa: E402
from local_ai_studio.services.system import SystemSampler  # noqa: E402


def main() -> int:
    app = QCoreApplication(sys.argv)
    db = Database(Path(TEMP_HOME) / "studio.db")
    library = ModelLibraryService(ModelFileRepo(db), UsageRepo(db))
    snapshot = library.scan([r"C:\AI\models"])
    print(f"[library] models={len(snapshot.models)} parsed={snapshot.parsed_count} cached={snapshot.cached_count} "
          f"missing={len(snapshot.missing)} missing_dirs={snapshot.missing_dirs} t={snapshot.duration_s:.2f}s")
    if not snapshot.models:
        print("NO MODELS FOUND")
        return 1
    entry = snapshot.models[0]
    print(f"[model] {entry.name} size={entry.size_text} arch={entry.arch_label} quant={entry.quant} "
          f"ctx={entry.context_text} params={entry.params_label} valid={entry.valid} key={entry.parse_error or '-'}")
    rec = library.recommend(entry, default_context=8192, default_gpu_layers=99, free_vram=5_900_000_000, vram_total=6_442_450_688)
    print(f"[recommend] ctx={rec.context_size} ngl={rec.gpu_layers} est={rec.estimated_vram.total_bytes/1e9:.2f}GB fits={rec.fits_vram} warnings={rec.warnings}")

    sampler = SystemSampler(monitor_gpu=True)
    info = sampler.initialize()
    time.sleep(0.6)
    sample = sampler.sample()
    print(f"[system] gpu_available={info.available} name={info.name!r} driver={info.driver} backend={info.backend} reason={info.reason!r}")
    print(f"[system] cpu={sample.cpu_percent:.1f}% ram={sample.ram_percent:.1f}% gpu_util={sample.gpu_util} temp={sample.gpu_temp} "
          f"vram={(sample.vram_used or 0)/1e9:.2f}/{(sample.vram_total or 0)/1e9:.2f}GB")

    backend = LlamaCppBackend()
    caps = backend.probe(r"C:\AI\llama.cpp\llama-server.exe")
    print(f"[backend] ok={caps.ok} version={caps.version} flags={len(caps.flags)}")

    server = ServerManager(backend)
    states: list[str] = []
    errors: list[tuple[str, str]] = []
    server.state_changed.connect(lambda s: states.append(s))
    server.failed.connect(lambda a, b: errors.append((a, b)))
    logs: list[dict] = []
    server.log_added.connect(lambda e: logs.append(e))
    runtime = RuntimeConfig(
        model_path=entry.path, model_name=entry.display_name,
        host="127.0.0.1", port=18080, context_size=4096, gpu_layers=99,
        threads=0, parallel=1, startup_timeout_s=120,
    )
    server.start(runtime, caps)
    deadline = time.time() + 100
    while time.time() < deadline and server.state in ("starting", "running"):
        if server.state == "running":
            break
        time.sleep(0.25)
    facts = server.facts
    print(f"[server] state={facts.state} pid={facts.pid} health={facts.health_ok} gpu_backend={facts.gpu_backend!r} "
          f"gpu_device={facts.gpu_device!r} gpu_layers={facts.gpu_layers}/{facts.gpu_total_layers} confirmed={facts.gpu_confirmed} "
          f"server_model_id={facts.server_model_id!r} n_ctx={facts.server_n_ctx} slots={facts.server_slots} errors={errors}")
    if facts.state != "running":
        for item in logs[-25:]:
            print("   LOG", item["level"], item["text"][:200])
        return 2
    print(f"[server] log warnings={server.log_counts()[0]} errors={server.log_counts()[1]}")

    # Stream a real chat completion
    params = GenerationParams(temperature=0.3, top_p=0.9, top_k=20, min_p=0.0, repeat_penalty=1.05, max_tokens=120)
    messages = build_messages(
        "You are a helpful, concise assistant. Reply in one short sentence.",
        [{"role": "user", "content": "In one sentence, what is a GGUF file?"}],
    )
    events: list[str] = []
    results: list = []
    done = threading.Event()

    def on_event(ev):
        events.append(ev.type)
        if ev.type == "delta":
            print(ev.text, end="", flush=True)

    def on_finished(result):
        results.append(result)
        done.set()

    runner = StreamRunner(facts.api_base, mode="chat", model=facts.server_model_id or entry.display_name,
                          params=params, messages=messages, kind="e2e")
    runner.event.connect(on_event)
    runner.finished.connect(on_finished)
    started = time.perf_counter()
    runner.start()
    deadline = time.time() + 120
    while time.time() < deadline and not results:
        app.processEvents()
        time.sleep(0.02)
    if not results:
        print("\n[chat] TIMEOUT waiting for completion")
        runner.stop()
        return 3
    print()
    res = results[0]
    print(f"[chat] ok={res.ok} cancelled={res.cancelled} finish={res.finish_reason} chars={len(res.text)} "
          f"prompt_tokens={res.prompt_tokens} completion_tokens={res.completion_tokens} estimated={res.tokens_estimated} "
          f"ttft={res.ttft_s:.3f}s duration={res.duration_s:.3f}s tps={res.tps:.2f} prompt_tps={res.prompt_tps}")
    print(f"[chat] error={res.error!r} timings_keys={sorted(res.timings.keys())[:12]} wall={time.perf_counter()-started:.2f}s")
    print(f"[chat] delta_chunks={events.count('delta')} finish_reason_from_result={res.finish_reason!r}")
    print(f"[chat] response_json keys={list(res.response_json().keys())}")

    # Persist a conversation to prove the repo path works
    convs = ConversationRepo(db)
    conv = convs.create(model=entry.display_name, system_prompt="test", preset_id="precise", params=params)
    convs.add_message(conv.id, "user", messages[-1]["content"])
    saved = convs.add_message(conv.id, "assistant", res.text, model=entry.display_name, stats=res.stats_dict())
    loaded = convs.messages(conv.id)
    print(f"[db] conversation title={convs.get(conv.id).title!r} messages={len(loaded)} stats_tps={saved.stats.get('tps')}")

    server.stop()
    deadline = time.time() + 10
    while time.time() < deadline and server.state not in ("stopped", "error"):
        time.sleep(0.1)
    print(f"[server] after stop state={server.state} pid={server.facts.pid} states={states}")
    print(f"[presets] {[p.name for p in PresetRepo(db).list()]}")
    db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
