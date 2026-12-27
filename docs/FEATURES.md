# Features

- **HUD-style interface** — Graphite (`dark`) and Obsidian (`midnight`) near-black
  surfaces with an electric cyan default accent (plus teal, blue, amber and rose),
  hairline panels, compact technical telemetry, a status-chip top bar, a collapsible
  grouped sidebar and responsive layouts down to 1280×720 (minimum window 960×640).
  A splash screen tracks the real startup stages and the main window opens only when it
  is built.
- **Overview** — live view of the loaded model, backend version, server state, GPU
  utilisation, VRAM, RAM, CPU, inference activity, recent conversations, recently used
  models and quick actions.
- **Runtime** — run several local model instances side by side with per-instance
  processes, reserved ports, health checks, bounded log buffers and saved configuration.
  Resource intelligence adds machine-wide and per-process telemetry, alert thresholds,
  budgets, admission scheduling (accepted / warning / queued / rejected), priority
  ordering, retries, idle unload with an active-request guard, and GGUF-metadata memory
  estimates with pre-launch reports.
- **Models** — recursive GGUF scan of your chosen folders, metadata read from the file
  itself (architecture, parameter count, context length, quantisation, GGUF version and
  more), search/filter/sort, duplicate and missing-file detection, file validation, and
  recommended runtime settings derived from the model and detected VRAM.
- **Downloads** — Hugging Face search and repository browsing (internet required), or
  paste a repository ID/URL. Filter `.gguf` files, choose a download folder and confirm
  before anything is downloaded. Downloads show progress, speed and ETA, support pause,
  resume, cancel and retry, resume across app restarts with HTTP Range, verify file size
  and SHA-256 when the repository publishes it, and add the finished file to the
  library. An optional Hugging Face access token for gated/private repositories is
  stored encrypted with Windows DPAPI.
- **Chat** — persistent conversations with a history sidebar (create, search, rename,
  delete), model selector, streaming Markdown responses with syntax-highlighted code
  and per-block copy buttons, per-conversation system prompt and sampling parameters,
  regenerate, edit & resend, stop, clear, and export to Markdown or JSON. Responses
  from reasoning-capable models show an optional Reasoning block.
- **Playground** — raw completion (`/v1/completions`) and chat completion
  (`/v1/chat/completions`) modes with timing metrics (TTFT, total duration, tokens/s,
  prompt/completion tokens, finish reason), exact request/response JSON inspection,
  side-by-side parameter comparison and an in-memory request history for the current
  session.
- **Server** — start, stop, restart, health-check and monitor `llama-server.exe`; live
  startup and runtime logs with text/level filters, copy-ready endpoint URL, and curl,
  Python and JavaScript examples generated from the configured endpoint.
- **Performance** — CPU, RAM, GPU utilisation/temperature, VRAM, server process RSS and
  generation speed charts with a configurable window, pause/resume, CSV export, and
  persisted session history (the newest 10 sessions are kept).
- **Settings** — General, Model folders, Inference, Chat, Performance and Advanced
  sections with validation and persistence.
- **System tray** — minimize or close to tray, live status badge, open, new chat,
  start/stop server and exit. Optional launch at Windows startup.
- **Neural Studio (under development)** — inspect GGUF architecture from real model
  bytes: component tree, 3D neural graph, live inference metrics, token inspector,
  attention/activation panel placeholders, static MoE structure and optional real
  tensor events through the Locano Probe. Capability probing shows skeleton tiles until
  the backend result settles. Panels that the standard llama.cpp API does not expose
  are reported honestly as unavailable.
- **Built-in presets** — Balanced, Creative, Precise, Coding and Step-by-step, plus
  custom presets with their own sampling parameters.
