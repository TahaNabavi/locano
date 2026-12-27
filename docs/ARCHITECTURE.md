# Architecture

This document describes the application architecture, design principles, repository
layout and technology stack.

```text
run.py / local_ai_studio/__main__.py
└── app.py                  entry point, CLI, first-run wizard, smoke-test runner
    ├── paths.py            data/cache/log locations, portable mode, path safety
    ├── controller.py       AppContext: services, settings application, model lifecycle
    ├── workers.py          Qt thread-pool helpers (results delivered via signals)
    ├── config/             Pydantic settings models + atomic JSON store
    ├── data/               SQLite database, repositories, DPAPI secret store, types
    ├── gguf/               GGUF header reader (metadata only from file bytes)
    ├── backends/           abstract backend adapter + llama.cpp implementation
    ├── services/           model scan/dedupe/recommend, downloads, Hugging Face,
    │                       server process manager, system metrics/GPU, autostart
    ├── inference/          HTTP client, request payload builder, SSE streaming runner
    ├── core/               typed errors, rotating JSON-lines logging with redaction
    └── ui/                 theme tokens/SVG icons, widgets, charts, dialogs, markdown,
                            main window, first-run wizard, pages/*
```

## Key design points

- **The UI thread never blocks.** Library scans, backend probing, model loading,
  health checks, Hugging Face calls, metrics sampling and downloads run on worker
  threads or the Qt thread pool; results return through Qt signals.
- **Single `AppContext`.** One object owns settings, database, repositories,
  `ServerManager`, `DownloadManager`, `SystemMonitor`, the inference tracker and model
  state. Pages subscribe to its signals instead of talking to services directly.
- **Backend abstraction.** `backends/base.py` defines the adapter interface
  (`discover_executable`, `validate_executable`, `probe`, argument construction, log
  parsing). Only the llama.cpp adapter is implemented. The installed `llama-server`
  is probed with `--version` and `--help`, and only flags the build actually supports
  are passed.
- **Server lifecycle.** Startup validates settings and port availability, spawns the
  process hidden, waits for `/health`, inspects startup output for errors and
  GPU-offload evidence, monitors the running process and health, and terminates
  gracefully before forcing termination.
- **Local storage.** Settings live in an atomically written `settings.json`; chats,
  messages, presets, model index, downloads, usage and metric sessions live in SQLite
  in WAL mode (`studio.db`); the Hugging Face token lives in a DPAPI-encrypted
  `secrets.dat`.
- **Design system.** Dark cyber-minimalist HUD: Graphite (`dark`: `#0B0D12` background,
  `#10131B` sidebar, `#141923` surfaces) and Obsidian (`midnight`) near-black themes,
  electric cyan default accent (`#22D3EE`, with teal, blue, amber and rose choices and
  `#39C98A` success), hairline borders, corner registration marks, uppercase
  micro-labels and controlled 5 px / 3 px radii. SVG stroke icons are rendered at 2×
  density through `QSvgRenderer`; Qt stylesheets are generated from theme tokens, with
  shared shimmer/spinner/loading-bar primitives for asynchronous work.

## Repository layout

```text
local_ai_studio/   application package (services, UI, storage, backends)
tests/             pytest suite (435 tests) with isolated temp data directories
tools/             developer scripts (icon generator, checks, diagnostics)
packaging/         PyInstaller spec, Inno Setup script, version resource, package README, build.ps1
scripts/build/     CI/build/release scripts (build, validation, checksums, release notes)
assets/            application icons, banner and branding assets
docs/              CI/CD guide, release preparation, documentation images
.github/           CI/build/release workflows, issue templates and pull-request template
```

## Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11+ (3.12 recommended; verified with 3.12.10) |
| Desktop UI | PySide6 6.12.1 (Qt 6 Widgets, Fusion style, Qt stylesheets) |
| Inference backend | [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (user-supplied) |
| HTTP client | httpx 0.29.0 |
| Settings validation | Pydantic 2.14.4 |
| Persistence | SQLite 3 (WAL mode, schema version 1) + JSON settings file |
| Secret storage | Windows Data Protection API (DPAPI, current-user scope) |
| GGUF parsing | Custom reader in `local_ai_studio/gguf/reader.py` (no third-party dependency) |
| System telemetry | psutil 7.2.2; nvidia-ml-py 13.620.70 (NVML) with an `nvidia-smi` fallback |
| Markdown & highlighting | markdown-it-py 4.4.0, Pygments 2.21.0 |
| Packaging | PyInstaller 6.22.3 (onedir, windowed) for the Portable ZIP; Inno Setup 6 for the Installer EXE; GitHub Actions CI/CD |
| Tests | pytest 9.2.0 |

Runtime dependencies are pinned in [`requirements.txt`](../requirements.txt); development,
test and packaging dependencies are in [`requirements-dev.txt`](../requirements-dev.txt)
and mirrored in [`pyproject.toml`](../pyproject.toml).
