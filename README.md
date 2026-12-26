<div align="center">
  <img src="assets/branding/logo.png" alt="Locano logo" width="112" />
  <h1>Locano</h1>
  <p><strong>Your Local AI Manager</strong></p>
  <p>A modern desktop application for managing, running, and interacting with local AI models.</p>
  <p>Windows 10/11 x64 · Python 3.11+ · Version 1.2.0 · MIT License</p>
</div>

![Locano — Your Local AI Manager](docs/images/banner.webp)

> **Naming note (v1.2.0)**
> Locano is the project name; the Windows application is **Locano AI Studio**. The
> window title, sidebar, tray menu, setup wizard and CLI output (`Locano AI Studio
> 1.2.0`) use that name, and the packaged executable is `LocanoAIStudio.exe` in
> `dist\LocanoAIStudio\`. Some internal identifiers keep the original working name for
> compatibility: the Python package is `local_ai_studio`, the default data directory is
> `%APPDATA%\LocalAIStudio`, and environment variables are prefixed `LOCAL_AI_STUDIO_`.
> Those internal names are used throughout this document where they refer to packages,
> paths, commands or environment variables.

## Table of contents

- [Introduction](#introduction)
- [Main features](#main-features)
- [Screenshots](#screenshots)
- [Architecture overview](#architecture-overview)
- [Technology stack](#technology-stack)
- [System requirements](#system-requirements)
- [Installation](#installation)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Privacy and local-first architecture](#privacy-and-local-first-architecture)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Limitations and notes](#limitations-and-notes)
- [Testing and verification](#testing-and-verification)
- [Contributing](#contributing)
- [License](#license)

## Introduction

Locano AI Studio is a local-first Windows desktop application for discovering,
downloading, running and chatting with GGUF language models through
[llama.cpp](https://github.com/ggml-org/llama.cpp). It is a PySide6 (Qt 6) application
with a dark, technical HUD-style interface backed by real process management, real
GPU/RAM telemetry and SQLite persistence. A startup splash reports the real
initialization stages, and pages show skeletons or inline loading bars only while
genuinely asynchronous work is in flight.

Everything the application manages stays on your computer: models, conversations,
settings, logs and performance samples. There is no telemetry, no analytics and no
automatic update check. Hardware readings that cannot be collected are shown as
unavailable rather than estimated, and model metadata is read from the GGUF file
header instead of being guessed.

## Main features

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

## Screenshots

The screenshots below were captured from the real v1.2.0 application at 1400×900 on
Windows 11 with its built-in `--smoke-test` capture (isolated data directory, real
`llama-server` detection, and one Qwen2.5-1.5B-Instruct Q4_K_M model in `C:\AI\models`).
The Neural Studio image was captured from the same build after its backend capability
probe settled. Provenance and capture instructions are documented in
[`docs/images/README.md`](docs/images/README.md).

| Overview | Models |
| --- | --- |
| ![Overview page](docs/images/screenshot-overview.png) | ![Models page](docs/images/screenshot-models.png) |
| **Chat** | **Playground** |
| ![Chat page](docs/images/screenshot-chat.png) | ![Playground page](docs/images/screenshot-playground.png) |
| **Server** | **Runtime** |
| ![Server page](docs/images/screenshot-server.png) | ![Runtime page](docs/images/screenshot-runtime.png) |
| **Performance** | **Neural Studio (under development)** |
| ![Performance page](docs/images/screenshot-performance.png) | ![Neural Studio page](docs/images/screenshot-neural.png) |

Startup splash shown while the real initialization stages run:

<img src="docs/images/screenshot-splash.png" alt="Startup splash" width="620" />

The banner at the top of this page is the official Locano brand artwork. It is a
branding preview; the screenshots in the table are the actual application UI.

## Architecture overview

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

Key design points:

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

### Repository layout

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

Runtime dependencies are pinned in [`requirements.txt`](requirements.txt); development,
test and packaging dependencies are in [`requirements-dev.txt`](requirements-dev.txt)
and mirrored in [`pyproject.toml`](pyproject.toml).

## System requirements

| Component | Requirement |
| --- | --- |
| Operating system | Windows 10 or Windows 11 x64. The UI is tuned for Windows 11 and only Windows is tested; see [Limitations and notes](#limitations-and-notes). |
| Python (source install) | Python 3.11 or newer; 3.12 recommended (verified on 3.12.10). |
| Backend | `llama-server.exe` from a CPU or CUDA build of llama.cpp. Its folder should contain the DLLs it needs. |
| GPU (optional) | NVIDIA GPU with driver support for NVML or `nvidia-smi` for GPU utilisation, temperature and VRAM readings. CPU-only inference works; unsupported or missing sensors are shown as unavailable. |
| Model | Any supported GGUF file, single-file or split shards. Example used during verification: Qwen2.5-1.5B-Instruct Q4_K_M. |
| Internet | Required only for Hugging Face search, file browsing and model downloads. Everything else works offline. |

The Python dependencies in `requirements.txt` include PySide6, which is a large
download; the model files themselves are not included in this repository.

## Project status

Locano AI Studio v1.2.0 is feature-complete for local model management, runtime
orchestration, download, chat, playback and server management on Windows x64. The core
application and its packaged build have been verified on a real Windows 11 desktop.

The optional **Locano Probe** (a native GGML proxy DLL for real-time tensor capture)
is verified against a compatible llama.cpp runtime and distributed separately through
GitHub Releases — see [Optional Locano Probe installation](#optional-locano-probe-installation).

**Neural Studio** (model architecture inspection and live-inference visualization)
is under active development. The GGUF architecture, component tree, 3D graph, live
inference metrics, token inspector and real tensor events work, but several panels
— attention matrices, hidden activations and live MoE routing — are not exposed by
llama.cpp's standard HTTP API and are intentionally reported as unavailable. See
[Neural Studio development status](#neural-studio-development-status).

### Verified capabilities (real Windows desktop)

- Native DLL proxy loading, original GGML DLL forwarding, named-pipe IPC, Hello/HelloAck
  handshake, probe diagnostics, process-identity verification
- CPU and CUDA tensor capture, capture enabled/disabled, payload validation,
  rate limiting, queue overflow handling, bounded UI event history
- Event delivery from Python to Qt and Neural Studio, capture counters and status
  reporting, server restart and reconnection, settings persistence, asynchronous
  capture controls

### Limitations

- Some Neural Studio visualizations are incomplete. Architecture Explorer and the
  3D architecture visualization are not yet production-ready.
- Attention matrices are not guaranteed to be available through the standard
  llama.cpp inference path.
- MoE routing requires an actual MoE model and supported runtime instrumentation.
- Captured tensor payloads may be partial because of configured size limits.
- Current verified GPU support is Windows x64 with a compatible llama.cpp runtime.

## Installation

### Option A — run from source (recommended for development)

PowerShell, from any folder:

```powershell
git clone https://github.com/TahaNabavi/locano.git
cd locano

python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Either launcher works:
.venv\Scripts\python.exe run.py
# or
.venv\Scripts\python.exe -m local_ai_studio
```

If `python` is not on your `PATH`, use `py -3.12 -m venv .venv` instead of the first
command.

### Option B — prebuilt Windows packages (GitHub Releases)

No prebuilt binaries are committed to this repository. When a release is published from
a version tag, the GitHub Release contains validated Windows x64 packages and checksums:

| File | Description |
| --- | --- |
| `Locano-1.2.0-Windows-x64-Portable.zip` | Standalone portable package: extract the whole archive to a writable folder and run `LocanoAIStudio.exe`. Keep the `_internal` folder beside the executable. |
| `Locano-1.2.0-Windows-x64-Installer.exe` | Per-user Inno Setup installer with Start Menu shortcuts, optional desktop shortcut, standard uninstaller and the same application files. |
| `SHA256SUMS.txt` | SHA-256 checksums for every release package. Verify downloads before running. |
| `ARTIFACTS.md` | Artifact manifest: files, types, sizes, SHA-256 hashes and package details. |

Packages are unsigned, so Windows SmartScreen may warn about an unknown publisher. No
GitHub Release exists at the time this repository snapshot was prepared; if none is
available yet, build locally (below) or run from source.

Neither package bundles `llama.cpp`, `llama-server.exe`, CUDA libraries or GGUF models.
The same Locano package works with a CPU or CUDA build of llama.cpp selected in
**Settings → Inference**; an NVIDIA GPU alone does not enable CUDA inference. See
[`docs/CI_CD.md`](docs/CI_CD.md) for CPU vs CUDA details, package contents, CI and the
release procedure.

#### Building the packages yourself

Prerequisites: Windows 10/11 x64, Python 3.11+ (3.12 recommended) with
`requirements-dev.txt` installed, and Inno Setup 6 (`ISCC.exe`) for the installer
variant.

```powershell
# Full portable build: tests -> PyInstaller -> packaged smoke test -> Portable ZIP + validation
powershell -ExecutionPolicy Bypass -File packaging\build.ps1

# Build and validate both Portable ZIP and Installer EXE (requires Inno Setup 6)
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Variant both

# Faster variants for iteration
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipTests
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipSmoke
```

`packaging\build.ps1` is a PowerShell 5.1-compatible wrapper around
`scripts\build\build_windows.py` and `scripts\build\validate_artifacts.py`. The flow:

1. validates version metadata and the packaging configuration;
2. runs the full pytest suite (unless `-SkipTests`);
3. generates `assets\icon.ico` and `assets\icon.png` via `tools\make_icon.py` only if
   they are missing;
4. runs PyInstaller with `packaging\local_ai_studio.spec` (windowed, onedir, icon +
   `packaging\version_info.txt`, certifi CA store, unused Qt modules excluded);
5. runs the packaged executable with `--smoke-test --smoke-out <dir>` against a fresh
   temporary data folder and checks `smoke-report.txt` for `RESULT: PASS`;
6. stages the package (adds `LICENSE` and package `README.txt`), writes the Portable ZIP
   or compiles the Inno Setup installer, and validates each artifact — including full ZIP
   extraction and extracted smoke test for the portable package, and silent install,
   installed-app smoke test and silent uninstall for the installer;
7. writes diagnostics to `build\diagnostics\` and finished packages to `release\`.

Set `LOCAL_AI_STUDIO_CONSOLE_BUILD=1` before invoking PyInstaller directly to produce a
console build for debugging. Build scripts require `requirements-dev.txt`. GitHub
Actions runs the same scripts to validate pull requests and to build and publish both
variants when a `v*` tag is pushed; see [`docs/CI_CD.md`](docs/CI_CD.md) for the full
pipeline and release steps.

> If `assets\icon.ico` is missing and `tools\make_icon.py` regenerates it, the generated
> icon uses the script's older orbit-ring artwork. The repository ships the current
> Locano mark in `assets\icon.ico` / `assets\icon.png`; keep those files unless you
> intend to replace the branding.

#### Portable mode

- Create an empty file named `portable.flag` next to `LocanoAIStudio.exe`; the app then
  stores everything in `<exe folder>\data`.
- Or set `LOCAL_AI_STUDIO_PORTABLE=<folder>` to use `<folder>\data` explicitly.

`LOCAL_AI_STUDIO_HOME` takes precedence over portable mode when both are set.

## Optional Locano Probe installation

The Locano Probe is an optional native DLL that sits between `llama-server` and the
original `ggml-base.dll` to capture real GGML tensor payloads during inference. It is
**not required** to run Locano — chat, playback, server management and model discovery
all work without it. You only need it if you want to inspect runtime tensor events in
Neural Studio.

The Probe is distributed as a compiled Windows x64 package from GitHub Releases, so you
do not need to compile C++ yourself:

| Asset | Description |
| --- | --- |
| `Locano-Probe-Windows-x64.zip` | User package: the proxy DLL (named `ggml-base.dll`), build manifest, SHA-256 checksums and installation instructions. |
| `Locano-Probe-SHA256.txt` | SHA-256 checksums for the package. Verify before installing. |
| `locano_probe.pdb` (optional) | Debugging symbols for the proxy DLL. |

### Installing the Probe

1. Download `Locano-Probe-Windows-x64.zip` and `Locano-Probe-SHA256.txt` from the
   [GitHub Releases](#release-download-links) page and verify the checksum.
2. Extract the zip. Inside you will find `ggml-base.dll` (the Locano proxy), plus
   `manifest.json`, `SHA256SUMS.txt` and `INSTALL.md`.
3. Make an isolated copy of your llama.cpp runtime folder (the folder containing
   `llama-server.exe` and `ggml-base.dll`). Never modify your only copy.
4. In the copy, rename the original `ggml-base.dll` to `ggml-base-orig.dll`.
5. Copy the downloaded `ggml-base.dll` (the Locano proxy) into the same folder.
6. In Locano **Settings → Inference**, point the server executable at the isolated
   copy's `llama-server.exe`.
7. Start the server, open **Neural Studio**, enable **Capture tensors**, then run
   inference. Real tensor events appear in the **Tensor Events** tab.

To stop capturing, disable the toggle in Neural Studio. To restore the original
runtime, delete the proxy `ggml-base.dll`, rename `ggml-base-orig.dll` back to
`ggml-base.dll`, and point Locano back at your original runtime folder.

The probe is a binary proxy tied to a specific GGML export/ABI set. Use a supported
llama.cpp build; if the runtime is incompatible, restore the original DLL and use a
supported build. Full steps, rollback and compatibility notes are in
[`docs/PROBE_INSTALLATION.md`](docs/PROBE_INSTALLATION.md) and the DLL tutorial in
[`docs/DLL_INSTALLATION.md`](docs/DLL_INSTALLATION.md).

> Capture is disabled by default. Nothing is captured unless you explicitly enable it
> in Neural Studio, and captured payloads may be partial because of the configured
> size limit.

## Getting started

On launch a frameless startup splash lists the real initialization stages — settings and
workspace profile, local history database, credential store, interface theme, hardware
monitor, inference backend probe and workspace pages — and closes as soon as the main
window has been built. The first launch then opens the **Setup wizard** with four steps:

1. **Welcome** — what the app does and where data is stored.
2. **Backend** — detects `llama-server.exe` automatically. If none is found, the
   wizard explains how to install llama.cpp (download a release from the llama.cpp
   GitHub releases page or build it, then select `llama-server.exe`). You can also
   finish setup and configure it later in **Settings → Inference**.
3. **Model folders** — add one or more folders containing `.gguf` files and optionally
   choose the download folder.
4. **Finish** — optionally start the library scan.

### Backend discovery

`llama-server.exe` is discovered automatically in this order on Windows:

1. `%LOCAL_AI_STUDIO_LLAMA_SERVER%` (if set)
2. `C:\AI\llama.cpp\llama-server.exe`
3. `C:\llama.cpp\llama-server.exe`
4. `C:\Program Files\llama.cpp\llama-server.exe`
5. Anything named `llama-server.exe` on `PATH`

You can always override the path in **Settings → Inference**. The backend is probed for
its real `--version` output and supported `--help` flags; the app only passes flags the
installed build actually supports. Results are cached in
`cache\backend_capabilities.json` and re-probed when the executable or validation
changes.

### Your first model

1. Put `.gguf` files in a folder configured under **Models → Folders**, or open
   **Models → Download models**, search Hugging Face (or paste a repository URL/ID),
   pick a GGUF file and confirm the download.
2. Select the model in the library and choose **Load model**. Locano starts
   `llama-server.exe` on `http://127.0.0.1:8080` (configurable), waits for the health
   endpoint and shows the live state on the **Server** page.
3. Open **Chat** or **Playground** to send prompts. **Chat** keeps conversations in
   SQLite when *persist conversations* is enabled; **Playground** is for ad-hoc runs
   with request/response inspection.

### Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+1` … `Ctrl+6` | Overview, Models, Chat, Playground, Server, Performance |
| `Ctrl+,` | Settings |
| `Ctrl+N` | New chat |

In the chat composer, **Enter** sends and **Shift+Enter** inserts a new line.

### Command-line options

```text
python -m local_ai_studio --version
python -m local_ai_studio --minimized        # start hidden in the tray
python -m local_ai_studio --smoke-test --smoke-out <dir>
```

`--smoke-test` opens the real window, probes the backend, scans the library if
configured, renders every page, checks the settings categories, the downloads tab,
theme switching and the new-chat signal, writes `smoke-report.txt` (and page
screenshots when `--smoke-out` is given), and exits `0` only if no errors occurred. It
does not apply startup-registry changes or persist theme changes. On a headless runner
set `QT_QPA_PLATFORM=offscreen`; on Windows also set `QT_QPA_FONTDIR=C:\Windows\Fonts`
for accurate glyphs. `--smoke-test` and `--smoke-out` are hidden testing options.

## Configuration

Settings are edited in the app and saved automatically to `settings.json` in the active
data directory. Values are validated with Pydantic before saving; invalid values are
rejected with an explanation and the previous value is kept. On load, invalid fields
fall back to their defaults individually instead of preventing startup.

### Settings sections

| Section | Contents |
| --- | --- |
| General | Appearance (theme Graphite (`dark`) / Obsidian (`midnight`), accent colour Cyan default / Teal / Blue / Amber / Rose, interface scale 80–150%), startup & window (launch at Windows sign-in, start minimized, minimize to tray, close to tray, keep `llama-server` running after quitting, page shown at launch), optional Hugging Face access token (saved/not saved indicator; encrypted with DPAPI) |
| Model folders | Library folders (add/remove; removing never deletes files), download folder, scan model folders when app starts, rescan now |
| Inference | Backend (llama.cpp), `llama-server.exe` path + validation, host/bind address, port, startup timeout, context size, GPU layers, CPU threads, parallel slots, batch size, micro-batch (ubatch) size, flash attention, extra arguments |
| Chat | Default system prompt, default preset, Markdown rendering, streaming replies, save conversations on this computer |
| Performance | Refresh interval (0.5–5.0 s), default chart window (60–1800 s), in-memory history (5–120 min), monitor GPU metrics, saved sessions (newest 10 kept) |
| Advanced | Log level, local data locations with open-folder buttons, reset all settings (does not delete models, conversations, presets or logs) |

### Notable defaults

| Setting | Default |
| --- | --- |
| Theme / accent colour | `dark` (Graphite) / `cyan` (`#22D3EE`) |
| Host / bind address | `127.0.0.1` (loopback only) |
| Port | `8080` |
| Context size | `8192` tokens (allowed range 512–262144) |
| GPU layers | `99` (0 = CPU only) |
| CPU threads | `0` (let llama.cpp choose) |
| Parallel slots | `1` |
| Batch size / micro-batch size | `2048` / `512` |
| Flash attention | `auto` |
| Startup timeout | `180` seconds |
| Extra arguments | empty |
| Model folders | first existing of `C:\AI\models`, `~/.lmstudio/models`, `~/models` (at most two); otherwise `C:\AI\models` |
| Download folder | `%USERPROFILE%\LocalAIModels` |
| Auto-scan on startup | on |
| Default preset | Balanced |
| Markdown / streaming / persist conversations | on / on / on |
| Performance refresh interval | `1.0` s |
| Chart window / in-memory history | `300` s / `30` min |
| Monitor GPU metrics | on |
| Log level | `INFO` |

### Built-in presets

Presets seed sampling defaults for new chats and Playground runs. They are starting
points, **not** guarantees of output quality or reasoning ability.

| Preset | Intent | Temperature | Max tokens |
| --- | --- | --- | --- |
| Balanced | Everyday questions and drafting | 0.70 | 1024 |
| Creative | More sampling variety for brainstorming and stories | 0.95 | 1024 |
| Precise | Low temperature for short, focused, repeatable answers | 0.20 | 768 |
| Coding | Low temperature with a longer output budget for code | 0.20 | 2048 |
| Step-by-step | Moderate temperature and extra output room for worked explanations | 0.60 | 2048 |

You can duplicate presets into custom presets, edit or delete custom ones, and choose a
default preset. Each conversation and Playground run stores its own generation
parameters: temperature, top_p, top_k, min_p, repeat_penalty, max_tokens, seed and stop
sequences. Changing them changes the actual request sent to `llama-server`.

### Data locations

Default data directory: `%APPDATA%\LocalAIStudio` on Windows.

| Path | Purpose |
| --- | --- |
| `settings.json` | Validated application settings |
| `studio.db` | SQLite database: conversations, messages, presets, model index, downloads, usage and metric sessions (WAL mode) |
| `secrets.dat` | DPAPI-encrypted secrets (Hugging Face token) |
| `logs\app.log` | Rotating JSON-lines application log (2 MB × 3 backups) |
| `logs\startup-error.log` | Written only if the Qt runtime fails to load |
| `cache\backend_capabilities.json` | Cached backend probe results |
| `cache\ui_assets\` | Rendered theme assets |

### Environment variables

| Variable | Effect |
| --- | --- |
| `LOCAL_AI_STUDIO_HOME` | Override the entire data directory (tests, isolated profiles). Highest precedence. |
| `LOCAL_AI_STUDIO_PORTABLE` | Use `<value>\data` as the data directory (portable profiles). |
| `LOCAL_AI_STUDIO_LLAMA_SERVER` | Preferred `llama-server` executable during discovery. |
| `LOCAL_AI_STUDIO_CONSOLE_BUILD` | `1` builds a console executable for debugging with the PyInstaller spec. |
| `QT_QPA_PLATFORM=offscreen` | Headless Qt rendering for the smoke test on machines without a display. |
| `QT_QPA_FONTDIR=C:\Windows\Fonts` | Font folder for accurate glyphs in offscreen rendering. |

The environment variable names are historical identifiers from the package name and
are intentionally left unchanged in v1.2.0.

## Privacy and local-first architecture

- **Local-first.** Models, conversations, settings, logs and performance samples stay
  on this machine. There is no telemetry, analytics, crash reporting or automatic
  update check.
- **Explicit internet features.** Only these actions contact the network:
  Hugging Face model/repository search, file browsing and model downloads (these contact
  `huggingface.co` and the file CDN); your prompts are sent only to the server address
  you configure (default `127.0.0.1:8080`); and links or the local endpoint open in your
  browser when you ask for them. Nothing else makes network requests.
- **Loopback by default.** The inference host defaults to `127.0.0.1`. Binding to a
  non-loopback address requires confirmation and shows a warning, because
  `llama-server` has no built-in authentication: anyone who can reach the address can
  send prompts to your loaded model. Only expose it on trusted networks.
- **Encrypted secrets.** The optional Hugging Face token is encrypted with the Windows
  Data Protection API (DPAPI, current-user scope) and stored in `secrets.dat`. It is
  never written to settings, logs or the database, and the UI only reports whether a
  token is saved. A corrupt or unreadable secrets file fails closed (secrets are
  treated as missing) and the file is kept for inspection.
- **Log redaction.** Application logs are written as JSON lines with a rotating file
  handler; a redaction filter masks anything resembling a Bearer token, `hf_…` token or
  API key before it reaches disk or the console.
- **No arbitrary command execution.** Only the selected backend executable is launched,
  with arguments built from validated settings and probed flags. Extra arguments are
  split without a shell, must be a single line, are rejected if they contain newlines
  or NUL bytes, and may not repeat flags managed by Locano settings. Unsupported flags
  are rejected before launch.
- **Download safety.** Repository file paths are validated against path traversal,
  destinations must remain inside the chosen download folder, free disk space is
  checked, and the finished file is verified for size (and SHA-256 when the repository
  publishes LFS metadata) before being moved into place and added to the library.
- **Sanitised Markdown.** Raw HTML from models is escaped, unsafe link schemes are
  neutralised, and remote images are never fetched (shown as `[image: alt text]`).
  Display math is shown as an escaped, labelled “Math · source” block instead of being
  executed or typeset.
- **Local data is readable by your Windows account.** `studio.db`, `settings.json` and
  logs are not encrypted. Protect your Windows account and the data folder like any
  other local application data, and do not share logs or databases containing private
  conversations.

See [`SECURITY.md`](SECURITY.md) for reporting vulnerabilities and handling sensitive
information.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Backend unavailable / “File not found” | Install `llama-server.exe` from a llama.cpp release (CPU or CUDA build). Set the path in **Settings → Inference** or set `LOCAL_AI_STUDIO_LLAMA_SERVER`. Keep the DLLs that ship with llama.cpp in the same folder as the executable. Run `llama-server.exe --version` and `--help` in a terminal to confirm it works outside Locano. |
| “This executable does not look like llama-server” | Make sure you selected `llama-server.exe`, not `llama-cli.exe` or another tool. Validation requires the `--help` output to list core options such as `--model` and `--port`, and the executable must produce output for `--version` / `--help`. |
| Server does not start or times out | Check the **Server** page logs (startup stdout/stderr are captured there and the log path is shown on failure). Confirm the selected port is free, increase **Startup timeout**, and check that the model fits in RAM/VRAM. Try fewer GPU layers (`0` for CPU only) or a smaller context. |
| Port already in use | Change the port in **Settings → Inference**. Locano checks port availability before spawning the server and reports conflicts. |
| Model shows as invalid, unknown or missing | The GGUF header may be incomplete or a split shard may be missing. Use **Validate file** on the Models page, confirm all shards are in the folder, then rescan. Metadata that the file does not contain is shown as unknown rather than guessed. |
| GPU metrics show “Unavailable” | GPU monitoring requires an NVIDIA GPU with a working driver exposing NVML or `nvidia-smi`, and **Monitor GPU metrics** enabled in **Settings → Performance**. CPU-only machines, other GPU vendors and disabled monitoring report unavailable by design. |
| GPU offload “could not be confirmed” | Locano only reports offload when the `llama-server` log contains layer offload lines. Some builds do not log this; the server may still be using the GPU. Check the server log with a higher llama.cpp verbosity via extra arguments if needed. |
| Hugging Face repo returns 401/403 or is gated | Save a Hugging Face read token in **Settings → General → Hugging Face access token (optional)**, then retry. Public repositories work without a token. The token is never displayed again after saving. |
| Download fails or stops | Use **Retry** in the queue; paused or interrupted downloads continue with HTTP Range from the `.part` file. Check free disk space and your connection. Cancel deletes partial data. |
| App starts hidden or disappears when closed | Check the system tray. When **start minimized** or **close to tray** is enabled the window is hidden there; use the tray menu → **Open**. If no tray is available at startup, the window is shown instead of starting invisibly. |
| Settings look wrong or the app misbehaves after edits | Reset settings in **Settings → Advanced → Reset all settings** (models, conversations, presets and logs are not deleted). Settings load repairs invalid fields per field; warnings are written to the log. |
| App fails during startup | Read `%APPDATA%\LocalAIStudio\logs\app.log` (or `logs\startup-error.log` if Qt itself could not load). Set the log level to `DEBUG` in **Settings → Advanced** for more detail. Ensure the data folder is writable and has free space. |
| Smoke test text looks garbled on Windows | The `offscreen` Qt platform plugin can render glyphs incorrectly on Windows. Use a real display for screenshots, or set `QT_QPA_FONTDIR=C:\Windows\Fonts` when running headless. This affects the smoke-test capture, not normal use. |
| Data folder or environment variables still say “LocalAIStudio” | Expected: the Windows app is Locano AI Studio, but the package (`local_ai_studio`), default data folder (`%APPDATA%\LocalAIStudio`) and `LOCAL_AI_STUDIO_*` variables keep the original internal names for compatibility. See the naming note at the top. |

Where to get help: see [`SUPPORT.md`](SUPPORT.md). For security issues, follow
[`SECURITY.md`](SECURITY.md) instead of opening a public issue.

## Roadmap

The following items are possible future work, not commitments or shipped features.
Nothing in this list is available in v1.2.0 unless stated otherwise.

- **Internal identifier alignment** — update the remaining internal identifiers (the
  Python package `local_ai_studio`, environment variables prefixed `LOCAL_AI_STUDIO_` and
  the default data directory `%APPDATA%\LocalAIStudio`) to Locano, with a migration path
  for existing data.
- **Additional backends** — the `BackendAdapter` interface is designed so other local
  engines can be added; only llama.cpp ships today. Remote OpenAI-compatible endpoints
  would also need an endpoint-resolution layer that is not implemented yet.
- **Math rendering** — proper typesetting for LaTeX-style math in chat replies; today
  display math is shown as a labelled source block.
- **Cross-platform support** — non-Windows fallbacks exist in parts of the code, but the
  secret store, tray behaviour, startup registration and packaging target Windows and
  other platforms are untested.
- **Code signing** — Windows packages are unsigned; a code-signing certificate and
  SmartScreen reputation are not configured. CI/CD builds and tag-driven releases are
  automated with GitHub Actions (see [`docs/CI_CD.md`](docs/CI_CD.md)).

## Neural Studio development status

**Neural Studio is under development.** It is intentionally not presented as a
finished or production-ready feature set.

- **Verified:** GGUF architecture from real model bytes, component tree, 3D neural
  graph, live inference metrics (TTFT, tok/s), token inspector, static MoE structure
  from GGUF metadata, and real tensor events from the Locano Probe.
- **Incomplete / experimental:** Architecture Explorer and the 3D architecture
  visualization are not yet production-ready.
- **Not available through the standard llama.cpp HTTP path:** attention matrices,
  hidden activations and live MoE routing. These panels report "unsupported" honestly
  and stay ready for a future backend; no data is fabricated.
- **Model-dependent:** MoE routing requires an actual MoE model and supported runtime
  instrumentation.

Neural Studio remains usable — the capture toggle, Probe telemetry and all working
inspection features stay available. A visible "Under Development" badge appears next to
the Neural Studio entry in the sidebar, and a warning banner shows at the top of the
Neural Studio page.

## Documentation

| Document | Purpose |
| --- | --- |
| [`docs/INSTALLATION.md`](docs/INSTALLATION.md) | User-friendly installation guide for Locano AI Studio (Windows, no C++ knowledge assumed). |
| [`docs/PROBE_INSTALLATION.md`](docs/PROBE_INSTALLATION.md) | Ordinary-user guide to installing, verifying and rolling back the optional Locano Probe DLL. |
| [`docs/DLL_INSTALLATION.md`](docs/DLL_INSTALLATION.md) | Step-by-step DLL install tutorial (back up, rename, install as `ggml-base.dll`, verify, restore). |
| [`docs/NEURAL_STUDIO.md`](docs/NEURAL_STUDIO.md) | Neural Studio architecture, capability panels and limitations. |
| [`native/README.md`](native/README.md) | Locano Probe native DLL architecture and build reference. |
| [`PROBE_BUILD_AND_RUN.md`](PROBE_BUILD_AND_RUN.md) | Native Probe build and run instructions (development). |
| [`docs/CI_CD.md`](docs/CI_CD.md) | CI/CD, packaging and release procedure. |
| [`docs/RELEASE_PREPARATION.md`](docs/RELEASE_PREPARATION.md) | v1.2.0 release preparation checklist. |

## Release download links

Published from a versioned `v*` tag (for example `v1.2.0`) on the
[GitHub Releases](https://github.com/TahaNabavi/locano/releases) page:

| Asset | Description |
| --- | --- |
| `Locano-1.2.0-Windows-x64-Portable.zip` | Standalone portable app package (`LocanoAIStudio.exe` + `_internal\`). |
| `Locano-1.2.0-Windows-x64-Installer.exe` | Per-user Inno Setup installer. |
| `Locano-Probe-Windows-x64.zip` | Optional Locano Probe DLL package (`ggml-base.dll` + manifest + checksums + install instructions). |
| `Locano-Probe-SHA256.txt` | SHA-256 checksums for the Probe package. |
| `SHA256SUMS.txt` | SHA-256 checksums for the app packages. |

> **Release status:** these assets are produced from a versioned `v*` tag (for example
> `v1.2.0`) through GitHub Actions. If a release for the current version is not yet
> listed on the Releases page, build locally or run from source (see
> [`packaging\build.ps1`](packaging/build.ps1)). Do not download probe DLLs from
> unverified sources.

Verify every download against its checksum file before running or installing. No
prebuilt binaries are committed to the repository; if no release is available yet,
build locally with [`packaging\build.ps1`](packaging/build.ps1) or run from source.

## Limitations and notes

- **Math rendering.** LaTeX-style math in chat is not typeset with a math renderer.
  Display math (`$$ ... $$`) is shown as an escaped, labelled “Math · source” block and
  single-`$` text is left as ordinary text.
- **Markdown images.** Remote images in model output are not downloaded; they are shown
  as `[image: alt text]` to avoid unexpected network requests.
- **Playground request history** is kept in memory for the current app session only; it
  is not written to the database.
- **Performance history** uses an in-memory ring buffer limited by the chart window and
  retention settings. Completed sessions are saved to SQLite (newest 10) and CSV export
  covers the samples shown for the selected live or historical session.
- **Server persistence on exit.** The inference server is stopped on exit unless *keep
  server running on exit* is enabled; use that option if you mainly use Locano as a
  server front end.
- **Single backend.** Only llama.cpp (`llama-server.exe`) is supported. Ollama,
  LM Studio and other runtimes are not wired in, although the adapter interface leaves
  room for them.
- **GGUF metadata** is limited to what the file header contains; missing values (for
  example a missing general name or architecture) are displayed as unknown.
- **GPU offload confirmation** depends on llama.cpp log lines. If a build does not log
  layer offload information, the UI says it could not be confirmed rather than
  claiming GPU use.
- **Windows-first.** The DPAPI secret store, tray behaviour, startup registry entry and
  packaging target Windows. Core code contains some non-Windows fallbacks, but other
  platforms are not tested and are not supported for v1.2.0.
- **Non-loopback hosts** are allowed after confirmation, but `llama-server` has no
  built-in authentication; do not expose it to untrusted networks.
- **Legacy internal identifiers.** The visible Windows app name is Locano AI Studio and
  the packaged executable is `LocanoAIStudio.exe`, but several internal identifiers keep
  the original working name for compatibility: the Python package (`local_ai_studio`),
  the default data directory (`%APPDATA%\LocalAIStudio`), environment variables
  (`LOCAL_AI_STUDIO_*`), the Windows startup registry value name and the version
  resource's CompanyName/LegalCopyright fields (pending the copyright-holder decision).
- **Hugging Face availability.** Search and downloads depend on the Hugging Face Hub and
  its CDN; gated or private repositories need a token with access. Download
  verification uses SHA-256 when the repository publishes LFS metadata.
- **Prebuilt packages are not committed.** When a release is published, download the
  Portable ZIP or Installer EXE from GitHub Releases (see [`docs/CI_CD.md`](docs/CI_CD.md));
  otherwise build them with `packaging\build.ps1` or run from source.

## Testing and verification

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q
```

The suite currently contains **435 tests** and passes on Windows 11 with Python 3.12.10
(434 passed, 1 skipped — the optional real `llama-server` integration test when
`LOCANO_TEST_LLAMA_SERVER` / `LOCANO_TEST_GGUF` are not set). It covers:

- settings validation, per-field fallback, atomic persistence and reset;
- GGUF header parsing, discovery, duplicate/missing handling, split shards and VRAM
  recommendations;
- Hugging Face URL/ID parsing, repository browsing and resumable downloads against
  local HTTP test servers (pause, resume, cancel, retry, size/SHA-256 verification,
  path safety);
- llama.cpp flag probing, argument construction, unsupported/conflicting flag handling
  and log parsing;
- server manager lifecycle, port checks, health checks, startup failure and shutdown;
- SSE stream parsing, inference request building, chat/playground payloads;
- conversation and preset persistence in SQLite, DPAPI secret storage;
- multi-model runtime orchestration, scheduling, budgets and SQLite schema v3 migration;
- resource monitoring (process-tree attribution, GPU providers, alerts, bounded history),
  memory estimation and persistence;
- Neural Studio capability detection, architecture helpers and GGUF inspection;
- native probe IPC protocol parsing and probe integration state machine;
- Markdown rendering and sanitisation, chart/CSV helpers, system metrics;
- `AppContext` lifecycle and a full offscreen UI smoke test of the real application
  (including the startup splash, all pages and theme switching).

### Verified environment

The application and its packaged build were verified on Windows 11 with Python 3.12,
PySide6 6.12.1, an NVIDIA GeForce RTX 3050 6 GB Laptop GPU (NVML), llama.cpp
`llama-server` 1.2.0-dev build 13512 (CUDA) and a Qwen2.5-1.5B-Instruct Q4_K_M GGUF
model: backend probe, model discovery, real server start/health/GPU offload, streaming
chat, persisted conversations, metrics, the redesigned interface at 1920×1080,
1600×900, 1440×900, 1366×768 and 1280×720, and the packaged `LocanoAIStudio.exe` smoke
test. The v1.2.0 UI was also checked end to end with the real GPU backend for chat,
playground, performance sampling and overview states (see
`tools/ui_integration_check.py`). The current test suite was re-run on the same machine
during release preparation (434 passed, 1 skipped).

### Developer scripts

| Script | Purpose |
| --- | --- |
| `tools/make_icon.py` | Paints `assets\icon.ico` and `icon.png` with Qt only (older orbit-ring artwork; do not run over the shipped Locano icon unless intended) |
| `tools/check_icons.py` | Verifies icon names used in code exist in the icon set |
| `tools/e2e_backend_check.py` | Drives a real `llama-server` and model end to end (uses local paths such as `C:\AI\llama.cpp` and `C:\AI\models`; not part of the test suite) |
| `tools/ui_integration_check.py` | Real-GPU offscreen integration run with screenshots (not part of the test suite) |
| `tools/diag_ui.py` | Small UI diagnostics helper; writes to `DIAG_OUT` or the system temp folder |

## Contributing

Contributions are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) for the
development setup, project structure, coding conventions, branch and commit naming,
pull-request workflow and testing requirements. Bug reports and feature requests use
the GitHub issue templates; security reports follow [`SECURITY.md`](SECURITY.md).

In short:

1. Fork the repository and create a branch from `main`.
2. Install `requirements-dev.txt` and run the full test suite.
3. Keep changes focused, add tests for behaviour changes, and do not commit models,
   secrets, local data, virtual environments or build outputs.
4. Open a pull request describing what changed and how it was verified.

## License

Locano AI Studio is released under the [MIT License](LICENSE). The existing `LICENSE`
file names `LocalAIStudio` as the copyright holder (the project's original working
name), and the Windows version resource still carries the same CompanyName and
LegalCopyright; the licence text itself is unchanged.

Third-party dependencies keep their own licences. In particular, PySide6 is distributed
under LGPL-3.0 / GPL-2.0 / GPL-3.0 (or commercial terms), and PyInstaller is used under
its GPL-2.0-or-later licence with the bootloader exception. Review the dependencies'
licence terms before redistributing binaries.
