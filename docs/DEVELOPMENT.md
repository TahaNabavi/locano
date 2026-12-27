# Development, building and testing

This document covers source setup, packaging, portable mode, testing and developer scripts.
For ordinary end-user installation instructions, see [`INSTALLATION.md`](INSTALLATION.md).

## System requirements

| Component | Requirement |
| --- | --- |
| Operating system | Windows 10 or Windows 11 x64. The UI is tuned for Windows 11 and only Windows is tested; see [Limitations and notes](LIMITATIONS.md). |
| Python (source install) | Python 3.11 or newer; 3.12 recommended (verified on 3.12.10). |
| Backend | `llama-server.exe` from a CPU or CUDA build of llama.cpp. Its folder should contain the DLLs it needs. |
| GPU (optional) | NVIDIA GPU with driver support for NVML or `nvidia-smi` for GPU utilisation, temperature and VRAM readings. CPU-only inference works; unsupported or missing sensors are shown as unavailable. |
| Model | Any supported GGUF file, single-file or split shards. Example used during verification: Qwen2.5-1.5B-Instruct Q4_K_M. |
| Internet | Required only for Hugging Face search, file browsing and model downloads. Everything else works offline. |

The Python dependencies in `requirements.txt` include PySide6, which is a large
download; the model files themselves are not included in this repository.

## Source installation and building packages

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
[`docs/CI_CD.md`](CI_CD.md) for CPU vs CUDA details, package contents, CI and the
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
variants when a `v*` tag is pushed; see [`docs/CI_CD.md`](CI_CD.md) for the full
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
