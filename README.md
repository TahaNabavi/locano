<div align="center">
  <img src="assets/branding/logo.png" alt="Locano logo" width="112" />
  <h1>Locano</h1>
  <p><strong>Your Local AI Manager</strong></p>
  <p>A modern desktop application for managing, running, and interacting with local AI models.</p>
  <p>Windows 10/11 x64 · Python 3.11+ · Version 1.2.0 · MIT License</p>
</div>

![Locano — Your Local AI Manager](docs/images/banner.webp)

Locano AI Studio is a local-first Windows desktop application for discovering,
downloading, running and chatting with GGUF language models through
[llama.cpp](https://github.com/ggml-org/llama.cpp). It is a PySide6 (Qt 6) application
with a dark, technical HUD-style interface backed by real process management, real
GPU/RAM telemetry and SQLite persistence.

Everything the application manages stays on your computer: models, conversations,
settings, logs and performance samples. There is no telemetry, no analytics and no
automatic update check. Hardware readings that cannot be collected are shown as
unavailable rather than estimated, and model metadata is read from the GGUF file
header instead of being guessed.

## Naming note

In v1.2.0, Locano is the project name; the Windows application is **Locano AI Studio**.
The window title, sidebar, tray menu, setup wizard and CLI output (`Locano AI Studio
1.2.0`) use that name, and the packaged executable is `LocanoAIStudio.exe` in
`dist\LocanoAIStudio\`. Some internal identifiers keep the original working name for
compatibility: the Python package is `local_ai_studio`, the default data directory is
`%APPDATA%\LocalAIStudio`, and environment variables are prefixed `LOCAL_AI_STUDIO_`.

## Highlights

- **Models** — recursive GGUF scans with metadata read from the file itself, validation,
  duplicate detection and recommended runtime settings.
- **Runtime & Server** — run several local model instances side by side with health
  checks, logs, resource telemetry, budgets, scheduling and idle unload.
- **Downloads** — Hugging Face search and browsing with resumable downloads, progress,
  verification and an optional DPAPI-encrypted access token.
- **Chat & Playground** — persistent streamed Markdown conversations with presets,
  plus raw completion and chat-completion inspection with timing metrics.
- **Performance** — CPU, RAM, GPU, VRAM and generation-speed charts with session
  history and CSV export.
- **Neural Studio (under development)** — inspect real GGUF architecture, token events
  and optional tensor capture through the Locano Probe.

See the full [feature list](docs/FEATURES.md) and [screenshots](docs/SCREENSHOTS.md).

<img src="docs/images/screenshot-overview.png" alt="Locano AI Studio overview page" width="720" />

## Quick start

Run from source on Windows 10/11 x64 with Python 3.11+ (3.12 recommended):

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

Then follow the setup wizard to point Locano at `llama-server.exe` and a folder of
`.gguf` models. Prebuilt Windows packages are published on
[GitHub Releases](https://github.com/TahaNabavi/locano/releases) from version tags; no
binaries are committed to this repository and `llama.cpp`, CUDA libraries and models
are not bundled.

- End-user installation: [`docs/INSTALLATION.md`](docs/INSTALLATION.md)
- First steps and CLI options: [`docs/USAGE.md`](docs/USAGE.md)
- Building packages from source: [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)

## Documentation

### User guides

| Document | Purpose |
| --- | --- |
| [`docs/INSTALLATION.md`](docs/INSTALLATION.md) | User-friendly installation guide (Windows, no C++ knowledge assumed). |
| [`docs/USAGE.md`](docs/USAGE.md) | Setup wizard, backend discovery, first model, keyboard shortcuts and command-line options. |
| [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) | Settings sections, defaults, built-in presets, data locations and environment variables. |
| [`docs/FEATURES.md`](docs/FEATURES.md) | Full feature overview. |
| [`docs/SCREENSHOTS.md`](docs/SCREENSHOTS.md) | Application screenshots and capture provenance. |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Common problems and what to check. |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | Known limitations and notes. |
| [`docs/PRIVACY.md`](docs/PRIVACY.md) | Privacy and local-first architecture guarantees. |
| [`docs/RELEASES.md`](docs/RELEASES.md) | Release assets and download verification. |
| [`SUPPORT.md`](SUPPORT.md) | Where to get help and how to report bugs. |
| [`SECURITY.md`](SECURITY.md) | Vulnerability reporting and sensitive information handling. |

### Neural Studio and the Locano Probe

| Document | Purpose |
| --- | --- |
| [`docs/NEURAL_STUDIO.md`](docs/NEURAL_STUDIO.md) | Neural Studio architecture, capability panels and limitations. |
| [`docs/PROBE_INSTALLATION.md`](docs/PROBE_INSTALLATION.md) | Ordinary-user guide to installing, verifying and rolling back the optional Locano Probe DLL. |
| [`docs/DLL_INSTALLATION.md`](docs/DLL_INSTALLATION.md) | Step-by-step DLL install tutorial (back up, rename, install as `ggml-base.dll`, verify, restore). |
| [`native/README.md`](native/README.md) | Locano Probe native DLL architecture and build reference. |
| [`PROBE_BUILD_AND_RUN.md`](PROBE_BUILD_AND_RUN.md) | Native Probe build and run instructions (development). |

### Development and project

| Document | Purpose |
| --- | --- |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) | Requirements, source setup, packaging, portable mode, testing and developer scripts. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Application architecture, design points, repository layout and technology stack. |
| [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) | Project status, verified capabilities, roadmap and Neural Studio status. |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Development setup, conventions, branch/commit naming and pull-request workflow. |
| [`docs/CI_CD.md`](docs/CI_CD.md) | CI/CD, packaging and release procedure. |
| [`docs/RELEASE_PREPARATION.md`](docs/RELEASE_PREPARATION.md) | v1.2.0 release preparation checklist. |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history. |

## Project status

Locano AI Studio v1.2.0 is feature-complete for local model management, runtime
orchestration, download, chat, playback and server management on Windows x64. The
optional Locano Probe is distributed separately, and **Neural Studio** is under active
development. See [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) for verified
capabilities, current limitations and the roadmap.

## Contributing

Contributions are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for the workflow,
keep changes focused, add tests for behaviour changes, and do not commit models,
secrets, local data, virtual environments or build outputs. Security reports follow
[`SECURITY.md`](SECURITY.md).

## License

Locano AI Studio is released under the [MIT License](LICENSE). The existing `LICENSE`
file names `LocalAIStudio` as the copyright holder (the project's original working
name). Third-party dependencies keep their own licences; see [`SECURITY.md`](SECURITY.md)
for redistribution notes.
