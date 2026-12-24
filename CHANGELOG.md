# Changelog

All notable changes to Locano AI Studio are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> The repository had no commits, tags or previous releases when this changelog was
> prepared. Version `1.1.0` is the version declared in `pyproject.toml`,
> `local_ai_studio/__init__.py` and the Windows version resource. The release date is
> left as **Unreleased** until the owner approves and tags `v1.1.0`.

## [1.1.0] - Unreleased

### Added

- **Desktop application** — PySide6 (Qt 6) Windows desktop app with a dark/minimal
  interface, six main pages, first-run setup wizard, system tray integration and a
  hidden smoke-test mode.
- **Overview** — live loaded-model status, backend details, server state, CPU/RAM/GPU/VRAM
  tiles, inference activity, recent conversations, recently used models and quick
  actions.
- **Model library** — recursive GGUF discovery across configured folders, metadata parsed
  from the GGUF header, fingerprint-based duplicate detection, missing-file tracking,
  split-shard handling, validation, search/filter/sort, and recommended context/GPU
  settings with a VRAM estimate.
- **Hugging Face downloads** — search and browse GGUF repositories or paste a repository
  URL/ID, choose files and download folder, confirm before downloading, progress/speed/ETA,
  pause/resume/cancel/retry, HTTP Range resume across restarts, size and optional SHA-256
  verification, and automatic addition to the library.
- **Chat** — persistent conversations, history search/rename/delete, streaming Markdown
  with syntax-highlighted code and copy buttons, per-conversation system prompt and
  sampling parameters, presets, regenerate, edit and resend, stop, clear, reasoning blocks
  and Markdown/JSON export.
- **Playground** — chat-completion and raw-completion modes, streaming output, timing
  metrics (TTFT, duration, tokens/s, token counts, finish reason), request/response JSON
  inspection, parameter comparison and in-memory request history.
- **Server management** — start/stop/restart, port-conflict checks, health and `/props`
  probing, log viewer with filters, copy-ready curl/Python/JavaScript examples generated
  from the configured endpoint, and startup-failure diagnostics.
- **Performance monitoring** — real CPU, RAM, GPU utilisation/temperature, VRAM, server
  RSS and generation-speed sampling off the UI thread; configurable charts, pause/resume,
  CSV export, and SQLite-persisted sessions (newest 10 kept).
- **Settings** — validated, atomically saved JSON settings covering appearance, startup,
  model folders, inference, chat defaults, performance and diagnostics, with reset to
  defaults.
- **Local persistence** — SQLite (WAL mode) for conversations, messages, presets, model
  index, downloads, usage and metric samples, plus a DPAPI-encrypted secret store for the
  optional Hugging Face token.
- **Windows integration** — PyInstaller *onedir* build script with packaged smoke test,
  portable mode, optional launch at Windows sign-in, tray behaviour and windowed
  executable with icon/version resource.
- **Windows packages and CI/CD** — GitHub Actions CI (Python 3.11 and 3.12), a
  reusable/manual Windows build workflow with a packaging matrix, and a tag-driven
  release workflow. It validates version metadata and packaging configuration, builds and
  smoke-tests a Portable ZIP and an Inno Setup installer, rejects models, backends,
  secrets and user data from packages, generates and verifies `SHA256SUMS.txt`, produces
  `ARTIFACTS.md` and release notes, and publishes a release without overwriting an
  existing one. CPU and CUDA use the same package because llama.cpp remains user-supplied.
- **Tests and developer tools** — 359 pytest tests (including an offscreen UI smoke test),
  icon generator and icon-reference checker, end-to-end backend and UI integration
  scripts, and a UI diagnostics helper.
- **Public repository documentation** — Locano README, this changelog, contributing,
  security, support, CI/CD and release guides, GitHub issue and pull-request templates,
  editor/line-ending configuration, branding assets and documentation screenshots.

### Changed

- Presented the repository publicly under the **Locano** name and tagline
  *Your Local AI Manager*, reusing the existing Locano icon and banner artwork.
- Renamed the visible Windows application from “Local AI Studio” to **Locano AI Studio**:
  window title, sidebar, setup wizard, tray menu, dialogs, autostart message, CLI output
  (`Locano AI Studio 1.1.0`), packaged smoke-test report, default performance CSV filename
  and HTTP User-Agent all use the new name.
- Renamed the packaged Windows executable and bundle folder from `LocalAIStudio.exe` /
  `dist\LocalAIStudio\` to `LocanoAIStudio.exe` / `dist\LocanoAIStudio\`, and updated the
  Windows version resource (ProductName, FileDescription, InternalName, OriginalFilename);
  CompanyName and LegalCopyright still read `LocalAIStudio` pending the copyright-holder
  decision.
- Kept the existing `local_ai_studio` Python package, `%APPDATA%\LocalAIStudio` data
  directory, `LOCAL_AI_STUDIO_*` environment variables, DPAPI entropy value, logger names
  and startup registry value name for v1.1.0 compatibility.
- Replaced the personal absolute development path in `tools/diag_ui.py` with the system
  temporary directory (still overridable with `DIAG_OUT`).
- Fixed `tools/check_icons.py` so it inspects only actual icon-name arguments instead of
  reporting tone/variant strings such as `accent`, `neutral` or `ghost` as missing icons;
  the check now passes on the current code.

### Security

- Hugging Face tokens are encrypted with Windows DPAPI (current-user scope), never
  written to settings, logs or the database, and the secret store fails closed if it
  cannot be decrypted.
- The inference server binds to `127.0.0.1` by default; non-loopback hosts require
  confirmation and show a warning, since `llama-server` has no built-in authentication.
- Only the selected backend executable is launched, with arguments built from validated
  settings and `--help`-probed flags; conflicting or unsupported extra arguments are
  rejected before launch.
- Download paths are validated against traversal, destinations must stay inside the
  download folder, and files are verified before being added to the library.
- Rendered Markdown escapes raw HTML, neutralises unsafe link schemes and never fetches
  remote images.
- Log output passes through a redaction filter that masks Bearer tokens, Hugging Face
  tokens and API-key-like strings.

[1.1.0]: https://github.com/TahaNabavi/locano/releases/tag/v1.1.0
