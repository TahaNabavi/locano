# Changelog

All notable changes to Locano AI Studio are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> The repository had no commits, tags or previous releases when this changelog was
> Version `1.2.0` is the version declared in `pyproject.toml`,
> `local_ai_studio/__init__.py` and the Windows version resource. It was released on
> 2026-12-26 (tag `v1.2.0`).

## [1.2.0] - 2026-12-26

### Added

- **Multi-Model Runtime** — new Runtime page and `runtime` package for running several
  local model instances side by side: per-instance processes, reserved ports, health
  checks, bounded log buffers, saved configuration, queue/scheduler admission (accepted,
  warning, queued or rejected), priority ordering, bounded retries and idle unload with
  an active-request guard.
- **Resource intelligence and smart scheduling** — `ResourceMonitorService` with
  process-tree attribution, per-process GPU memory where the driver exposes it, alerts
  with de-duplication, bounded history and buffered persistence; vendor-agnostic GPU
  provider contract (NVIDIA NVML with `nvidia-smi` fallback and an Unavailable provider);
  GGUF-metadata memory estimation with pre-launch reports; persistent per-instance
  budgets, global policies, alert thresholds and scheduler policy dialogs. SQLite schema
  migrated to version 3.
- **Startup splash screen** — a frameless HUD panel that reports the real initialization
  stages (settings, local database, credential store, interface theme, hardware monitor,
  inference backend probe, workspace pages) with an indeterminate sweep bar and elapsed
  time. The main window appears only when the window has been built.
- **Real loading and skeleton states** — shared shimmer blocks, spinners, indeterminate
  loading bars and loading state panels are used for genuinely asynchronous work: library
  scans (skeleton list, progress text, inline scanning label), backend validation
  (overview bar and "Validating…" pill), neural capability probing (skeleton capability
  tiles until the real probe settles), chart and telemetry tiles, and server
  start/stop transitions. Failures show inline error text with retry.
- **New accent choices** — Cyan (default), Teal, Blue, Amber and Rose; previously saved
  `violet` settings remain valid and render with the cyan accent.

### Changed

- **Complete visual redesign (Dark Cyber-Minimalism / Modern HUD Utility)** — new
  Graphite (`dark`) and Obsidian (`midnight`) surfaces, electric cyan default accent,
  hairline borders, compact technical panels, uppercase micro-labels, corner registration
  marks, controlled 5 px panel / 3 px control radii and a refined HUD icon set with a new
  "L" rune logo.
- **Application shell** — rebuilt sidebar with WORKSPACE/SYSTEM grouping, an
  `EXPERIMENTAL BUILD` tag under Neural Studio, loaded-model card, telemetry summary and
  version footer; a 40 px top bar with breadcrumb and live SERVER / BACKEND / GPU / VRAM
  status chips that elide long values; sidebar collapses to an icon rail below 1280 px
  and the window minimum is now 960×640.
- **Every page redesigned** — Overview, Models, Chat, Playground, Server, Runtime
  (resource monitoring, budgets, policies, alerts, history, instance logs), Performance,
  Settings and Neural Studio all use the new card, tile, table, toolbar and empty-state
  language; dynamic panels are scroll-safe on short windows.
- **Neural Studio layout** — capability banner rebuilt as a compact 4-column grid of
  capability tiles with status pill and probe bar; page and model rail scroll
  independently; graph and toolbar controls tightened; live metric tiles shortened with
  full values in tooltips.
- **Telemetry presentation** — resource-monitoring tiles show concise values with full
  detail in tooltips; charts use a 150 px minimum height and stay inside plot bounds at
  narrow widths; performance source selector resized so toolbars fit at 1280 px.
- **Chat and sidebar responsiveness** — chat history and generation settings collapse
  to rails when space is tight; collapsed rail controls hide cleanly.
- **Typography and spacing scales** — 8 consistent font sizes and a 4 px spacing grid in
  the theme; buttons gained a secondary variant and consistent hover/pressed/disabled
  states; small stat tiles reflow from 4 to 2 columns below 1150 px.
- **Documentation and screenshots** refreshed for the v1.2.0 interface, release
  preparation checklist, installation guide and release-note template references.

### Fixed

- Neural Studio table and note overlapping after layout changes; hidden-page artifacts
  and clipped controls at smaller window sizes.
- Horizontal overflow in Settings → Inference at 1366×768 and 1280×720 (backend path,
  source selector and GPU pill); GPU values now elide with full tooltips.
- Runtime page and resource-monitoring panel clipping at 1600×900 and shorter heights.
- Models page duplicate scan triggers and stale details scroll position when selecting
  another model.
- Chart x-axis first/last timestamp labels clipping outside the plot rectangle.
- Sidebar brand title and subtitle truncation at the default width.
- An invalid `palette(mid)` stylesheet reference on the Overview page.
- Locano Probe capture enabled as soon as the handshake completed could be reset to
  disabled by the connect worker finishing diagnostics; capture state transitions are
  now race-free.
- Release publishing: application checksums are verified before the native Probe
  assets are staged, the Probe checksum file is verified explicitly (LF endings,
  lowercase SHA-256), and the Probe package's inner `SHA256SUMS.txt` now lists
  package-relative file names instead of absolute Windows paths.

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

[1.2.0]: https://github.com/TahaNabavi/locano/releases/tag/v1.2.0
[1.1.0]: https://github.com/TahaNabavi/locano/releases/tag/v1.1.0
