# Contributing to Locano

Thanks for your interest in improving Locano. This guide explains how to set up a
development environment, the conventions used in the codebase, and how to submit
changes.

Locano is a local-first Windows desktop application written in Python with PySide6. It
manages and runs GGUF models through `llama.cpp`'s `llama-server`. Please keep changes
focused, tested and consistent with the existing architecture.

## Quick start

```powershell
git clone https://github.com/TahaNabavi/locano.git
cd locano

python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# Run the application from source
.venv\Scripts\python.exe run.py

# Run the full test suite
.venv\Scripts\python.exe -m pytest -q
```

## Development environment setup

### Requirements

- Windows 10/11 x64 (the application and test suite are only verified on Windows).
- Python 3.11 or newer; 3.12 is recommended and used for verification.
- Git.
- Optional, for end-to-end scripts and manual testing: a llama.cpp `llama-server.exe`
  build and at least one GGUF model. The normal test suite does **not** need a real
  backend, GPU or model.

### Setup steps

1. Fork the repository on GitHub and clone your fork.
2. Create and activate a virtual environment at the repository root:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --upgrade pip
   .venv\Scripts\python.exe -m pip install -r requirements-dev.txt
   ```

   `requirements-dev.txt` includes the pinned runtime dependencies plus `pytest` and
   `pyinstaller`.

3. Verify your environment:

   ```powershell
   .venv\Scripts\python.exe -m pytest -q
   .venv\Scripts\python.exe tools\check_icons.py
   .venv\Scripts\python.exe -m local_ai_studio --version
   ```

The tests are isolated from your real application data: `tests/conftest.py` points
`LOCAL_AI_STUDIO_HOME` at a temporary directory and runs Qt with the `offscreen`
platform plugin.

### Packaging and CI changes

Package, build-script and workflow changes should be validated with the real Windows
build:

```powershell
# Full portable build and artifact validation (tests, PyInstaller, smoke test, ZIP)
powershell -ExecutionPolicy Bypass -File packaging\build.ps1

# Build and validate both the Portable ZIP and the Installer EXE (requires Inno Setup 6)
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Variant both
```

Useful variants while iterating:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipTests
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipSmoke
```

The script calls `scripts\build\build_windows.py` and
`scripts\build\validate_artifacts.py`. The full build validates version metadata and
packaging configuration, runs the test suite, builds `dist\LocanoAIStudio\LocanoAIStudio.exe`
with PyInstaller, smoke-tests the packaged executable against a fresh temporary data
folder, creates a Portable ZIP (and, with `-Variant installer`/`both`, an Inno Setup
installer), and validates each artifact. Installer validation silently installs into a
temporary directory, smoke-tests the installed app and silently uninstalls. Inno Setup 6
is only needed for the installer variant.

Build outputs (`build\`, `dist\`, `release\`) are ignored by Git and must not be
committed. GitHub Actions runs `CI` (tests, packaging configuration validation and a
portable smoke build), the reusable/manual `Build` workflow, and the tag-driven `Release`
workflow; only the Release workflow can publish a GitHub Release, and it requires a
`vX.Y.Z` tag (or a manual `publish=true` dispatch). Never add publishing to CI or to
pull-request runs. See [`docs/CI_CD.md`](docs/CI_CD.md) for the pipeline, release
procedure and troubleshooting.

Additional local checks used by CI:

```powershell
.venv\Scripts\python.exe scripts\build\validate_version.py
.venv\Scripts\python.exe scripts\build\validate_packaging.py
.venv\Scripts\python.exe scripts\build\generate_checksums.py --dir release
.venv\Scripts\python.exe scripts\build\generate_checksums.py --dir release --check release\SHA256SUMS.txt
```

## Project structure

```text
local_ai_studio/          Application package
├── __init__.py           Version and product name constants (APP_NAME, ORG_NAME, VERSION)
├── __main__.py           ``python -m local_ai_studio`` entry point
├── app.py                CLI, startup, first-run wizard, smoke-test runner
├── paths.py              Data/cache/log directories, portable mode, path-safety helpers
├── controller.py         AppContext: owns services, settings, repositories and signals
├── workers.py            Qt thread-pool helpers
├── config/               Pydantic settings models and atomic JSON store
├── core/                 Typed errors and rotating JSON-lines logging with redaction
├── data/                 SQLite database, repositories, DPAPI secret store, shared types
├── gguf/                 Dependency-free GGUF header reader and VRAM estimation
├── backends/             BackendAdapter interface, llama.cpp adapter, registry
├── services/             Model library, Hugging Face client, download manager,
│                         server process manager, system/GPU metrics, autostart
├── inference/            OpenAI-compatible HTTP client, SSE parsing, streaming runner
└── ui/                   Theme and icons, widgets, charts, dialogs, Markdown renderer,
                          main window, setup wizard, pages/*
tests/                    pytest suite (conftest, helpers, unit and UI smoke tests)
tools/                    Developer utilities (icon generator/checker, e2e diagnostics)
packaging/                PyInstaller spec, Inno Setup script, version resource, package README, release-notes template, build.ps1
scripts/build/            CI/build/release helpers (build, validation, checksums, release notes)
assets/                   Application icons, banner and branding assets
docs/                     CI/CD guide, release preparation guide and documentation images
.github/                  CI/build/release workflows, issue templates and pull-request template
```

Key architectural rules:

- `AppContext` (`controller.py`) wires services and exposes Qt signals. Pages and widgets
  subscribe to the context; they do not spawn long-running work themselves.
- Blocking work (disk scans, network calls, process startup, health checks, downloads)
  must run on worker threads or the Qt thread pool and report back through Qt signals.
  Never block the UI thread.
- Backend-specific behaviour belongs behind `BackendAdapter`
  (`backends/base.py`). Only pass `llama-server` flags that were discovered by probing
  the executable's `--help` output.
- All persistent application data goes through the path helpers in `paths.py` (data
  directory, database, logs, cache, secrets) so tests and portable mode stay isolated.

## Coding conventions

- **Python version and style.** Target Python 3.11+ syntax. Use
  `from __future__ import annotations`, type hints on public functions and methods,
  4-space indentation, LF line endings, and wrap lines around 100 columns where
  practical. Follow the style of the surrounding module.
- **Docstrings and naming.** Add module docstrings that explain the responsibility of a
  file, and short docstrings for non-obvious classes and functions. Use `snake_case` for
  functions/variables, `PascalCase` for classes and `UPPER_SNAKE_CASE` for constants.
- **UI and theme.** Use palette/theme tokens from `ui/theme.py` and SVG icons from
  `ui/icons.py` rather than hard-coded colours or new icon files. Run
  `python tools\check_icons.py` after touching icon names.
- **Validation and persistence.** Extend the Pydantic models in `config/models.py` for
  new settings so values are validated before saving and repaired per field on load.
  Use atomic writes or the existing repositories; do not add ad-hoc JSON/SQLite access
  in UI code.
- **Security-sensitive code.** Keep secrets in `SecretStore` only; never log tokens or
  include them in settings, errors, database rows or test snapshots. Preserve path
  containment checks (`is_subpath`), Markdown sanitisation, log redaction and
  probed-flag validation. See [`SECURITY.md`](SECURITY.md).
- **Dependencies.** Avoid adding runtime dependencies unless necessary; discuss new
  dependencies in an issue first. Runtime versions are pinned in `requirements.txt` and
  `pyproject.toml`. Keep test and packaging dependencies in `requirements-dev.txt`.
- **Tests.** Tests must be deterministic, offline and isolated. Use `tmp_path`,
  `isolated_home` and local HTTP servers rather than the network, real user data
  folders or a real model. Mark Windows-only tests with
  `@pytest.mark.skipif(sys.platform != "win32", ...)`.
- **Build scripts.** `packaging/build.ps1` must remain compatible with Windows
  PowerShell 5.1; check `$LASTEXITCODE` explicitly after native commands. Build and
  validation logic belongs in `scripts/build/` and must use only the Python standard
  library where possible so validation jobs can run without installing runtime
  dependencies. Never bundle `llama.cpp`, CUDA DLLs, GGUF models or user data, and never
  add publishing to CI or pull-request workflows.
- **Naming compatibility.** The visible Windows application is **Locano AI Studio** and
  the packaged executable is `LocanoAIStudio.exe`, but v1.2.0 intentionally keeps the
  `local_ai_studio` package, the `%APPDATA%\LocalAIStudio` data directory, the
  `LOCAL_AI_STUDIO_*` environment variables and the startup registry value name for
  compatibility. Do not rename those internal identifiers as part of an unrelated
  change; a future migration is tracked in the roadmap.
- **Documentation.** Write in English, use relative links, do not include personal
  paths, local model files, secrets or fabricated screenshots/test output, and update
  the docs when behaviour or commands change.

## Branch naming

Create branches from an up-to-date `main` branch. Keep one logical change per branch and
use kebab-case after the type prefix:

| Type | Pattern | Example |
| --- | --- | --- |
| Feature | `feature/<short-slug>` | `feature/preset-import` |
| Bug fix | `fix/<short-slug>` | `fix/tray-restore-window` |
| Documentation | `docs/<short-slug>` | `docs/troubleshooting-guide` |
| Tests | `test/<short-slug>` | `test/download-resume` |
| Refactor | `refactor/<short-slug>` | `refactor/server-health-loop` |
| Maintenance / CI / build | `chore/<short-slug>` | `chore/update-ci-python` |

Do not push directly to `main`; open a pull request instead. Delete branches after they
are merged.

## Commit message conventions

Use [Conventional Commits](https://www.conventionalcommits.org/) style:

```text
<type>(<optional scope>): <short summary>

<optional body explaining what and why>

<optional footer, e.g. BREAKING CHANGE: ...>
```

- **Types:** `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `build`, `ci`, `style`,
  `perf`.
- **Scopes (optional):** areas such as `chat`, `downloads`, `server`, `settings`,
  `models`, `ui`, `packaging`, `ci`, `docs`.
- **Summary:** imperative mood, lowercase, no trailing period, 72 characters or fewer.
- **Body:** explain motivation and notable decisions rather than restating the diff.
- **Breaking changes:** describe the impact and migration in the body or a
  `BREAKING CHANGE:` footer.

Examples:

```text
fix(downloads): resume partial files after restart
docs: add troubleshooting entry for backend validation
feat(playground): show finish reason for completed runs
```

Do not commit generated files, virtual environments, model weights, local data, logs or
secrets, and never rewrite shared history with force-pushes.

## Pull request workflow

1. **Discuss first for larger changes.** Open an issue (bug report or feature request)
   before starting a substantial change, new dependency or visible UI change.
2. **Branch and implement.** Keep the change focused; avoid unrelated formatting or
   refactoring in the same pull request.
3. **Add or update tests and docs.** Behaviour changes need tests; user-facing changes
   should update `README.md` / `CHANGELOG.md` and screenshots where relevant.
4. **Run the checks locally** (see [Testing requirements](#testing-requirements)).
5. **Open the pull request** using the pull-request template. Describe the problem,
   the approach, how it was tested and any limitations. Link related issues with
   `Fixes #123` where applicable. For UI changes, include real screenshots captured from
   the running application (not mock-ups) and avoid personal paths or conversation
   content.
6. **CI must pass.** The `CI` workflow runs syntax checks, the icon reference check and
   the full pytest suite on Windows with Python 3.11 and 3.12, validates version and
   packaging configuration, and runs a real portable build with packaged smoke tests.
   Fix failures rather than bypassing checks. Pull requests never publish a release; only
   pushes of `vX.Y.Z` tags or explicitly authorised manual Release runs do.
7. **Review and merge.** Address review comments with new commits. A maintainer merges
   when the pull request is approved and CI is green; squash merging with a
   Conventional Commit title is preferred.

Maintainers may close changes that are out of scope, untested, include secrets or model
files, or do not follow these guidelines. Be respectful and constructive in reviews.

## Testing requirements

Before opening a pull request, run:

```powershell
# Full test suite (must pass)
.venv\Scripts\python.exe -m pytest -q

# Python syntax check
.venv\Scripts\python.exe -m compileall -q local_ai_studio tools tests run.py

# Icon references (required when touching UI icons)
.venv\Scripts\python.exe tools\check_icons.py
```

Additional expectations:

- **Bug fixes** should include a regression test that fails before the fix.
- **New behaviour** should be covered by unit tests in `tests/`. Test public behaviour
  and edge cases (invalid input, failure paths, persistence round-trips), not just the
  happy path.
- **UI changes** should keep the UI thread unblocked and should still pass the offscreen
  UI smoke test (`tests/test_app_smoke.py`). Run the real application for a manual check
  of visible changes; on Windows, offscreen rendering can garble text.
- **Packaging changes** require running `packaging\build.ps1` (use `-Variant both` when
  changing the installer or shared packaging files; `-SkipTests` is not enough for the
  final check — run the full script before requesting review). If Inno Setup 6 is not
  installed locally, report that the installer path was verified only by CI or by a
  manual **Build** workflow run, and do not claim it passed locally.
- **Do not weaken or delete tests** to make a change pass. If a test is genuinely
  obsolete, explain why in the pull request.
- **Report real results.** Include the commands you ran and their outcome in the pull
  request. Do not claim a test or build passed if it was not run.

End-to-end scripts in `tools/` (`e2e_backend_check.py`, `ui_integration_check.py`) need a
real `llama-server` and local model at the paths configured inside those scripts, and
they use a real GPU when available. They are optional local verification aids and are
not part of CI or the default test suite.

## License

By contributing, you agree that your contributions are licensed under the project's
[MIT License](LICENSE). Third-party code or assets must be compatible with that licence
and clearly attributed.
