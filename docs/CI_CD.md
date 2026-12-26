# CI/CD and releases

This document describes how Locano AI Studio is tested, built, packaged and
released with GitHub Actions. It covers the workflow files, build scripts, artifact
names, package contents, CPU/CUDA expectations, release procedure and troubleshooting.

> **Current state:** the current prepared release is tag `v1.2.0` following the v1.1.0
> baseline (see [`docs/RELEASE_PREPARATION.md`](RELEASE_PREPARATION.md)). Assets are
> published from the `v*` tag push by the **Release** workflow.

## 1. Design principles

- **Windows-only packages.** Locano depends on Windows DPAPI, the system tray, Windows
  startup registration and `llama-server.exe`. CI tests and packages run on
  `windows-latest`; no Linux or macOS application builds are produced.
- **Backend-agnostic packages.** Locano does not bundle `llama.cpp`, `llama-server.exe`,
  CUDA libraries or model files. The same Locano package works with a user-supplied CPU
  or CUDA build of llama.cpp, so there are no separate "CPU" and "CUDA" Locano packages.
- **Build once, package in a matrix.** `build.yml` builds the PyInstaller *onedir*
  bundle once, then packages each selected variant in parallel. Both variants start
  from the same validated bundle.
- **Validate before publishing.** Every artifact is checked (structure, exclusions,
  version metadata, extraction/installation, optional smoke test) before it is uploaded.
  Checksums are generated and verified. Release publishing only runs after builds and
  validation succeed.
- **No accidental publishing.** Pull requests and ordinary pushes to `main` never
  publish. Release publishing requires a pushed `vX.Y.Z` tag, or an explicitly
  authorised manual run with `publish` enabled. Existing releases are never overwritten.
- **Standard tooling.** Workflows use official `actions/*` major versions, the
  preinstalled `gh` CLI, `pip` caching and Inno Setup 6 (installed with Chocolatey if
  the runner image does not already provide it).

## 2. Workflows at a glance

| Workflow | File | Triggers | Publishes a release? |
| --- | --- | --- | --- |
| **CI** | `.github/workflows/ci.yml` | Pull requests to `main`, pushes to `main`, manual `workflow_dispatch` | No |
| **Build** | `.github/workflows/build.yml` | Called by CI/Release via `workflow_call`; manual `workflow_dispatch` | No |
| **Native Probe** | `.github/workflows/build_native_probe.yml` | Manual `workflow_dispatch`; called by `release.yml` on a `v*` tag. Builds, tests and verifies the DLL, then assembles the user-facing package (ZIP, `ggml-base.dll`, manifest, checksums). | No (attached to the release by `release.yml`) |
| **Release** | `.github/workflows/release.yml` | Pushes of tags matching `v*`; manual `workflow_dispatch` | Only on a `vX.Y.Z` tag push or manual run with `publish=true` |

All workflows declare top-level `permissions: contents: read`. Only the `publish` job in
`release.yml` raises permissions to `contents: write`, and it runs in the `release`
environment.

### CI (`ci.yml`)

Triggered by pull requests to `main`, pushes to `main`, and manual dispatch. Uses
concurrency control to cancel superseded runs on the same ref.

1. **`test` matrix** on `windows-latest`, Python **3.11** and **3.12**:
   - installs `requirements-dev.txt` with `actions/setup-python` pip caching;
   - syntax-checks the package, tools, tests, scripts and `run.py` with `compileall`;
   - runs `tools/check_icons.py`;
   - runs the full `pytest` suite and uploads the JUnit XML report even on failure;
   - imports the main modules and checks `python -m local_ai_studio --version` and
     `python run.py --version`;
   - validates source version metadata with `scripts/build/validate_version.py`.
2. **`packaging-config`** on `ubuntu-latest`:
   - validates version consistency and packaging configuration with
     `scripts/build/validate_packaging.py`.
3. **`build-smoke`**: calls the reusable `build.yml` with `variants: portable`,
   `run_tests: false` (tests already ran) and `run_smoke: true`. This performs a real
   PyInstaller build, packaged `--smoke-test`, portable ZIP creation, ZIP validation and
   extracted-executable smoke test. CI test reports are retained for 14 days and the
   build artifacts/diagnostics for 7 days. A failed build fails CI; workflow artifacts
   are diagnostics only.

CI needs no secrets.

### Build (`build.yml`)

A reusable workflow (`workflow_call`) and manual `workflow_dispatch` workflow. It never
creates tags or releases.

| Input | Type | Default | Meaning |
| --- | --- | --- | --- |
| `version` | string | `""` | Plain version to build. Empty uses the version declared in source; if supplied, it must match all source declarations. |
| `ref` | string | `""` | Git ref to check out for validation, build and packaging. Empty checks out the triggering ref; `release.yml` passes the validated tag so a manual release builds the tagged commit. |
| `variants` | choice (`both`, `portable`, `installer`) | `both` | Variants to package. |
| `run_tests` | boolean | `true` | Run `pytest` once before the bundle build. |
| `run_smoke` | boolean | `true` | Run packaged executables in `--smoke-test` mode (bundle, extracted ZIP and installed app). |
| `retention_days` | number | `14` | Workflow artifact retention (1–90). |

Jobs:

1. **`prepare`** (`ubuntu-latest`): validates the version against all source locations
   and validates the packaging configuration, then resolves the variant matrix.
2. **`bundle`** (`windows-latest`, Python 3.12): installs `requirements-dev.txt`, syntax
   checks, optionally runs pytest (JUnit XML), builds the PyInstaller onedir bundle via
   `scripts/build/build_windows.py --bundle-only`, optionally smoke-tests it, and uploads
   `locano-bundle` plus build diagnostics (`locano-bundle-diagnostics`).
3. **`package`** (`windows-latest`, matrix over selected variants, Python 3.12):
   downloads the bundle, installs Inno Setup 6 through Chocolatey when the installer
   variant is selected and `ISCC.exe` is not already present, packages the variant via
   `scripts/build/build_windows.py --package-only`, validates the artifact with
   `scripts/build/validate_artifacts.py`, and uploads `locano-package-<variant>` and
   diagnostics (`locano-diagnostics-<variant>`).
4. **`collect`** (`ubuntu-latest`): downloads every `locano-package-*` artifact, writes
   `SHA256SUMS.txt`, verifies the checksums, and uploads `locano-release-assets`
   containing the validated packages and checksum file.

Workflow artifacts from `build.yml` are never uploaded to a GitHub Release directly.
Manual runs keep artifacts for the chosen `retention_days`. `collect` only runs if every
selected package job succeeds; a partial/failed matrix produces no release assets.

### Release (`release.yml`)

Triggers:

- **Push of a tag matching `v*`.** The tag is validated as `vMAJOR.MINOR.PATCH`
  (`v1.2.0`, `v1.2.3`, etc.; no leading zeros, no suffixes). Invalid tags fail in
  `prepare` before any build or publish.
- **`workflow_dispatch`** with inputs `tag` (required), `publish` (default `false`),
  `run_tests` (default `true`) and `run_smoke` (default `true`). The tag must already
  exist in the repository; push it first.

Jobs:

1. **`prepare`** (`ubuntu-latest`):
   - checks out the tagged commit with full history;
   - validates tag format and that `pyproject.toml`, `local_ai_studio/__init__.py` and
     `packaging/version_info.txt` (string and fixed tuple versions) all match the tag;
   - confirms the tag commit is an ancestor of `origin/main` (fetching `main`);
   - validates the packaging configuration;
   - when the run may publish (tag push or manual `publish=true`), refuses to continue
     if a GitHub Release for that tag already exists.
2. **`build`**: calls `build.yml` with `variants: both`, `version` and `ref` from
   `prepare` (so a manual release run checks out the selected tag rather than `main`),
   tests and smoke tests enabled (manual runs can disable them for a dry run), and 7-day
   artifact retention. Both the Portable ZIP and the Installer EXE must build and pass
   validation.
3. **`publish`** (`ubuntu-latest`, `environment: release`, `permissions: contents: write`):
   - runs only when `github.event_name == 'push'` or manual `publish == true`;
   - downloads `locano-release-assets` and verifies `SHA256SUMS.txt`;
   - calls GitHub's generated-notes API for the tag commit (non-fatal if unavailable);
   - generates `release-notes.md` and `ARTIFACTS.md` with
     `scripts/build/generate_release_notes.py`;
   - checks again that the release does not exist;
   - creates the GitHub Release with `gh release create --verify-tag`, title
     **`Locano vX.Y.Z`** (for example `Locano v1.2.0`), notes from
     `release-notes.md`, `--latest` (stable releases), and uploads every file from
     `release-assets/`;
   - verifies the published release asset count and prints tag/title/assets.

Release notes sections are generated from repository data, never invented:

- **What's new**, **Improvements**, **Bug fixes** and **Other changes** come from the
  matching `## [X.Y.Z]` section of `CHANGELOG.md` (Added → What's new, Changed →
  Improvements, Fixed → Bug fixes; Security/Removed/Deprecated → Other changes). Missing
  sections say so explicitly.
- **Supported build variants** and **Downloads** tables are computed from the artifacts
  actually present in `release-assets/`.
- **Installation**, **CPU vs CUDA**, **System requirements**, **Known limitations** and
  links come from `packaging/release_notes_template.md`.
- **Full changelog** contains GitHub's generated commit notes when the API returns them,
  otherwise a note pointing to the tag's commit history.

If `CHANGELOG.md` still marks the version as `Unreleased`, the notes remind readers that
the GitHub publication date is the release date.

Duplicate/overwrite protection is layered: the workflow concurrency group serialises
runs per tag, `prepare` checks for an existing release before building, `publish` checks
again before `gh release create`, and the command uses `--verify-tag`. If any validation
step or either variant build fails, nothing is published.

## 3. Build and validation scripts

All build scripts use only the Python standard library (plus PyInstaller, pytest and
Inno Setup when actually building). Run them from the repository root with the same
Python environment used for the build.

| Script | Purpose |
| --- | --- |
| `scripts/build/_common.py` | Shared helpers: source version parsing/validation, forbidden-file rules, command runner with logs, Windows PE version-resource reader, packaged smoke-test runner, `ISCC.exe` discovery. |
| `scripts/build/validate_version.py` | Validates `vX.Y.Z` tags / plain versions and consistency across `pyproject.toml`, `local_ai_studio/__init__.py` and `packaging/version_info.txt`. |
| `scripts/build/validate_packaging.py` | Static checks of packaging files, dependency pins, PyInstaller spec, Inno Setup script, package README, release-notes template, icons, licence and tracked repository hygiene. |
| `scripts/build/build_windows.py` | Builds the PyInstaller bundle, runs the packaged smoke test, stages packages, writes the deterministic portable ZIP, compiles the Inno Setup installer, and writes build diagnostics. |
| `scripts/build/validate_artifacts.py` | Validates a built Portable ZIP or Installer EXE (see below). |
| `scripts/build/generate_checksums.py` | Writes or verifies `SHA256SUMS.txt`. |
| `scripts/build/generate_release_notes.py` | Builds `release-notes.md` and `ARTIFACTS.md` from `CHANGELOG.md`, the template, the actual asset files and optional generated notes. |

### What artifact validation checks

**Portable ZIP** (`--variant portable`):

- archive is a valid, non-trivial ZIP; paths are relative, safe, duplicate-free (case
  insensitive);
- required files exist: `LocanoAIStudio.exe`, `_internal/base_library.zip`,
  `_internal/python312.dll`, PySide6 core/GUI/widgets/SVG DLLs, Windows and offscreen
  Qt platform plugins, `_internal/certifi/cacert.pem`, bundled icons, `LICENSE` and
  `README.txt`;
- forbidden files are absent (see [Package contents](#5-package-contents));
- the entire archive extracts, the executable has a PE header, Windows version metadata
  matches the expected product name, version, original filename and fixed version tuple,
  and README/LICENSE content is checked;
- with `--run-smoke`, the extracted `LocanoAIStudio.exe` runs in `--smoke-test` mode
  against a fresh temporary data directory and must exit 0 with `RESULT: PASS`.

**Installer EXE** (`--variant installer`):

- non-trivial PE executable with version metadata (ProductName, ProductVersion,
  FileVersion);
- silent install (`/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /SP- /DIR=<temp> /TASKS=`)
  exits 0 into an isolated temporary directory;
- installed tree contains the executable, `_internal` runtime and Qt plugins, `LICENSE`,
  `README.txt`, and Inno Setup's `unins000.exe`/`unins000.dat`; no forbidden files are
  present;
- with `--run-smoke`, the installed executable runs in `--smoke-test` mode and passes;
- silent uninstall removes the installed files (user data outside the install directory
  is not touched).

Diagnostics (logs, smoke reports, validation reports, build metadata) are written to
`build/diagnostics/` by default and uploaded as workflow artifacts.

### Smoke test

The packaged executable accepts hidden `--smoke-test --smoke-out <dir>` arguments. The
smoke runner starts it with a fresh temporary `LOCAL_AI_STUDIO_HOME`, minimal
deterministic `settings.json`, `QT_QPA_PLATFORM=offscreen` and `QT_QPA_FONTDIR` pointing
at Windows fonts when present. It checks exit code 0 and `RESULT: PASS` in
`smoke-report.txt`. It does not require `llama-server.exe`, models, network or a GPU.

## 4. Local builds and validation

### Prerequisites

- Windows 10/11 x64.
- Python 3.11+ (3.12 recommended) with `.venv` created and `requirements-dev.txt`
  installed.
- **Inno Setup 6** (`ISCC.exe`) only for the installer variant. Install it from
  <https://jrsoftware.org/isdl.php> or let CI install it with Chocolatey. The build
  scripts search `Inno Setup*` folders under `Program Files (x86)`, `Program Files`
  and `%LOCALAPPDATA%\Programs`, then `PATH` and the `ISCC` environment variable.

### Common commands

```powershell
# Version and packaging configuration checks (no build)
.venv\Scripts\python.exe scripts\build\validate_version.py
.venv\Scripts\python.exe scripts\build\validate_packaging.py

# Full local build + validation via the PowerShell wrapper:
# tests -> PyInstaller -> packaged smoke test -> portable ZIP -> validation + extracted smoke
powershell -ExecutionPolicy Bypass -File packaging\build.ps1

# Faster iteration
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipTests
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipTests -SkipSmoke

# Build and validate both variants (requires Inno Setup 6)
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Variant both

# Installer only
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Variant installer
```

The wrapper delegates to the Python scripts:

```powershell
# Equivalent direct commands
.venv\Scripts\python.exe scripts\build\build_windows.py --variant portable --output-dir release
.venv\Scripts\python.exe scripts\build\validate_artifacts.py --variant portable `
  --artifact release\Locano-1.2.0-Windows-x64-Portable.zip --version 1.2.0 --run-smoke

# Build the bundle once, then package/validate both variants
.venv\Scripts\python.exe scripts\build\build_windows.py --bundle-only
.venv\Scripts\python.exe scripts\build\build_windows.py --package-only --variant portable `
  --bundle-dir dist\LocanoAIStudio --version 1.2.0 --output-dir release
.venv\Scripts\python.exe scripts\build\build_windows.py --package-only --variant installer `
  --bundle-dir dist\LocanoAIStudio --version 1.2.0 --output-dir release
.venv\Scripts\python.exe scripts\build\validate_artifacts.py --variant installer `
  --artifact release\Locano-1.2.0-Windows-x64-Installer.exe --version 1.2.0 --run-smoke

# Checksums and release notes
.venv\Scripts\python.exe scripts\build\generate_checksums.py --dir release
.venv\Scripts\python.exe scripts\build\generate_checksums.py --dir release --check release\SHA256SUMS.txt
.venv\Scripts\python.exe scripts\build\generate_release_notes.py --version 1.2.0 --tag v1.2.0 `
  --assets-dir release --manifest release\ARTIFACTS.md --output release-notes.md
```

`packaging\build.ps1` stays compatible with Windows PowerShell 5.1 and keeps the
`-SkipTests`, `-SkipSmoke`, `-Variant` and `-Version` parameters. `-Version` is optional
and must match all source declarations.

Build output locations:

- PyInstaller onedir bundle: `dist\LocanoAIStudio\` (`LocanoAIStudio.exe` +
  `_internal\`);
- staged packages: `build\package\`;
- diagnostics: `build\diagnostics\` (`build-info-<variant>.json`, smoke reports,
  PyInstaller/ISCC logs, validation reports);
- finished release files: `release\`.

`build\`, `dist\` and `release\` are ignored by Git and must never be committed.

### Portable ZIP determinism

`make_portable_zip` writes files in sorted order with fixed ZIP metadata using
`SOURCE_DATE_EPOCH` (or the latest Git commit time, falling back to the current time).
The same bundle and timestamp produce the same ZIP ordering and metadata. PyInstaller's
embedded PE timestamp/archive may still vary by build unless the toolchain is fully
reproducible; checksums are per-build and published in `SHA256SUMS.txt`.

## 5. Package contents

Artifact names for version `X.Y.Z`:

| File | Description |
| --- | --- |
| `Locano-X.Y.Z-Windows-x64-Portable.zip` | Standalone portable package. `LocanoAIStudio.exe`, `_internal\`, `README.txt`, `LICENSE` at the ZIP root. |
| `Locano-X.Y.Z-Windows-x64-Installer.exe` | Inno Setup 6 installer for Windows x64 containing the same application files. |
| `SHA256SUMS.txt` | SHA-256 checksums for the application packages (`Locano-*-Windows-x64-*`); verified before the native Probe assets are staged. |
| `Locano-Probe-Windows-x64.zip`, `ggml-base.dll`, `Locano-Probe-SHA256.txt` | Optional Locano Probe package and its checksums, built by `build_native_probe.yml` and attached to the release by `release.yml` (verified with the Probe checksum file, not the application `SHA256SUMS.txt`). |
| `ARTIFACTS.md` | Release artifact manifest generated at publish time: table of files, sizes, SHA-256 hashes, package descriptions and runtime requirements. |

The installer:

- is a per-user install by default (`PrivilegesRequired=lowest`) and does not need
  administrator rights; the user can choose to install for all users in the dialog;
- installs to `{autopf}\Locano AI Studio` (or a chosen directory), with the executable
  at `<install dir>\LocanoAIStudio.exe`, `_internal\` beside it, `README.txt` and
  `LICENSE`;
- creates Start Menu shortcuts (app + uninstall) and offers an optional desktop shortcut
  task (checked by default, `checkedonce`), with an optional post-install launch
  (skipped in silent installs);
- registers a standard uninstaller (`unins000.exe`); uninstalling removes application
  files only and does **not** delete `%APPDATA%\LocalAIStudio` or portable data folders;
- carries the Locano icon and Windows version metadata (`Locano AI Studio`, product
  version `X.Y.Z.0` / file version `X.Y.Z.0`);
- requires Windows 10/11 x64 (`ArchitecturesAllowed=x64os`,
  `ArchitecturesInstallIn64BitMode=x64os`, `MinVersion=10.0`).

The Portable ZIP:

- extracts to a writable folder and runs `LocanoAIStudio.exe` directly; no installer,
  admin rights or registry changes are required;
- is standalone (bundled Python runtime, Qt/PySide6, certifi CA store, icons) and does
  not need Python installed;
- supports portable data via an empty `portable.flag` next to `LocanoAIStudio.exe`
  (stores data in `<exe folder>\data`) or `LOCAL_AI_STUDIO_PORTABLE`; otherwise data is
  stored in `%APPDATA%\LocalAIStudio`.

**Never included in either package** (enforced during staging and validation):

- `llama.cpp` binaries (`llama-server.exe`, `llama-cli.exe`, `llama-bench.exe`, CUDA
  runtime DLLs, etc.) and any GGUF/GGML/Safetensors model files;
- user data and secrets: `studio.db`, `*.db`, `*.sqlite*`, `settings.json`,
  `secrets.dat`, `portable.flag`, logs (`*.log`), environment files (`.env*`), temporary
  and backup files;
- repository metadata, build directories, virtual environments, tests and caches.

Binaries are unsigned, so Windows SmartScreen may warn about an unknown publisher.

## 6. CPU vs CUDA

Locano does not embed an inference runtime, and no CUDA/CPU-specific Locano packages
exist. The same Portable ZIP or Installer EXE supports either backend configuration:

- **CPU inference:** user installs a CPU build of `llama-server.exe` from
  [llama.cpp](https://github.com/ggml-org/llama.cpp/releases), selects it in
  **Settings → Inference** (or sets `LOCAL_AI_STUDIO_LLAMA_SERVER`), and uses GGUF
  models. No NVIDIA GPU is required.
- **CUDA inference:** user installs a CUDA build of `llama-server.exe`, keeps its CUDA
  runtime DLLs beside it, and has a CUDA-capable NVIDIA GPU with a compatible driver.
  An NVIDIA GPU being present does not by itself enable CUDA inference; the selected
  llama.cpp build must support CUDA.
- **GPU metrics (NVML/nvidia-smi):** NVIDIA utilisation, temperature and VRAM readings
  use NVML or the `nvidia-smi` fallback. These metrics are independent of whether
  inference runs on CPU or CUDA and may be unavailable for unsupported hardware.

The build pipeline must not bundle CUDA DLLs or claim CUDA support merely because a GPU
is present on the build runner.

## 7. Release procedure

### Before tagging

1. Update the version in **all three** source locations (they must match exactly):
   - `pyproject.toml` `[project].version`
   - `local_ai_studio/__init__.py` `__version__`
   - `packaging/version_info.txt` `filevers`, `prodvers` (4-part tuple `X,Y,Z,0`),
     `FileVersion` and `ProductVersion`.
   Update the version in docs/README where stated.
2. Update `CHANGELOG.md`: replace `## [X.Y.Z] - Unreleased` with the release date
   (`## [X.Y.Z] - YYYY-MM-DD`) and add the comparison link for the tag. Keep entries
   factual; the release notes use this section verbatim.
3. Run the local checks and build (see [Local builds](#4-local-builds-and-validation)).
4. Commit the changes and merge them to `main`. The tag must point to a commit that is
   an ancestor of `main`.

### Publishing by tag push (normal path)

```powershell
# Annotated or lightweight tag on the approved commit
git tag vX.Y.Z
git push origin vX.Y.Z
```

(or `git tag -a vX.Y.Z -m "Locano vX.Y.Z"`). The push of `v*` triggers `release.yml`.
The workflow validates the tag and source versions, builds and validates both variants,
checksums the assets, generates notes and publishes the release titled
**`Locano vX.Y.Z`** with the Portable ZIP, Installer EXE, `SHA256SUMS.txt` and
`ARTIFACTS.md`.

### Manual release run (dry run or republish of an existing tag commit)

Actions → **Release** → **Run workflow**:

- `tag`: an existing tag, e.g. `v1.2.0` (push the tag first).
- `publish`: leave **unchecked** for a build-only dry run; check it only to publish.
- `run_tests` / `run_smoke`: keep enabled unless doing a quick dry run.

A dry run builds and validates both variants and uploads workflow artifacts without
publishing. A run with `publish=true` behaves like a tag push. If a release already
exists for the tag, the run fails before building/publishing and never overwrites or
edits the existing release.

### Manual build (no release workflow)

Actions → **Build** → **Run workflow** lets you choose `variants`, `version`, tests,
smoke tests and retention. It only creates workflow artifacts (`locano-release-assets`,
`locano-package-*`, `locano-bundle`, diagnostics); it never creates a GitHub Release.
The same build is available locally with `packaging\build.ps1` or the Python scripts.

### Exit codes and failure behaviour

- A failing test, syntax error, invalid version/tag, packaging validation failure,
  PyInstaller failure, smoke-test failure, installer compile failure, artifact
  validation failure or checksum mismatch exits non-zero and stops downstream jobs.
- In `build.yml`, package jobs run with `fail-fast: false` so diagnostics from both
  variants are uploaded; `collect` runs only if all package jobs succeed.
- In `release.yml`, `publish` requires `prepare` and `build`; any failure prevents
  publication. Partial artifacts are never uploaded to a release.
- Generated-notes API failure alone is non-fatal: the notes fall back to a clear note
  pointing at the commit history; the step is marked `continue-on-error` and the release
  proceeds with the other validated sections.

## 8. Permissions, concurrency and supply chain

- Top-level `permissions: contents: read` in every workflow; `publish` alone has
  `contents: write` and uses `environment: release`. Add required reviewers to that
  environment in repository settings if owner approval should be required for
  publishing. `GITHUB_TOKEN` is the only credential; no signing secrets or PATs are
  stored.
- `concurrency` cancels superseded CI runs per ref; Build and Release runs are
  serialised per ref/version/tag (`cancel-in-progress: false`), and Release uses one
  group per tag.
- Actions used: `actions/checkout@v4`, `actions/setup-python@v5`,
  `actions/upload-artifact@v4`, `actions/download-artifact@v4` (official GitHub
  actions). GitHub CLI (`gh`) and Chocolatey (for Inno Setup fallback on Windows
  runners) are runner-provided tools. No third-party release actions are used.
- Dependency installs are pinned by `requirements*.txt`; pip downloads are cached by
  `actions/setup-python`.
- Release tags must be on `main`; invalid tag names are rejected before builds.
- Enable branch/tag protection for `v*` tags and required CI checks for `main` in
  repository settings to prevent unreviewed tags.

## 9. What can only be verified on GitHub-hosted runners

Local checks can validate scripts, packaging configuration, and (with Inno Setup
installed) both artifacts including silent install/uninstall and smoke tests. These
things inherently require real GitHub Actions runs:

- actual workflow syntax/semantic acceptance by GitHub, expression evaluation,
  reusable-workflow calls, artifact upload/download across jobs, `GITHUB_TOKEN`
  permissions, environment protection and concurrency behaviour;
- fresh `windows-latest` runner provisioning (Python 3.11/3.12 setup, PyInstaller
  build in the runner environment, Chocolatey fallback installing Inno Setup if absent);
- branch/tag protection and ruleset behaviour on the remote repository;
- GitHub-generated release notes API response, `gh release create` against the real
  repository, and the final public release page/asset upload.

A dry-run manual Release workflow (publish unchecked) exercises the whole build and
artifact path without publishing.

## 10. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `Inno Setup compiler (ISCC.exe) was not found` | Install Inno Setup 6 or set `ISCC` to the full path of `ISCC.exe`. CI installs it via Chocolatey (`choco install innosetup -y`) when absent. Only the installer variant needs it. |
| `Invalid release tag` / version mismatch error | Tags must be `vMAJOR.MINOR.PATCH` with no leading zeros. Update `pyproject.toml`, `local_ai_studio/__init__.py`, `packaging/version_info.txt` (including 4-part tuples) and the tag so they match. |
| `Tag ... does not exist` on a manual run | Push the tag first (`git push origin vX.Y.Z`), then dispatch the Release workflow with that tag. |
| `Release tags must point to a commit that is on main` | Create the tag on the approved `main` commit (or merge the commit into `main` first) and move/recreate the tag. |
| `A GitHub Release already exists for ...` | Releases are never overwritten. Delete/edit the existing release manually if intentional, or use a new version/tag. Manual dry runs (`publish=false`) still work. |
| `version metadata is inconsistent` | Sync all version fields; the validator reports each mismatching location. |
| Package build fails with "Refusing to package files that must never ship" | A forbidden file (model, database, log, `llama-server.exe`, etc.) was placed in the bundle/stage directory. Remove it; never commit or stage those files. |
| Smoke test fails or times out | Inspect `build/diagnostics/smoke-*.txt` and the uploaded `locano-diagnostics-*` / `locano-bundle-diagnostics` artifacts. Run the packaged executable locally with `--smoke-test --smoke-out <dir>` to reproduce. |
| Installer silent install/uninstall validation fails | Inspect `build/diagnostics/installer-*.log` and the Inno Setup log files. Confirm no running instance is locking files in the install directory. |
| Check failed: `SHA-256 mismatch` | A release asset changed after `SHA256SUMS.txt` was generated. Rebuild/regenerate checksums with `generate_checksums.py`; never edit checksums by hand. |
| Download missing from release | Only variants that built and passed validation are collected. Check `collect`/`package` jobs and logs; failed variants are intentionally not published. |
| Windows SmartScreen warning | Binaries are unsigned; use only files from this repository's GitHub Releases and verify against `SHA256SUMS.txt`. |
| `git push` of a tag publishes unexpectedly | Only `v*` tags trigger release; protect `v*` tags or use a manual dispatch workflow if stricter approval is needed. Delete tags only per your process. |
