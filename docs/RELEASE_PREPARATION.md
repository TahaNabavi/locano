# Release preparation — Locano v1.1.0

> **Status: prepared only — not released.** No Git tag, GitHub Release, commit or push
> has been created by these changes. Creating a release requires the repository owner's
> explicit approval, completion of the checklist below, and either pushing the `v1.1.0`
> tag or manually dispatching the **Release** workflow with `publish` enabled.
>
> The automated pipeline is documented in [`docs/CI_CD.md`](CI_CD.md).

## 1. Version recommendation

| Item | Value |
| --- | --- |
| Version | **1.1.0** |
| Git tag | **`v1.1.0`** (annotated tag on the approved release commit) |
| GitHub Release title | **`Locano v1.1.0`** (generated as `Locano vX.Y.Z`) |
| Release channel | Latest / stable |
| Release date | Change `CHANGELOG.md` from `Unreleased` to the approved date before tagging |

**Why 1.1.0:** the version is already declared consistently in `pyproject.toml`
(`version = "1.1.0"`), `local_ai_studio/__init__.py` (`__version__ = "1.1.0"`), the CLI
(`python -m local_ai_studio --version` prints `Locano AI Studio 1.1.0`) and the Windows
version resource (`packaging/version_info.txt`: file/product version 1.1.0 and fixed
tuple `(1, 0, 0, 0)`). The test suite passes in full. No version bump is needed.

## 2. Release notes

Release notes are generated automatically during a publishing run by
`scripts/build/generate_release_notes.py` from:

- the `## [1.1.0]` section of [`CHANGELOG.md`](../CHANGELOG.md) — Added becomes
  **What's new**, Changed becomes **Improvements**, Fixed becomes **Bug fixes**, and
  Security/Removed/Deprecated become **Other changes**;
- the artifacts actually present in `release-assets/` — the **Supported build variants**
  and **Downloads** tables list only packages that were built and validated;
- GitHub's generated-notes API output for the tag commit (best effort, **Full
  changelog** section);
- [`packaging/release_notes_template.md`](../packaging/release_notes_template.md) —
  project description, CPU vs CUDA explanation, installation instructions, system
  requirements, known limitations, links and checksum instructions.

No changes are invented: if a changelog section is missing, the generated notes say so.
If `CHANGELOG.md` still marks the entry as `Unreleased`, the notes remind readers that
the GitHub publication date is the release date. The notes are written to
`release-notes.md` in the publish job only and are not uploaded as a release asset;
`ARTIFACTS.md` in the assets directory is the artifact manifest and is uploaded.

Before tagging, review the `CHANGELOG.md` section carefully because it becomes the
release-notes body verbatim.

## 3. Installation instructions (published in the release notes)

The generated notes include the full installation steps. Summary for the expected
artifacts:

### Windows x64 — Portable ZIP

1. Download `Locano-1.1.0-Windows-x64-Portable.zip` and `SHA256SUMS.txt` from the
   GitHub Release.
2. Verify the checksum in PowerShell:

   ```powershell
   Get-FileHash .\Locano-1.1.0-Windows-x64-Portable.zip -Algorithm SHA256
   Get-Content .\SHA256SUMS.txt
   ```

3. Extract the **entire** archive to a writable folder (for example `C:\Tools\Locano`)
   and run `LocanoAIStudio.exe`. Keep the `_internal` folder beside the executable.
4. On first launch, complete the setup wizard: confirm/select the user-supplied
   `llama-server.exe` (a CPU or CUDA build of llama.cpp), add GGUF model folders and
   optionally scan the library.
5. Optional portable data: create an empty file named `portable.flag` next to
   `LocanoAIStudio.exe` to keep data in `<exe folder>\data` instead of
   `%APPDATA%\LocalAIStudio`.

### Windows x64 — Installer EXE

1. Download `Locano-1.1.0-Windows-x64-Installer.exe` and `SHA256SUMS.txt`.
2. Verify the SHA-256 hash against `SHA256SUMS.txt`.
3. Run the installer. The default install is per-user and does not require
   administrator rights; an optional desktop shortcut is offered (Start Menu shortcuts
   and an uninstaller are always created).
4. Launch **Locano AI Studio** from the Start Menu or the optional desktop shortcut.
5. Uninstall from **Settings → Apps → Installed apps** (or the Start Menu uninstaller).
   Application files are removed; user data in `%APPDATA%\LocalAIStudio` (or a portable
   data folder) is kept.

Packages are unsigned; Windows SmartScreen may show a warning for a new, unrecognised
publisher. Download only from this repository's release page and verify checksums.

### From source

Requirements: Windows 10/11 x64 and Python 3.11+ (3.12 verified).

```powershell
git clone https://github.com/TahaNabavi/locano.git
cd locano

python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\python.exe run.py
```

Install `llama-server.exe` from llama.cpp and add a folder containing GGUF models, or
download models from inside the app via **Models → Download models**.

## 4. Known limitations to state in the release

These facts are reflected in `packaging/release_notes_template.md` and are verified
against the v1.1.0 code and README:

1. **Windows-only.** Windows 10/11 x64 is the only tested and supported platform. Some
   non-Windows fallbacks exist in the code, but DPAPI secrets, tray behaviour, startup
   registration and packaging target Windows.
2. **Single backend.** Only llama.cpp (`llama-server.exe`) is supported; the
   `BackendAdapter` interface leaves room for others but no other runtime is wired in.
3. **Legacy internal identifiers.** The visible Windows app name is Locano AI Studio and
   the executable is `LocanoAIStudio.exe`, but the Python package (`local_ai_studio`),
   default data directory (`%APPDATA%\LocalAIStudio`), environment variables
   (`LOCAL_AI_STUDIO_*`), startup registry value name and the version resource's
   CompanyName/LegalCopyright still use the original working name (`LocalAIStudio`).
4. **No model or backend bundling.** Users must supply `llama-server.exe` (with its
   DLLs) and GGUF models. Locano does not bundle or automatically download llama.cpp.
   There are no separate CPU/CUDA Locano packages; the same package works with either
   user-supplied llama.cpp build. An NVIDIA GPU alone does not enable CUDA inference.
5. **Markdown limits.** Raw HTML is escaped, remote images are not fetched (shown as
   `[image: alt text]`), and LaTeX math is not typeset (display math is shown as a
   labelled “Math · source” block).
6. **Playground history is in memory** for the current app session and is not saved.
7. **Performance history limits.** Live charts use an in-memory buffer bounded by the
   chart window and retention settings; only the newest 10 completed sessions are kept
   in SQLite. CSV export covers the selected session's samples.
8. **Server on exit.** The inference server is stopped when the app exits unless *keep
   server running on exit* is enabled.
9. **GPU support is NVIDIA-centric.** GPU metrics rely on NVML or `nvidia-smi` and
   **Monitor GPU metrics**. Offload is only reported when llama.cpp logs include offload
   information.
10. **No authentication on `llama-server`.** The app binds to `127.0.0.1` by default;
    non-loopback hosts require confirmation and are unsafe on untrusted networks.
11. **Hugging Face dependency.** Search, browsing and downloads need internet access
    and depend on Hugging Face availability. Gated/private repositories require a
    read-only Hugging Face token.
12. **Unsigned Windows packages.** No code-signing certificate is configured;
    SmartScreen warnings are expected.
13. **No auto-update, crash reporting or telemetry.** Updates are manual.

## 5. Release artifacts

| Artifact | How it is produced | Notes |
| --- | --- | --- |
| `Locano-1.1.0-Windows-x64-Portable.zip` | Release/Build workflow (`build_windows.py` → `validate_artifacts.py --run-smoke`) | `LocanoAIStudio.exe`, `_internal\`, `LICENSE`, `README.txt` at the ZIP root. |
| `Locano-1.1.0-Windows-x64-Installer.exe` | Release/Build workflow (Inno Setup 6 via `packaging/locano.iss`), then silent install/smoke/uninstall validation | Per-user Inno Setup installer; same files installed under the chosen directory. |
| `SHA256SUMS.txt` | `scripts/build/generate_checksums.py` | `<sha256>  <filename>` lines, ASCII, LF; verified in `collect` and again in `publish`. |
| `ARTIFACTS.md` | `scripts/build/generate_release_notes.py` | Artifact manifest table (files, types, sizes, hashes, package descriptions, requirements). Generated in the publish job and uploaded with the release. |
| Source code (ZIP / tar.gz) | Generated automatically by GitHub for the tag | Not produced by this workflow. |
| GitHub release notes | Generated in the publish job | Not a release asset; stored as the release body. |
| Workflow diagnostics | Uploaded by `build.yml` | Retention 7 days; not release assets. |

**Do not publish as release assets:** `.venv/`, `build/`, `dist/`, `release/` folders,
`studio.db`, `secrets.dat`, `settings.json` from a real profile, logs, `*.gguf` models,
`llama-server.exe` / llama.cpp binaries, CUDA runtime DLLs, or anything containing
personal information. The packaging scripts exclude these defensively and validation fails
if any forbidden file is found.

### Local packaging commands (optional, after approval)

Requires `requirements-dev.txt` installed in `.venv` and Inno Setup 6 for the installer.

```powershell
# Tests, PyInstaller build, packaged smoke test, portable ZIP and installer EXE,
# followed by artifact validation (silent install/smoke/uninstall for the installer)
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Variant both

# Checksums and release notes (manual dry run; GitHub generated notes are omitted)
.venv\Scripts\python.exe scripts\build\generate_checksums.py --dir release
.venv\Scripts\python.exe scripts\build\generate_checksums.py --dir release --check release\SHA256SUMS.txt
.venv\Scripts\python.exe scripts\build\generate_release_notes.py --version 1.1.0 --tag v1.1.0 `
  --assets-dir release --manifest release\ARTIFACTS.md --output release-notes.md
```

Before publishing, extract the Portable ZIP into a clean folder on a Windows machine
without the repository/virtual environment and run `LocanoAIStudio.exe`. Test the
installer on a clean profile as well (install, launch, uninstall, confirm user data is
kept).

## 6. Pre-release checklist

### Owner decisions (resolve before tagging)

- [ ] **License copyright holder.** `LICENSE` is the existing MIT license with
  `Copyright (c) 2026 LocalAIStudio`. Confirm whether the copyright line should stay as
  `LocalAIStudio`, change to the maintainer, or change to another legal entity.
  `pyproject.toml` (`authors`) and `packaging/version_info.txt` (`CompanyName`,
  `LegalCopyright`) contain the same name; changing them requires owner approval and a
  separate commit.
- [ ] **Internal identifiers.** Approve releasing v1.1.0 as **Locano AI Studio** with the
  remaining legacy identifiers (package `local_ai_studio`, `%APPDATA%\LocalAIStudio`
  data directory, `LOCAL_AI_STUDIO_*` variables, startup registry value name and version
  resource CompanyName/LegalCopyright), or schedule their migration before release.
- [ ] **Release date.** Approve the release date and update `CHANGELOG.md`
  (`## [1.1.0] - Unreleased` → `## [1.1.0] - YYYY-MM-DD`).
- [ ] **Binary release scope.** Confirm both variants (Portable ZIP and Installer EXE)
  should be published, and approve the unsigned-package caveat.
- [ ] **Repository settings.** Confirm the remote
  (`https://github.com/TahaNabavi/locano.git`), that GitHub Actions are enabled, and
  that private vulnerability reporting is enabled under
  **Settings → Security → Code security and analysis** (required for the reporting link
  in `SECURITY.md` and the issue chooser).
- [ ] **Release protection (recommended).** Configure required reviewers for the
  `release` environment and tag protection for `v*` tags, and enable required CI checks
  on `main`.
- [ ] **Usage questions channel (optional).** Enable GitHub Discussions if desired;
  `SUPPORT.md` points to Discussions when available and otherwise asks users to open an
  issue.

### Repository and documentation checks

- [ ] `git status` shows only intended files; no `.venv/`, `build/`, `dist/`,
  `release/`, `*.gguf`, `studio.db`, `secrets.dat`, `portable.flag`, logs, `.env` files
  or caches are staged.
- [ ] Initial commit(s) created on `main` (the repository currently has no commits) and
  pushed by the owner after review.
- [ ] `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `SUPPORT.md`,
  `docs/CI_CD.md` and the GitHub templates render correctly on GitHub.
- [ ] Version string `1.1.0` is consistent in `pyproject.toml`,
  `local_ai_studio/__init__.py`, `packaging/version_info.txt`, README, CHANGELOG and
  release docs.
- [ ] `LICENSE` is unchanged from the existing MIT file unless the owner approved an
  edit.
- [ ] Secret and personal-path scan is clean.
- [ ] Screenshots in `docs/images/` are genuine, contain no personal paths or private
  content, and match the text in the README and `docs/images/README.md`.
- [ ] The README Option B text matches the artifacts the workflows actually produce.

### Build and test verification

- [ ] `python -m pip install -r requirements-dev.txt` succeeds on a clean Windows
  Python 3.12 environment (and Python 3.11 in the CI matrix).
- [ ] `python -m compileall -q local_ai_studio tools tests scripts run.py` succeeds.
- [ ] `python tools/check_icons.py` succeeds.
- [ ] `python scripts/build/validate_version.py` and
  `python scripts/build/validate_packaging.py` succeed.
- [ ] `python -m pytest -q` passes in full (last local run before this pipeline work:
  **359 passed**; re-run after any change).
- [ ] **CI** workflow passes on GitHub (Windows Python 3.11 + 3.12, packaging config,
  portable smoke build).
- [ ] `powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Variant both`
  completes locally (or the local portable build plus a manual **Build** workflow run
  with `variants: both`), including packaged smoke tests and installer
  install/uninstall validation.
- [ ] Optionally run the **Build** workflow manually with `variants: both`, download
  `locano-release-assets`, verify `SHA256SUMS.txt`, and inspect `locano-diagnostics-*`
  if anything fails.
- [ ] Extract the Portable ZIP into a clean folder on a Windows machine without the
  repository or virtual environment; launch `LocanoAIStudio.exe`, confirm the window
  title reads “Locano AI Studio”, backend validation works with `llama-server.exe`, and
  a GGUF model can be loaded and chatted with.
- [ ] Run the Installer EXE on a clean profile: confirm installation without admin
  rights, Start Menu/optional desktop shortcut, launch, uninstall, and that user data
  outside the install directory is preserved.
- [ ] Verify the SHA-256 values in `SHA256SUMS.txt` match both downloaded packages.

### Publishing (owner only, after every item above)

- [ ] Merge the approved release commit to `main`, then create and push the tag:

      git tag -a v1.1.0 -m "Locano v1.1.0"
      git push origin v1.1.0

  Pushing the `v1.1.0` tag triggers **Release**, which builds and validates both
  variants, generates checksums/notes/manifest and publishes the release titled
  **`Locano v1.1.0`**. Alternatively, push the tag first and dispatch **Release**
  manually with `tag: v1.1.0` and `publish: true`.
- [ ] Or, for a dry run without publishing: Actions → **Release** → `tag: v1.1.0`,
  `publish` unchecked → download `locano-release-assets` and review the logs.
- [ ] Post-publish: check the release page title (`Locano v1.1.0`), links, download
  links, `SHA256SUMS.txt`, `ARTIFACTS.md`, that the release is marked **Latest** (not
  pre-release), and that README/CHANGELOG links resolve. Publish nothing if any
  workflow step failed.

## 7. Automation notes

- `.github/workflows/ci.yml` runs the test matrix (Windows, Python 3.11 + 3.12),
  packaging configuration validation, and a portable smoke build through the reusable
  build workflow. CI never publishes a release.
- `.github/workflows/build.yml` is a reusable workflow (`workflow_call`) and a manual
  `workflow_dispatch` build. It validates version/packaging, builds the PyInstaller
  bundle once, packages selected variants in a matrix, validates each artifact, writes
  and verifies `SHA256SUMS.txt`, and uploads workflow artifacts only. It never creates
  tags or releases.
- `.github/workflows/release.yml` runs on `v*` tag pushes and manual dispatch. It
  validates the tag, source versions and that the tag commit is on `main`; refuses to
  overwrite an existing release; calls `build.yml` with both variants; verifies
  checksums; generates notes and `ARTIFACTS.md`; and publishes through `gh release
  create` in a `contents: write` publish job guarded by the `release` environment.
- No workflow uploads to a package registry, stores signing secrets or publishes from
  pull requests/main pushes. Signing remains future work.
- Full details, inputs, artifact validation rules, CPU/CUDA notes and troubleshooting are
  in [`docs/CI_CD.md`](CI_CD.md).
