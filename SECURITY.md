# Security Policy

Locano is a local-first desktop application. It runs a local `llama-server` process,
stores conversations and settings on your computer, and can download models from
Hugging Face when you ask it to. This document explains which versions receive security
fixes, how to report a vulnerability privately, and how to use and contribute to the
project securely.

## Supported versions

| Version | Supported |
| --- | --- |
| 1.0.x (the 1.0 release line, starting with the planned first public release v1.1.0) | Yes — security fixes target the latest 1.0.x release once published |
| Earlier versions or unversioned development snapshots | No — no earlier public releases exist; unreleased snapshots are unsupported |

No public release has been tagged at the time this policy was prepared; v1.1.0 is the
first planned release. When a security fix is released, the changelog will describe the
impact and the fixed version. Always use the latest available release or the current
`main` branch.

## Reporting a vulnerability

**Please do not report security vulnerabilities through public GitHub issues,
discussions or pull requests.**

Use GitHub's private vulnerability reporting:

1. Go to the repository's **Security** tab on GitHub:
   <https://github.com/TahaNabavi/locano/security>
2. Choose **Report a vulnerability** to open a private advisory draft
   (direct link: <https://github.com/TahaNabavi/locano/security/advisories/new>).

Private reporting lets you share details with the maintainers before any public
disclosure. If private vulnerability reporting is not enabled for the repository, open
a minimal public issue asking the maintainers to provide a private channel — do not
include vulnerability details, proof-of-concept code or secrets in that issue.

This project does not publish a private security email address. Please do not send
reports to personal addresses or to third parties.

### What to include

- A clear description of the vulnerability and its potential impact.
- The affected Locano AI Studio version (output of `python -m local_ai_studio --version` or `LocanoAIStudio.exe --version`) and installation method (source or Windows bundle).
- Operating system and Python version, plus relevant hardware/backend details if the
  issue involves `llama-server`.
- Step-by-step reproduction instructions or a minimal proof of concept.
- Relevant logs or screenshots with **all tokens, personal paths, conversation content
  and other sensitive data removed**.
- Any suggested fix or mitigation, if you have one.

### What to expect

This is a volunteer-maintained project. Reports are reviewed and handled on a
best-effort basis; no fixed response or resolution time is guaranteed. Maintainers will
aim to acknowledge the report, confirm the impact, prepare a fix and coordinate
disclosure with you through the private advisory. Please give reasonable time for a fix
before publishing details. Credit will be given in the advisory/release notes unless you
prefer to remain anonymous.

## Scope

In scope:

- The Locano application code in this repository (`local_ai_studio/`, `run.py`,
  `tools/`).
- Packaging and build scripts (`packaging/`).
- Handling of secrets, local data, paths, network requests, model downloads, Markdown
  rendering and `llama-server` process arguments.

Out of scope for this repository:

- Vulnerabilities in `llama.cpp` / `llama-server` itself, GGUF model files or model
  providers, Hugging Face services, PySide6/Qt, Python or other third-party
  dependencies. Please report those to the respective upstream projects; if Locano's
  usage of a dependency makes an issue worse, report it here as well.
- Issues that require an attacker to already have full control of the user's Windows
  account or local machine, or that rely only on a malicious model performing its
  intended function without crossing a Locano trust boundary.
- Vulnerabilities in unsupported versions or modified builds.

## Security best practices

### For users

- **Keep the server on loopback.** The inference host defaults to `127.0.0.1`.
  `llama-server` has no built-in authentication, so anyone who can reach a non-loopback
  bind address can send prompts to your loaded model and read its responses. Binding
  beyond loopback requires confirmation and shows a warning; only do it on trusted
  networks, and never expose the port to the internet. Use a firewall or keep the
  default loopback setting.
- **Run as a normal user.** Locano does not need administrator rights. Launch at
  Windows sign-in is registered in the current user's `HKCU\...\Run` key.
- **Protect your Windows account.** Local data is stored under
  `%APPDATA%\LocalAIStudio` (or your portable folder): `settings.json`, `studio.db`,
  `secrets.dat`, `logs\` and `cache\`. `studio.db`, settings and logs are not encrypted;
  anyone with access to your Windows profile or the data folder can read them. The
  Hugging Face token in `secrets.dat` is encrypted with DPAPI for the current Windows
  user only.
- **Use least-privilege Hugging Face tokens.** If you save a token for gated or private
  repositories, use a read-only token with access only to the repositories you need.
  Remove it in **Settings → General** when it is no longer needed. If a token may have
  been exposed, revoke it in your Hugging Face account settings immediately and create
  a new one.
- **Download models from sources you trust.** Model files are data, not inert content:
  GGUF files can be large and malformed files may crash the backend. Locano validates
  downloaded paths, checks free disk space, and verifies size and (when published)
  SHA-256, but this does not guarantee that a model is safe or suitable.
- **Review custom backend arguments.** Extra arguments are passed only if the probed
  `llama-server` build lists them and they do not conflict with settings managed by
  Locano. Only pass flags you understand.
- **Sanitise before sharing.** Logs, `studio.db`, exported chats and screenshots may
  contain prompts, model output, file paths or machine details. Remove sensitive
  information before posting them in an issue or sharing them publicly.
- **Keep everything updated.** Update Locano, Windows, your NVIDIA driver (if you use
  GPU metrics) and `llama-server` from trusted official sources.
- **Prefer releases or verified clones.** Obtain Locano from the official repository or
  a release you trust. Build scripts execute local tools (`pytest`, `PyInstaller`) and
  the packaged executable, so review changes before running them.

### For contributors

- Never bypass or weaken existing safeguards: path containment checks (`is_subpath`),
  destination checks in the downloader, Markdown sanitisation, log redaction, DPAPI
  secret handling, confirmation for non-loopback binds, and probed-flag validation for
  backend arguments.
- Never launch a shell or interpolate user input into a command line. Backend
  arguments are passed as an argument list to the selected executable.
- Do not introduce remote resource loading in rendered model output (for example remote
  images, scripts, iframes or unsanitised HTML).
- New network requests must be explicit, user-facing features, documented in the
  README privacy section, and must not send local data anywhere else.
- Keep secrets out of logs, error messages, exceptions, telemetry and tests. Use
  synthetic values in tests.
- Add tests for security-relevant changes (path traversal attempts, malformed inputs,
  invalid settings, secret-store failures, unsafe Markdown/URLs, unsupported flags).

## Sensitive information handling

### Never commit

- API keys, Hugging Face tokens (`hf_...`), passwords, credentials, `.env` files, local
  environment files or `secrets.dat`.
- Local model files (`*.gguf`, `*.ggml`, `*.safetensors`), downloaded model folders,
  `data/`, `studio.db` or other runtime databases.
- Logs (`*.log`), `settings.json` copied from a real profile, screenshots containing
  personal paths, conversation content or tokens.
- Virtual environments (`.venv/`), build outputs (`build/`, `dist/`), caches or
  personal absolute paths.

The repository's `.gitignore` excludes these categories, but do not rely on it alone:
check `git status` and review your diff before committing.

### If sensitive information is committed or shared

1. Revoke/rotate the exposed credential immediately (for example, revoke the Hugging
   Face token). Treat it as compromised even if the commit is removed later.
2. Remove the data from the working tree and, if it was pushed, from Git history.
   History rewrites require coordination with maintainers and anyone with clones.
3. Check logs, CI artifacts and release assets for copies.
4. If the exposure affects other users, report it privately as described above.

### Handling reports and data

- Share vulnerability details only through the private advisory.
- Redact tokens, personal paths, usernames, prompts and conversation content from
  logs, screenshots and attachments.
- Test fixtures must use obviously fake values and temporary directories; never attach
  a real user's `studio.db`, `secrets.dat` or `settings.json`.

## Dependency and redistribution notes

Locano depends on third-party packages with their own licences and security practices
(see the [README](README.md#license)). PySide6 is distributed under LGPL-3.0 / GPL-2.0 /
GPL-3.0 (or commercial terms), and PyInstaller is used under GPL-2.0-or-later with the
bootloader exception. If you redistribute a packaged build, review the licence
obligations of the bundled components. Security fixes for `llama.cpp` and Python
dependencies should be applied by updating those upstream components; report their
vulnerabilities to the respective projects.
