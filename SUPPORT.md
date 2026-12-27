# Support

Thanks for using Locano. This page explains where to get help, how to report a bug
or request a feature, and what to check first.

Locano is a volunteer-maintained, local-first Windows desktop application for managing
and running GGUF models with `llama.cpp`. Support is provided on a best-effort basis
through GitHub; there is no paid support, SLA or private help desk.

## Before asking for help

Most problems are covered by the [Troubleshooting guide](docs/TROUBLESHOOTING.md).
A quick checklist:

- **Run from source or from a release bundle?** Confirm which one and the version
  (`python -m local_ai_studio --version` or `LocanoAIStudio.exe --version`). In v1.2.0
  this prints `Locano AI Studio 1.2.0`.
- **Is `llama-server.exe` installed and working?** Run `llama-server.exe --version` and
  `llama-server.exe --help` in a terminal. Locano does not ship llama.cpp or any model
  files. Keep llama.cpp's DLLs next to the executable, and point Locano to the path in
  **Settings → Inference** or with `LOCAL_AI_STUDIO_LLAMA_SERVER`.
- **Is the log readable?** Check `%APPDATA%\LocalAIStudio\logs\app.log` (or
  `<portable folder>\data\logs\app.log` in portable mode). Set the log level to `DEBUG`
  in **Settings → Advanced** for more detail.
- **Is the problem with a specific model?** Try a small, known-good GGUF file and
  include the model name/quantisation. Use **Validate file** on the Models page and
  make sure all split shards are present.
- **Did you change settings?** **Settings → Advanced → Reset all settings** restores
  defaults without deleting models, conversations, presets or logs.
- **Is the window hidden?** Check the system tray if *start minimized* or *close to
  tray* is enabled.

> **Security issues are not handled through public issues.** If you believe you found a
> vulnerability, follow [SECURITY.md](SECURITY.md) and report it privately.

## Where to ask

| I want to… | Where |
| --- | --- |
| Report a reproducible bug | [Open a bug report](https://github.com/TahaNabavi/locano/issues/new?template=bug_report.md) |
| Suggest a feature or improvement | [Open a feature request](https://github.com/TahaNabavi/locano/issues/new?template=feature_request.md) |
| Ask a usage question | Read [Questions and troubleshooting](#questions-and-troubleshooting) below; if you still need help, use GitHub Discussions on the repository when enabled, otherwise open a bug report describing the question as a usage problem |
| Report a security vulnerability | [Private vulnerability report](https://github.com/TahaNabavi/locano/security/advisories/new) — see [SECURITY.md](SECURITY.md) |
| Contribute a fix or feature | Read [CONTRIBUTING.md](CONTRIBUTING.md) and open a pull request |
| Read the documentation | [README.md](README.md) · [CHANGELOG.md](CHANGELOG.md) · [docs/RELEASE_PREPARATION.md](docs/RELEASE_PREPARATION.md) |

The issue chooser links to the bug report and feature request templates and to this
support guide. Security reports must use the private advisory link above, never a public
issue.

## Reporting a bug

Please use the [bug report template](https://github.com/TahaNabavi/locano/issues/new?template=bug_report.md).
A useful report includes:

1. **What happened** and **what you expected** to happen.
2. **Exact steps to reproduce**, including the model (name and quantisation), backend
   version (`llama-server.exe --version`) and settings that matter (host/port, GPU
   layers, context size).
3. **Environment**: Locano version, Windows version, Python version (for a source
   install), GPU/driver and whether it is a source install or the packaged bundle.
4. **Relevant logs**: the lines around the failure from `logs\app.log` and, for server
   problems, the output shown on the **Server** page. A full log is only needed if the
   maintainers ask for it.
5. **Screenshots** of the application if the issue is visual. Capture real screenshots
   from the running app.

Before posting, **remove secrets and personal information**:

- Hugging Face tokens (`hf_...`), API keys, passwords and anything from `secrets.dat`.
- Your Windows username and personal paths (for example in file paths, logs or
  screenshots).
- Private prompts, conversations or exported chats unless they are essential to the
  bug.
- Screenshots of other applications or personal files.

Never attach `studio.db`, `secrets.dat`, a real `settings.json` profile, `.env` files,
model weight files or virtual environments. A minimal synthetic reproduction is far
more useful than a full private profile.

## Requesting a feature

Use the [feature request template](https://github.com/TahaNabavi/locano/issues/new?template=feature_request.md).
Explain the problem you are trying to solve, your proposed solution, which existing
features or pages it relates to, and any alternatives you considered. Feature requests
are discussed on GitHub before implementation; please check the
[roadmap](docs/PROJECT_STATUS.md#roadmap) and existing issues first. Large features, new
dependencies, additional inference backends and visible UI redesigns should be agreed
in an issue before a pull request is opened.

Features that conflict with the project's local-first, privacy-respecting design (for
example telemetry, cloud accounts or silently fetching remote content) are unlikely to
be accepted.

## Questions and troubleshooting

If you are not sure whether something is a bug, look at the
[troubleshooting guide](docs/TROUBLESHOOTING.md) and the
[known limitations](docs/LIMITATIONS.md) first. The most common causes are:

| Symptom | First thing to check |
| --- | --- |
| Backend unavailable / server never starts | `llama-server.exe` path, its DLLs, port availability, startup timeout, model size vs. RAM/VRAM |
| Model missing or invalid | All split shards present, folder added in **Settings → Model folders**, rescan, **Validate file** |
| GPU metrics show “Unavailable” | NVIDIA GPU with NVML or `nvidia-smi`, **Monitor GPU metrics** enabled |
| Download fails (401/403) | Gated repository needs a read-only Hugging Face token in **Settings → General** |
| Window missing after launch | Check the tray icon; *start minimized* / *close to tray* may be enabled |
| Garbled text in smoke-test screenshots | Use a real display for captures; offscreen Qt rendering can garble glyphs on Windows |

If none of that helps, open a bug report or a question issue with the details above
(redacted). Please do not send private messages to maintainers' personal accounts.

## What to expect

- **Issues** are triaged when maintainers have time. Incomplete reports may be labelled
  as needing information and closed if there is no response after a reasonable period.
- **Pull requests** are reviewed against [CONTRIBUTING.md](CONTRIBUTING.md); CI must be
  green and behaviour changes need tests.
- **Security reports** are handled privately as described in [SECURITY.md](SECURITY.md).
- **Out-of-scope requests** — support for third-party backends not implemented in the
  code, help with `llama.cpp` itself, model quality complaints or requests for features
  the project deliberately excludes — may be closed with a short explanation. For
  `llama.cpp`/model problems, use the upstream llama.cpp and model provider channels.

## Related documents

- [README.md](README.md) — project overview and documentation index
- [docs/INSTALLATION.md](docs/INSTALLATION.md) — end-user installation guide
- [docs/USAGE.md](docs/USAGE.md) — setup, first model and command-line options
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — settings, defaults and data locations
- [docs/FEATURES.md](docs/FEATURES.md) — full feature overview
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — common problems and fixes
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — known limitations and notes
- [CONTRIBUTING.md](CONTRIBUTING.md) — development setup, conventions, pull requests
- [SECURITY.md](SECURITY.md) — vulnerability reporting and sensitive data handling
- [CHANGELOG.md](CHANGELOG.md) — release history
- [docs/RELEASE_PREPARATION.md](docs/RELEASE_PREPARATION.md) — release notes draft and
  pre-release checklist
