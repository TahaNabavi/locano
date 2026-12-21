---
name: Bug report
about: Report a reproducible problem with Locano
title: "[Bug]: "
labels: ["bug", "needs triage"]
assignees: []
---

<!--
Before submitting:
- Search existing issues to avoid duplicates.
- Remove tokens, API keys, personal paths, usernames, private prompts and conversations
  from logs, screenshots and attachments.
- Do NOT attach studio.db, secrets.dat, real settings.json profiles, .env files, model
  weights or virtual environments.
- For security vulnerabilities, use the private advisory link instead of this template:
  https://github.com/TahaNabavi/locano/security/advisories/new
-->

## Bug description

<!-- A clear and concise description of what is wrong. -->

## Steps to reproduce

1.
2.
3.

## Expected behaviour

<!-- What you expected to happen. -->

## Actual behaviour

<!-- What actually happened. Include the exact error message or text you saw. -->

## Environment

- **Locano AI Studio version** (output of `python -m local_ai_studio --version` or
  `LocanoAIStudio.exe --version`; v1.0.0 prints `Locano AI Studio 1.0.0`):
- **Installation:** <!-- source checkout / packaged Windows bundle / other -->
- **Operating system:** <!-- e.g. Windows 11 x64 (build ...) -->
- **Python version** (source installs only; output of `python --version`):
- **Inference backend:** `llama-server.exe --version` output or "not detected":
- **Model** (name, quantisation, file size; only if relevant):
- **GPU / driver** (only if the bug involves metrics or GPU offload):
- **Relevant settings:** <!-- e.g. host/port, context size, GPU layers, theme, preset -->

## Logs and diagnostics

<!--
Paste only the relevant lines from %APPDATA%\LocalAIStudio\logs\app.log (or the
portable/log folder shown in Settings > Advanced) and, for server issues, the output
shown on the Server page. Remove tokens, personal paths and conversation content first.
Write "none" if there are no logs.
-->

```text

```

## Screenshots or recordings

<!--
Optional. Real screenshots of the running application are welcome. Redact personal
information first. Do not include mock-ups or screenshots from other apps.
-->

## Additional context

<!-- Anything else that helps: when it started, workarounds tried, resetting settings, etc. -->

## Checklist

- [ ] I searched existing issues and this is not a duplicate.
- [ ] I reproduced the problem on the latest version or current `main`.
- [ ] I included the version, environment and steps to reproduce.
- [ ] I removed tokens, personal paths, private conversations and other sensitive data.
- [ ] I did not attach `studio.db`, `secrets.dat`, `.env` files, model weights or virtual environments.
- [ ] This is a bug report, not a security vulnerability (those go through SECURITY.md).
