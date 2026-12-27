# Limitations and notes

- **Math rendering.** LaTeX-style math in chat is not typeset with a math renderer.
  Display math (`$$ ... $$`) is shown as an escaped, labelled “Math · source” block and
  single-`$` text is left as ordinary text.
- **Markdown images.** Remote images in model output are not downloaded; they are shown
  as `[image: alt text]` to avoid unexpected network requests.
- **Playground request history** is kept in memory for the current app session only; it
  is not written to the database.
- **Performance history** uses an in-memory ring buffer limited by the chart window and
  retention settings. Completed sessions are saved to SQLite (newest 10) and CSV export
  covers the samples shown for the selected live or historical session.
- **Server persistence on exit.** The inference server is stopped on exit unless *keep
  server running on exit* is enabled; use that option if you mainly use Locano as a
  server front end.
- **Single backend.** Only llama.cpp (`llama-server.exe`) is supported. Ollama,
  LM Studio and other runtimes are not wired in, although the adapter interface leaves
  room for them.
- **GGUF metadata** is limited to what the file header contains; missing values (for
  example a missing general name or architecture) are displayed as unknown.
- **GPU offload confirmation** depends on llama.cpp log lines. If a build does not log
  layer offload information, the UI says it could not be confirmed rather than
  claiming GPU use.
- **Windows-first.** The DPAPI secret store, tray behaviour, startup registry entry and
  packaging target Windows. Core code contains some non-Windows fallbacks, but other
  platforms are not tested and are not supported for v1.2.0.
- **Non-loopback hosts** are allowed after confirmation, but `llama-server` has no
  built-in authentication; do not expose it to untrusted networks.
- **Legacy internal identifiers.** The visible Windows app name is Locano AI Studio and
  the packaged executable is `LocanoAIStudio.exe`, but several internal identifiers keep
  the original working name for compatibility: the Python package (`local_ai_studio`),
  the default data directory (`%APPDATA%\LocalAIStudio`), environment variables
  (`LOCAL_AI_STUDIO_*`), the Windows startup registry value name and the version
  resource's CompanyName/LegalCopyright fields (pending the copyright-holder decision).
- **Hugging Face availability.** Search and downloads depend on the Hugging Face Hub and
  its CDN; gated or private repositories need a token with access. Download
  verification uses SHA-256 when the repository publishes LFS metadata.
- **Prebuilt packages are not committed.** When a release is published, download the
  Portable ZIP or Installer EXE from GitHub Releases (see [`docs/CI_CD.md`](CI_CD.md));
  otherwise build them with `packaging\build.ps1` or run from source.
