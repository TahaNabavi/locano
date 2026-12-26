# Documentation images

This folder contains the images used in the project README. All files here are either
existing Locano brand artwork or genuine screenshots of the running application. No
mock-ups or placeholder images are used.

## Files

| File | What it shows | Source |
| --- | --- | --- |
| `banner.webp` | Locano banner artwork with the app preview (3840×2160 WebP) | Exact copy of `assets/banner.webp` (existing Locano brand asset) |
| `screenshot-overview.png` | **Overview** page: HUD cards for the loaded model and inference backend, live CPU/RAM/GPU/VRAM tiles, no model loaded | Real app capture (`--smoke-test`), see below |
| `screenshot-models.png` | **Models** page with one scanned GGUF model, metadata and recommended runtime settings | Real app capture (`--smoke-test`), see below |
| `screenshot-chat.png` | **Chat** page in the empty "Start a conversation" state with generation settings | Real app capture (`--smoke-test`), see below |
| `screenshot-playground.png` | **Playground** page in its initial state before any run | Real app capture (`--smoke-test`), see below |
| `screenshot-server.png` | **Server** page with the backend detected and the server stopped, including API examples | Real app capture (`--smoke-test`), see below |
| `screenshot-runtime.png` | **Multi-Model Runtime** page: instance tiles, resource intelligence tiles, live monitor charts, budgets/policies controls and empty instance/log panels | Real app capture (`--smoke-test`), see below |
| `screenshot-performance.png` | **Performance** page with live CPU, memory, GPU and VRAM readings and charts | Real app capture (`--smoke-test`), see below |
| `screenshot-neural.png` | **Neural Studio** page with the under-development banner, capability banner settled to "Detected", GGUF model metadata and architecture overview | Real app capture (same build, after the capability probe settled), see below |
| `screenshot-splash.png` | **Startup splash** (620×404) showing the real initialization stages while the backend probe runs | Real app capture (`--smoke-test`) |

## Provenance of the screenshots

- **Captured:** 2026-12-26, from the v1.2.0 source tree on Windows 11 x64.
- **Method:** the application's built-in smoke test with a real visible window (not the
  `offscreen` Qt platform plugin, which can garble glyphs on Windows), using a fresh
  isolated data directory:

  ```powershell
  $env:LOCAL_AI_STUDIO_HOME = "<fresh temporary data folder>"
  .venv\Scripts\python.exe -m local_ai_studio --smoke-test --smoke-out "<output folder>"
  ```

  The run wrote `smoke-report.txt` with version `1.2.0` and `RESULT: PASS`. The
  1400×900 page screenshots from that run were copied here unchanged and renamed from
  `page-*.png` to `screenshot-*.png`; `page-splash.png` was copied as
  `screenshot-splash.png` at its native 620×404 size. `screenshot-neural.png` was
  captured from the same v1.2.0 build at 1400×900 after waiting for the real backend
  capability probe to settle (`Detected`) instead of the mid-probe skeleton state that
  the smoke run's page capture shows.
- **State during capture:** fresh, isolated data directory (`LOCAL_AI_STUDIO_HOME`);
  no saved conversations or presets; the default model folder resolved to a local
  `C:\AI\models` folder containing one model,
  `qwen2.5-1.5b-instruct-q4_k_m.gguf` (Qwen2.5-1.5B-Instruct, Q4_K_M); NVIDIA GeForce
  RTX 3050 6 GB Laptop GPU visible through NVML; llama.cpp `llama-server` 1.2.0-dev
  (build 13512, CUDA) detected at `C:\AI\llama.cpp\llama-server.exe`.
- **What they deliberately do not show:** no model is loaded and the server is stopped,
  because the smoke test does not start a loaded model or generate a response. The
  screenshots contain only generic `C:\AI\...` paths and no personal information,
  conversations or tokens. The **Settings** page capture was not included because its
  data-folder field displays the machine-specific temporary profile path.
- **In-app title:** the captures show the current **Locano AI Studio** name and
  `v1.2.0` version label in the sidebar (see the naming note in the
  [README](../../README.md#introduction) for the internal identifiers that keep the
  original working name).

## Screenshots not yet supplied

The following states are implemented in the application but are not shown in the
current documentation images. They are intentionally left out rather than faked; add
real captures when available:

- An active conversation with a streaming reply, Markdown code blocks, a reasoning
  block and the conversation history populated (requires a loaded model or a
  representative local test conversation with no sensitive content).
- A running `llama-server` with live logs, GPU-offload confirmation and a loaded model.
- A running multi-model Runtime instance with queue, budget or alert activity.
- A download in progress in **Models → Download models** (progress, speed, ETA, resume
  controls).
- **Settings** sections (General, Model folders, Inference, Chat, Performance, Advanced),
  the first-run **Setup wizard**, the Obsidian (`midnight`) theme, alternative accents
  and the system tray menu.

### Capturing additional screenshots

1. Use a clean profile (`LOCAL_AI_STUDIO_HOME` pointing at a fresh temporary folder) or
   a profile that contains no private data.
2. Use only generic paths in the UI (for example `C:\AI\models` and `C:\AI\llama.cpp`).
   Do not show your Windows username, personal folders, Hugging Face tokens, private
   conversations or machine-specific identifiers.
3. Capture from the real application window (for example Windows `Win+Shift+S` or the
   app's `--smoke-test --smoke-out <dir>` page captures). Do not use offscreen rendering
   for documentation images on Windows.
4. Prefer 1400×900 or larger PNGs, crop to the application, and keep the UI text
   readable.
5. Save under `docs/images/` as `screenshot-<page>.png`, add the file to the table
   above and link it from the README.
6. Never commit screenshots that contain secrets, `.env` contents, tokens, emails,
   personal paths or someone else's conversation content.
