# Installing Locano AI Studio

Locano AI Studio is a local-first Windows desktop application for discovering,
downloading, running and chatting with GGUF language models through
[llama.cpp](https://github.com/ggml-org/llama.cpp). This guide walks an ordinary
Windows user through downloading, installing and running the application.

No C++ knowledge is required. You do not need to compile anything.

---

## 1. Requirements

| Component | Requirement |
| --- | --- |
| Operating system | Windows 10 or Windows 11 (64-bit). |
| llama.cpp backend | `llama-server.exe` from a CPU or CUDA build of llama.cpp (you supply this; Locano does not bundle it). Keep its DLLs in the same folder as the executable. |
| Models | One or more GGUF models (single-file or split shards). Models are not included. |
| Internet | Required only for Hugging Face search, browsing and downloads. Everything else works offline. |
| GPU (optional) | An NVIDIA GPU with NVML / `nvidia-smi` for GPU metrics. CPU-only inference works without a GPU. An NVIDIA GPU alone does not enable CUDA inference — the llama.cpp build must support CUDA. |

---

## 2. Download Locano

Download the application package from the [GitHub Releases](https://github.com/TahaNabavi/locano/releases) page:

| File | Description |
| --- | --- |
| `Locano-1.2.0-Windows-x64-Portable.zip` | Standalone portable package — extract and run. No installer or admin rights needed. |
| `Locano-1.2.0-Windows-x64-Installer.exe` | Per-user Inno Setup installer with Start Menu shortcuts. |
| `SHA256SUMS.txt` | SHA-256 checksums for the packages above. |

### Verify the download (recommended)

Open PowerShell in the folder where you downloaded the files and run:

```powershell
Get-FileHash .\Locano-1.2.0-Windows-x64-Portable.zip -Algorithm SHA256
Get-Content .\SHA256SUMS.txt
```

Compare the printed hash with the matching line in `SHA256SUMS.txt`. They must match.
Do not run a package whose hash does not match.

Binaries are unsigned, so Windows SmartScreen may warn about an unknown publisher.
Download only from this repository's release page.

---

## 3. Install or extract

### Option A — Portable ZIP (recommended to try first)

1. Extract the **entire** archive to a writable folder, for example `C:\Tools\Locano`.
2. Keep the `_internal` folder next to `LocanoAIStudio.exe` — the app will not run without it.
3. Run `LocanoAIStudio.exe`.

Optional portable data: create an empty file named `portable.flag` next to
`LocanoAIStudio.exe`. The app then stores settings, chats, logs and caches in
`<exe folder>\data` instead of `%APPDATA%\LocalAIStudio`.

### Option B — Installer EXE

1. Run `Locano-1.2.0-Windows-x64-Installer.exe`.
2. The default install is per-user and does not require administrator rights.
3. Launch **Locano AI Studio** from the Start Menu (or the optional desktop shortcut).
4. Uninstall later from **Settings → Apps → Installed apps** or the Start Menu
   uninstaller. User data in `%APPDATA%\LocalAIStudio` is kept.

---

## 4. Download and install models

Locano does not include models. You need GGUF files:

- **From your computer:** place `.gguf` files in any folder, then add that folder in
  **Models → Folders**. Locano scans it and reads metadata (architecture, size,
  quantisation, context length) directly from each file.
- **From Hugging Face:** open **Models → Download models**, search or paste a
  repository URL/ID, choose a GGUF file and a download folder, then confirm the
  download. Downloads show progress, speed and ETA and support pause/resume.
  Public repositories work without a token; gated or private repositories need a
  Hugging Face read token saved in **Settings → General**.

---

## 5. Configure the runtime (llama-server)

On first launch the **Setup wizard** helps you:

1. **Backend** — Locano detects `llama-server.exe` automatically. If none is found,
   point it at the `llama-server.exe` from your llama.cpp build (CPU or CUDA).
   You can skip and set it later in **Settings → Inference**.
2. **Model folders** — add one or more folders containing `.gguf` files.
3. **Finish** — optionally start the library scan.

`llama-server.exe` is discovered in this order:

1. The `LOCAL_AI_STUDIO_LLAMA_SERVER` environment variable (if set)
2. `C:\AI\llama.cpp\llama-server.exe`
3. `C:\llama.cpp\llama-server.exe`
4. `C:\Program Files\llama.cpp\llama-server.exe`
5. Anything named `llama-server.exe` on `PATH`

You can override the path anytime in **Settings → Inference**. Locano probes the
executable for its real version and supported flags, and only passes flags the
installed build actually supports.

---

## 6. Run local inference

On launch a short HUD splash screen lists the real initialization stages (settings,
database, credential store, theme, hardware monitor, backend probe and workspace pages)
and closes as soon as the main window is ready.

1. Select a model in the library and choose **Load model**.
2. Locano starts `llama-server.exe` on `http://127.0.0.1:8080` (configurable), waits
   for the health endpoint and shows the live state on the **Server** page.
3. Open **Chat** or **Playground** to send prompts. Chat keeps conversations (when
   "save conversations" is enabled); Playground is for ad-hoc runs with request and
   response inspection.
4. To run several models side by side, open **Runtime**. Each instance gets its own
   process, port, health checks and log buffer; the same page shows resource
   telemetry, budgets, policies and queue state.

Keyboard shortcuts: `Ctrl+1`…`Ctrl+6` switch pages, `Ctrl+N` starts a new chat,
`Ctrl+,` opens Settings.

---

## 7. Optional: Locano Probe (tensor capture)

The Locano Probe is an optional native DLL that captures real GGML tensor payloads
during inference for inspection in **Neural Studio**. It is not required for normal
use.

Install it separately from GitHub Releases:

- `Locano-Probe-Windows-x64.zip` — the proxy DLL (named `ggml-base.dll`), manifest,
  checksums and installation instructions.
- `Locano-Probe-SHA256.txt` — checksums for the package.

Full steps — back up your runtime, rename the original DLL, install the proxy,
verify capture, and roll back — are in:

- [`docs/PROBE_INSTALLATION.md`](PROBE_INSTALLATION.md) — user guide for the Probe.
- [`docs/DLL_INSTALLATION.md`](DLL_INSTALLATION.md) — step-by-step install tutorial.

Capture is disabled by default; nothing is captured unless you enable it.

---

## 8. Data and settings

By default the app stores data in `%APPDATA%\LocalAIStudio`:

| Path | Purpose |
| --- | --- |
| `settings.json` | Validated application settings |
| `studio.db` | Conversations, messages, presets, model index, downloads and metrics (SQLite) |
| `secrets.dat` | DPAPI-encrypted Hugging Face token (optional) |
| `logs\app.log` | Rotating application log |
| `cache\` | Cached backend capability results |

Settings are saved automatically and validated before saving; invalid values are
rejected and the previous value kept. Reset all settings in
**Settings → Advanced → Reset all settings** (models, conversations, presets and logs
are not deleted).

---

## 9. Troubleshooting

| Symptom | What to check |
| --- | --- |
| Backend unavailable / "File not found" | Install `llama-server.exe` from a llama.cpp release. Set the path in **Settings → Inference** or set `LOCAL_AI_STUDIO_LLAMA_SERVER`. Keep the DLLs that ship with llama.cpp next to the executable. |
| Server does not start or times out | Check the **Server** page logs. Confirm the port is free, raise the startup timeout, and try fewer GPU layers (`0` for CPU only) or a smaller context. |
| Port already in use | Change the port in **Settings → Inference**. |
| Model shows as invalid or missing | Use **Validate file** on the Models page and confirm all split shards are present. |
| GPU metrics show "Unavailable" | Enable **Monitor GPU metrics** in **Settings → Performance**. Requires an NVIDIA GPU with NVML or `nvidia-smi`. |
| App looks wrong after editing settings | Reset settings in **Settings → Advanced → Reset all settings**. |
| App fails at startup | Read `%APPDATA%\LocalAIStudio\logs\app.log` (or `logs\startup-error.log`). |

For more help, see [`SUPPORT.md`](../SUPPORT.md). For security issues, follow
[`SECURITY.md`](../SECURITY.md).

---

## 10. Release download links

| Asset | Description |
| --- | --- |
| `Locano-1.2.0-Windows-x64-Portable.zip` | Portable app package |
| `Locano-1.2.0-Windows-x64-Installer.exe` | Installer EXE |
| `Locano-Probe-Windows-x64.zip` | Optional Probe DLL package |
| `Locano-Probe-SHA256.txt` | Probe package checksums |
| `SHA256SUMS.txt` | App package checksums |

All are published on the [GitHub Releases](https://github.com/TahaNabavi/locano/releases)
page from a versioned tag.
