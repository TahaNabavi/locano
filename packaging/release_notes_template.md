# Locano {{TAG}}

**Locano — Your Local AI Manager** is a local-first Windows desktop workspace for
discovering, running and chatting with GGUF models through llama.cpp. This release
contains the Windows x64 desktop packages built from tag `{{TAG}}`.

{{CHANGELOG_NOTE}}

{{ADDED_SECTION}}

{{CHANGED_SECTION}}

{{FIXED_SECTION}}

{{OTHER_SECTION}}

## Supported build variants

{{VARIANTS_TABLE}}

Only the artifacts listed in `{{CHECKSUMS_FILE}}` and in the download table below are
published for this release. Variants that were not built or failed validation are not
included.

## Downloads

{{ARTIFACTS_TABLE}}

## CPU vs CUDA

Locano does **not** bundle llama.cpp or any inference runtime. The same Locano package
works with a CPU build or a CUDA build of llama.cpp:

- **CPU** — use a CPU build of `llama-server.exe` from llama.cpp. It works without an
  NVIDIA GPU.
- **CUDA** — use a CUDA build of `llama-server.exe` and keep its CUDA runtime DLLs
  beside it. This requires a compatible NVIDIA driver and a CUDA-capable GPU. The mere
  presence of an NVIDIA GPU does not enable CUDA inference.
- **GPU metrics** — Locano reads NVIDIA utilisation, temperature and VRAM through NVML
  or `nvidia-smi`. Metrics work independently of whether inference uses CUDA.

There are no separate Locano "CPU" or "CUDA" packages because the backend is
intentionally user-supplied and configured in **Settings → Inference** (or with the
`LOCAL_AI_STUDIO_LLAMA_SERVER` environment variable). This preserves the application's
existing architecture and avoids shipping unverified third-party binaries.

## Locano Probe (optional)

The Locano Probe is an optional native GGML proxy DLL for real-time tensor capture
in Neural Studio. It is **not required** to run Locano and is published separately
from the application packages:

| Asset | Description |
| --- | --- |
| `Locano-Probe-Windows-x64.zip` | Proxy DLL (installed as `ggml-base.dll`), build manifest, checksums and installation instructions. |
| `Locano-Probe-SHA256.txt` | SHA-256 checksums for the Probe package. |
| `locano_probe.pdb` | (optional) Debugging symbols for the proxy DLL. |

The probe is built for **Windows x64** in **Release** configuration from the tagged
source, and its exports and build manifest are verified before publishing. It is a
binary proxy tied to a specific llama.cpp/GGML export set (recorded in
`manifest.json`) and works with a compatible user-supplied llama.cpp build — it does
not replace or bundle the original `ggml-base.dll`.

Installation and rollback steps are in [`docs/DLL_INSTALLATION.md`](../docs/DLL_INSTALLATION.md).
Capture is disabled by default; nothing is captured unless enabled in Neural Studio.

## Installation

### Portable ZIP

1. Download `Locano-{{VERSION}}-Windows-x64-Portable.zip` and `{{CHECKSUMS_FILE}}`.
2. Verify the SHA-256 hash (see below).
3. Extract the **entire** archive to a writable folder, for example `C:\Tools\Locano`.
4. Run `LocanoAIStudio.exe`. Keep the `_internal` folder next to the executable.
5. Optional portable data: create an empty file named `portable.flag` next to
   `LocanoAIStudio.exe`; settings, chats, logs and caches are then stored in
   `<exe folder>\data`. Otherwise data is stored in `%APPDATA%\LocalAIStudio`.

### Windows installer

1. Download `Locano-{{VERSION}}-Windows-x64-Installer.exe` and `{{CHECKSUMS_FILE}}`.
2. Verify the SHA-256 hash (see below).
3. Run the installer. The default install is per-user and does not require
   administrator rights; an optional desktop shortcut is offered.
4. Launch **Locano AI Studio** from the Start Menu or desktop.
5. Uninstall from **Settings → Apps → Installed apps**, or use the Start Menu
   uninstaller. User data in `%APPDATA%\LocalAIStudio` is kept.

The binaries are not code-signed. Windows SmartScreen may show a warning for a new,
unrecognised publisher; only download files from this repository's release page.

## Verify downloads

```powershell
Get-FileHash .\Locano-{{VERSION}}-Windows-x64-Portable.zip -Algorithm SHA256
Get-FileHash .\Locano-{{VERSION}}-Windows-x64-Installer.exe -Algorithm SHA256
Get-Content .\{{CHECKSUMS_FILE}}
```

Every hash must match the corresponding line in `{{CHECKSUMS_FILE}}`.

## System requirements

| Component | Requirement |
| --- | --- |
| Operating system | Windows 10 or Windows 11 x64. Other platforms are not supported. |
| Backend | User-supplied `llama-server.exe` from a CPU or CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp), with its DLLs in the same folder. |
| Models | One or more GGUF models (single-file or split shards). Models are not included. |
| GPU (optional) | NVIDIA GPU with a driver that supports NVML or `nvidia-smi` for metrics. CUDA inference requires a CUDA-enabled llama.cpp build and a compatible driver. |
| Internet | Only for Hugging Face search, browsing and downloads. Everything else works offline. |
| Source install | Python 3.11+ (3.12 recommended); see the README. |

## Known limitations

- Windows 10/11 x64 only; Linux and macOS builds are not produced or supported.
- Only the llama.cpp (`llama-server.exe`) backend is supported.
- llama.cpp and GGUF models are not bundled; users must supply both.
- Binaries are unsigned; Windows SmartScreen warnings are expected.
- No auto-update, crash reporting or telemetry is included.
- `llama-server` has no built-in authentication; Locano binds to `127.0.0.1` by default.
- GPU offload is only reported when llama.cpp logs include offload information.
- Playground request history is kept in memory for the current session only.
- Performance history keeps the newest 10 saved sessions.
- Several internal identifiers still use the original `LocalAIStudio` name (the Python
  package, `%APPDATA%\LocalAIStudio` and `LOCAL_AI_STUDIO_*` variables); see the README.
- LaTeX math is not typeset in chat, and remote Markdown images are not fetched.

## Full changelog

{{GENERATED_NOTES}}

## Project links

- Repository: {{REPO_URL}}
- Documentation: {{REPO_URL}}#readme
- Issues: {{REPO_URL}}/issues
- Security policy: {{REPO_URL}}/security/policy
- License: MIT

## Thank you

Thanks to everyone who tests, reports issues and contributes to Locano, and to the
llama.cpp, Qt/PySide6 and Hugging Face communities.
