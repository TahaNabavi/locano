Locano AI Studio {{VERSION}} - {{PACKAGE_TYPE}}
====================================================

This package was built for Windows 10/11 x64. It contains the Locano AI Studio
application, its bundled Qt runtime and supporting Python libraries. It does not
contain llama.cpp, llama-server.exe or any GGUF model files.

This package variant: {{VARIANT}}

RUN
---
- Portable ZIP: extract the ENTIRE archive to a writable folder (for example
  C:\Tools\Locano) and run LocanoAIStudio.exe. Keep the _internal folder next to
  the executable.
- Installer: launch Locano AI Studio from the Start Menu or the optional desktop
  shortcut created by the installer.

On first launch, the Setup wizard explains how to select llama-server.exe, add
model folders and scan your GGUF library.

REQUIRED: LLAMA.CPP BACKEND
----------------------------
Locano runs inference through a user-supplied llama-server.exe from llama.cpp.

1. Download a CPU or CUDA build of llama.cpp for Windows x64 from:
   https://github.com/ggml-org/llama.cpp/releases
2. Extract it to its own folder and keep its DLLs beside llama-server.exe.
3. In Locano, open Settings -> Inference and select llama-server.exe.
   Alternatively, set the environment variable LOCAL_AI_STUDIO_LLAMA_SERVER to
   the full path of llama-server.exe before starting Locano.

CPU vs CUDA
-----------
Locano does not bundle llama.cpp, so there is no separate Locano CPU or CUDA
package. The same Locano build works with either backend:

- CPU backend: choose a CPU build of llama-server.exe. No NVIDIA GPU is needed.
- CUDA backend: choose a CUDA build of llama-server.exe and keep its CUDA runtime
  DLLs in the same folder. This requires a CUDA-capable NVIDIA GPU and a compatible
  NVIDIA driver. Having an NVIDIA GPU installed does not by itself enable CUDA
  inference; the selected llama-server build must support CUDA.
- GPU metrics: Locano reads NVIDIA utilisation, temperature and VRAM through NVML
  or nvidia-smi. These metrics are optional and separate from inference.

REQUIRED: MODELS
----------------
Add one or more folders containing .gguf model files (single files or split
shards) in the Setup wizard or Settings -> Folders. Models are not included in
this package and are never downloaded automatically.

DATA LOCATION AND PORTABLE MODE
-------------------------------
By default, settings, chats, logs, caches and the encrypted optional Hugging Face
token are stored in %APPDATA%\LocalAIStudio.

Portable mode: create an empty file named portable.flag next to LocanoAIStudio.exe.
Locano then stores its data in <exe folder>\data. You can also set
LOCAL_AI_STUDIO_HOME to use an explicit data directory; it takes precedence over
portable mode.

VERIFY THE DOWNLOAD
-------------------
The release page publishes SHA256SUMS.txt. In PowerShell:

    Get-FileHash .\Locano-{{VERSION}}-Windows-x64-Portable.zip -Algorithm SHA256
    Get-FileHash .\Locano-{{VERSION}}-Windows-x64-Installer.exe -Algorithm SHA256
    Get-Content .\SHA256SUMS.txt

Compare the full hash with the matching line. Binaries are unsigned; Windows
SmartScreen may show a warning for a new, unrecognised publisher.

UNINSTALL (INSTALLER)
---------------------
Uninstall from Settings -> Apps -> Installed apps, or use the Start Menu
uninstaller. Uninstalling removes the application files but keeps user data in
%APPDATA%\LocalAIStudio (or the portable data folder) so chats and settings are
not lost.

MORE INFORMATION
----------------
Project:      https://github.com/TahaNabavi/locano
Issues:       https://github.com/TahaNabavi/locano/issues
Security:     https://github.com/TahaNabavi/locano/security/policy
License:      MIT (see LICENSE in this package)
