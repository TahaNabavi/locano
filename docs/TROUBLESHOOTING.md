# Troubleshooting

| Symptom | What to check |
| --- | --- |
| Backend unavailable / “File not found” | Install `llama-server.exe` from a llama.cpp release (CPU or CUDA build). Set the path in **Settings → Inference** or set `LOCAL_AI_STUDIO_LLAMA_SERVER`. Keep the DLLs that ship with llama.cpp in the same folder as the executable. Run `llama-server.exe --version` and `--help` in a terminal to confirm it works outside Locano. |
| “This executable does not look like llama-server” | Make sure you selected `llama-server.exe`, not `llama-cli.exe` or another tool. Validation requires the `--help` output to list core options such as `--model` and `--port`, and the executable must produce output for `--version` / `--help`. |
| Server does not start or times out | Check the **Server** page logs (startup stdout/stderr are captured there and the log path is shown on failure). Confirm the selected port is free, increase **Startup timeout**, and check that the model fits in RAM/VRAM. Try fewer GPU layers (`0` for CPU only) or a smaller context. |
| Port already in use | Change the port in **Settings → Inference**. Locano checks port availability before spawning the server and reports conflicts. |
| Model shows as invalid, unknown or missing | The GGUF header may be incomplete or a split shard may be missing. Use **Validate file** on the Models page, confirm all shards are in the folder, then rescan. Metadata that the file does not contain is shown as unknown rather than guessed. |
| GPU metrics show “Unavailable” | GPU monitoring requires an NVIDIA GPU with a working driver exposing NVML or `nvidia-smi`, and **Monitor GPU metrics** enabled in **Settings → Performance**. CPU-only machines, other GPU vendors and disabled monitoring report unavailable by design. |
| GPU offload “could not be confirmed” | Locano only reports offload when the `llama-server` log contains layer offload lines. Some builds do not log this; the server may still be using the GPU. Check the server log with a higher llama.cpp verbosity via extra arguments if needed. |
| Hugging Face repo returns 401/403 or is gated | Save a Hugging Face read token in **Settings → General → Hugging Face access token (optional)**, then retry. Public repositories work without a token. The token is never displayed again after saving. |
| Download fails or stops | Use **Retry** in the queue; paused or interrupted downloads continue with HTTP Range from the `.part` file. Check free disk space and your connection. Cancel deletes partial data. |
| App starts hidden or disappears when closed | Check the system tray. When **start minimized** or **close to tray** is enabled the window is hidden there; use the tray menu → **Open**. If no tray is available at startup, the window is shown instead of starting invisibly. |
| Settings look wrong or the app misbehaves after edits | Reset settings in **Settings → Advanced → Reset all settings** (models, conversations, presets and logs are not deleted). Settings load repairs invalid fields per field; warnings are written to the log. |
| App fails during startup | Read `%APPDATA%\LocalAIStudio\logs\app.log` (or `logs\startup-error.log` if Qt itself could not load). Set the log level to `DEBUG` in **Settings → Advanced** for more detail. Ensure the data folder is writable and has free space. |
| Smoke test text looks garbled on Windows | The `offscreen` Qt platform plugin can render glyphs incorrectly on Windows. Use a real display for screenshots, or set `QT_QPA_FONTDIR=C:\Windows\Fonts` when running headless. This affects the smoke-test capture, not normal use. |
| Data folder or environment variables still say “LocalAIStudio” | Expected: the Windows app is Locano AI Studio, but the package (`local_ai_studio`), default data folder (`%APPDATA%\LocalAIStudio`) and `LOCAL_AI_STUDIO_*` variables keep the original internal names for compatibility. See the [naming note](../README.md#naming-note). |

Where to get help: see [`SUPPORT.md`](../SUPPORT.md). For security issues, follow
[`SECURITY.md`](../SECURITY.md) instead of opening a public issue.
