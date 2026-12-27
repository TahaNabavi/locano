# Getting started

On launch a frameless startup splash lists the real initialization stages — settings and
workspace profile, local history database, credential store, interface theme, hardware
monitor, inference backend probe and workspace pages — and closes as soon as the main
window has been built. The first launch then opens the **Setup wizard** with four steps:

1. **Welcome** — what the app does and where data is stored.
2. **Backend** — detects `llama-server.exe` automatically. If none is found, the
   wizard explains how to install llama.cpp (download a release from the llama.cpp
   GitHub releases page or build it, then select `llama-server.exe`). You can also
   finish setup and configure it later in **Settings → Inference**.
3. **Model folders** — add one or more folders containing `.gguf` files and optionally
   choose the download folder.
4. **Finish** — optionally start the library scan.

## Backend discovery

`llama-server.exe` is discovered automatically in this order on Windows:

1. `%LOCAL_AI_STUDIO_LLAMA_SERVER%` (if set)
2. `C:\AI\llama.cpp\llama-server.exe`
3. `C:\llama.cpp\llama-server.exe`
4. `C:\Program Files\llama.cpp\llama-server.exe`
5. Anything named `llama-server.exe` on `PATH`

You can always override the path in **Settings → Inference**. The backend is probed for
its real `--version` output and supported `--help` flags; the app only passes flags the
installed build actually supports. Results are cached in
`cache\backend_capabilities.json` and re-probed when the executable or validation
changes.

## Your first model

1. Put `.gguf` files in a folder configured under **Models → Folders**, or open
   **Models → Download models**, search Hugging Face (or paste a repository URL/ID),
   pick a GGUF file and confirm the download.
2. Select the model in the library and choose **Load model**. Locano starts
   `llama-server.exe` on `http://127.0.0.1:8080` (configurable), waits for the health
   endpoint and shows the live state on the **Server** page.
3. Open **Chat** or **Playground** to send prompts. **Chat** keeps conversations in
   SQLite when *persist conversations* is enabled; **Playground** is for ad-hoc runs
   with request/response inspection.

## Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+1` … `Ctrl+6` | Overview, Models, Chat, Playground, Server, Performance |
| `Ctrl+,` | Settings |
| `Ctrl+N` | New chat |

In the chat composer, **Enter** sends and **Shift+Enter** inserts a new line.

## Command-line options

```text
python -m local_ai_studio --version
python -m local_ai_studio --minimized        # start hidden in the tray
python -m local_ai_studio --smoke-test --smoke-out <dir>
```

`--smoke-test` opens the real window, probes the backend, scans the library if
configured, renders every page, checks the settings categories, the downloads tab,
theme switching and the new-chat signal, writes `smoke-report.txt` (and page
screenshots when `--smoke-out` is given), and exits `0` only if no errors occurred. It
does not apply startup-registry changes or persist theme changes. On a headless runner
set `QT_QPA_PLATFORM=offscreen`; on Windows also set `QT_QPA_FONTDIR=C:\Windows\Fonts`
for accurate glyphs. `--smoke-test` and `--smoke-out` are hidden testing options.
