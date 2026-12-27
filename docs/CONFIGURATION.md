# Configuration

Settings are edited in the app and saved automatically to `settings.json` in the active
data directory. Values are validated with Pydantic before saving; invalid values are
rejected with an explanation and the previous value is kept. On load, invalid fields
fall back to their defaults individually instead of preventing startup.

## Settings sections

| Section | Contents |
| --- | --- |
| General | Appearance (theme Graphite (`dark`) / Obsidian (`midnight`), accent colour Cyan default / Teal / Blue / Amber / Rose, interface scale 80–150%), startup & window (launch at Windows sign-in, start minimized, minimize to tray, close to tray, keep `llama-server` running after quitting, page shown at launch), optional Hugging Face access token (saved/not saved indicator; encrypted with DPAPI) |
| Model folders | Library folders (add/remove; removing never deletes files), download folder, scan model folders when app starts, rescan now |
| Inference | Backend (llama.cpp), `llama-server.exe` path + validation, host/bind address, port, startup timeout, context size, GPU layers, CPU threads, parallel slots, batch size, micro-batch (ubatch) size, flash attention, extra arguments |
| Chat | Default system prompt, default preset, Markdown rendering, streaming replies, save conversations on this computer |
| Performance | Refresh interval (0.5–5.0 s), default chart window (60–1800 s), in-memory history (5–120 min), monitor GPU metrics, saved sessions (newest 10 kept) |
| Advanced | Log level, local data locations with open-folder buttons, reset all settings (does not delete models, conversations, presets or logs) |

## Notable defaults

| Setting | Default |
| --- | --- |
| Theme / accent colour | `dark` (Graphite) / `cyan` (`#22D3EE`) |
| Host / bind address | `127.0.0.1` (loopback only) |
| Port | `8080` |
| Context size | `8192` tokens (allowed range 512–262144) |
| GPU layers | `99` (0 = CPU only) |
| CPU threads | `0` (let llama.cpp choose) |
| Parallel slots | `1` |
| Batch size / micro-batch size | `2048` / `512` |
| Flash attention | `auto` |
| Startup timeout | `180` seconds |
| Extra arguments | empty |
| Model folders | first existing of `C:\AI\models`, `~/.lmstudio/models`, `~/models` (at most two); otherwise `C:\AI\models` |
| Download folder | `%USERPROFILE%\LocalAIModels` |
| Auto-scan on startup | on |
| Default preset | Balanced |
| Markdown / streaming / persist conversations | on / on / on |
| Performance refresh interval | `1.0` s |
| Chart window / in-memory history | `300` s / `30` min |
| Monitor GPU metrics | on |
| Log level | `INFO` |

## Built-in presets

Presets seed sampling defaults for new chats and Playground runs. They are starting
points, **not** guarantees of output quality or reasoning ability.

| Preset | Intent | Temperature | Max tokens |
| --- | --- | --- | --- |
| Balanced | Everyday questions and drafting | 0.70 | 1024 |
| Creative | More sampling variety for brainstorming and stories | 0.95 | 1024 |
| Precise | Low temperature for short, focused, repeatable answers | 0.20 | 768 |
| Coding | Low temperature with a longer output budget for code | 0.20 | 2048 |
| Step-by-step | Moderate temperature and extra output room for worked explanations | 0.60 | 2048 |

You can duplicate presets into custom presets, edit or delete custom ones, and choose a
default preset. Each conversation and Playground run stores its own generation
parameters: temperature, top_p, top_k, min_p, repeat_penalty, max_tokens, seed and stop
sequences. Changing them changes the actual request sent to `llama-server`.

## Data locations

Default data directory: `%APPDATA%\LocalAIStudio` on Windows.

| Path | Purpose |
| --- | --- |
| `settings.json` | Validated application settings |
| `studio.db` | SQLite database: conversations, messages, presets, model index, downloads, usage and metric sessions (WAL mode) |
| `secrets.dat` | DPAPI-encrypted secrets (Hugging Face token) |
| `logs\app.log` | Rotating JSON-lines application log (2 MB × 3 backups) |
| `logs\startup-error.log` | Written only if the Qt runtime fails to load |
| `cache\backend_capabilities.json` | Cached backend probe results |
| `cache\ui_assets\` | Rendered theme assets |

## Environment variables

| Variable | Effect |
| --- | --- |
| `LOCAL_AI_STUDIO_HOME` | Override the entire data directory (tests, isolated profiles). Highest precedence. |
| `LOCAL_AI_STUDIO_PORTABLE` | Use `<value>\data` as the data directory (portable profiles). |
| `LOCAL_AI_STUDIO_LLAMA_SERVER` | Preferred `llama-server` executable during discovery. |
| `LOCAL_AI_STUDIO_CONSOLE_BUILD` | `1` builds a console executable for debugging with the PyInstaller spec. |
| `QT_QPA_PLATFORM=offscreen` | Headless Qt rendering for the smoke test on machines without a display. |
| `QT_QPA_FONTDIR=C:\Windows\Fonts` | Font folder for accurate glyphs in offscreen rendering. |

The environment variable names are historical identifiers from the package name and
are intentionally left unchanged in v1.2.0.
