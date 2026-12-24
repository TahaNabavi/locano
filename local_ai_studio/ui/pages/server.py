"""Server page: live llama-server process, health, API examples and logs."""

from __future__ import annotations

import html
import json
import time
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
    QSizePolicy, QTabBar, QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...data.types import GenerationParams
from ..dialogs import confirm
from ..icons import icon
from ..theme import active_palette
from ..widgets import (
    Banner, Card, PageHeader, Pill, SearchField, StatTile, ToggleSwitch, caption, fmt_clock,
    fmt_uptime, human_bytes, icon_button, make_button, muted, refresh_icons, set_combo_data,
)
from .common import STATE_TEXT, STATE_TONE, apply_state_pill

_LOG_LIMIT = 2500

_FILTERS = (
    ("All logs", "all"),
    ("Warnings & errors", "problems"),
    ("Errors", "error"),
    ("Warnings", "warning"),
    ("stderr", "stderr"),
    ("stdout", "stdout"),
)

_EXAMPLE_TABS = ("Chat completions", "List models", "Health check")
_LANGUAGES = ("curl", "Python", "JavaScript")


class ServerPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._known_log_count = 0
        self._uptime_timer = QTimer(self)
        self._uptime_timer.setInterval(1000)
        self._uptime_timer.timeout.connect(self._tick_uptime)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        self.header = PageHeader(
            "Server",
            "Run and inspect the local inference server that powers chat and the playground. "
            "Everything stays on this computer unless you bind it to another interface.",
        )
        self.start_btn = make_button("Start last model", variant="primary", icon_name="play",
                                     tooltip="Start the server again with the most recently loaded model")
        self.start_btn.clicked.connect(self._start)
        self.stop_btn = make_button("Stop", variant="secondary", icon_name="stop",
                                    tooltip="Gracefully stop the server and unload the model")
        self.stop_btn.clicked.connect(self._stop)
        self.restart_btn = make_button("Restart", variant="secondary", icon_name="refresh",
                                       tooltip="Stop and start the server with the current model and settings")
        self.restart_btn.clicked.connect(self._restart)
        self.health_btn = make_button("Check health", variant="ghost", icon_name="activity",
                                      tooltip="Probe GET /health right now")
        self.health_btn.clicked.connect(self._check_health)
        for btn in (self.start_btn, self.stop_btn, self.restart_btn, self.health_btn):
            self.header.add_action(btn)
        root.addWidget(self.header)

        self.error_banner = Banner("", "error")
        self.error_banner.set_action("Clear error", self._dismiss_error)
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        self.expose_banner = Banner("", "warning")
        self.expose_banner.set_action("Open inference settings", lambda: ctx.navigate("settings", "inference"))
        self.expose_banner.hide()
        root.addWidget(self.expose_banner)

        # ---- top row: status + examples ---------------------------------------------
        top = QHBoxLayout()
        top.setSpacing(14)
        root.addLayout(top)

        # status card
        self.status_card = Card("Process", "Live state reported by the server manager.", "server",
                                margins=(18, 14, 18, 16), spacing=10)
        self.state_pill = Pill("Server · Stopped", "neutral")
        self.status_card.add_action(self.state_pill)
        top.addWidget(self.status_card, 5)

        self.facts_grid = QGridLayout()
        self.facts_grid.setContentsMargins(0, 0, 0, 0)
        self.facts_grid.setHorizontalSpacing(18)
        self.facts_grid.setVerticalSpacing(9)
        self._fact_labels: dict[str, QLabel] = {}
        facts = (
            ("model", "Loaded model"),
            ("backend", "Backend"),
            ("endpoint", "Endpoint"),
            ("pid", "Process ID"),
            ("uptime", "Uptime"),
            ("health", "Health"),
            ("gpu", "GPU offload"),
            ("context", "Context / slots"),
            ("path", "Model file"),
            ("exe", "Executable"),
            ("warnings", "Startup notes"),
        )
        for row, (key, title) in enumerate(facts):
            key_label = QLabel(title)
            key_label.setObjectName("Muted")
            key_label.setFixedWidth(110)
            key_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            value = QLabel("—")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            value.setStyleSheet("font-weight: 600;")
            self.facts_grid.addWidget(key_label, row, 0, Qt.AlignTop)
            self.facts_grid.addWidget(value, row, 1)
            self._fact_labels[key] = value
        self.facts_grid.setColumnStretch(1, 1)
        self.status_card.body.addLayout(self.facts_grid)
        self.status_card.body.addStretch(1)

        # examples card
        self.examples_card = Card(
            "API examples",
            "Copy-ready requests against the actual endpoint and model name advertised by this server.",
            "terminal", margins=(18, 14, 18, 16), spacing=8,
        )
        self.examples_url = QLabel("—")
        self.examples_url.setObjectName("Mono")
        self.examples_url.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.examples_card.add_action(self.examples_url)
        top.addWidget(self.examples_card, 4)

        self.example_tabs = QTabBar()
        self.example_tabs.setDrawBase(False)
        self.example_tabs.setExpanding(False)
        for title in _EXAMPLE_TABS:
            self.example_tabs.addTab(title)
        self.example_tabs.currentChanged.connect(lambda _i: self._refresh_examples())
        self.examples_card.body.addWidget(self.example_tabs)
        ex_row = QHBoxLayout()
        ex_row.setSpacing(8)
        lang_label = QLabel("Language")
        lang_label.setObjectName("MutedSmall")
        ex_row.addWidget(lang_label)
        self.lang_combo = QComboBox()
        for lang in _LANGUAGES:
            self.lang_combo.addItem(lang, lang)
        self.lang_combo.setFixedWidth(118)
        self.lang_combo.currentIndexChanged.connect(lambda _i: self._refresh_examples())
        ex_row.addWidget(self.lang_combo)
        self.copy_example_btn = make_button("Copy", variant="ghost", icon_name="copy", small=True, tooltip="Copy this example")
        self.copy_example_btn.clicked.connect(self._copy_example)
        ex_row.addWidget(self.copy_example_btn)
        ex_row.addStretch(1)
        self.examples_card.body.addLayout(ex_row)

        self.example_view = QPlainTextEdit()
        self.example_view.setObjectName("LogView")
        self.example_view.setReadOnly(True)
        self.example_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.example_view.setMinimumHeight(196)
        self.example_view.setFocusPolicy(Qt.ClickFocus)
        self.examples_card.body.addWidget(self.example_view, 1)
        self.examples_note = muted("", small=True, wrap=True)
        self.examples_card.body.addWidget(self.examples_note)
        self._example_text = ""

        # ---- logs --------------------------------------------------------------------
        self.logs_card = Card(
            "Logs",
            "Server stdout/stderr and lifecycle messages. Warnings and errors are highlighted.",
            "list", margins=(18, 13, 18, 14), spacing=8,
        )
        root.addWidget(self.logs_card, 1)

        self.log_count_pill = Pill("0 errors · 0 warnings", "neutral")
        self.logs_card.add_action(self.log_count_pill)
        self.clear_logs_btn = make_button("Clear logs", variant="ghost", small=True, icon_name="trash")
        self.clear_logs_btn.clicked.connect(self._clear_logs)
        self.logs_card.add_action(self.clear_logs_btn)
        self.copy_logs_btn = make_button("Copy", variant="ghost", small=True, icon_name="copy")
        self.copy_logs_btn.clicked.connect(self._copy_logs)
        self.logs_card.add_action(self.copy_logs_btn)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.log_filter = QComboBox()
        for label, value in _FILTERS:
            self.log_filter.addItem(label, value)
        self.log_filter.currentIndexChanged.connect(lambda _i: self._render_logs())
        self.log_filter.setFixedWidth(172)
        controls.addWidget(self.log_filter)
        self.log_search = SearchField("Filter log text…")
        self.log_search.textChanged.connect(lambda _t: self._render_logs())
        controls.addWidget(self.log_search, 1)
        auto_label = muted("Auto-scroll", small=True)
        controls.addWidget(auto_label)
        self.autoscroll = ToggleSwitch(True)
        self.autoscroll.setToolTip("Keep the newest log line visible")
        controls.addWidget(self.autoscroll)
        self.logs_card.body.addLayout(controls)

        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.log_view.setMaximumBlockCount(_LOG_LIMIT)
        self.log_view.setMinimumHeight(170)
        self.log_view.setFocusPolicy(Qt.ClickFocus)
        self.logs_card.body.addWidget(self.log_view, 1)
        self.log_empty = muted("No log lines yet. Start a model to see server output here.", small=True)
        self.logs_card.body.addWidget(self.log_empty)

        # ---- wiring ------------------------------------------------------------------
        server = ctx.server
        server.state_changed.connect(self._on_state_changed)
        server.facts_changed.connect(self._on_facts_changed)
        server.log_added.connect(self._on_log_added)
        server.logs_cleared.connect(self._on_logs_cleared)
        ctx.settings_changed.connect(lambda _s: self._refresh_all())
        ctx.backend_status_changed.connect(lambda _c: self._refresh_all())
        ctx.backend_checking_changed.connect(lambda _b: self._refresh_all())
        ctx.model_loaded.connect(lambda _e: self._refresh_all())
        ctx.model_unloaded.connect(lambda: self._refresh_all())
        ctx.library_changed.connect(lambda _s: self._refresh_all())

        self._render_logs()
        self._refresh_all()

    # ================================================================== lifecycle

    def on_show(self, payload: Any = None) -> None:
        self._refresh_all()
        self._render_logs()
        if self.ctx.server.state == "running":
            self._uptime_timer.start()
        else:
            self._uptime_timer.stop()

    def hideEvent(self, event: Any) -> None:
        self._uptime_timer.stop()
        super().hideEvent(event)

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        self._render_logs()
        self._refresh_all()

    # ================================================================== updates

    def _tick_uptime(self) -> None:
        facts = self.ctx.server.facts
        if facts.state != "running":
            self._uptime_timer.stop()
            return
        text = fmt_uptime(facts.uptime_s)
        self._fact_labels["uptime"].setText(text)
        self._fact_labels["uptime"].setToolTip(
            f"Started {fmt_clock(facts.started_at)}" if facts.started_at else ""
        )

    def _on_state_changed(self, _state: str) -> None:
        if self.ctx.server.state == "running" and self.isVisible():
            self._uptime_timer.start()
        else:
            self._uptime_timer.stop()
        self._refresh_all()

    def _on_facts_changed(self, _facts: Any) -> None:
        self._refresh_all()

    def _refresh_all(self, *_args: Any) -> None:
        if not hasattr(self, "status_card"):
            return
        ctx = self.ctx
        facts = ctx.server.facts
        state = facts.state
        runtime = ctx.preview_runtime()
        configured = ctx.settings.inference
        caps = ctx.capabilities

        apply_state_pill(self.state_pill, state, prefix="Server")
        self.header.set_subtitle(
            "Run and inspect the local inference server that powers chat and the playground. "
            "Everything stays on this computer unless you bind it to another interface."
        )

        # buttons
        last = ctx.last_loaded_entry
        can_start = state in ("stopped", "error") and last is not None and bool(last.path)
        self.start_btn.setEnabled(bool(can_start))
        if last is None:
            self.start_btn.setToolTip("Load a model from the library first, then it can be restarted here.")
        elif not can_start:
            self.start_btn.setToolTip(
                "Stop the current model before starting another." if state != "running" else "The server is already running."
            )
        else:
            self.start_btn.setToolTip(f"Start llama-server with {last.display_name}")
        self.stop_btn.setEnabled(state in ("starting", "running"))
        self.restart_btn.setEnabled(state == "running")
        self.health_btn.setEnabled(state == "running")

        # facts
        model_name = facts.model_name or (ctx.loaded_entry.display_name if ctx.loaded_entry else "")
        if not model_name and last is not None:
            model_name = last.display_name + (" (last loaded)" if state in ("stopped", "error") else "")
        if not model_name:
            model_name = "No model loaded"
        self._fact_labels["model"].setText(model_name)
        self._fact_labels["model"].setToolTip(facts.model_path or (last.path if last else ""))

        version = facts.backend_version or (caps.version if caps is not None and caps.ok else "")
        if version:
            version_short = version.split(" (build")[0].strip() or version
            backend_text = f"llama.cpp · {version_short}"
            if facts.backend_version and facts.backend_version != version_short:
                self._fact_labels["backend"].setToolTip(facts.backend_version)
            else:
                self._fact_labels["backend"].setToolTip("")
        elif ctx.backend_checking:
            backend_text = "llama.cpp · validating…"
        elif caps is not None and not caps.ok:
            backend_text = "llama.cpp · backend unavailable"
        else:
            backend_text = "llama.cpp · not validated yet"
        self._fact_labels["backend"].setText(backend_text)

        url = ""
        if state in ("running", "starting", "stopping") and facts.runtime is not None:
            url = facts.public_base or facts.api_base
        elif state == "error" and facts.runtime is not None:
            url = facts.public_base or facts.api_base
        else:
            url = runtime.public_url
        self._fact_labels["endpoint"].setText(url or "—")

        if facts.pid:
            self._fact_labels["pid"].setText(f"{facts.pid} · {facts.executable or runtime_executable(ctx)}")
        else:
            self._fact_labels["pid"].setText("Not running")

        if state == "running":
            self._fact_labels["uptime"].setText(fmt_uptime(facts.uptime_s))
            if facts.started_at:
                self._fact_labels["uptime"].setToolTip(f"Started {fmt_clock(facts.started_at)}")
        elif state == "starting" and facts.started_at:
            self._fact_labels["uptime"].setText(f"Starting for {fmt_uptime(facts.uptime_s)}")
        else:
            self._fact_labels["uptime"].setText("—")

        if state == "running":
            if facts.health_ok is True:
                latency = f" · {facts.health_latency_ms:.0f} ms" if facts.health_latency_ms is not None else ""
                checked = f" · checked {fmt_clock(facts.health_checked_at)}" if facts.health_checked_at else ""
                self._fact_labels["health"].setText(f"Healthy{latency}{checked}")
            elif facts.health_ok is False:
                self._fact_labels["health"].setText(f"Unhealthy · {facts.health_detail or 'no detail'}")
            else:
                self._fact_labels["health"].setText("Awaiting first probe")
        elif state == "starting":
            self._fact_labels["health"].setText("Waiting for startup…")
        else:
            self._fact_labels["health"].setText("—")

        if state in ("running", "starting") and facts.gpu_confirmed:
            total = f" / {facts.gpu_total_layers}" if facts.gpu_total_layers else ""
            layers = facts.gpu_layers if facts.gpu_layers is not None else "?"
            gpu_text = f"Confirmed by server logs: {layers}{total} layers on {facts.gpu_backend or 'GPU'}"
            if facts.gpu_device:
                gpu_text += f" ({facts.gpu_device})"
            self._fact_labels["gpu"].setText(gpu_text)
        elif state == "running":
            gpu_text = "Not confirmed by server logs — GPU offload may or may not be active."
            if configured.gpu_layers <= 0:
                gpu_text = "Disabled in settings (GPU layers = 0)."
            self._fact_labels["gpu"].setText(gpu_text)
        else:
            req = "requested" if configured.gpu_layers != 0 else "disabled"
            self._fact_labels["gpu"].setText(f"Not active. Configured GPU layers: {configured.gpu_layers} ({req}).")

        if state == "running":
            n_ctx = facts.server_n_ctx or (facts.runtime.context_size if facts.runtime else runtime.context_size)
            slots = facts.server_slots or (facts.runtime.parallel if facts.runtime else runtime.parallel)
            self._fact_labels["context"].setText(f"{n_ctx:,} tokens · {slots} slot(s)")
        else:
            self._fact_labels["context"].setText(
                f"{runtime.context_size:,} tokens · {runtime.parallel} slot(s) (configured)"
            )

        model_path = facts.model_path or (runtime.model_path if runtime is not None else "")
        self._fact_labels["path"].setText(model_path or "—")
        self._fact_labels["exe"].setText(facts.executable or (ctx.backend_path or runtime_executable(ctx) or "—"))

        notes: list[str] = []
        if facts.start_warnings:
            notes.extend(str(w) for w in facts.start_warnings)
        if configured.extra_args.strip():
            notes.append(f"Extra arguments: {configured.extra_args.strip()}")
        self._fact_labels["warnings"].setText("\n".join(notes) if notes else "None")
        self._fact_labels["warnings"].setStyleSheet(
            f"font-weight: 600; color: {active_palette().warning if facts.start_warnings else active_palette().text2};"
        )

        # banners
        if state == "error" and (facts.last_error or facts.health_detail):
            self.error_banner.set_message(facts.last_error or facts.health_detail, "error")
            self.error_banner.set_action("Dismiss", self._dismiss_error)
            self.error_banner.show()
        elif state != "error":
            self.error_banner.hide()

        host = runtime.host or configured.host
        if state in ("running", "starting") and (facts.expose_warning or runtime.binds_beyond_loopback):
            self.expose_banner.set_message(
                f"The server is listening on {runtime.host}:{runtime.port} — reachable from other devices on your network, "
                "not only this computer. Anyone who can reach that address can use the API. "
                "Use 127.0.0.1 in Settings → Inference unless you intentionally need remote access.",
                "warning",
            )
            self.expose_banner.show()
        elif state not in ("running", "starting") and runtime.binds_beyond_loopback:
            self.expose_banner.set_message(
                f"Startup settings bind to {runtime.host}:{runtime.port}, which is reachable from other devices on your network. "
                "Use 127.0.0.1 in Settings → Inference to keep the server local-only.",
                "warning",
            )
            self.expose_banner.show()
        else:
            self.expose_banner.hide()

        self._refresh_examples(url)
        self._update_log_counts()

    def _dismiss_error(self) -> None:
        self.error_banner.hide()
        ctx = self.ctx
        if ctx.server.state == "error":
            try:
                ctx.server.stop()
            except Exception:
                pass
        self.logs_card.setVisible(True)

    # ================================================================== actions

    def _start(self) -> None:
        ctx = self.ctx
        last = ctx.last_loaded_entry
        if last is None:
            ctx.notify("Load a model from the library first.", "warning")
            return
        try:
            ctx.load_model(last)
        except Exception as exc:
            ctx.notify(str(exc), "error")
            return
        if ctx.server.state != "running":
            ctx.notify(f"Starting {last.display_name}…", "info")

    def _stop(self) -> None:
        ctx = self.ctx
        if ctx.server.state == "stopping":
            return
        if ctx.server.state == "stopped":
            return
        ctx.unload_model()

    def _restart(self) -> None:
        ctx = self.ctx
        try:
            ctx.restart_server()
        except Exception as exc:
            ctx.notify(str(exc), "error")
            return
        ctx.notify("Restarting the server…", "info")

    def _check_health(self) -> None:
        if self.ctx.server.state != "running":
            return
        self._fact_labels["health"].setText("Checking…")
        self.ctx.server.check_health()

    # ================================================================== examples

    def _example_base(self) -> tuple[str, str]:
        ctx = self.ctx
        facts = ctx.server.facts
        runtime = ctx.preview_runtime()
        if facts.state in ("running", "starting") and facts.runtime is not None:
            base = facts.public_base or facts.api_base
        else:
            base = runtime.public_url
        model = ctx.active_model_id() or (ctx.loaded_entry.display_name if ctx.loaded_entry else "") or "local-model"
        return base.rstrip("/"), model

    def _refresh_examples(self, _url: str = "") -> None:
        if not hasattr(self, "example_view"):
            return
        base, model = self._example_base()
        self.examples_url.setText(base)
        self.examples_url.setToolTip("Base URL of the OpenAI-compatible API")
        tab = max(0, self.example_tabs.currentIndex())
        language = self.lang_combo.currentData() or "curl"
        params = GenerationParams()
        inf = self.ctx.settings.inference

        if tab == 0:
            body = {
                "model": model,
                "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
                "temperature": params.temperature,
                "max_tokens": 128,
                "stream": False,
            }
            path = "/v1/chat/completions"
            payload = body
        elif tab == 1:
            path = "/v1/models"
            payload = None
        else:
            path = "/health"
            payload = None

        if language == "curl":
            lines = [f'curl "{base}{path}"']
            if payload is not None:
                lines = [
                    f'curl -X POST "{base}{path}" \\',
                    '  -H "Content-Type: application/json" \\',
                    f"  -d '{json.dumps(payload, ensure_ascii=False)}'",
                ]
            else:
                lines[0] = f'curl "{base}{path}"'
            text = "\n".join(lines)
            note = (
                "Uses the OpenAI-compatible chat endpoint. Replace the prompt text as needed. "
                "No API key is required while the server runs without one."
            )
        elif language == "Python":
            if tab == 0:
                text = (
                    "import httpx\n\n"
                    f"url = \"{base}{path}\"\n"
                    "payload = " + json.dumps(payload, indent=4, ensure_ascii=False) + "\n\n"
                    "with httpx.Client(timeout=120) as client:\n"
                    "    response = client.post(url, json=payload)\n"
                    "    response.raise_for_status()\n"
                    "    print(response.json()[\"choices\"][0][\"message\"][\"content\"])\n"
                )
            elif tab == 1:
                text = (
                    "import httpx\n\n"
                    f"with httpx.Client(timeout=10) as client:\n"
                    f"    response = client.get(\"{base}{path}\")\n"
                    "    response.raise_for_status()\n"
                    "    for model in response.json()[\"data\"]:\n"
                    "        print(model[\"id\"])\n"
                )
            else:
                text = (
                    "import httpx\n\n"
                    f"with httpx.Client(timeout=5) as client:\n"
                    f"    response = client.get(\"{base}{path}\")\n"
                    "    print(response.status_code, response.json())\n"
                )
            note = "Both examples use the plain httpx package available on this machine's Python environment."
        else:
            if tab == 0:
                text = (
                    "// Node.js 18+ (built-in fetch)\n"
                    "const response = await fetch(\n"
                    f"  \"{base}{path}\",\n"
                    "  {\n"
                    "    method: \"POST\",\n"
                    "    headers: { \"Content-Type\": \"application/json\" },\n"
                    "    body: JSON.stringify(" + json.dumps(payload, ensure_ascii=False) + "),\n"
                    "  },\n"
                    ");\n"
                    "const data = await response.json();\n"
                    "console.log(data.choices[0].message.content);\n"
                )
            elif tab == 1:
                text = (
                    f"const response = await fetch(\"{base}{path}\");\n"
                    "const data = await response.json();\n"
                    "console.log(data.data.map((m) => m.id));\n"
                )
            else:
                text = (
                    f"const response = await fetch(\"{base}{path}\");\n"
                    "console.log(response.status, await response.json());\n"
                )
            note = "Node.js 18 or newer includes fetch. In the browser, enable CORS on the backend first."
        if payload is not None and tab == 0:
            note = (
                f"Requests go to the loaded model alias shown above. Conversation context is limited to "
                f"{inf.context_size:,} tokens (configured context size)."
            )
        self._example_text = text
        self.example_view.setPlainText(text)
        self.examples_note.setText(note)

    def _copy_example(self) -> None:
        if not self._example_text:
            return
        QApplication.clipboard().setText(self._example_text)
        self.ctx.notify("API example copied to clipboard.", "success")

    # ================================================================== logs

    def _matches(self, entry: dict[str, Any]) -> bool:
        level = str(entry.get("level", "")).lower()
        kind = str(entry.get("kind", "")).lower()
        mode = self.log_filter.currentData() or "all"
        if mode == "problems":
            if level not in ("warning", "error"):
                return False
        elif mode in ("error", "warning"):
            if level != mode:
                return False
        elif mode in ("stderr", "stdout"):
            if kind != mode:
                return False
        term = self.log_search.text().strip().lower()
        if term and term not in str(entry.get("text", "")).lower():
            return False
        return True

    def _format_log_html(self, entry: dict[str, Any]) -> str:
        p = active_palette()
        level = str(entry.get("level", "info")).lower()
        kind = str(entry.get("kind", "lifecycle")).lower()
        ts = entry.get("ts")
        stamp = fmt_clock(ts) if isinstance(ts, (int, float)) else "--:--:--"
        color = {
            "error": p.danger,
            "warning": p.warning,
            "success": p.success,
        }.get(level, p.text2 if kind != "stdout" else p.text)
        prefix = f"{stamp}  {level.upper():<7} [{kind}] "
        text = f"{prefix}{entry.get('text', '')}"
        return (
            f'<span style="color:{color}; white-space:pre-wrap;">'
            f"{html.escape(text)}</span>"
        )

    def _render_logs(self) -> None:
        if not hasattr(self, "log_view"):
            return
        entries = self.ctx.server.logs
        self.log_view.clear()
        visible = [e for e in entries if self._matches(e)]
        if len(visible) > _LOG_LIMIT:
            visible = visible[-_LOG_LIMIT:]
        for entry in visible:
            self.log_view.appendHtml(self._format_log_html(entry))
        self._known_log_count = len(entries)
        self.log_empty.setVisible(not visible)
        self.log_view.setVisible(bool(visible))
        self._update_log_counts()
        if self.autoscroll.isChecked() and visible:
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def _on_log_added(self, entry: Any) -> None:
        if not isinstance(entry, dict):
            return
        if not self._matches(entry):
            self._update_log_counts()
            return
        if self.log_empty.isVisible():
            self.log_empty.hide()
            self.log_view.show()
        sb = self.log_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        self.log_view.appendHtml(self._format_log_html(entry))
        if self.autoscroll.isChecked() and at_bottom:
            sb.setValue(sb.maximum())
        self._update_log_counts()

    def _on_logs_cleared(self) -> None:
        self.log_view.clear()
        self._known_log_count = 0
        self.log_empty.show()
        self._update_log_counts()

    def _update_log_counts(self) -> None:
        try:
            errors, warnings = self.ctx.server.log_counts()
        except Exception:
            errors, warnings = 0, 0
        tone = "danger" if errors else ("warning" if warnings else "neutral")
        self.log_count_pill.set(
            f"{errors} error{'s' if errors != 1 else ''} · {warnings} warning{'s' if warnings != 1 else ''}",
            tone,
        )
        total = len(self.ctx.server.logs)
        has_logs = total > 0
        self.clear_logs_btn.setEnabled(has_logs)
        self.copy_logs_btn.setEnabled(has_logs)

    def _clear_logs(self) -> None:
        if not confirm(self, "Clear logs", "Remove all captured server log lines from this window?", "Clear logs"):
            return
        self.ctx.server.clear_logs()

    def _copy_logs(self) -> None:
        entries = self.ctx.server.logs
        if not entries:
            return
        lines = []
        for entry in entries:
            ts = entry.get("ts")
            stamp = fmt_clock(ts) if isinstance(ts, (int, float)) else "--:--:--"
            lines.append(
                f"{stamp} {str(entry.get('level', 'info')).upper():<7} [{entry.get('kind', '')}] {entry.get('text', '')}"
            )
        QApplication.clipboard().setText("\n".join(lines))
        self.ctx.notify(f"Copied {len(lines)} log line(s) to clipboard.", "success")


def runtime_executable(ctx: AppContext) -> str:
    runtime = ctx.server.runtime
    if runtime is not None and getattr(runtime, "executable", ""):
        return str(getattr(runtime, "executable"))
    return ctx.backend_path or ""
