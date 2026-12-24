"""Playground: ad-hoc chat-completion and raw-completion testing with inspection tools."""

from __future__ import annotations

import json
import time
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
    QScrollArea, QSizePolicy, QStackedWidget, QTabBar, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...data.types import GenerationParams
from ...inference.runner import GenerationResult, StreamRunner
from ...neural.events import InferenceObserver
from ..icons import icon
from ..markdown import render_markdown
from ..theme import active_palette
from ..widgets import (
    Banner, Card, IconBadge, PageHeader, ParamsPanel, Pill, caption, clear_layout, elide,
    fmt_clock, human_bytes, make_button, muted, refresh_icons, repolish, set_prop,
)
from .chat import ChatTextBrowser
from .common import apply_state_pill, fmt_tps

_MODE_LABELS = {"chat": "Chat completion", "completion": "Raw completion"}


def _fmt_param(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _param_rows(params: GenerationParams) -> list[tuple[str, str]]:
    data = params.model_dump()
    stop = ", ".join(repr(s) for s in data.get("stop") or []) or "—"
    seed = data.get("seed", -1)
    max_tokens = data.get("max_tokens", -1)
    return [
        ("temperature", _fmt_param(data.get("temperature"))),
        ("top_p", _fmt_param(data.get("top_p"))),
        ("top_k", _fmt_param(data.get("top_k"))),
        ("min_p", _fmt_param(data.get("min_p"))),
        ("repeat_penalty", _fmt_param(data.get("repeat_penalty"))),
        ("max_tokens", "unlimited (-1)" if max_tokens < 0 else str(max_tokens)),
        ("seed", "random (-1)" if seed < 0 else str(seed)),
        ("stop", stop),
    ]


class PlaygroundPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._mode = "chat"
        self._runner: StreamRunner | None = None
        self._generating = False
        self._stream_text = ""
        self._stream_reasoning = ""
        self._run_started = 0.0
        self._current_request: dict[str, Any] = {}
        self._pending_request: dict[str, Any] = {}
        self._history: list[dict[str, Any]] = []
        self._inspected: dict[str, Any] | None = None
        self._last_text = ""
        self._last_is_stream = True

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._paint_stream)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        self.header = PageHeader(
            "Playground",
            "Test prompts and sampling settings directly against the loaded model. Runs here are not added to chat history.",
        )
        self.model_pill = Pill("No model loaded", "neutral")
        self.header.add_action(self.model_pill)
        root.addWidget(self.header)

        self.banner = Banner("", "error")
        self.banner.set_action("Open Models", lambda: ctx.navigate("models"))
        self.banner.hide()
        root.addWidget(self.banner)

        body = QHBoxLayout()
        body.setSpacing(14)
        root.addLayout(body, 1)

        # ---- left: prompt, response, history --------------------------------------
        self.left_scroll = QScrollArea()
        self.left_scroll.setObjectName("PlainScroll")
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setFrameShape(QFrame.NoFrame)
        self.left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_host = QWidget()
        left = QVBoxLayout(left_host)
        left.setContentsMargins(0, 0, 8, 0)
        left.setSpacing(12)
        self.left_scroll.setWidget(left_host)
        body.addWidget(self.left_scroll, 1)

        # prompt card
        prompt_card = Card(
            "Prompt", "Choose an endpoint mode, then describe what you want the model to do.",
            "edit", margins=(16, 13, 16, 14), spacing=8,
        )
        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        seg = QFrame()
        seg.setObjectName("Segmented")
        seg_layout = QHBoxLayout(seg)
        seg_layout.setContentsMargins(0, 0, 0, 0)
        seg_layout.setSpacing(2)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.chat_mode_btn = make_button("Chat completion", variant="ghost", tooltip="POST /v1/chat/completions with system + user messages")
        self.completion_mode_btn = make_button("Raw completion", variant="ghost", tooltip="POST /v1/completions with a raw text prompt")
        for index, btn in enumerate((self.chat_mode_btn, self.completion_mode_btn)):
            btn.setCheckable(True)
            btn.setProperty("segment", "true")
            btn.clicked.connect(lambda _checked=False, m=("chat", "completion")[index]: self._set_mode(m))
            self.mode_group.addButton(btn, index)
            seg_layout.addWidget(btn)
        self.chat_mode_btn.setChecked(True)
        mode_row.addWidget(seg)
        self.mode_hint = muted("", small=True, wrap=True)
        mode_row.addWidget(self.mode_hint, 1)
        prompt_card.body.addLayout(mode_row)

        self.system_caption = caption("SYSTEM PROMPT (OPTIONAL)")
        prompt_card.body.addWidget(self.system_caption)
        self.system_edit = QPlainTextEdit()
        self.system_edit.setPlaceholderText("Instructions that shape the assistant's behaviour…")
        self.system_edit.setFixedHeight(62)
        self.system_edit.setTabChangesFocus(True)
        prompt_card.body.addWidget(self.system_edit)

        prompt_card.body.addWidget(caption("PROMPT"))
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText("Write a message for the model…")
        self.prompt_edit.setMinimumHeight(96)
        self.prompt_edit.setMaximumHeight(180)
        self.prompt_edit.setTabChangesFocus(True)
        prompt_card.body.addWidget(self.prompt_edit)

        prompt_actions = QHBoxLayout()
        prompt_actions.setSpacing(8)
        self.prompt_hint = QLabel("Runs count as inference activity and appear on Performance.")
        self.prompt_hint.setObjectName("MutedSmall")
        prompt_actions.addWidget(self.prompt_hint, 1)
        self.clear_prompt_btn = make_button("Clear", variant="ghost", small=True)
        self.clear_prompt_btn.clicked.connect(self._clear_prompt)
        prompt_actions.addWidget(self.clear_prompt_btn)
        self.run_btn = make_button("Run", variant="primary", icon_name="play", tooltip="Send this request to the loaded model")
        self.run_btn.clicked.connect(self._run_or_stop)
        prompt_actions.addWidget(self.run_btn)
        prompt_card.body.addLayout(prompt_actions)
        left.addWidget(prompt_card)

        # response card
        response_card = Card(
            "Response", "Live output from the local server.", "sparkles",
            margins=(16, 13, 16, 14), spacing=8,
        )
        self.state_pill = Pill("Idle", "neutral")
        response_card.add_action(self.state_pill)
        copy_out = make_button("Copy output", variant="ghost", small=True, icon_name="copy")
        copy_out.clicked.connect(self._copy_output)
        response_card.add_action(copy_out)
        self._copy_out_btn = copy_out

        stats_grid = QGridLayout()
        stats_grid.setHorizontalSpacing(16)
        stats_grid.setVerticalSpacing(2)
        self._stat_values: dict[str, QLabel] = {}
        for col, (key, label) in enumerate((
            ("ttft", "Time to first token"),
            ("total", "Total time"),
            ("tps", "Generation speed"),
            ("completion", "Output tokens"),
            ("prompt", "Prompt tokens"),
            ("finish", "Finish reason"),
        )):
            value = QLabel("—")
            value.setObjectName("CardTitle")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            name = muted(label, small=True)
            cell = QVBoxLayout()
            cell.setSpacing(0)
            cell.addWidget(value)
            cell.addWidget(name)
            stats_grid.addLayout(cell, 0, col)
            stats_grid.setColumnStretch(col, 1)
            self._stat_values[key] = value
        response_card.body.addLayout(stats_grid)

        self.output = ChatTextBrowser()
        self.output.setMinimumHeight(170)
        self.output.document().setDocumentMargin(2)
        response_card.body.addWidget(self.output)
        left.addWidget(response_card)

        # history card
        history_card = Card(
            "Request history", "Every run from this page session. Select a row to inspect or compare it.",
            "clock", margins=(16, 13, 16, 14), spacing=8,
        )
        clear_history_btn = make_button("Clear history", variant="ghost", small=True, icon_name="trash")
        clear_history_btn.clicked.connect(self._clear_history)
        history_card.add_action(clear_history_btn)
        self.history_table = QTableWidget(0, 7)
        self.history_table.setHorizontalHeaderLabels(
            ["Time", "Mode", "Tokens", "tok/s", "TTFT", "Total", "Finish"]
        )
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.history_table.setSelectionMode(QTableWidget.SingleSelection)
        self.history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.history_table.setShowGrid(False)
        self.history_table.setFocusPolicy(Qt.StrongFocus)
        self.history_table.verticalHeader().setDefaultSectionSize(32)
        self.history_table.setMinimumHeight(150)
        self.history_table.setMaximumHeight(210)
        hh = self.history_table.horizontalHeader()
        from PySide6.QtWidgets import QHeaderView

        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for col in range(2, 7):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.history_table.itemSelectionChanged.connect(self._history_selection_changed)
        history_card.body.addWidget(self.history_table)
        self.history_empty = muted("No runs yet. Write a prompt above and press Run.", small=True, wrap=True)
        history_card.body.addWidget(self.history_empty)
        left.addWidget(history_card)
        left.addStretch(1)

        # ---- right: parameters -----------------------------------------------------
        self.right_panel = QFrame()
        self.right_panel.setObjectName("ChatRightPanel")
        self.right_panel.setMinimumWidth(260)
        self.right_panel.setMaximumWidth(360)
        rp_outer = QVBoxLayout(self.right_panel)
        rp_outer.setContentsMargins(0, 0, 0, 0)
        rp_outer.setSpacing(0)
        rp_scroll = QScrollArea()
        rp_scroll.setWidgetResizable(True)
        rp_scroll.setFrameShape(QFrame.NoFrame)
        rp_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        rp_host = QWidget()
        rp = QVBoxLayout(rp_host)
        rp.setContentsMargins(14, 12, 14, 14)
        rp.setSpacing(9)
        rp_title = QLabel("Generation settings")
        rp_title.setObjectName("CardTitle")
        rp.addWidget(rp_title)
        rp.addWidget(muted("Applied to the next run. The model selector follows whatever is loaded in the Server page.", small=True, wrap=True))
        self.params_panel = ParamsPanel(show_presets=True)
        rp.addWidget(self.params_panel)
        self.manage_presets_btn = make_button("Manage presets…", variant="ghost", small=True, icon_name="sliders")
        self.manage_presets_btn.clicked.connect(self._manage_presets)
        rp.addWidget(self.manage_presets_btn)
        rp.addStretch(1)
        rp_scroll.setWidget(rp_host)
        rp_outer.addWidget(rp_scroll)
        body.addWidget(self.right_panel)

        # ---- bottom: JSON inspector ------------------------------------------------
        self.inspector = Card(
            "Inspect request & response", "Request payload, final response object and a parameter comparison for the selected run.",
            "terminal", margins=(16, 10, 16, 12), spacing=6,
        )
        self.inspect_tabs = QTabBar()
        self.inspect_tabs.setDrawBase(False)
        self.inspect_tabs.setExpanding(False)
        self.inspect_tabs.addTab("Request JSON")
        self.inspect_tabs.addTab("Response JSON")
        self.inspect_tabs.addTab("Compare parameters")
        self.inspect_tabs.currentChanged.connect(lambda _i: self._update_inspector())
        self.inspector.add_action(self.inspect_tabs)
        self.inspector_copy = make_button("Copy", variant="ghost", small=True, icon_name="copy")
        self.inspector_copy.clicked.connect(self._copy_inspector)
        self.inspector.add_action(self.inspector_copy)
        self.inspector_edit = QPlainTextEdit()
        self.inspector_edit.setObjectName("LogView")
        self.inspector_edit.setReadOnly(True)
        self.inspector_edit.setFixedHeight(132)
        self.inspector_edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.inspector_edit.setPlaceholderText("Run a request to inspect the exact JSON sent to llama-server and the parsed response.")
        self.inspector.body.addWidget(self.inspector_edit)
        root.addWidget(self.inspector)

        # ---- wiring ----------------------------------------------------------------
        ctx.model_loaded.connect(lambda _e: self._refresh_model_state())
        ctx.model_unloaded.connect(self._refresh_model_state)
        ctx.server.state_changed.connect(lambda _s: self._refresh_model_state())
        ctx.server.facts_changed.connect(lambda _f: self._refresh_model_state())
        ctx.presets_changed.connect(self._reload_presets)
        ctx.settings_changed.connect(lambda _s: self._refresh_model_state())
        self.params_panel.preset_applied.connect(lambda _p: self._update_inspector())

        self._set_mode("chat", announce=False)
        self._reload_presets()
        self._refresh_model_state()
        self._set_output("")
        self._update_inspector()

    # ================================================================== lifecycle / theme

    def on_show(self, payload: Any = None) -> None:
        self._reload_presets()
        self._refresh_model_state()
        self.prompt_edit.setFocus()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        p = active_palette()
        self.run_btn.setIcon(icon("stop" if self._generating else "play", p.text if self._generating else p.on_accent, 17))
        self._render_output(self._last_text if self._last_text else "")

    def _reload_presets(self) -> None:
        try:
            presets = self.ctx.presets_repo.list()
        except Exception:
            presets = []
        wanted = self.params_panel.current_preset_id() or self.ctx.settings.chat.default_preset_id
        self.params_panel.set_presets(presets, wanted)

    def _manage_presets(self) -> None:
        from ..dialogs import PresetManagerDialog

        dialog = PresetManagerDialog(self.ctx, self)
        dialog.exec()
        dialog.deleteLater()
        self._reload_presets()

    # ================================================================== model state / mode

    def _refresh_model_state(self, *_args: Any) -> None:
        ctx = self.ctx
        state = ctx.server.state
        if state == "running" and ctx.active_model_id():
            entry = ctx.loaded_entry
            label = entry.display_name if entry is not None else ctx.active_model_id()
            self.model_pill.set(f"Model · {elide(label, 34)}", "success")
            self.model_pill.setToolTip(f"{label}\n{ctx.api_base()}")
        elif state in ("starting", "stopping"):
            self.model_pill.set("Server busy…", "warning")
        else:
            self.model_pill.set("No model loaded", "neutral")
        facts = ctx.server.facts
        parts: list[str] = []
        if state == "running":
            n_ctx = facts.server_n_ctx or (facts.runtime.context_size if facts.runtime else None)
            if n_ctx:
                parts.append(f"Server context window: {n_ctx:,} tokens (prompt + output).")
            if facts.server_slots:
                parts.append(f"{facts.server_slots} slot(s).")
        else:
            parts.append("Load a model in the Models page to run prompts.")
        self.params_panel.set_context_note(" ".join(parts))

    def _set_mode(self, mode: str, announce: bool = True) -> None:
        if self._generating and announce:
            self._reset_mode_buttons()
            self.ctx.notify("Stop the current run before switching modes.", "warning")
            return
        self._mode = mode
        self.chat_mode_btn.setChecked(mode == "chat")
        self.completion_mode_btn.setChecked(mode == "completion")
        is_chat = mode == "chat"
        self.system_caption.setVisible(is_chat)
        self.system_edit.setVisible(is_chat)
        if is_chat:
            self.mode_hint.setText("Sends system + user messages to /v1/chat/completions.")
            self.prompt_edit.setPlaceholderText("Write a message for the model…")
            self.prompt_hint.setText("Chat runs use the model's chat template. Enter is not needed — use Run.")
        else:
            self.mode_hint.setText("Sends the text as-is to /v1/completions (no chat template).")
            self.prompt_edit.setPlaceholderText("Write text for the model to continue…")
            self.prompt_hint.setText("Raw completions do not use a chat template or system prompt.")
        self._update_inspector()

    def _reset_mode_buttons(self) -> None:
        self.chat_mode_btn.setChecked(self._mode == "chat")
        self.completion_mode_btn.setChecked(self._mode == "completion")

    def _clear_prompt(self) -> None:
        self.prompt_edit.clear()
        self.prompt_edit.setFocus()

    # ================================================================== running

    def _show_error(self, message: str) -> None:
        self.banner.set_message(message, "error")
        self.banner.set_action("Open Models", lambda: self.ctx.navigate("models"))
        self.banner.show()

    def _clear_error(self) -> None:
        self.banner.clear()

    def _set_running(self, running: bool) -> None:
        self._generating = running
        p = active_palette()
        if running:
            self.run_btn.setText("Stop")
            self.run_btn.setProperty("variant", "danger")
            self.run_btn.setIcon(icon("stop", p.text, 17))
            self.run_btn.setToolTip("Stop this run (partial output is kept)")
            self.state_pill.set("Generating…", "accent")
        else:
            self.run_btn.setText("Run")
            self.run_btn.setProperty("variant", "primary")
            self.run_btn.setIcon(icon("play", p.on_accent, 17))
            self.run_btn.setToolTip("Send this request to the loaded model")
        repolish(self.run_btn)
        self.run_btn.setEnabled(True)
        self.chat_mode_btn.setEnabled(not running)
        self.completion_mode_btn.setEnabled(not running)

    def _run_or_stop(self) -> None:
        if self._generating:
            if self._runner is not None:
                self._runner.stop()
            self.run_btn.setEnabled(False)
            return
        self._run()

    def _run(self) -> None:
        ctx = self.ctx
        if ctx.server.state != "running" or not ctx.active_model_id():
            self._show_error(
                "No model is running. Load a GGUF model from the library and wait for the server to report healthy."
            )
            ctx.notify("Load a model before running the playground.", "warning")
            return
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            self._show_error("Write a prompt first." if self._mode == "chat" else "Write some text to complete first.")
            self.prompt_edit.setFocus()
            return
        self._clear_error()
        params = self.params_panel.params()
        model_id = ctx.active_model_id() or "local-model"
        system_prompt = self.system_edit.toPlainText().strip()
        if self._mode == "chat":
            messages: list[dict[str, str]] | None = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            raw_prompt = None
        else:
            messages = None
            raw_prompt = prompt

        runner = StreamRunner(
            ctx.api_base(),
            mode=self._mode,
            model=model_id,
            params=params,
            messages=messages,
            prompt=raw_prompt,
            kind="playground",
            tracker=ctx.monitor.tracker,
            observer=InferenceObserver(ctx.neural_hub, kind="playground", model=model_id),
            parent=self,
        )
        runner.event.connect(self._on_event)
        runner.finished.connect(self._on_finished)
        self._runner = runner
        self._stream_text = ""
        self._stream_reasoning = ""
        self._run_started = time.time()
        self._current_request = {
            "mode": self._mode,
            "model": model_id,
            "params": params,
            "prompt": prompt,
            "system": system_prompt if self._mode == "chat" else "",
        }
        self._last_is_stream = bool(ctx.settings.chat.stream_responses)
        from ...inference.client import InferenceClient

        self._pending_request = InferenceClient(ctx.api_base()).build_payload(
            mode=self._mode, model=model_id, params=params, messages=messages, prompt=raw_prompt
        )
        self._set_running(True)
        for key in ("ttft", "total", "tps", "completion", "prompt", "finish"):
            self._stat_values[key].setText("…" if key != "finish" else "streaming")
        self._last_text = ""
        self._render_output("…")
        self.inspected = None
        self._inspected = None
        self._update_inspector()
        runner.start()

    def _on_event(self, event: Any) -> None:
        if not self._generating:
            return
        etype = getattr(event, "type", "")
        if etype == "delta":
            self._stream_text += getattr(event, "text", "")
            if self._last_is_stream and not self._render_timer.isActive():
                self._render_timer.start(55)
        elif etype == "reasoning":
            self._stream_reasoning += getattr(event, "text", "")
        elif etype == "error":
            self._show_error(getattr(event, "text", "The server reported an error."))

    def _paint_stream(self) -> None:
        if not self._generating or not self._last_is_stream:
            return
        self._render_output(self._stream_text if self._stream_text else "…")
        view = (self._stat_values["ttft"].text() if self._stream_text else "—")

    def _on_finished(self, result: Any) -> None:
        if not isinstance(result, GenerationResult):
            return
        self._render_timer.stop()
        runner = self._runner
        self._runner = None
        if runner is not None:
            runner.deleteLater()
        self._set_running(False)
        text = result.text or ""
        stats = result.stats_dict()
        if result.cancelled:
            stats["finish_reason"] = stats.get("finish_reason") or "cancelled"

        self._stat_values["ttft"].setText(
            f"{result.ttft_s:.2f} s" if result.ttft_s is not None else "—"
        )
        self._stat_values["total"].setText(f"{result.duration_s:.2f} s")
        self._stat_values["tps"].setText(fmt_tps(result.tps) if result.tps is not None else "—")
        self._stat_values["completion"].setText(
            (f"{result.completion_tokens:,}" + (" est." if result.tokens_estimated else ""))
            if result.completion_tokens is not None else "—"
        )
        self._stat_values["prompt"].setText(
            f"{result.prompt_tokens:,}" if result.prompt_tokens is not None else "—"
        )
        self._stat_values["finish"].setText(result.finish_reason or ("error" if result.error else "—"))

        if result.error and not text:
            self._last_text = ""
            self._render_output("")
            self.state_pill.set("Failed", "danger")
            self._show_error(result.error)
        elif not text.strip() and not result.cancelled:
            self._last_text = ""
            self._render_output("")
            self.state_pill.set("Empty", "warning")
            self._show_error("The model returned an empty response.")
        else:
            self._last_text = text
            self._render_output(text)
            if result.cancelled:
                self.state_pill.set("Stopped", "warning")
            elif result.error:
                self.state_pill.set("Partial", "warning")
                self._show_error(f"The response was cut short: {result.error}")
            else:
                self.state_pill.set("Completed", "success")

        response_json = result.response_json()
        entry = {
            "ts": self._run_started,
            "mode": self._mode,
            "model": result.model or self._current_request.get("model", ""),
            "prompt": self._current_request.get("prompt", ""),
            "system": self._current_request.get("system", ""),
            "params": self._current_request["params"],
            "request": result.request_payload or {},
            "response": response_json,
            "text": text,
            "stats": stats,
            "finish_reason": stats.get("finish_reason", "") or result.finish_reason,
            "error": result.error,
            "cancelled": result.cancelled,
        }
        self._history.insert(0, entry)
        del self._history[50:]
        self._fill_history_table(select_index=0)

    def _set_output(self, text: str) -> None:
        self._last_text = text
        self._render_output(text)

    def _render_output(self, text: str) -> None:
        if text:
            rendered = render_markdown(text, enabled=True)
        else:
            p = active_palette()
            rendered = render_markdown(
                "", enabled=True
            )
            from ..markdown import RenderedMarkdown

            rendered = RenderedMarkdown(
                f'<p style="color: {p.text3};">The response will appear here after you press Run.</p>'
            )
        self.output.set_rendered(rendered)

    def _copy_output(self) -> None:
        if not self._last_text:
            self.ctx.notify("There is no output to copy yet.", "info")
            return
        QApplication.clipboard().setText(self._last_text)
        self.ctx.notify("Output copied to clipboard.", "success")

    # ================================================================== history & inspector

    def _fill_history_table(self, select_index: int = -1) -> None:
        table = self.history_table
        table.blockSignals(True)
        table.setRowCount(0)
        table.setRowCount(len(self._history))
        for row, entry in enumerate(self._history):
            stats = entry.get("stats") or {}
            tokens = stats.get("completion_tokens")
            tps = stats.get("tps")
            ttft = stats.get("ttft_s")
            duration = stats.get("duration_s")
            finish = str(stats.get("finish_reason") or ("error" if entry.get("error") else ""))
            values = [
                fmt_clock(entry["ts"]),
                _MODE_LABELS.get(entry["mode"], entry["mode"]),
                f"{int(tokens):,}" if isinstance(tokens, (int, float)) else "—",
                fmt_tps(float(tps)) if isinstance(tps, (int, float)) else "—",
                f"{float(ttft):.2f} s" if isinstance(ttft, (int, float)) else "—",
                f"{float(duration):.2f} s" if isinstance(duration, (int, float)) else "—",
                finish or "—",
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, row)
                if col >= 2:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if col == 1:
                    item.setToolTip(elide(entry.get("prompt", ""), 200))
                table.setItem(row, col, item)
        table.blockSignals(False)
        self.history_empty.setVisible(not self._history)
        table.setVisible(bool(self._history))
        if self._history and 0 <= select_index < len(self._history):
            table.selectRow(select_index)
        elif not self._history:
            self._inspected = None
            self._update_inspector()

    def _history_selection_changed(self) -> None:
        rows = self.history_table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        if 0 <= row < len(self._history):
            self._inspected = self._history[row]
            self._update_inspector()

    def _clear_history(self) -> None:
        if not self._history:
            return
        self._history = []
        self._inspected = None
        self._fill_history_table()
        self._update_inspector()

    def _current_params(self) -> GenerationParams:
        try:
            return self.params_panel.params()
        except Exception:
            return GenerationParams()

    def _update_inspector(self) -> None:
        if not hasattr(self, "inspector_edit"):
            return
        tab = self.inspect_tabs.currentIndex()
        entry = self._inspected
        if tab == 0:
            if self._generating and not entry:
                payload: Any = self._runner_payload_preview()
                if payload is None:
                    self.inspector_edit.setPlainText("Sending request…")
                else:
                    self.inspector_edit.setPlainText(json.dumps(payload, indent=2, ensure_ascii=False))
                return
            if not entry:
                self.inspector_edit.setPlainText("No run selected yet. Run a prompt above to inspect the exact JSON sent to the server.")
                return
            self.inspector_edit.setPlainText(json.dumps(entry.get("request") or {}, indent=2, ensure_ascii=False))
        elif tab == 1:
            if not entry:
                self.inspector_edit.setPlainText(
                    "Waiting for the response…" if self._generating else "No response yet. Run a prompt above to inspect the response JSON."
                )
                return
            self.inspector_edit.setPlainText(json.dumps(entry.get("response") or {}, indent=2, ensure_ascii=False))
        else:
            self._show_compare(entry)

    def _runner_payload_preview(self) -> dict[str, Any] | None:
        return self._pending_request or None

    def _show_compare(self, entry: dict[str, Any] | None) -> None:
        current = self._current_params()
        current_rows = dict(_param_rows(current))
        if entry is None:
            lines = ["Compare the current generation settings against an earlier run.", ""]
            lines.append(f"{'parameter':<16}{'current setting':<28}")
            for key, value in _param_rows(current):
                lines.append(f"{key:<16}{value:<28}")
            self.inspector_edit.setPlainText("\n".join(lines))
            return
        run_params: GenerationParams = entry["params"]
        run_rows = dict(_param_rows(run_params))
        lines = [
            f"Selected run: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(entry['ts']))} · "
            f"{_MODE_LABELS.get(entry['mode'], entry['mode'])} · {entry.get('model', '')}",
            "",
            f"{'parameter':<16}{'current setting':<26}{'selected run':<26}",
            "-" * 68,
        ]
        for key, current_value in current_rows.items():
            run_value = run_rows.get(key, "—")
            marker = "  (differs)" if current_value != run_value else ""
            lines.append(f"{key:<16}{current_value:<26}{run_value:<26}{marker}")
        self.inspector_edit.setPlainText("\n".join(lines))

    def _copy_inspector(self) -> None:
        text = self.inspector_edit.toPlainText()
        if not text.strip():
            return
        QApplication.clipboard().setText(text)
        self.ctx.notify("Inspector contents copied to clipboard.", "success")
