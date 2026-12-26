"""Chat workspace: persisted conversations, streaming replies and generation settings."""

from __future__ import annotations

import html
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QTextDocument
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QStackedWidget,
    QTextBrowser, QVBoxLayout, QWidget,
)

from ...controller import AppContext
from ...data.types import Conversation, GenerationParams, Message, Preset
from ...inference.runner import GenerationResult, StreamRunner, build_messages
from ...neural.events import InferenceObserver
from ..dialogs import ask_text, confirm
from ..icons import icon, pixmap
from ..markdown import RenderedMarkdown, markdown_css, render_markdown
from ..theme import active_palette
from ..widgets import (
    Banner, Card, ComposerEdit, IconBadge, LoadingBar, ParamsPanel, Pill, SearchField, caption,
    clear_layout,
    elide, fmt_ago, fmt_clock, human_bytes, icon_button, make_button, muted, refresh_icons,
    repolish, set_combo_data, set_prop,
)
from .common import apply_state_pill, fmt_tps

log = logging.getLogger(__name__)

_WELCOME_SUGGESTIONS = [
    ("Explain a concept", "Explain how a transformer language model generates text, in simple terms."),
    ("Write code", "Write a Python function that retries a flaky network call with exponential backoff."),
    ("Summarise text", "Summarise the following text in three bullet points:\n\n"),
    ("Brainstorm ideas", "Give me five practical ideas for a weekend side project."),
]


def _format_stats(stats: dict[str, Any] | None) -> str:
    if not isinstance(stats, dict) or not stats:
        return ""
    parts: list[str] = []
    finish = str(stats.get("finish_reason") or "")
    if finish:
        parts.append("finish: " + finish)
    tokens = stats.get("completion_tokens")
    if isinstance(tokens, (int, float)):
        text = f"{int(tokens)} tokens"
        if stats.get("estimated_tokens"):
            text += " (estimated)"
        parts.append(text)
    tps = stats.get("tps")
    if isinstance(tps, (int, float)):
        parts.append(fmt_tps(float(tps)))
    prompt_tokens = stats.get("prompt_tokens")
    if isinstance(prompt_tokens, (int, float)):
        parts.append(f"prompt {int(prompt_tokens)} tokens")
    ttft = stats.get("ttft_s")
    if isinstance(ttft, (int, float)):
        parts.append(f"first token {ttft:.2f} s")
    duration = stats.get("duration_s")
    if isinstance(duration, (int, float)):
        parts.append(f"{duration:.2f} s total")
    return " · ".join(parts)


class ChatTextBrowser(QTextBrowser):
    """Auto-sizing markdown view used inside chat bubbles."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChatMessageBody")
        self.setReadOnly(True)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(22)
        self.viewport().setAutoFillBackground(False)
        self.setFocusPolicy(Qt.ClickFocus)
        self._rendered = RenderedMarkdown("")
        self._fitting = False
        self.document().setDocumentMargin(0)
        self._apply_style()
        self.document().setHtml("")

    def _apply_style(self) -> None:
        p = active_palette()
        self.setStyleSheet(
            f"QTextBrowser {{ background: transparent; border: none; color: {p.text}; }}"
        )
        self.document().setDefaultStyleSheet(markdown_css() + f"\nbody {{ color: {p.text}; }}")

    def set_rendered(self, rendered: RenderedMarkdown) -> None:
        self._rendered = rendered
        self._apply_style()
        self.document().setHtml(rendered.html)
        self._fit_height()
        self.viewport().update()

    def rendered(self) -> RenderedMarkdown:
        return self._rendered

    def _fit_height(self) -> None:
        if self._fitting:
            return
        self._fitting = True
        try:
            width = max(80, self.viewport().width())
            doc = self.document()
            doc.setTextWidth(width)
            height = int(doc.size().height()) + 6
            self.setFixedHeight(max(22, height))
        except Exception:
            pass
        finally:
            self._fitting = False

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._fit_height()


class MessageView(QFrame):
    """One chat message bubble: role header, rendered body, stats and actions."""

    copy_requested = Signal(str)
    edit_requested = Signal(str)
    regenerate_requested = Signal(str)

    def __init__(
        self,
        role: str,
        content: str = "",
        *,
        msg_id: str = "",
        model: str = "",
        created_at: float | None = None,
        stats: dict[str, Any] | None = None,
        reasoning: str = "",
        streaming: bool = False,
        markdown_enabled: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self.msg_id = msg_id
        self.content = content
        self.reasoning = reasoning
        self.model = model
        self.markdown_enabled = markdown_enabled
        self.created_at = created_at or time.time()
        self.stats = dict(stats or {})
        self.streaming = streaming
        self._action_row: QWidget | None = None
        self._browser: ChatTextBrowser | None = None
        self._reasoning_host: QWidget | None = None
        self._reasoning_label: QLabel | None = None
        self.setObjectName("UserBubble" if role == "user" else "AssistantBubble")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(5)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self._role_icon = QLabel()
        self._role_icon.setFixedSize(16, 16)
        header.addWidget(self._role_icon)
        self._role_label = QLabel()
        self._role_label.setStyleSheet("font-weight: 600;")
        header.addWidget(self._role_label)
        self._time_label = QLabel("")
        self._time_label.setObjectName("MutedSmall")
        header.addWidget(self._time_label)
        header.addStretch(1)
        self._header = header
        root.addLayout(header)

        self._reasoning_host = QWidget()
        rl = QVBoxLayout(self._reasoning_host)
        rl.setContentsMargins(10, 7, 10, 7)
        rl.setSpacing(2)
        self._reasoning_label = QLabel("Reasoning")
        self._reasoning_label.setObjectName("Caption")
        rl.addWidget(self._reasoning_label)
        self._reasoning_text = QLabel("")
        self._reasoning_text.setObjectName("Muted")
        self._reasoning_text.setWordWrap(True)
        self._reasoning_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rl.addWidget(self._reasoning_text)
        self._reasoning_host.hide()
        self._style_reasoning_host()
        root.addWidget(self._reasoning_host)

        self._browser = ChatTextBrowser()
        self._browser.anchorClicked.connect(self._on_anchor_clicked)
        root.addWidget(self._browser)

        self._stats_label = QLabel("")
        self._stats_label.setObjectName("StatsLine")
        self._stats_label.setWordWrap(True)
        self._stats_label.setVisible(False)
        root.addWidget(self._stats_label)

        self._action_row = QWidget()
        actions = QHBoxLayout(self._action_row)
        actions.setContentsMargins(0, 2, 0, 0)
        actions.setSpacing(2)
        self._copy_btn = make_button("Copy", variant="ghost", icon_name="copy", small=True, tooltip="Copy the raw message text")
        self._copy_btn.clicked.connect(lambda: self.copy_requested.emit(self.msg_id))
        actions.addWidget(self._copy_btn)
        self._edit_btn = make_button("Edit", variant="ghost", icon_name="edit", small=True, tooltip="Edit this message and resend from here")
        self._edit_btn.clicked.connect(lambda: self.edit_requested.emit(self.msg_id))
        actions.addWidget(self._edit_btn)
        self._regen_btn = make_button("Regenerate", variant="ghost", icon_name="refresh", small=True, tooltip="Discard this reply and generate it again")
        self._regen_btn.clicked.connect(lambda: self.regenerate_requested.emit(self.msg_id))
        actions.addWidget(self._regen_btn)
        actions.addStretch(1)
        root.addWidget(self._action_row)

        self.refresh(streaming=streaming)

    def _style_reasoning_host(self) -> None:
        p = active_palette()
        if self._reasoning_host is not None:
            self._reasoning_host.setStyleSheet(
                f"QWidget {{ background: {p.bg}; border: 1px solid {p.border_soft}; border-radius: 8px; }}"
            )

    def _on_anchor_clicked(self, url: QUrl) -> None:
        raw = url.toString()
        if raw.startswith("copycode:"):
            try:
                index = int(raw.split(":", 1)[1])
                code = self._browser.rendered().code_blocks[index]
            except (ValueError, IndexError):
                return
            QApplication.clipboard().setText(code)
            self.copy_requested.emit("__code__")
            return
        if url.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(url)

    def copy_text(self) -> None:
        QApplication.clipboard().setText(self.content)

    def set_streaming_content(self, content: str, reasoning: str = "") -> None:
        self.content = content
        self.reasoning = reasoning
        self.refresh(streaming=True)

    def finish(self, content: str, reasoning: str, stats: dict[str, Any], model: str) -> None:
        self.content = content
        self.reasoning = reasoning
        self.stats = dict(stats or {})
        if model:
            self.model = model
        self.streaming = False
        self.refresh(streaming=False)

    def refresh(self, streaming: bool | None = None) -> None:
        if streaming is not None:
            self.streaming = streaming
        p = active_palette()
        is_user = self.role == "user"
        icon_name = "chat" if is_user else "sparkles"
        tone = p.text2 if is_user else p.accent_hover
        self._role_icon.setPixmap(pixmap(icon_name, tone, 15))
        self._role_label.setText("You" if is_user else (self.model or "Assistant"))
        self._role_label.setToolTip(self.model)
        self._time_label.setText(fmt_clock(self.created_at))

        self._style_reasoning_host()
        has_reasoning = bool(self.reasoning.strip()) and not streaming
        if streaming and self.reasoning.strip():
            has_reasoning = True
        self._reasoning_host.setVisible(has_reasoning)
        if has_reasoning and self._reasoning_text is not None:
            text = self.reasoning.strip()
            if streaming:
                text = text[-400:]
            self._reasoning_text.setText(elide(text, 1600) if len(text) > 1600 else text)

        if streaming:
            body = self.content if self.content else "…"
            rendered = render_markdown(body, enabled=self.markdown_enabled)
        else:
            rendered = render_markdown(self.content, enabled=self.markdown_enabled)
        if self._browser is not None:
            self._browser.set_rendered(rendered)

        stats_text = "Generating…" if self.streaming else _format_stats(self.stats)
        self._stats_label.setText(stats_text)
        self._stats_label.setVisible(bool(stats_text))

        if self._action_row is not None:
            self._action_row.setVisible(not self.streaming)
        self._regen_btn.setVisible(self.role == "assistant")
        self._edit_btn.setVisible(self.role == "user")
        self._stats_label.setVisible(bool(stats_text))


class ConversationRow(QFrame):
    opened = Signal(str)
    rename_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(self, conv: Conversation, active: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.conv_id = conv.id
        self.setObjectName("ConversationRow")
        self.setProperty("active", "true" if active else "false")
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(conv.title + (f"\n{conv.preview}" if conv.preview else ""))
        row = QHBoxLayout(self)
        row.setContentsMargins(9, 7, 5, 7)
        row.setSpacing(4)
        col = QVBoxLayout()
        col.setSpacing(1)
        title = QLabel(elide(conv.title or "New chat", 30))
        title.setStyleSheet("font-weight: 600;")
        col.addWidget(title)
        sub_text = fmt_ago(conv.updated_at)
        if conv.message_count:
            sub_text += f" · {conv.message_count} message{'s' if conv.message_count != 1 else ''}"
        sub = QLabel(sub_text)
        sub.setObjectName("MutedSmall")
        col.addWidget(sub)
        row.addLayout(col, 1)
        self.rename_btn = icon_button("edit", "Rename conversation", button_size=24, size=13)
        self.rename_btn.setProperty("rowAction", "true")
        self.rename_btn.setFocusPolicy(Qt.TabFocus)
        self.rename_btn.clicked.connect(lambda: self.rename_requested.emit(self.conv_id))
        row.addWidget(self.rename_btn)
        self.delete_btn = icon_button("trash", "Delete conversation", button_size=24, size=13)
        self.delete_btn.setProperty("rowAction", "true")
        self.delete_btn.setFocusPolicy(Qt.TabFocus)
        self.delete_btn.clicked.connect(lambda: self.delete_requested.emit(self.conv_id))
        row.addWidget(self.delete_btn)

    def set_active(self, active: bool) -> None:
        set_prop(self, "active", "true" if active else "false")

    def mouseReleaseEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.opened.emit(self.conv_id)
        super().mouseReleaseEvent(event)


class ChatPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._conv: Conversation | None = None
        self._ephemeral = False
        self._messages: list[Message] = []
        self._views: dict[str, MessageView] = {}
        self._presets: list[Preset] = []
        self._params: GenerationParams = GenerationParams()
        self._runner: StreamRunner | None = None
        self._generating = False
        self._stream_view: MessageView | None = None
        self._stream_text = ""
        self._stream_reasoning = ""
        self._stream_pending_id = ""
        self._stream_clock = time.time()
        self._editing: tuple[int, str] | None = None
        self._loading_ui = False

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._paint_stream)
        self._params_timer = QTimer(self)
        self._params_timer.setSingleShot(True)
        self._params_timer.timeout.connect(self._persist_params)
        self._system_timer = QTimer(self)
        self._system_timer.setSingleShot(True)
        self._system_timer.timeout.connect(self._persist_system_prompt)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        # ---- history sidebar -------------------------------------------------------
        self.sidebar = QFrame()
        self.sidebar.setObjectName("ChatSidebar")
        self.sidebar.setFixedWidth(264)
        self.sidebar.setProperty("collapsed", "false")
        self._sidebar_collapsed = False
        sb = QVBoxLayout(self.sidebar)
        sb.setContentsMargins(12, 12, 12, 12)
        sb.setSpacing(9)

        sb_top = QHBoxLayout()
        sb_top.setSpacing(6)
        self._sb_top = sb_top
        sb_title = QLabel("Conversations")
        sb_title.setObjectName("SectionTitle")
        self._sb_title = sb_title
        sb_top.addWidget(sb_title, 1)
        self.new_btn = make_button("New chat", variant="subtle", icon_name="plus", small=True, tooltip="Start a new chat (Ctrl+N)")
        self.new_btn.clicked.connect(self.new_chat)
        sb_top.addWidget(self.new_btn)
        self.sidebar_toggle_btn = icon_button("chevron-left", "Collapse conversations sidebar", variant="ghost", button_size=24, size=13)
        self.sidebar_toggle_btn.setProperty("collapsed", "false")
        self.sidebar_toggle_btn.clicked.connect(self._toggle_history_sidebar)
        sb_top.addWidget(self.sidebar_toggle_btn)
        sb.addLayout(sb_top)

        self.search = SearchField("Search conversations")
        self.search.textChanged.connect(self._refresh_history)
        sb.addWidget(self.search)

        self.history_container = QWidget()
        self.history_layout = QVBoxLayout(self.history_container)
        self.history_layout.setContentsMargins(0, 0, 2, 0)
        self.history_layout.setSpacing(3)
        self.history_layout.addStretch(1)
        self.history_scroll = QScrollArea()
        self.history_scroll.setWidgetResizable(True)
        self.history_scroll.setFrameShape(QFrame.NoFrame)
        self.history_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.history_scroll.setWidget(self.history_container)
        sb.addWidget(self.history_scroll, 1)

        self.history_empty = muted("No conversations yet. Your chats will appear here.", small=True, wrap=True)
        sb.addWidget(self.history_empty)
        self.persistence_note = muted("Conversations are stored only on this computer.", small=True, wrap=True)
        sb.addWidget(self.persistence_note)
        self._history_empty_wanted = True
        self._history_sidebar_parts = (
            self._sb_title, self.new_btn, self.search, self.history_scroll, self.persistence_note,
        )
        root.addWidget(self.sidebar)

        # ---- centre column ---------------------------------------------------------
        centre = QVBoxLayout()
        centre.setSpacing(8)
        root.addLayout(centre, 1)

        top_bar = QVBoxLayout()
        top_bar.setContentsMargins(2, 0, 2, 0)
        top_bar.setSpacing(6)
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.title_label = QLabel("New chat")
        self.title_label.setObjectName("SectionTitle")
        self.title_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.title_label.setMinimumWidth(0)
        self.title_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        top_row.addWidget(self.title_label, 1)
        self.state_pill = Pill("Server stopped", "neutral")
        top_row.addWidget(self.state_pill)
        self.settings_toggle = icon_button("sliders", "Show or hide generation settings", variant="ghost", button_size=30, size=17)
        self.settings_toggle.setCheckable(True)
        self.settings_toggle.setChecked(True)
        self.settings_toggle.toggled.connect(self._toggle_settings_panel)
        top_row.addWidget(self.settings_toggle)
        top_bar.addLayout(top_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(150)
        self.model_combo.setMaximumWidth(300)
        self.model_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.model_combo.setToolTip("The model llama-server is currently serving")
        action_row.addWidget(self.model_combo, 1)
        action_row.addStretch(0)
        self.export_btn = QPushButton("Export")
        self.export_btn.setProperty("variant", "secondary")
        self.export_btn.setProperty("size", "sm")
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.setToolTip("Export this conversation as Markdown or JSON")
        self.export_menu = QMenu(self.export_btn)
        self.export_menu.addAction("Export as Markdown (.md)", self._export_markdown)
        self.export_menu.addAction("Export as JSON (.json)", self._export_json)
        self.export_btn.setMenu(self.export_menu)
        action_row.addWidget(self.export_btn)

        self.clear_btn = make_button("Clear", variant="ghost", icon_name="trash", small=True, tooltip="Clear all messages in this conversation")
        self.clear_btn.clicked.connect(self._clear_conversation)
        action_row.addWidget(self.clear_btn)
        top_bar.addLayout(action_row)
        centre.addLayout(top_bar)

        self.model_load_bar = LoadingBar()
        centre.addWidget(self.model_load_bar)

        self.banner = Banner("", "error")
        self.banner.set_action("Choose a model", lambda: ctx.navigate("models"))
        self.banner.hide()
        centre.addWidget(self.banner)

        self.stack = QStackedWidget()
        centre.addWidget(self.stack, 1)

        # welcome view
        self.welcome = QWidget()
        wl = QVBoxLayout(self.welcome)
        wl.setContentsMargins(20, 20, 20, 20)
        wl.setSpacing(12)
        wl.addStretch(1)
        badge = IconBadge("chat", "accent", 58, 28)
        wl.addWidget(badge, 0, Qt.AlignHCenter)
        welcome_title = QLabel("Start a conversation")
        welcome_title.setObjectName("WelcomeTitle")
        welcome_title.setAlignment(Qt.AlignCenter)
        wl.addWidget(welcome_title)
        self.welcome_text = QLabel("")
        self.welcome_text.setObjectName("WelcomeText")
        self.welcome_text.setWordWrap(True)
        self.welcome_text.setAlignment(Qt.AlignCenter)
        self.welcome_text.setMaximumWidth(620)
        wl.addWidget(self.welcome_text, 0, Qt.AlignHCenter)
        suggestions_host = QWidget()
        sg = QVBoxLayout(suggestions_host)
        sg.setContentsMargins(0, 8, 0, 0)
        sg.setSpacing(8)
        sg_label = caption("SUGGESTED PROMPTS")
        sg_label.setAlignment(Qt.AlignCenter)
        sg.addWidget(sg_label)
        grid = QHBoxLayout()
        grid.setSpacing(8)
        for title, prompt in _WELCOME_SUGGESTIONS:
            btn = QPushButton(title)
            btn.setObjectName("Suggestion")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(prompt)
            btn.clicked.connect(lambda _checked=False, pr=prompt: self._use_suggestion(pr))
            grid.addWidget(btn)
        sg.addLayout(grid)
        wl.addWidget(suggestions_host, 0, Qt.AlignHCenter)
        wl.addStretch(2)
        self.stack.addWidget(self.welcome)

        # conversation view
        self.conv_view = QWidget()
        cv = QVBoxLayout(self.conv_view)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)
        self.messages_scroll = QScrollArea()
        self.messages_scroll.setObjectName("ChatScroll")
        self.messages_scroll.setWidgetResizable(True)
        self.messages_scroll.setFrameShape(QFrame.NoFrame)
        self.messages_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.messages_host = QWidget()
        self.messages_layout = QVBoxLayout(self.messages_host)
        self.messages_layout.setContentsMargins(4, 4, 10, 8)
        self.messages_layout.setSpacing(12)
        self.messages_layout.addStretch(1)
        self.messages_scroll.setWidget(self.messages_host)
        cv.addWidget(self.messages_scroll, 1)
        self.stack.addWidget(self.conv_view)
        self.stack.setCurrentWidget(self.welcome)

        # edit bar
        self.edit_bar = QFrame()
        self.edit_bar.setObjectName("EditBar")
        eb = QHBoxLayout(self.edit_bar)
        eb.setContentsMargins(10, 6, 8, 6)
        eb.setSpacing(8)
        self.edit_label = QLabel("Editing an earlier message — sending replaces it and everything after it.")
        self.edit_label.setWordWrap(True)
        eb.addWidget(self.edit_label, 1)
        cancel_edit = make_button("Cancel edit", variant="ghost", small=True, icon_name="x")
        cancel_edit.clicked.connect(self._cancel_edit)
        eb.addWidget(cancel_edit)
        self.edit_bar.hide()
        centre.addWidget(self.edit_bar)

        # composer
        composer_card = QFrame()
        composer_card.setObjectName("Composer")
        cc = QVBoxLayout(composer_card)
        cc.setContentsMargins(12, 10, 10, 10)
        cc.setSpacing(6)
        self.composer = ComposerEdit()
        self.composer.submitted.connect(self._send)
        cc.addWidget(self.composer)
        composer_row = QHBoxLayout()
        composer_row.setSpacing(8)
        self.composer_hint = QLabel("Enter to send · Shift+Enter for a new line")
        self.composer_hint.setObjectName("ComposerHint")
        composer_row.addWidget(self.composer_hint, 1)
        self.send_btn = make_button("Send", variant="primary", icon_name="send", tooltip="Send the message (Enter)")
        self.send_btn.clicked.connect(self._send_or_stop)
        composer_row.addWidget(self.send_btn)
        cc.addLayout(composer_row)
        centre.addWidget(composer_card)

        # ---- right settings panel --------------------------------------------------
        self.right_scroll = QScrollArea()
        self.right_scroll.setWidgetResizable(True)
        self.right_scroll.setFrameShape(QFrame.NoFrame)
        self.right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.right_scroll.setFixedWidth(312)
        self.right_scroll.setProperty("collapsed", "false")
        self._right_panel_collapsed = False
        self.right_panel = QFrame()
        self.right_panel.setObjectName("ChatRightPanel")
        rp = QVBoxLayout(self.right_panel)
        rp.setContentsMargins(14, 12, 14, 14)
        rp.setSpacing(9)
        rp_head = QHBoxLayout()
        rp_title = QLabel("Generation settings")
        rp_title.setObjectName("CardTitle")
        rp_head.addWidget(rp_title, 1)
        rp.addLayout(rp_head)
        rp_sub = muted("Changes apply to the next reply and are saved with this conversation.", small=True, wrap=True)
        rp.addWidget(rp_sub)

        rp.addWidget(caption("SYSTEM PROMPT"))
        self.system_edit = QPlainTextEdit()
        self.system_edit.setPlaceholderText("Optional instructions for the assistant…")
        self.system_edit.setFixedHeight(96)
        self.system_edit.setTabChangesFocus(True)
        self.system_edit.textChanged.connect(self._system_prompt_edited)
        rp.addWidget(self.system_edit)
        prompt_row = QHBoxLayout()
        prompt_row.setSpacing(4)
        self.reset_prompt_btn = make_button("Reset to default", variant="link", small=True)
        self.reset_prompt_btn.clicked.connect(self._reset_system_prompt)
        prompt_row.addWidget(self.reset_prompt_btn)
        prompt_row.addStretch(1)
        rp.addLayout(prompt_row)

        self.params_panel = ParamsPanel(show_presets=True)
        self.params_panel.params_changed.connect(self._on_params_changed)
        self.params_panel.preset_applied.connect(self._on_preset_applied)
        rp.addWidget(self.params_panel)
        manage_presets = make_button("Manage presets…", variant="ghost", small=True, icon_name="sliders")
        manage_presets.clicked.connect(self._manage_presets)
        rp.addWidget(manage_presets)
        rp.addStretch(1)
        self.right_scroll.setWidget(self.right_panel)
        root.addWidget(self.right_scroll)

        # ---- wiring ----------------------------------------------------------------
        ctx.new_chat_requested.connect(self.new_chat)
        ctx.open_conversation_requested.connect(self.open_conversation)
        ctx.presets_changed.connect(self._reload_presets)
        ctx.model_loaded.connect(lambda _e: self._refresh_model_state())
        ctx.model_unloaded.connect(self._refresh_model_state)
        ctx.server.state_changed.connect(lambda _s: self._refresh_model_state())
        ctx.server.facts_changed.connect(lambda _f: self._refresh_model_state())
        ctx.settings_changed.connect(lambda _s: self._settings_changed())

        self._reload_presets()
        self._refresh_history()
        self._refresh_model_state()
        self._load_conversation_ui()

    # ================================================================== public navigation

    def on_show(self, payload: Any = None) -> None:
        if isinstance(payload, str) and payload:
            self.open_conversation(payload)
        self._refresh_model_state()
        self._refresh_history()
        self.composer.setFocus()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        # Auto-collapse secondary panels on narrow windows
        narrow = self.width() < 1100
        if narrow and not self._sidebar_collapsed:
            self._toggle_history_sidebar()
        elif not narrow and self._sidebar_collapsed:
            self._toggle_history_sidebar()

    def on_theme_changed(self) -> None:
        refresh_icons(self)
        self._refresh_icons_explicit()
        for view in self._views.values():
            view.refresh()
        self._refresh_history()

    def _refresh_icons_explicit(self) -> None:
        p = active_palette()
        self.export_btn.setIcon(icon("download", p.text2, 15))
        self.send_btn.setIcon(icon("stop" if self._generating else "send", p.on_accent if self._generating else p.on_accent, 17))

    # ================================================================== history sidebar

    def _refresh_history(self, *_args: Any) -> None:
        if not hasattr(self, "history_layout"):
            return
        clear_layout(self.history_layout)
        term = self.search.text().strip() if hasattr(self, "search") else ""
        try:
            conversations = self.ctx.conversations.list(term)
        except Exception as exc:
            log.warning("Could not list conversations: %s", exc)
            conversations = []
        persist = bool(self.ctx.settings.chat.persist_conversations)
        self.persistence_note.setText(
            "Saved locally in studio.db on this PC. Nothing is uploaded."
            if persist
            else "Saving is off (Settings → Chat): chats are kept in memory and vanish when you leave this page."
        )
        self._history_empty_wanted = not conversations
        if not conversations:
            self.history_empty.setText(
                "No conversations match your search." if term else "No conversations yet. Your chats will appear here."
            )
        active_id = self._conv.id if self._conv is not None else ""
        for conv in conversations:
            row = ConversationRow(conv, conv.id == active_id)
            row.opened.connect(self.open_conversation)
            row.rename_requested.connect(self._rename_conversation)
            row.delete_requested.connect(self._delete_conversation)
            self.history_layout.addWidget(row)
        self.history_layout.addStretch(1)
        self._apply_history_sidebar_state()

    def _rename_conversation(self, conv_id: str) -> None:
        conv = self.ctx.conversations.get(conv_id)
        if conv is None:
            return
        new_title = ask_text(self, "Rename conversation", "Conversation title", conv.title)
        if new_title is None:
            return
        clean = " ".join(new_title.split())[:80]
        if not clean:
            self.ctx.notify("A conversation needs a title.", "warning")
            return
        try:
            self.ctx.conversations.rename(conv_id, clean)
        except Exception as exc:
            self.ctx.notify(f"Could not rename conversation: {exc}", "error")
            return
        self.ctx.conversations_changed.emit()
        if self._conv is not None and self._conv.id == conv_id:
            self._conv.title = clean
            self.title_label.setText(elide(clean, 60))
        self._refresh_history()

    def _delete_conversation(self, conv_id: str) -> None:
        conv = self.ctx.conversations.get(conv_id)
        if conv is None:
            return
        if self._generating and self._conv is not None and self._conv.id == conv_id:
            self.ctx.notify("Stop the current generation before deleting this conversation.", "warning")
            return
        if not confirm(
            self, "Delete conversation",
            f"Delete “{elide(conv.title, 60)}” and all of its messages?\n\nThis cannot be undone.",
            "Delete", danger=True,
        ):
            return
        try:
            self.ctx.conversations.delete(conv_id)
        except Exception as exc:
            self.ctx.notify(f"Could not delete conversation: {exc}", "error")
            return
        self.ctx.conversations_changed.emit()
        if self._conv is not None and not self._ephemeral and self._conv.id == conv_id:
            self._conv = None
            self._messages = []
            self._clear_message_views()
            self._load_conversation_ui()
        self._refresh_history()
        self.ctx.notify("Conversation deleted.", "success")

    # ================================================================== conversation switching

    def _default_params(self) -> tuple[GenerationParams, str]:
        settings = self.ctx.settings.chat
        preset = self.ctx.presets_repo.get(settings.default_preset_id)
        if preset is None:
            preset = next((p for p in self._presets if p.id == settings.default_preset_id), None)
        if preset is None:
            preset = self._presets[0] if self._presets else None
        if preset is not None:
            return preset.params.model_copy(deep=True), preset.id
        return GenerationParams(), ""

    def new_chat(self) -> None:
        if self._generating:
            self.ctx.notify("Stop the current generation before starting a new chat.", "warning")
            return
        self._conv = None
        self._ephemeral = False
        self._messages = []
        self._clear_message_views()
        self._cancel_edit(silent=True)
        params, preset_id = self._default_params()
        self._params = params
        self._load_conversation_ui()
        self._refresh_history()
        self.composer.setFocus()
        self.ctx.navigate("chat")

    def open_conversation(self, conv_id: str) -> None:
        if self._generating:
            self.ctx.notify("Stop the current generation before switching conversations.", "warning")
            return
        if self._conv is not None and not self._ephemeral and self._conv.id == conv_id:
            self._refresh_history()
            return
        conv = self.ctx.conversations.get(conv_id)
        if conv is None:
            self.ctx.notify("That conversation no longer exists.", "warning")
            self._refresh_history()
            return
        self._flush_pending_saves()
        self._conv = conv
        # With saving turned off, continue in memory only even for previously saved chats.
        self._ephemeral = not bool(self.ctx.settings.chat.persist_conversations)
        self._messages = self.ctx.conversations.messages(conv_id)
        self._params = conv.params.model_copy(deep=True)
        self._cancel_edit(silent=True)
        self._load_conversation_ui()
        self._refresh_history()
        self.composer.setFocus()

    def _flush_pending_saves(self) -> None:
        if self._params_timer.isActive():
            self._params_timer.stop()
            self._persist_params()
        if self._system_timer.isActive():
            self._system_timer.stop()
            self._persist_system_prompt()

    def _clear_message_views(self) -> None:
        while self.messages_layout.count() > 1:
            item = self.messages_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._views.clear()

    def _load_conversation_ui(self) -> None:
        """Push the active conversation (or the empty new-chat state) into all widgets."""
        self._loading_ui = True
        try:
            conv = self._conv
            self.system_edit.blockSignals(True)
            if conv is None:
                self.title_label.setText("New chat")
                self.system_edit.setPlainText(self.ctx.settings.chat.default_system_prompt)
                self.params_panel.set_context_note("")
                default_params, default_preset = self._default_params()
                self._params = default_params
                self.params_panel.set_params(default_params, preset_id=default_preset)
            else:
                self.title_label.setText(elide(conv.title or "New chat", 60))
                self.system_edit.setPlainText(conv.system_prompt or "")
                self.params_panel.set_params(conv.params, preset_id=conv.preset_id or "")
                self._params = self.params_panel.params()
            self.system_edit.blockSignals(False)

            self._clear_message_views()
            if conv is None or not self._messages:
                if conv is not None:
                    self.stack.setCurrentWidget(self.welcome)
                    self.welcome_text.setText(
                        "This conversation is empty. Type a message below to begin."
                    )
                else:
                    self.stack.setCurrentWidget(self.welcome)
                    self.welcome_text.setText(self._welcome_text())
            else:
                for msg in self._messages:
                    self._add_message_view(msg)
                self.stack.setCurrentWidget(self.conv_view)
                QTimer.singleShot(0, self._scroll_to_bottom)
            has_conv = conv is not None
            self.export_btn.setEnabled(has_conv)
            self.clear_btn.setEnabled(has_conv and bool(self._messages))
            self._update_edit_bar()
        finally:
            self._loading_ui = False
        self._update_context_note()

    def _welcome_text(self) -> str:
        ctx = self.ctx
        if ctx.server.state == "running" and ctx.loaded_entry is not None:
            return (
                f"{ctx.loaded_entry.display_name} is loaded and ready. Ask a question below — "
                "replies stream from llama-server running on this computer."
            )
        if ctx.server.state in ("starting", "stopping"):
            return "The local model server is busy. You can write a message now and send it once it is ready."
        return (
            "No model is loaded yet. Load a GGUF model from your library first, then come back here "
            "to chat. Conversations stay on this computer."
        )

    def _use_suggestion(self, prompt: str) -> None:
        self.composer.set_plain(prompt)
        cursor = self.composer.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.composer.setTextCursor(cursor)
        self.composer.setFocus()

    # ================================================================== presets / params

    def _reload_presets(self) -> None:
        try:
            self._presets = self.ctx.presets_repo.list()
        except Exception as exc:
            log.warning("Could not load presets: %s", exc)
            self._presets = []
        if not hasattr(self, "params_panel"):
            return
        wanted = self.params_panel.current_preset_id()
        if self._conv is not None and not self._ephemeral:
            wanted = self._conv.preset_id
        elif self._conv is None:
            wanted = self._default_params()[1]
        self.params_panel.set_presets(self._presets, wanted)
        # set_presets only changes the combo; keep the parameter values untouched.

    def _manage_presets(self) -> None:
        from ..dialogs import PresetManagerDialog

        dialog = PresetManagerDialog(self.ctx, self)
        dialog.exec()
        dialog.deleteLater()
        self._reload_presets()

    def _on_preset_applied(self, preset: Any) -> None:
        if not isinstance(preset, Preset):
            return
        self._params = preset.params.model_copy(deep=True)
        if self._conv is not None:
            self._conv.preset_id = preset.id
            self._conv.params = self._params.model_copy(deep=True)
        self._schedule_params_save()

    def _on_params_changed(self, params: Any) -> None:
        if self._loading_ui or not isinstance(params, GenerationParams):
            return
        self._params = params.model_copy(deep=True)
        if self._conv is not None:
            self._conv.params = self._params.model_copy(deep=True)
            self._conv.preset_id = self.params_panel.current_preset_id()
        self._schedule_params_save()

    def _schedule_params_save(self) -> None:
        if self._conv is not None and not self._ephemeral:
            self._params_timer.start(350)

    def _persist_params(self) -> None:
        conv = self._conv
        if conv is None or self._ephemeral:
            return
        try:
            self.ctx.conversations.set_params(conv.id, self._params, self.params_panel.current_preset_id())
        except Exception as exc:
            log.warning("Could not save conversation parameters: %s", exc)

    def _system_prompt_edited(self) -> None:
        if self._loading_ui:
            return
        if self._conv is not None:
            self._conv.system_prompt = self.system_edit.toPlainText()
            if not self._ephemeral:
                self._system_timer.start(500)

    def _persist_system_prompt(self) -> None:
        conv = self._conv
        if conv is None or self._ephemeral:
            return
        try:
            conv.system_prompt = self.system_edit.toPlainText()
            self.ctx.conversations.update(conv, touch=False)
        except Exception as exc:
            log.warning("Could not save system prompt: %s", exc)

    def _reset_system_prompt(self) -> None:
        self.system_edit.setPlainText(self.ctx.settings.chat.default_system_prompt)
        if self._conv is not None:
            self._conv.system_prompt = self.system_edit.toPlainText()
            if not self._ephemeral:
                self._system_timer.start(100)

    def _toggle_settings_panel(self, visible: bool) -> None:
        self.right_scroll.setVisible(visible)
        self._right_panel_collapsed = not visible
        self.right_scroll.setProperty("collapsed", "true" if not visible else "false")
        set_prop(self.settings_toggle, "active", "true" if visible else "false")
        self._adjust_panel_widths()

    # ================================================================== model state

    def _toggle_history_sidebar(self) -> None:
        self._sidebar_collapsed = not self._sidebar_collapsed
        self.sidebar.setProperty("collapsed", "true" if self._sidebar_collapsed else "false")
        self.sidebar_toggle_btn.setProperty("collapsed", "true" if self._sidebar_collapsed else "false")
        self.sidebar_toggle_btn.setIcon(icon("chevron-right" if self._sidebar_collapsed else "chevron-left", active_palette().text2, 13))
        self.sidebar_toggle_btn.setToolTip("Expand conversations" if self._sidebar_collapsed else "Collapse conversations")
        self.sidebar.setFixedWidth(56 if self._sidebar_collapsed else 264)
        self._apply_history_sidebar_state()
        repolish(self.sidebar)
        repolish(self.sidebar_toggle_btn)
        self._adjust_panel_widths()

    def _apply_history_sidebar_state(self) -> None:
        """Hide history controls when the sidebar is collapsed to a rail."""
        if not hasattr(self, "_history_sidebar_parts"):
            return
        collapsed = self._sidebar_collapsed
        for widget in self._history_sidebar_parts:
            widget.setVisible(not collapsed)
        self.history_empty.setVisible((not collapsed) and self._history_empty_wanted)
        self._sb_top.setAlignment(
            self.sidebar_toggle_btn, Qt.AlignHCenter if collapsed else Qt.AlignRight
        )

    def _adjust_panel_widths(self) -> None:
        """Adjust fixed panel widths based on collapsed state."""
        if hasattr(self, "sidebar"):
            self.sidebar.setFixedWidth(56 if self._sidebar_collapsed else 264)
        if hasattr(self, "right_scroll") and not self._right_panel_collapsed:
            self.right_scroll.setFixedWidth(312)

    def _refresh_model_state(self, *_args: Any) -> None:
        ctx = self.ctx
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        state = ctx.server.state
        if state == "running" and ctx.active_model_id():
            entry = ctx.loaded_entry
            label = entry.display_name if entry is not None else ctx.active_model_id()
            self.model_combo.addItem(label, ctx.active_model_id())
            self.model_combo.setEnabled(True)
            self.model_combo.setToolTip(
                f"Serving {label} through {ctx.describe_backend()} at {ctx.api_base()}"
            )
        else:
            self.model_combo.addItem("No model loaded", "")
            self.model_combo.setEnabled(False)
            self.model_combo.setToolTip("Load a model in the Models page to chat.")
        self.model_combo.blockSignals(False)

        apply_state_pill(self.state_pill, state, prefix="Server")
        self.model_load_bar.setVisible(state in ("starting", "stopping"))
        self._welcome_hint_refresh()
        self._update_send_button()
        self._update_context_note()

    def _welcome_hint_refresh(self) -> None:
        if self._conv is None:
            self.welcome_text.setText(self._welcome_text())

    def _update_context_note(self) -> None:
        facts = self.ctx.server.facts
        parts: list[str] = []
        if facts.state == "running":
            n_ctx = facts.server_n_ctx or (facts.runtime.context_size if facts.runtime else None)
            if n_ctx:
                parts.append(f"Server context window: {n_ctx:,} tokens (prompt + reply).")
            if facts.server_slots:
                parts.append(f"{facts.server_slots} slot(s).")
        elif self._conv is not None and not self._ephemeral:
            parts.append("The server is not running; prompts are sent once a model is loaded.")
        self.params_panel.set_context_note(" ".join(parts))

    def _settings_changed(self, *_args: Any) -> None:
        self._welcome_hint_refresh()
        self._refresh_history()
        markdown = bool(self.ctx.settings.chat.markdown_enabled)
        for view in self._views.values():
            # Markdown setting only affects rendering; re-render all messages.
            view.markdown_enabled = markdown
            view.refresh()
        self._update_context_note()

    # ================================================================== message views

    def _add_message_view(self, msg: Message) -> MessageView:
        view = MessageView(
            msg.role,
            msg.content,
            msg_id=msg.id,
            model=msg.model or "",
            created_at=msg.created_at,
            stats=msg.stats,
            markdown_enabled=bool(self.ctx.settings.chat.markdown_enabled),
            parent=self.messages_host,
        )
        view.copy_requested.connect(self._on_copy_message)
        view.edit_requested.connect(self._on_edit_message)
        view.regenerate_requested.connect(self._on_regenerate_message)
        self._views[msg.id] = view
        self.messages_layout.insertWidget(max(0, self.messages_layout.count() - 1), view)
        return view

    def _is_last_assistant(self, msg_id: str) -> bool:
        if not self._messages:
            return False
        last = self._messages[-1]
        return last.id == msg_id and last.role == "assistant"

    def _update_message_actions(self) -> None:
        last_assistant_id = ""
        if self._messages and self._messages[-1].role == "assistant":
            last_assistant_id = self._messages[-1].id
        for msg_id, view in self._views.items():
            view._action_row.setEnabled(not self._generating)
            view._edit_btn.setEnabled(not self._generating)
            can_regen = (
                not self._generating
                and view.role == "assistant"
                and msg_id == last_assistant_id
            )
            view._regen_btn.setEnabled(can_regen)
            view._regen_btn.setVisible(view.role == "assistant")
            view._edit_btn.setVisible(view.role == "user")

    def _on_copy_message(self, msg_id: str) -> None:
        if msg_id == "__code__":
            self.ctx.notify("Code block copied to clipboard.", "success")
            return
        view = self._views.get(msg_id)
        if view is not None:
            view.copy_text()
            self.ctx.notify("Message copied to clipboard.", "success")

    def _on_edit_message(self, msg_id: str) -> None:
        if self._generating:
            self.ctx.notify("Stop the current generation before editing.", "warning")
            return
        msg = next((m for m in self._messages if m.id == msg_id), None)
        if msg is None or msg.role != "user":
            return
        self._editing = (msg.seq, msg.content)
        self.composer.set_plain(msg.content)
        self._update_edit_bar()
        self.composer.setFocus()

    def _cancel_edit(self, silent: bool = False) -> None:
        if self._editing is None:
            return
        self._editing = None
        if not silent:
            self.composer.set_plain("")
        self._update_edit_bar()

    def _update_edit_bar(self) -> None:
        editing = self._editing is not None
        self.edit_bar.setVisible(editing)
        if editing:
            self.edit_label.setText(
                "Editing an earlier message — sending replaces it and everything after it."
            )

    def _on_regenerate_message(self, msg_id: str) -> None:
        if self._generating:
            return
        if not self._messages or self._messages[-1].id != msg_id or self._messages[-1].role != "assistant":
            self.ctx.notify("Only the most recent reply can be regenerated.", "info")
            return
        if self.ctx.server.state != "running":
            self._show_error("Load a model before generating a reply.")
            return
        self._clear_error()
        last = self._messages.pop()
        view = self._views.pop(last.id, None)
        if view is not None:
            view.setParent(None)
            view.deleteLater()
        if self._conv is not None and not self._ephemeral and not last.id.startswith("m_local_"):
            try:
                self.ctx.conversations.delete_message(last.id)
            except Exception as exc:
                log.warning("Could not delete message for regeneration: %s", exc)
        if not self._messages and self._conv is not None:
            self.stack.setCurrentWidget(self.welcome)
        self._run_generation()

    # ================================================================== send / stream

    def _show_error(self, message: str) -> None:
        self.banner.set_message(message, "error")
        self.banner.set_action("Choose a model", lambda: self.ctx.navigate("models"))
        self.banner.show()

    def _clear_error(self) -> None:
        self.banner.clear()

    def _update_send_button(self) -> None:
        p = active_palette()
        if self._generating:
            self.send_btn.setText("Stop")
            self.send_btn.setProperty("variant", "danger")
            self.send_btn.setIcon(icon("stop", p.text, 17))
            self.send_btn.setToolTip("Stop generating (partial text is kept)")
            self.composer_hint.setText("Generating… press Stop to cancel")
        else:
            self.send_btn.setText("Send")
            self.send_btn.setProperty("variant", "primary")
            self.send_btn.setIcon(icon("send", p.on_accent, 17))
            self.send_btn.setToolTip("Send the message (Enter)")
            self.composer_hint.setText("Enter to send · Shift+Enter for a new line")
        repolish(self.send_btn)

    def _send_or_stop(self) -> None:
        if self._generating:
            if self._runner is not None:
                self._runner.stop()
            self.send_btn.setEnabled(False)
            return
        self._send()

    def _send(self) -> None:
        if self._generating:
            return
        text = self.composer.toPlainText().strip()
        if not text:
            self.composer.setFocus()
            return
        ctx = self.ctx
        if ctx.server.state != "running":
            self._show_error(
                "No model is running. Load a GGUF model from the library and wait for the server to become ready."
            )
            ctx.notify("Load a model before sending a message.", "warning")
            return

        self._clear_error()
        # Apply an in-progress edit first: drop the edited message and everything after it.
        if self._editing is not None:
            cut_seq, _old = self._editing
            self._editing = None
            self._update_edit_bar()
            if self._conv is not None and not self._ephemeral:
                try:
                    ctx.conversations.delete_messages_from_seq(self._conv.id, cut_seq)
                except Exception as exc:
                    log.warning("Could not apply edit: %s", exc)
            self._messages = [m for m in self._messages if m.seq < cut_seq]
            for msg_id in [mid for mid, v in self._views.items() if self._seq_of(mid) >= cut_seq]:
                view = self._views.pop(msg_id, None)
                if view is not None:
                    view.setParent(None)
                    view.deleteLater()

        persist = bool(ctx.settings.chat.persist_conversations)
        model_id = ctx.active_model_id() or "local-model"
        self._sync_conversation_for_send(model_id, persist)
        assert self._conv is not None

        conv = self._conv
        if persist:
            try:
                msg = ctx.conversations.add_message(
                    conv.id, "user", text, model=model_id, preset_id=self.params_panel.current_preset_id()
                )
            except Exception as exc:
                self._show_error(f"Could not save your message: {exc}")
                return
        else:
            seq = (self._messages[-1].seq + 1) if self._messages else 0
            msg = Message(
                id="m_local_" + uuid.uuid4().hex[:12],
                conversation_id=conv.id,
                role="user",
                content=text,
                model=model_id,
                created_at=time.time(),
                seq=seq,
            )
        self._messages.append(msg)
        self._add_message_view(msg)
        self.composer.set_plain("")
        self.stack.setCurrentWidget(self.conv_view)
        self.clear_btn.setEnabled(True)
        QTimer.singleShot(0, self._scroll_to_bottom)
        self._run_generation()

    def _seq_of(self, msg_id: str) -> int:
        for m in self._messages:
            if m.id == msg_id:
                return m.seq
        return 10 ** 9

    def _sync_conversation_for_send(self, model_id: str, persist: bool) -> None:
        ctx = self.ctx
        system_prompt = self.system_edit.toPlainText()
        params = self.params_panel.params()
        preset_id = self.params_panel.current_preset_id()
        self._params = params
        if not persist:
            if self._conv is None:
                self._conv = Conversation(
                    id="ephemeral_" + uuid.uuid4().hex[:12],
                    title="New chat",
                    model=model_id,
                    system_prompt=system_prompt,
                    preset_id=preset_id,
                    params=params,
                    created_at=time.time(),
                    updated_at=time.time(),
                    message_count=len(self._messages),
                    preview="",
                )
                self._messages = []
            elif not self._ephemeral:
                # Detach an existing saved conversation: continue in memory only, keeping
                # the messages already on screen as context.
                old = self._conv
                self._conv = Conversation(
                    id="ephemeral_" + uuid.uuid4().hex[:12],
                    title=old.title,
                    model=model_id,
                    system_prompt=system_prompt,
                    preset_id=preset_id,
                    params=params.model_copy(deep=True),
                    created_at=old.created_at,
                    updated_at=time.time(),
                    message_count=len(self._messages),
                    preview="",
                )
            self._ephemeral = True
            self._conv.model = model_id
            self._conv.system_prompt = system_prompt
            self._conv.params = params.model_copy(deep=True)
            self._conv.preset_id = preset_id
            return

        if self._conv is None or self._ephemeral:
            conv = ctx.conversations.create(
                model=model_id, system_prompt=system_prompt, preset_id=preset_id, params=params
            )
            self._conv = conv
            self._ephemeral = False
            self._messages = []
            self.title_label.setText(conv.title)
        else:
            self._conv.model = model_id
            self._conv.system_prompt = system_prompt
            self._conv.params = params.model_copy(deep=True)
            self._conv.preset_id = preset_id
            try:
                ctx.conversations.update(self._conv, touch=False)
                ctx.conversations.set_params(self._conv.id, params, preset_id)
            except Exception as exc:
                log.warning("Could not persist conversation settings: %s", exc)

    def _run_generation(self) -> None:
        ctx = self.ctx
        if not self._messages:
            return
        model_id = ctx.active_model_id() or "local-model"
        system_prompt = self.system_edit.toPlainText()
        payload = build_messages(system_prompt, [
            {"role": m.role, "content": m.content} for m in self._messages if m.role in ("user", "assistant")
        ])
        if not payload or payload[-1]["role"] != "user":
            self._show_error("There is no user message to answer.")
            return

        # Instantiate and bind the runner (parented so it is cleaned up with the page).
        self._runner = StreamRunner(
            ctx.api_base(),
            mode="chat",
            model=model_id,
            params=self._params.model_copy(deep=True),
            messages=payload,
            kind="chat",
            tracker=ctx.monitor.tracker,
            observer=InferenceObserver(ctx.neural_hub, kind="chat", model=model_id),
            parent=self,
        )
        self._runner.event.connect(self._on_stream_event)
        self._runner.finished.connect(self._on_stream_finished)
        self._runner.failed.connect(self._on_stream_failed)

        self._generating = True
        self._stream_text = ""
        self._stream_reasoning = ""
        self._stream_clock = time.time()
        self._stream_pending_id = "m_local_" + uuid.uuid4().hex[:12]
        stream_view = MessageView(
            "assistant",
            "",
            msg_id=self._stream_pending_id,
            model=model_id,
            created_at=self._stream_clock,
            streaming=True,
            markdown_enabled=bool(ctx.settings.chat.markdown_enabled),
            parent=self.messages_host,
        )
        stream_view.copy_requested.connect(self._on_copy_message)
        self._stream_view = stream_view
        self._views[self._stream_pending_id] = stream_view
        self.messages_layout.insertWidget(max(0, self.messages_layout.count() - 1), stream_view)
        self._update_message_actions()
        self._update_send_button()
        self.stack.setCurrentWidget(self.conv_view)
        self.send_btn.setEnabled(True)
        QTimer.singleShot(0, self._scroll_to_bottom)
        self._runner.start()

    def _on_stream_event(self, event: Any) -> None:
        if not self._generating:
            return
        etype = getattr(event, "type", "")
        if etype == "delta":
            self._stream_text += getattr(event, "text", "")
            self._schedule_stream_paint()
        elif etype == "reasoning":
            self._stream_reasoning += getattr(event, "text", "")

    def _schedule_stream_paint(self) -> None:
        if not self.ctx.settings.chat.stream_responses:
            return
        if not self._render_timer.isActive():
            self._render_timer.start(55)

    def _paint_stream(self) -> None:
        view = self._stream_view
        if view is None or not self._generating:
            return
        if not self.ctx.settings.chat.stream_responses:
            return
        view.set_streaming_content(self._stream_text, self._stream_reasoning)
        self._scroll_to_bottom()

    def _on_stream_failed(self, message: str) -> None:
        # The runner reports failures through ``finished``; this is only a safety net.
        log.error("Stream runner failed: %s", message)

    def _on_stream_finished(self, result: Any) -> None:
        if not isinstance(result, GenerationResult):
            return
        self._render_timer.stop()
        self._generating = False
        runner = self._runner
        self._runner = None
        if runner is not None:
            runner.deleteLater()

        view = self._stream_view
        pending_id = self._stream_pending_id
        self._stream_view = None
        self._stream_pending_id = ""
        model_id = result.model or (self.ctx.active_model_id() or "local-model")
        text = result.text or ""
        reasoning = result.reasoning or ""
        error = result.error or ""
        self._update_send_button()
        self.send_btn.setEnabled(True)

        # Remove the placeholder view; a real message view is created only if we keep the reply.
        if view is not None:
            self._views.pop(pending_id, None)
            view.setParent(None)
            view.deleteLater()

        if error and not text:
            self._update_message_actions()
            self._show_error(error)
            self.ctx.notify("Generation failed.", "error")
            if not self._messages:
                self.stack.setCurrentWidget(self.welcome)
            QTimer.singleShot(0, self._scroll_to_bottom)
            return

        if not text.strip():
            self._update_message_actions()
            if result.cancelled:
                self.ctx.notify("Generation stopped.", "info")
            else:
                self._show_error("The model returned an empty reply." + (f" {error}" if error else ""))
            QTimer.singleShot(0, self._scroll_to_bottom)
            return

        stats = result.stats_dict()
        if result.cancelled:
            stats["finish_reason"] = stats.get("finish_reason") or "cancelled"
        if reasoning:
            stats["reasoning_chars"] = len(reasoning)
        conv = self._conv
        if conv is not None and not self._ephemeral:
            try:
                saved = self.ctx.conversations.add_message(
                    conv.id, "assistant", text, model=model_id,
                    preset_id=self.params_panel.current_preset_id(), stats=stats,
                )
                msg_id, created_at, seq = saved.id, saved.created_at, saved.seq
            except Exception as exc:
                log.warning("Could not save assistant message: %s", exc)
                msg_id, created_at, seq = pending_id, self._stream_clock, (self._messages[-1].seq + 1 if self._messages else 0)
        else:
            msg_id = pending_id
            created_at = self._stream_clock
            seq = (self._messages[-1].seq + 1) if self._messages else 0

        msg = Message(
            id=msg_id,
            conversation_id=conv.id if conv is not None else "",
            role="assistant",
            content=text,
            model=model_id,
            preset_id=self.params_panel.current_preset_id(),
            stats=stats,
            created_at=created_at,
            seq=seq,
        )
        self._messages.append(msg)
        self._add_message_view(msg)
        self._update_message_actions()
        if error:
            self._show_error(f"The reply was cut short: {error}")
        else:
            self._clear_error()
        if conv is not None and not self._ephemeral:
            try:
                fresh = self.ctx.conversations.get(conv.id)
                if fresh is not None:
                    self._conv = fresh
                    self.title_label.setText(elide(fresh.title, 60))
            except Exception:
                pass
            self.ctx.conversations_changed.emit()
            self._refresh_history()
        if result.cancelled:
            self.ctx.notify("Generation stopped — partial reply kept.", "info")
        QTimer.singleShot(0, self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> None:
        bar = self.messages_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    # ================================================================== clear / export

    def _clear_conversation(self) -> None:
        if self._generating:
            self.ctx.notify("Stop the current generation before clearing.", "warning")
            return
        if self._conv is None or not self._messages:
            return
        if not confirm(
            self, "Clear conversation",
            "Remove every message from this conversation?\n\nThe conversation itself stays in the list.",
            "Clear messages", danger=True,
        ):
            return
        if not self._ephemeral and self._conv is not None:
            try:
                self.ctx.conversations.clear_messages(self._conv.id)
                self.ctx.conversations_changed.emit()
            except Exception as exc:
                self.ctx.notify(f"Could not clear conversation: {exc}", "error")
                return
            fresh = self.ctx.conversations.get(self._conv.id)
            if fresh is not None:
                self._conv = fresh
        self._messages = []
        self._clear_message_views()
        self._cancel_edit(silent=True)
        self._load_conversation_ui()
        self._refresh_history()
        self.ctx.notify("Conversation cleared.", "success")

    def _export_payload(self) -> dict[str, Any]:
        conv = self._conv
        return {
            "title": (conv.title if conv is not None else "New chat"),
            "model": (conv.model if conv is not None else ""),
            "system_prompt": self.system_edit.toPlainText(),
            "preset_id": self.params_panel.current_preset_id(),
            "params": self.params_panel.params().model_dump(),
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "model": m.model,
                    "stats": m.stats,
                    "created_at": m.created_at,
                }
                for m in self._messages
            ],
        }

    def _export_markdown(self) -> None:
        if self._conv is None:
            return
        payload = self._export_payload()
        title = str(payload["title"] or "conversation")
        safe = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in title).strip() or "conversation"
        default = str(Path.home() / f"{safe[:48]}.md")
        path, _filter = QFileDialog.getSaveFileName(self, "Export conversation as Markdown", default, "Markdown (*.md)")
        if not path:
            return
        if not path.lower().endswith(".md"):
            path += ".md"
        lines: list[str] = [f"# {payload['title']}", ""]
        if payload["model"]:
            lines.append(f"*Model: {payload['model']}*")
        lines.append(f"*Exported: {payload['exported_at']}*")
        lines.append("")
        if payload["system_prompt"].strip():
            lines += ["## System prompt", "", payload["system_prompt"].strip(), ""]
        for msg in payload["messages"]:
            role = "You" if msg["role"] == "user" else f"Assistant{(' · ' + msg['model']) if msg.get('model') else ''}"
            lines += [f"## {role}", "", str(msg["content"]).strip(), ""]
            stats = _format_stats(msg.get("stats"))
            if stats:
                lines += [f"<sub>{stats}</sub>", ""]
        try:
            Path(path).write_text("\n".join(lines), encoding="utf-8")
        except OSError as exc:
            self.ctx.notify(f"Could not export: {exc}", "error")
            return
        self.ctx.notify(f"Exported to {path}", "success")

    def _export_json(self) -> None:
        if self._conv is None:
            return
        payload = self._export_payload()
        title = str(payload["title"] or "conversation")
        safe = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in title).strip() or "conversation"
        default = str(Path.home() / f"{safe[:48]}.json")
        path, _filter = QFileDialog.getSaveFileName(self, "Export conversation as JSON", default, "JSON (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            self.ctx.notify(f"Could not export: {exc}", "error")
            return
        self.ctx.notify(f"Exported to {path}", "success")
