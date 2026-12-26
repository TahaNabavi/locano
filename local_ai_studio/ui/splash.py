"""Startup loading screen driven by the real initialization stages.

The splash is purely presentational: it has no artificial delays. Each stage is
marked active by ``create_context`` at the exact moment the corresponding real
operation starts, so the bar and stage list always reflect actual startup work.
"""

from __future__ import annotations

import math
import time
from typing import Any

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QWidget

from .. import APP_NAME, VERSION
from .icons import draw_logo
from .theme import active_palette, blend

STAGES: list[tuple[str, str]] = [
    ("settings", "Settings & workspace profile"),
    ("database", "Local history database"),
    ("secrets", "Credential store"),
    ("theme", "Interface theme"),
    ("monitor", "Hardware monitor"),
    ("backend", "Inference backend probe"),
    ("window", "Workspace pages"),
]
_STAGE_INDEX = {key: i for i, (key, _label) in enumerate(STAGES)}

_WIDTH = 620
_HEIGHT = 404


class SplashScreen(QWidget):
    """Frameless HUD boot panel with stage list and an indeterminate sweep."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.Window | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFixedSize(_WIDTH, _HEIGHT)
        self._states = ["pending"] * len(STAGES)
        self._notes: dict[str, str] = {}
        self._active_index = -1
        self._detail = "Preparing local workspace…"
        self._phase = 0.0
        self._started = time.monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self.setWindowTitle(f"{APP_NAME} — starting")

    # ------------------------------------------------------------------ API
    def begin(self, stage_key: str, detail: str = "") -> None:
        """Mark ``stage_key`` active and all earlier stages complete."""
        index = _STAGE_INDEX.get(stage_key)
        if index is None:
            if detail:
                self._detail = detail
            self.update()
            return
        for i in range(index):
            if self._states[i] != "failed":
                self._states[i] = "done"
        self._states[index] = "active"
        for i in range(index + 1, len(STAGES)):
            if self._states[i] == "active":
                self._states[i] = "pending"
        self._active_index = index
        self._detail = detail or STAGES[index][1]
        self.update()

    def complete(self, stage_key: str, note: str = "") -> None:
        index = _STAGE_INDEX.get(stage_key)
        if index is None:
            return
        self._states[index] = "done"
        if note:
            self._notes[stage_key] = note
        self.update()

    def set_note(self, stage_key: str, note: str) -> None:
        if stage_key in _STAGE_INDEX:
            self._notes[stage_key] = note
            self.update()

    def fail(self, stage_key: str, message: str = "") -> None:
        index = _STAGE_INDEX.get(stage_key)
        if index is None:
            return
        self._states[index] = "failed"
        if message:
            self._notes[stage_key] = message
            self._detail = message
        self.update()

    def finish_all(self) -> None:
        for i in range(len(STAGES)):
            if self._states[i] != "failed":
                self._states[i] = "done"
        self._detail = "Ready"
        self.update()

    def center(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.move(geo.center().x() - self.width() // 2, geo.center().y() - self.height() // 2)

    # ------------------------------------------------------------------ events
    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.center()
        self._timer.start()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def closeEvent(self, event: Any) -> None:
        self._timer.stop()
        super().closeEvent(event)

    def _tick(self) -> None:
        self._phase = (self._phase + 0.016) % 1.0
        self.update()

    # ------------------------------------------------------------------ paint
    def paintEvent(self, event: Any) -> None:
        p = active_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        # panel shell
        shell = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        painter.setPen(QPen(QColor(p.border), 1))
        painter.setBrush(QColor(p.bg))
        painter.drawRoundedRect(shell, 6, 6)

        # inner top glow hairline
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(p.accent))
        painter.drawRect(QRectF(1, 1, 96, 2))

        # corner registration ticks
        painter.setPen(QPen(QColor(p.border_strong), 1))
        w, h = self.width(), self.height()
        for x, y, dx, dy in ((w - 14, 6, 8, 8), (6, h - 14, 8, -8)):
            painter.drawLine(x, y, x + dx, y)
            painter.drawLine(x + dx, y, x + dx, y + dy)

        # ---- brand block ------------------------------------------------------
        logo = draw_logo(44)
        painter.drawPixmap(30, 27, logo)
        title_font = QFont("Segoe UI", 17)
        title_font.setWeight(QFont.Bold)
        title_font.setLetterSpacing(QFont.AbsoluteSpacing, 4.6)
        painter.setFont(title_font)
        painter.setPen(QColor(p.text))
        painter.drawText(QRectF(90, 24, w - 90 - 186, 32), Qt.AlignLeft | Qt.AlignVCenter,
                         APP_NAME.upper())

        sub_font = QFont("Segoe UI", 8)
        sub_font.setWeight(QFont.DemiBold)
        sub_font.setLetterSpacing(QFont.AbsoluteSpacing, 2.4)
        painter.setFont(sub_font)
        painter.setPen(QColor(p.text3))
        painter.drawText(QRectF(91, 55, 400, 18), Qt.AlignLeft | Qt.AlignVCenter,
                         "AI STUDIO // LOCAL INFERENCE WORKSPACE")

        tag_font = QFont("Consolas", 8)
        tag_font.setWeight(QFont.DemiBold)
        tag_font.setLetterSpacing(QFont.AbsoluteSpacing, 1.6)
        painter.setFont(tag_font)
        painter.setPen(QColor(p.accent))
        painter.drawText(QRectF(w - 196, 30, 166, 18), Qt.AlignRight | Qt.AlignVCenter, "BOOT SEQUENCE")
        painter.setPen(QColor(p.text3))
        painter.drawText(QRectF(w - 196, 48, 166, 18), Qt.AlignRight | Qt.AlignVCenter, f"v{VERSION}")

        # header rule
        y_rule = 88
        painter.fillRect(QRectF(30, y_rule, w - 60, 1), QColor(p.border_soft))
        painter.fillRect(QRectF(30, y_rule, 64, 1), QColor(p.accent))

        # ---- stage list -------------------------------------------------------
        row_y = 104
        row_h = 30
        num_font = QFont("Consolas", 8)
        num_font.setWeight(QFont.DemiBold)
        label_font = QFont("Segoe UI", 10)
        note_font = QFont("Consolas", 8)
        for i, (key, label) in enumerate(STAGES):
            state = self._states[i]
            y = row_y + i * row_h
            active = state == "active"
            if active:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(p.accent_soft))
                painter.drawRoundedRect(QRectF(30, y, w - 60, row_h - 2), 3, 3)
                painter.setBrush(QColor(p.accent))
                painter.drawRect(QRectF(30, y, 2, row_h - 2))
            # index
            painter.setFont(num_font)
            painter.setPen(QColor(p.accent if active else (p.text3 if state == "pending" else p.text2)))
            painter.drawText(QRectF(42, y, 26, row_h - 2), Qt.AlignLeft | Qt.AlignVCenter, f"{i + 1:02d}")
            # status glyph
            gx, gy = 74, y + (row_h - 2) / 2
            if state == "done":
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(p.success))
                painter.drawEllipse(QRectF(gx - 4, gy - 4, 8, 8))
            elif state == "active":
                pulse = 3.0 + 1.6 * (0.5 + 0.5 * math.sin(self._phase * 6.283 * 3))
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(p.accent))
                painter.drawEllipse(QRectF(gx - pulse, gy - pulse, pulse * 2, pulse * 2))
            elif state == "failed":
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(p.danger))
                painter.drawEllipse(QRectF(gx - 4, gy - 4, 8, 8))
            else:
                painter.setPen(QPen(QColor(p.border_strong), 1.2))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(QRectF(gx - 3.5, gy - 3.5, 7, 7))
            # label
            painter.setFont(label_font)
            label_color = {
                "done": p.text2, "active": p.text, "failed": p.danger,
            }.get(state, p.text3)
            painter.setPen(QColor(label_color))
            painter.drawText(QRectF(92, y, 320, row_h - 2), Qt.AlignLeft | Qt.AlignVCenter, label)
            # note / state
            note = "FAILED" if state == "failed" else self._notes.get(key, "")
            if not note:
                note = {"done": "OK", "active": "WORKING", "pending": "QUEUED"}.get(state, "")
            painter.setFont(note_font)
            note_color = {
                "done": p.success if self._notes.get(key) else p.text3,
                "active": p.accent, "failed": p.danger,
            }.get(state, p.text3)
            painter.setPen(QColor(note_color))
            painter.drawText(QRectF(w - 190, y, 150, row_h - 2), Qt.AlignRight | Qt.AlignVCenter, note)

        # ---- progress area ----------------------------------------------------
        bar_y = h - 78
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(p.border_soft))
        painter.drawRoundedRect(QRectF(30, bar_y, w - 60, 3), 1.5, 1.5)
        seg_w = 150.0
        bx = -seg_w + self._phase * (w - 60 + seg_w)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(30, bar_y, w - 60, 3), 1.5, 1.5)
        painter.save()
        painter.setClipPath(clip)
        grad = QLinearGradient(30 + bx, 0, 30 + bx + seg_w, 0)
        grad.setColorAt(0.0, QColor(0, 0, 0, 0))
        grad.setColorAt(0.5, QColor(p.accent))
        grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.fillRect(QRectF(30 + bx, bar_y, seg_w, 3), grad)
        painter.restore()

        # status line + footer
        status_font = QFont("Segoe UI", 9)
        status_font.setWeight(QFont.DemiBold)
        painter.setFont(status_font)
        painter.setPen(QColor(p.text2))
        painter.drawText(QRectF(30, bar_y + 12, w - 190, 20), Qt.AlignLeft | Qt.AlignVCenter, self._detail)
        elapsed = time.monotonic() - self._started
        painter.setFont(note_font)
        painter.setPen(QColor(p.text3))
        painter.drawText(QRectF(w - 160, bar_y + 12, 130, 20), Qt.AlignRight | Qt.AlignVCenter,
                         f"T+{elapsed:05.2f}s")
        painter.drawText(QRectF(30, h - 34, w - 60, 18), Qt.AlignLeft | Qt.AlignVCenter,
                         "LOCAL-FIRST · NO TELEMETRY · NOTHING LEAVES THIS MACHINE")
        painter.end()
