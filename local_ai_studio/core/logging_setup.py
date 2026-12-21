"""Structured logging: rotating JSON-lines file plus a compact console stream.

Secrets are never passed to the logger. A redaction filter additionally masks
anything that looks like an Authorization header or Hugging Face token so that
accidental leaks do not reach disk.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import re
import sys
import time
from typing import Any

from ..paths import logs_dir

_REDACTIONS = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"(hf_)[A-Za-z0-9]{8,}"), r"\1***"),
    (re.compile(r"(?i)(api[_-]?key\"?\s*[:=]\s*\"?)[^\s\",}]+"), r"\1***"),
]

_configured = False


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        cleaned = message
        for pattern, repl in _REDACTIONS:
            cleaned = pattern.sub(repl, cleaned)
        if cleaned != message:
            record.msg = cleaned
            record.args = ()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created))
            + f".{int(record.msecs):03d}",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = time.strftime("%H:%M:%S", time.localtime(record.created))
        return f"{ts} {record.levelname:<7} {record.name}: {record.getMessage()}"


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logging once. Safe to call repeatedly with a new level."""
    global _configured
    root = logging.getLogger()
    numeric = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric)
    if _configured:
        return logging.getLogger("local_ai_studio")

    root.handlers.clear()
    redact = RedactFilter()

    file_handler = logging.handlers.RotatingFileHandler(
        logs_dir() / "app.log", maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(JsonFormatter())
    file_handler.setLevel(logging.DEBUG)
    file_handler.addFilter(redact)
    root.addHandler(file_handler)

    if sys.stderr is not None:
        console = logging.StreamHandler(stream=sys.stderr)
        console.setFormatter(ConsoleFormatter())
        console.setLevel(numeric)
        console.addFilter(redact)
        root.addHandler(console)

    # Third-party libraries are noisy at INFO/DEBUG.
    for noisy in ("httpx", "httpcore", "urllib3", "psutil", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
    return logging.getLogger("local_ai_studio")


def set_log_level(level: str) -> None:
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.getLogger().setLevel(numeric)
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            handler.setLevel(numeric)
