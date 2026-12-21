"""Server-Sent Events parsing for llama.cpp's streaming endpoints."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator


@dataclass
class StreamEvent:
    type: str  # delta | reasoning | finish | timings | usage | error | done
    text: str = ""
    finish_reason: str = ""
    data: Any = None
    field_extra: dict[str, Any] = field(default_factory=dict)


class SSEAccumulator:
    """Incremental SSE parser.

    Feed one line at a time; ``feed`` returns zero or more complete ``data``
    payloads. Handles comments, CRLF, multi-line ``data:`` fields, arbitrary
    other fields (event/id/retry) and final flush at end of stream.
    """

    def __init__(self) -> None:
        self._data_lines: list[str] = []

    def feed(self, line: str) -> list[str]:
        line = line.rstrip("\r\n")
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return []
        if ":" in line:
            field_name, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field_name, value = line, ""
        if field_name == "data":
            self._data_lines.append(value)
        return []

    def flush(self) -> list[str]:
        return self._dispatch()

    def _dispatch(self) -> list[str]:
        if not self._data_lines:
            return []
        payload = "\n".join(self._data_lines)
        self._data_lines.clear()
        return [payload]


def iter_sse_payloads(lines: Iterable[str]) -> Iterator[str]:
    acc = SSEAccumulator()
    for line in lines:
        for payload in acc.feed(line):
            yield payload
    for payload in acc.flush():
        yield payload


def extract_error_message(payload: Any) -> str:
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()
        elif isinstance(err, str) and err.strip():
            return err.strip()
        msg = payload.get("message")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
    return ""


def parse_stream_payload(payload: str, mode: str = "chat") -> list[StreamEvent]:
    """Convert one SSE ``data`` payload into typed events."""
    text = payload.strip()
    if not text:
        return []
    if text == "[DONE]":
        return [StreamEvent("done")]
    try:
        obj = json.loads(text)
    except ValueError:
        return [StreamEvent("error", text="Received a malformed chunk from the server.")]
    if not isinstance(obj, dict):
        return []
    events: list[StreamEvent] = []
    meta = {k: obj[k] for k in ("id", "model", "created", "system_fingerprint") if k in obj}
    if meta:
        events.append(StreamEvent("meta", data=meta))
    error_message = extract_error_message(obj)
    if error_message and "choices" not in obj:
        return [StreamEvent("error", text=error_message)]

    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0] if isinstance(choices[0], dict) else {}
        if mode == "completion":
            piece = choice.get("text")
            if isinstance(piece, str) and piece:
                events.append(StreamEvent("delta", text=piece))
        else:
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str) and content:
                    events.append(StreamEvent("delta", text=content))
                reasoning = delta.get("reasoning_content")
                if not isinstance(reasoning, str):
                    reasoning = delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    events.append(StreamEvent("reasoning", text=reasoning))
        finish = choice.get("finish_reason")
        if isinstance(finish, str) and finish:
            events.append(StreamEvent("finish", finish_reason=finish))

    timings = obj.get("timings")
    if isinstance(timings, dict) and timings:
        events.append(StreamEvent("timings", data=timings))
    usage = obj.get("usage")
    if isinstance(usage, dict) and usage:
        events.append(StreamEvent("usage", data=usage))
    return events
