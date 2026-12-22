"""Server-Sent Events parsing for llama.cpp's streaming endpoints."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator


@dataclass
class StreamEvent:
    # delta | reasoning | logprobs | token_ids | finish | timings | usage | meta | error | done
    type: str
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


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _as_token_id(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def _top_logprob_entries(raw: Any) -> list[dict[str, Any]]:
    """Normalise top-logprob alternatives from list or mapping shapes."""
    entries: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                token = item.get("token", item.get("text"))
                if token is None and isinstance(item.get("bytes"), list):
                    token = _bytes_to_text(item.get("bytes"))
                if isinstance(token, str):
                    entries.append({
                        "token": token,
                        "text": token,
                        "logprob": _as_number(item.get("logprob")),
                        "token_id": _as_token_id(item.get("id", item.get("token_id"))),
                    })
    elif isinstance(raw, dict):
        for token, value in raw.items():
            if isinstance(token, str):
                logprob = _as_number(value)
                if logprob is None and isinstance(value, dict):
                    logprob = _as_number(value.get("logprob"))
                    token_id = _as_token_id(value.get("id", value.get("token_id")))
                else:
                    token_id = None
                entries.append({
                    "token": token,
                    "text": token,
                    "logprob": logprob,
                    "token_id": token_id,
                })
    return entries


def _bytes_to_text(raw: Any) -> str | None:
    if not isinstance(raw, list) or not raw:
        return None
    try:
        return bytes(int(b) & 0xFF for b in raw if isinstance(b, int)).decode("utf-8", errors="replace")
    except (TypeError, ValueError):
        return None


def _chat_logprob_entry(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    token = item.get("token", item.get("text"))
    if token is None and isinstance(item.get("bytes"), list):
        token = _bytes_to_text(item.get("bytes"))
    if not isinstance(token, str):
        token = ""
    return {
        "token": token,
        "text": token,
        "logprob": _as_number(item.get("logprob")),
        "token_id": _as_token_id(item.get("id", item.get("token_id"))),
        "top_logprobs": _top_logprob_entries(item.get("top_logprobs")),
    }


def parse_logprobs_payload(raw: Any) -> list[dict[str, Any]]:
    """Normalise token log-probability payloads from OpenAI-compatible chunks.

    Supports the chat-completions shape (``{"content": [{token, logprob,
    top_logprobs}]}``), the legacy completions shape (parallel ``tokens`` /
    ``token_logprobs`` / ``top_logprobs`` lists) and lists of token objects.
    Returns only entries the server actually sent; missing values stay ``None``.
    """
    entries: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            entry = _chat_logprob_entry(item)
            if entry is not None:
                entries.append(entry)
        return entries
    if not isinstance(raw, dict):
        return []
    content = raw.get("content")
    if isinstance(content, list):
        for item in content:
            entry = _chat_logprob_entry(item)
            if entry is not None and (entry["token"] or entry["logprob"] is not None):
                entries.append(entry)
    tokens = raw.get("tokens")
    if isinstance(tokens, list):
        token_logprobs = raw.get("token_logprobs")
        token_logprobs = token_logprobs if isinstance(token_logprobs, list) else []
        top_logprobs = raw.get("top_logprobs")
        top_logprobs = top_logprobs if isinstance(top_logprobs, list) else []
        token_ids = raw.get("token_ids")
        token_ids = token_ids if isinstance(token_ids, list) else []
        offsets = raw.get("text_offset")
        offsets = offsets if isinstance(offsets, list) else []
        for index, token in enumerate(tokens):
            if isinstance(token, dict):
                entry = _chat_logprob_entry(token)
                if entry is not None:
                    entries.append(entry)
                continue
            if not isinstance(token, str):
                continue
            top = _top_logprob_entries(
                top_logprobs[index] if index < len(top_logprobs) else None
            )
            entry = {
                "token": token,
                "text": token,
                "logprob": _as_number(token_logprobs[index]) if index < len(token_logprobs) else None,
                "token_id": _as_token_id(token_ids[index]) if index < len(token_ids) else None,
                "top_logprobs": top,
            }
            if index < len(offsets) and isinstance(offsets[index], (int, float)):
                entry["text_offset"] = int(offsets[index])
            entries.append(entry)
    return entries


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
        logprobs = choice.get("logprobs")
        if isinstance(logprobs, (dict, list)) and logprobs:
            entries = parse_logprobs_payload(logprobs)
            if entries:
                events.append(StreamEvent("logprobs", data=entries))
        token_ids = choice.get("token_ids")
        if not isinstance(token_ids, list):
            token_ids = obj.get("token_ids")
        if isinstance(token_ids, list):
            clean_ids = [x for x in token_ids if isinstance(x, int) and not isinstance(x, bool)]
            if clean_ids:
                events.append(StreamEvent("token_ids", data=clean_ids))
        single_id = _as_token_id(choice.get("token_id"))
        if single_id is not None:
            events.append(StreamEvent("token_ids", data=[single_id]))

    timings = obj.get("timings")
    if isinstance(timings, dict) and timings:
        events.append(StreamEvent("timings", data=timings))
    usage = obj.get("usage")
    if isinstance(usage, dict) and usage:
        events.append(StreamEvent("usage", data=usage))
    return events
