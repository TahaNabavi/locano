"""One-shot streaming inference runner: asyncio worker thread → Qt signals."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QObject, Signal
import httpx

from ..data.types import GenerationParams
from .client import InferenceClient
from .stream import StreamEvent

log = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    text: str = ""
    reasoning: str = ""
    finish_reason: str = ""
    error: str = ""
    cancelled: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_s: float | None = None
    duration_s: float = 0.0
    tps: float | None = None
    prompt_tps: float | None = None
    tokens_estimated: bool = False
    timings: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    request_payload: dict[str, Any] = field(default_factory=dict)
    mode: str = "chat"
    model: str = ""
    request_id: str = ""
    token_probability_events: int = 0
    token_id_events: int = 0

    @property
    def ok(self) -> bool:
        return not self.error

    def stats_dict(self) -> dict[str, Any]:
        return {
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "ttft_s": round(self.ttft_s, 3) if self.ttft_s is not None else None,
            "duration_s": round(self.duration_s, 3),
            "tps": round(self.tps, 2) if self.tps is not None else None,
            "prompt_tps": round(self.prompt_tps, 2) if self.prompt_tps is not None else None,
            "estimated_tokens": self.tokens_estimated,
            "timings": self.timings,
        }

    def response_json(self) -> dict[str, Any]:
        """OpenAI-shaped summary of the final response for inspection."""
        choice: dict[str, Any] = {"index": 0, "finish_reason": self.finish_reason or None}
        if self.mode == "completion":
            choice["text"] = self.text
        else:
            message: dict[str, Any] = {"role": "assistant", "content": self.text}
            if self.reasoning:
                message["reasoning_content"] = self.reasoning
            choice["message"] = message
        out: dict[str, Any] = {
            "id": self.meta.get("id", ""),
            "object": "text_completion" if self.mode == "completion" else "chat.completion",
            "created": self.meta.get("created", None),
            "model": self.meta.get("model", self.model),
            "choices": [choice],
        }
        if self.usage:
            out["usage"] = self.usage
        elif self.completion_tokens is not None:
            out["usage"] = {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": (self.prompt_tokens or 0) + self.completion_tokens,
            }
        if self.timings:
            out["timings"] = self.timings
        return out


class StreamRunner(QObject):
    """Runs one streaming request on a background thread.

    Emits ``started``, then ``event(StreamEvent)`` for every streamed item, then
    exactly one ``finished(GenerationResult)``. ``stop()`` cancels immediately.
    """

    started = Signal()
    event = Signal(object)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        base_url: str,
        *,
        mode: str = "chat",
        model: str = "",
        params: GenerationParams | None = None,
        messages: list[dict[str, str]] | None = None,
        prompt: str | None = None,
        kind: str = "chat",
        tracker: Any = None,
        observer: Any = None,
        transport: httpx.AsyncBaseTransport | None = None,
        read_timeout: float = 600.0,
        logprobs: bool | int | None = None,
        top_logprobs: int | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.base_url = base_url
        self.mode = mode
        self.model = model
        self.params = params or GenerationParams()
        self.messages = messages
        self.prompt = prompt
        self.kind = kind
        self.tracker = tracker
        self.observer = observer
        self.request_id = uuid.uuid4().hex[:12]
        self._transport = transport
        self._read_timeout = read_timeout
        self._logprobs = logprobs
        self._top_logprobs = top_logprobs
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[GenerationResult] | None = None
        self._thread: threading.Thread | None = None

    # ---- public API ---------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._cancel.clear()
        self._thread = threading.Thread(target=self._run, name=f"inference-{self.kind}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._cancel.set()
        with self._lock:
            loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass  # loop already closed

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: float = 3.0) -> None:
        self._cancel.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    # ---- worker --------------------------------------------------------------------

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        with self._lock:
            self._loop = loop
        result: GenerationResult | None = None
        try:
            task = loop.create_task(self._consume())
            with self._lock:
                self._task = task
            if self._cancel.is_set():
                task.cancel()
            result = loop.run_until_complete(task)
        except asyncio.CancelledError:
            result = None
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("Inference worker crashed")
            result = GenerationResult(error=f"Unexpected inference error: {exc}", mode=self.mode, model=self.model)
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            try:
                loop.close()
            except Exception:
                pass
            with self._lock:
                self._loop = None
                self._task = None
        if result is not None:
            self.finished.emit(result)

    async def _consume(self) -> GenerationResult:
        client = InferenceClient(
            self.base_url, transport=self._transport, read_timeout=self._read_timeout
        )
        request_payload = client.build_payload(
            mode=self.mode,
            model=self.model,
            params=self.params,
            messages=self.messages,
            prompt=self.prompt,
        )
        result = GenerationResult(
            mode=self.mode, model=self.model, request_payload=request_payload,
            request_id=self.request_id,
        )
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        handle = None
        if self.tracker is not None:
            try:
                handle = self.tracker.request_started(self.kind, self.model)
            except Exception:
                handle = None
        started_perf = time.perf_counter()
        first_token_perf: float | None = None
        chunks = 0
        self._notify_observer("on_request_started", self._request_start())
        self.started.emit()
        try:
            async for event in client.stream_generation(
                mode=self.mode,
                model=self.model,
                params=self.params,
                messages=self.messages,
                prompt=self.prompt,
                cancel_event=self._cancel,
                logprobs=self._logprobs,
                top_logprobs=self._top_logprobs,
            ):
                if event.type != "done":
                    self._notify_observer("on_stream_event", self.request_id, event)
                if event.type == "delta":
                    if first_token_perf is None:
                        first_token_perf = time.perf_counter()
                    text_parts.append(event.text)
                    chunks += 1
                    if self.tracker is not None and handle is not None:
                        try:
                            self.tracker.request_chunk(handle, 1)
                        except Exception:
                            pass
                    self.event.emit(event)
                elif event.type == "reasoning":
                    if first_token_perf is None:
                        first_token_perf = time.perf_counter()
                    reasoning_parts.append(event.text)
                    if self.tracker is not None and handle is not None:
                        try:
                            self.tracker.request_chunk(handle, 1)
                        except Exception:
                            pass
                    self.event.emit(event)
                elif event.type == "meta":
                    if isinstance(event.data, dict):
                        result.meta.update(event.data)
                elif event.type == "timings":
                    if isinstance(event.data, dict):
                        result.timings = dict(event.data)
                        self.event.emit(event)
                elif event.type == "usage":
                    if isinstance(event.data, dict):
                        result.usage = dict(event.data)
                        self.event.emit(event)
                elif event.type == "finish":
                    result.finish_reason = event.finish_reason
                elif event.type == "logprobs":
                    result.token_probability_events += 1
                    self.event.emit(event)
                elif event.type == "token_ids":
                    result.token_id_events += 1
                    self.event.emit(event)
                elif event.type == "error":
                    result.error = event.text
                    self.event.emit(event)
                elif event.type == "done":
                    break
        except asyncio.CancelledError:
            # Stop was pressed: return the partial result so the UI can save it.
            result.cancelled = True
            return result
        except Exception as exc:
            result.error = f"Inference request failed: {exc}"
        finally:
            ended_perf = time.perf_counter()
            result.duration_s = ended_perf - started_perf
            result.text = "".join(text_parts)
            result.reasoning = "".join(reasoning_parts)
            if first_token_perf is not None:
                result.ttft_s = first_token_perf - started_perf
            if self._cancel.is_set():
                result.cancelled = True
            _finalize_metrics(result, chunks)
            if result.cancelled and not result.finish_reason:
                result.finish_reason = "cancelled"
            if self.tracker is not None and handle is not None:
                try:
                    self.tracker.request_finished(handle, result)
                except Exception:
                    pass
            self._notify_observer("on_request_finished", self.request_id, result)
        return result

    # ---- Neural Studio observer hooks ----------------------------------------------

    def _request_start(self) -> Any:
        from ..neural.types import RequestStart

        prompt_text = ""
        if self.mode == "completion":
            prompt_text = self.prompt or ""
        elif self.messages:
            for message in reversed(self.messages):
                if isinstance(message, dict) and message.get("role") == "user":
                    content = message.get("content")
                    if isinstance(content, str):
                        prompt_text = content
                        break
        return RequestStart(
            request_id=self.request_id,
            kind=self.kind,
            model=self.model,
            mode=self.mode,
            prompt_text=prompt_text,
            params=self.params.to_request_fields(),
            logprobs_requested=self._logprobs is not None,
        )

    def _notify_observer(self, method: str, *args: Any) -> None:
        observer = self.observer
        if observer is None:
            return
        callback = getattr(observer, method, None)
        if not callable(callback):
            return
        try:
            callback(*args)
        except Exception:  # noqa: BLE001 - visualization must never break inference
            log.debug("Neural observer hook %s failed", method, exc_info=True)


def _finalize_metrics(result: GenerationResult, chunks: int) -> None:
    timings = result.timings or {}
    usage = result.usage or {}
    predicted_n = _as_int(timings.get("predicted_n"))
    predicted_ms = _as_float(timings.get("predicted_ms"))
    prompt_n = _as_int(timings.get("prompt_n"))
    prompt_ms = _as_float(timings.get("prompt_ms"))

    completion = None
    if predicted_n and predicted_n > 0:
        completion = predicted_n
    elif usage.get("completion_tokens"):
        completion = _as_int(usage.get("completion_tokens"))
    elif chunks > 0 and (result.text or result.cancelled):
        completion = chunks
        result.tokens_estimated = True
    result.completion_tokens = completion

    prompt_tokens = None
    if prompt_n and prompt_n > 0:
        prompt_tokens = prompt_n
    elif usage.get("prompt_tokens"):
        prompt_tokens = _as_int(usage.get("prompt_tokens"))
    result.prompt_tokens = prompt_tokens

    if completion and predicted_ms and predicted_ms > 0 and predicted_n:
        result.tps = completion / (predicted_ms / 1000.0)
    elif completion and result.duration_s > 0:
        decode_s = result.duration_s - (result.ttft_s or 0.0)
        if decode_s > 0.05:
            result.tps = completion / decode_s
        elif result.ttft_s is None:
            result.tps = completion / result.duration_s
        result.tokens_estimated = True

    if prompt_n and prompt_ms and prompt_ms > 0:
        result.prompt_tps = prompt_n / (prompt_ms / 1000.0)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def build_messages(
    system_prompt: str, history: list[dict[str, str] | Any]
) -> list[dict[str, str]]:
    """Build the OpenAI-style message list from a system prompt and stored messages."""
    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    for item in history:
        if isinstance(item, dict):
            role, content = item.get("role", ""), item.get("content", "")
        else:
            role, content = getattr(item, "role", ""), getattr(item, "content", "")
        if role in ("user", "assistant") and isinstance(content, str) and content:
            messages.append({"role": role, "content": content})
    return messages
