"""Inference event hub with subscription cleanup.

A central, backend-independent bus that :class:`~inference.runner.StreamRunner`
feeds via its observer hook. Pages (Neural Studio, Performance) subscribe to the
events they care about and unsubscribe on model switch / unload / shutdown so
there are no leaks and no dangling callbacks.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal

from ..inference.runner import GenerationResult, StreamEvent
from .types import InferenceEvent, RequestStart, TokenEvent

log = logging.getLogger(__name__)


@dataclass
class Subscription:
    """One registered listener on the hub."""

    callback: Callable[[InferenceEvent], None]
    kinds: tuple[str, ...] = ()  # empty = all kinds
    once: bool = False
    active: bool = True


class InferenceEventHub(QObject):
    """Thread-safe fan-in/fan-out bus for inference lifecycle events.

    Events arrive on the runner's worker thread. The hub re-emits them as a Qt
    signal so GUI subscribers receive them on the UI thread (queued connection),
    while direct (synchronous) subscribers are called on the worker thread.
    Subscribers must be quick and must not raise.

    Call :meth:`shutdown` / :meth:`unsubscribe` when a page is torn down or a
    model is unloaded to avoid leaks.
    """

    # Emitted on the UI thread; payload is a plain InferenceEvent (picklable-ish).
    event_received = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._subscriptions: dict[int, Subscription] = {}
        self._counter = 0
        self._history: list[InferenceEvent] = []
        self._max_history = 2000
        # Re-emit on UI thread for any Qt-connected listeners.
        self.event_received.connect(self._dispatch_to_subscribers)

    # ---- subscription management ------------------------------------------

    def subscribe(
        self,
        callback: Callable[[InferenceEvent], None],
        *,
        kinds: tuple[str, ...] = (),
        once: bool = False,
    ) -> int:
        """Register a listener. Returns a subscription id to pass to unsubscribe."""
        with self._lock:
            self._counter += 1
            sid = self._counter
            self._subscriptions[sid] = Subscription(
                callback=callback, kinds=kinds, once=once, active=True,
            )
        return sid

    def unsubscribe(self, sid: int) -> None:
        with self._lock:
            sub = self._subscriptions.pop(sid, None)
        if sub is not None:
            sub.active = False

    def unsubscribe_all(self) -> None:
        with self._lock:
            self._subscriptions.clear()

    # ---- publishing -------------------------------------------------------

    def publish(self, event: InferenceEvent) -> None:
        """Publish an event. Called from the worker thread; re-emits via Qt."""
        with self._lock:
            self._history.append(event)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history:]
        # Qt-emit so GUI subscribers run on the UI thread.
        try:
            self.event_received.emit(event)
        except RuntimeError:
            # Object may be deleted during shutdown; swallow.
            pass

    def _dispatch_to_subscribers(self, event: InferenceEvent) -> None:
        """Run on UI thread: fan out to matching subscribers."""
        with self._lock:
            subs = list(self._subscriptions.values())
        dead: list[int] = []
        for sub in subs:
            if not sub.active:
                dead.append(id(sub))
                continue
            if sub.kinds and event.type not in sub.kinds:
                continue
            try:
                sub.callback(event)
            except Exception:  # noqa: BLE001 - a listener must never break the bus
                log.exception("Inference event subscriber %r failed", sub.callback)
            if sub.once:
                sub.active = False
        for sid in dead:
            self.unsubscribe(sid)

    # ---- builder helpers: convert runner primitives into InferenceEvent ---

    @staticmethod
    def request_started_event(start: RequestStart) -> InferenceEvent:
        return InferenceEvent(
            type="request_started",
            request_id=start.request_id,
            kind=start.kind,
            model=start.model,
            text=start.prompt_text,
            data={"params": start.params, "logprobs_requested": start.logprobs_requested,
                  "prompt_tokens": start.prompt_tokens},
        )

    @staticmethod
    def stream_event(request_id: str, event: StreamEvent, kind: str = "", model: str = "") -> InferenceEvent:
        ev = InferenceEvent(
            type=event.type,
            request_id=request_id,
            kind=kind,
            model=model,
            text=event.text,
            finish_reason=event.finish_reason,
            data=event.data,
        )
        if event.type == "logprobs" and isinstance(event.data, list):
            ev.logprob_entries = list(event.data)
        if event.type == "token_ids" and isinstance(event.data, list):
            ev.token_ids = [x for x in event.data if isinstance(x, int)]
        if event.type == "timings" and isinstance(event.data, dict):
            ev.timings = dict(event.data)
        if event.type == "usage" and isinstance(event.data, dict):
            ev.usage = dict(event.data)
        if event.type == "error":
            ev.error = event.text
        return ev

    @staticmethod
    def request_finished_event(request_id: str, result: GenerationResult, kind: str = "", model: str = "") -> InferenceEvent:
        return InferenceEvent(
            type="request_finished",
            request_id=request_id,
            kind=kind,
            model=model,
            text=result.text,
            finish_reason=result.finish_reason,
            error=result.error,
            data={
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "ttft_s": result.ttft_s,
                "duration_s": result.duration_s,
                "tps": result.tps,
                "tokens_estimated": result.tokens_estimated,
                "cancelled": result.cancelled,
                "token_probability_events": result.token_probability_events,
                "token_id_events": result.token_id_events,
            },
            metrics=result.stats_dict(),
            usage=dict(result.usage),
            timings=dict(result.timings),
        )

    # ---- introspection ----------------------------------------------------

    def snapshot(self) -> list[dict[str, Any]]:
        return [e.__dict__ for e in self._history]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for s in self._subscriptions.values() if s.active)

    def shutdown(self) -> None:
        self.unsubscribe_all()
        self._history.clear()
        try:
            self.event_received.disconnect()
        except (TypeError, RuntimeError):
            pass


class InferenceObserver:
    """Adapts a :class:`StreamRunner` observer protocol to the hub.

    Pass an instance as ``observer=`` to StreamRunner; it forwards
    ``on_request_started`` / ``on_stream_event`` / ``on_request_finished`` to the
    hub, translating runner primitives into :class:`InferenceEvent`.
    """

    def __init__(self, hub: InferenceEventHub, kind: str, model: str) -> None:
        self._hub = hub
        self._kind = kind
        self._model = model

    def on_request_started(self, start: RequestStart) -> None:
        self._hub.publish(self._hub.request_started_event(start))

    def on_stream_event(self, request_id: str, event: StreamEvent) -> None:
        self._hub.publish(self._hub.stream_event(request_id, event, self._kind, self._model))

    def on_request_finished(self, request_id: str, result: GenerationResult) -> None:
        self._hub.publish(self._hub.request_finished_event(request_id, result, self._kind, self._model))
