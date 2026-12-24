"""Independent per-instance health scheduling and idle tracking.

Each registered instance gets its own daemon thread. A slow or failing probe
for one instance cannot delay or stop probes for another instance.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)

CheckCallback = Callable[[str], None]
IdleCallback = Callable[[str], None]


@dataclass
class _MonitorEntry:
    instance_id: str
    interval_s: float
    check: CheckCallback
    idle: IdleCallback | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    trigger: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


class HealthMonitor:
    def __init__(self, *, idle_tick_s: float = 0.2) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, _MonitorEntry] = {}
        self._idle_tick_s = max(0.02, float(idle_tick_s))
        self._shutdown = False

    def register(
        self,
        instance_id: str,
        interval_s: float,
        check: CheckCallback,
        *,
        idle: IdleCallback | None = None,
    ) -> None:
        interval = max(0.05, float(interval_s))
        with self._lock:
            self._shutdown = False
            existing = self._entries.pop(instance_id, None)
            if existing is not None:
                existing.stop.set()
                if existing.thread is not None:
                    existing.thread.join(timeout=1.0)
            entry = _MonitorEntry(
                instance_id=instance_id,
                interval_s=interval,
                check=check,
                idle=idle,
            )
            self._entries[instance_id] = entry
            thread = threading.Thread(
                target=self._run,
                args=(entry,),
                name=f"runtime-health-{instance_id}",
                daemon=True,
            )
            entry.thread = thread
            thread.start()

    def unregister(self, instance_id: str) -> None:
        with self._lock:
            entry = self._entries.pop(instance_id, None)
        if entry is None:
            return
        entry.stop.set()
        entry.trigger.set()
        if entry.thread is not None and entry.thread is not threading.current_thread():
            entry.thread.join(timeout=1.5)

    def set_interval(self, instance_id: str, interval_s: float) -> None:
        with self._lock:
            entry = self._entries.get(instance_id)
            if entry is not None:
                entry.interval_s = max(0.05, float(interval_s))
                entry.trigger.set()

    def trigger(self, instance_id: str) -> None:
        with self._lock:
            entry = self._entries.get(instance_id)
        if entry is not None:
            entry.trigger.set()

    def is_registered(self, instance_id: str) -> bool:
        with self._lock:
            return instance_id in self._entries

    def registered_ids(self) -> list[str]:
        with self._lock:
            return list(self._entries.keys())

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            entry.stop.set()
            entry.trigger.set()
        for entry in entries:
            if entry.thread is not None and entry.thread is not threading.current_thread():
                entry.thread.join(timeout=1.5)

    def _run(self, entry: _MonitorEntry) -> None:
        next_check = time.monotonic() + entry.interval_s
        while not entry.stop.is_set():
            now = time.monotonic()
            wait_s = min(self._idle_tick_s, max(0.01, next_check - now))
            triggered = entry.trigger.wait(wait_s)
            if entry.stop.is_set():
                break
            if entry.trigger.is_set() and not triggered:
                entry.trigger.clear()
            now = time.monotonic()
            if triggered:
                entry.trigger.clear()
            if entry.idle is not None:
                try:
                    entry.idle(entry.instance_id)
                except Exception as exc:  # pragma: no cover - defensive
                    log.debug("Idle sweep failed for %s: %s", entry.instance_id, exc)
            if triggered or now >= next_check:
                try:
                    entry.check(entry.instance_id)
                except Exception as exc:  # pragma: no cover - defensive
                    log.debug("Health check scheduling failed for %s: %s", entry.instance_id, exc)
                next_check = time.monotonic() + entry.interval_s


__all__ = ["HealthMonitor"]
