"""Per-instance bounded runtime log storage.

Each instance owns its own ring buffer (``deque(maxlen=...)``), so a noisy
instance can never evict another instance's startup/failure evidence. A global
entry ceiling keeps memory bounded even with many instances.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict, deque
from typing import Any


DEFAULT_LOG_LIMIT = 4000
DEFAULT_TOTAL_LIMIT = 20000


class RuntimeLogManager:
    def __init__(
        self,
        *,
        per_instance_limit: int = DEFAULT_LOG_LIMIT,
        total_limit: int = DEFAULT_TOTAL_LIMIT,
    ) -> None:
        self._per_limit = max(1, int(per_instance_limit))
        self._total_limit = max(self._per_limit, int(total_limit))
        self._lock = threading.RLock()
        self._logs: "OrderedDict[str, deque[dict[str, Any]]]" = OrderedDict()
        self._total = 0

    def _ensure(self, instance_id: str) -> deque[dict[str, Any]]:
        deque_for = self._logs.get(instance_id)
        if deque_for is None:
            deque_for = deque(maxlen=self._per_limit)
            self._logs[instance_id] = deque_for
        else:
            self._logs.move_to_end(instance_id)
        return deque_for

    def register(self, instance_id: str) -> None:
        with self._lock:
            self._ensure(instance_id)

    def remove(self, instance_id: str) -> None:
        with self._lock:
            bucket = self._logs.pop(instance_id, None)
            if bucket is not None:
                self._total -= len(bucket)

    def append(
        self,
        instance_id: str,
        level: str,
        kind: str,
        text: str,
        *,
        ts: float | None = None,
    ) -> dict[str, Any]:
        entry = {
            "ts": float(ts if ts is not None else time.time()),
            "level": str(level or "info").lower(),
            "kind": str(kind or "info"),
            "text": str(text),
        }
        with self._lock:
            bucket = self._ensure(instance_id)
            if len(bucket) == self._per_limit:
                bucket.popleft()
                self._total -= 1
            bucket.append(entry)
            self._total += 1
            self._trim_total()
        return dict(entry)

    def append_entry(self, instance_id: str, entry: dict[str, Any]) -> dict[str, Any]:
        return self.append(
            instance_id,
            str(entry.get("level", "info")),
            str(entry.get("kind", "info")),
            str(entry.get("text", "")),
            ts=entry.get("ts") if isinstance(entry.get("ts"), (int, float)) else None,
        )

    def _trim_total(self) -> None:
        while self._total > self._total_limit and len(self._logs) > 1:
            oldest_id = next(iter(self._logs))
            bucket = self._logs[oldest_id]
            if bucket:
                bucket.popleft()
                self._total -= 1
            if not bucket:
                self._logs.pop(oldest_id, None)

    def logs(self, instance_id: str, *, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            bucket = self._logs.get(instance_id)
            if not bucket:
                return []
            entries = list(bucket)
        if limit is not None and limit >= 0 and len(entries) > limit:
            entries = entries[-limit:]
        return [dict(entry) for entry in entries]

    def counts(self, instance_id: str) -> tuple[int, int]:
        """Return ``(errors, warnings)`` for an instance."""
        with self._lock:
            bucket = self._logs.get(instance_id)
            if not bucket:
                return 0, 0
            errors = sum(1 for item in bucket if item.get("level") == "error")
            warnings = sum(1 for item in bucket if item.get("level") == "warning")
            return errors, warnings

    def clear(self, instance_id: str) -> None:
        with self._lock:
            bucket = self._logs.get(instance_id)
            if bucket is not None:
                self._total -= len(bucket)
                bucket.clear()

    def last_error(self, instance_id: str) -> str:
        with self._lock:
            bucket = self._logs.get(instance_id)
            if not bucket:
                return ""
            for entry in reversed(bucket):
                if entry.get("level") == "error":
                    return str(entry.get("text", ""))
        return ""

    def instance_ids(self) -> list[str]:
        with self._lock:
            return list(self._logs.keys())

    def total_entries(self) -> int:
        with self._lock:
            return self._total

    def export_text(self, instance_id: str, *, limit: int | None = None) -> str:
        lines: list[str] = []
        for entry in self.logs(instance_id, limit=limit):
            stamp = time.strftime("%H:%M:%S", time.localtime(float(entry.get("ts", 0.0))))
            level = str(entry.get("level", "info")).upper()
            kind = str(entry.get("kind", "info"))
            lines.append(f"{stamp} {level:<7} [{kind}] {entry.get('text', '')}")
        return "\n".join(lines)

    def snapshot_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(entry)


__all__ = ["DEFAULT_LOG_LIMIT", "DEFAULT_TOTAL_LIMIT", "RuntimeLogManager"]
