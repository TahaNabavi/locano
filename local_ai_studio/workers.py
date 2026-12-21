"""Background task helpers: run callables off the UI thread and deliver results via Qt signals."""

from __future__ import annotations

import itertools
import logging
import threading
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

log = logging.getLogger(__name__)

_counter = itertools.count(1)


class _WorkerSignals(QObject):
    succeeded = Signal(object)
    failed = Signal(str, str)  # message, traceback-ish detail
    finished = Signal()


class _Worker(QRunnable):
    def __init__(self, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = _WorkerSignals()
        self.setAutoDelete(True)

    def run(self) -> None:  # runs in pool thread
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # noqa: BLE001 - report everything to the UI
            import traceback

            detail = traceback.format_exc(limit=6)
            log.error("Background task failed: %s\n%s", exc, detail)
            try:
                self.signals.failed.emit(str(exc) or type(exc).__name__, detail)
            except RuntimeError:
                pass
        else:
            try:
                self.signals.succeeded.emit(result)
            except RuntimeError:
                pass
        finally:
            try:
                self.signals.finished.emit()
            except RuntimeError:
                pass


class TaskRunner(QObject):
    """Fire-and-forget background tasks with callbacks executed on the UI thread.

    The runner keeps references to in-flight workers so signals are never
    garbage-collected mid-flight.
    """

    def __init__(self, parent: QObject | None = None, max_threads: int = 6) -> None:
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(2, max_threads))
        self._lock = threading.Lock()
        self._active: dict[int, _Worker] = {}

    def run(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> int:
        task_id = next(_counter)
        worker = _Worker(fn, args, kwargs)
        with self._lock:
            self._active[task_id] = worker

        def _success(result: Any) -> None:
            try:
                if on_success is not None:
                    on_success(result)
            except Exception:  # pragma: no cover - defensive
                log.exception("on_success callback failed")
            finally:
                if on_finished is not None:
                    try:
                        on_finished()
                    except Exception:
                        log.exception("on_finished callback failed")
                self._discard(task_id)

        def _error(message: str, detail: str) -> None:
            try:
                if on_error is not None:
                    on_error(message, detail)
            except Exception:  # pragma: no cover - defensive
                log.exception("on_error callback failed")
            finally:
                if on_finished is not None:
                    try:
                        on_finished()
                    except Exception:
                        log.exception("on_finished callback failed")
                self._discard(task_id)

        worker.signals.succeeded.connect(_success)
        worker.signals.failed.connect(_error)
        self._pool.start(worker)
        return task_id

    def _discard(self, task_id: int) -> None:
        with self._lock:
            self._active.pop(task_id, None)

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def shutdown(self, timeout_ms: int = 1500) -> None:
        self._pool.clear()
        self._pool.waitForDone(timeout_ms)
