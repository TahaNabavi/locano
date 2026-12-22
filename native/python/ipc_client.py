"""Locano Probe IPC client - public Python API.

Provides the hardened named-pipe client (``ProbeIPCClient``) and the bounded
high-level ``ProbeManager`` used by the application. Protocol structures and
constants are re-exported here for convenience.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Any, Callable, Optional

try:  # package import and direct import from native/python both work
    from .locano_ipc_protocol import (
        PIPE_NAME, PROTOCOL_VERSION, MAGIC,
        MSG_HELLO, MSG_HELLO_ACK, MSG_TENSOR_EVENT, MSG_CAPTURE_CONFIG,
        MSG_CAPTURE_STATUS, MSG_SHUTDOWN, MSG_HEARTBEAT, MSG_DIAGNOSTICS,
        MAX_PAYLOAD_SIZE, MAX_CAPTURE_BYTES, MAX_PENDING_EVENTS,
        MAX_TENSORS_PER_SECOND, MAX_NAME_FILTER_BYTES, MAX_OP_FILTER_BYTES,
        TENSOR_TYPE_F32, TENSOR_TYPE_F16, TENSOR_TYPE_Q4_0, TENSOR_TYPE_Q4_1,
        TENSOR_TYPE_Q5_0, TENSOR_TYPE_Q5_1, TENSOR_TYPE_Q8_0, TENSOR_TYPE_Q8_1,
        TENSOR_TYPE_Q2_K, TENSOR_TYPE_Q3_K, TENSOR_TYPE_Q4_K, TENSOR_TYPE_Q5_K,
        TENSOR_TYPE_Q6_K, TENSOR_TYPE_Q8_K, TENSOR_TYPE_IQ2_XXS, TENSOR_TYPE_IQ2_XS,
        TENSOR_TYPE_IQ3_XXS, TENSOR_TYPE_IQ1_S, TENSOR_TYPE_IQ4_NL, TENSOR_TYPE_IQ3_S,
        TENSOR_TYPE_IQ2_S, TENSOR_TYPE_IQ4_XS, TENSOR_TYPE_I8, TENSOR_TYPE_I16,
        TENSOR_TYPE_I32, TENSOR_TYPE_I64, TENSOR_TYPE_F64, TENSOR_TYPE_IQ1_M,
        TENSOR_TYPE_BF16, TENSOR_TYPE_TQ1_0, TENSOR_TYPE_TQ2_0, TENSOR_TYPE_MXFP4,
        TENSOR_TYPE_NVFP4, TENSOR_TYPE_Q1_0, TENSOR_TYPE_Q2_0, TENSOR_TYPE_F8_E4M3,
        TENSOR_TYPE_PTQ1_0, TENSOR_TYPE_UNKNOWN, TENSOR_TYPE_NAMES,
        LOCANO_FLAG_DLL_LOADED, LOCANO_FLAG_ORIGINAL_DLL_LOADED,
        LOCANO_FLAG_EXPORTS_RESOLVED, LOCANO_FLAG_PROBE_INITIALIZED,
        LOCANO_FLAG_IPC_SERVER_RUNNING, LOCANO_FLAG_IPC_CLIENT_CONNECTED,
        LOCANO_FLAG_HANDSHAKE_COMPLETED, LOCANO_FLAG_INTERCEPTION_OBSERVED,
        LOCANO_FLAG_TENSOR_CAPTURE_ENABLED, LOCANO_FLAG_TENSOR_EVENTS_RECEIVED,
        LOCANO_FLAG_INIT_FAILED, FLAG_NAMES,
        STATE_UNINITIALIZED, STATE_INITIALIZING, STATE_READY, STATE_STOPPING,
        STATE_STOPPED, STATE_FAILED, STATE_NAMES,
        CAP_TENSOR_PAYLOAD, CAP_DIAGNOSTICS, CAP_CAPTURE_CONFIG,
        IPC_HEADER_SIZE, IPC_HEADER_FORMAT,
        ProbeIPCError, ProbeProtocolError, ProbeConfigurationError,
        ProbeConnectionError, IpcHeader, ProbeHello, ProbeCaptureStatus,
        ProbeDiagnostics, LocanoTensorEvent, parse_server_header,
        validate_capture_config, validate_op_filter,
    )
    from .ipc_client_core import (
        ProbeIPCClient, ConnectionResult, OperationResult, ClientStatus,
        format_win32_error,
    )
except ImportError:  # pragma: no cover - direct import when native/python is on sys.path
    from locano_ipc_protocol import (  # type: ignore
        PIPE_NAME, PROTOCOL_VERSION, MAGIC,
        MSG_HELLO, MSG_HELLO_ACK, MSG_TENSOR_EVENT, MSG_CAPTURE_CONFIG,
        MSG_CAPTURE_STATUS, MSG_SHUTDOWN, MSG_HEARTBEAT, MSG_DIAGNOSTICS,
        MAX_PAYLOAD_SIZE, MAX_CAPTURE_BYTES, MAX_PENDING_EVENTS,
        MAX_TENSORS_PER_SECOND, MAX_NAME_FILTER_BYTES, MAX_OP_FILTER_BYTES,
        TENSOR_TYPE_F32, TENSOR_TYPE_F16, TENSOR_TYPE_Q4_0, TENSOR_TYPE_Q4_1,
        TENSOR_TYPE_Q5_0, TENSOR_TYPE_Q5_1, TENSOR_TYPE_Q8_0, TENSOR_TYPE_Q8_1,
        TENSOR_TYPE_Q2_K, TENSOR_TYPE_Q3_K, TENSOR_TYPE_Q4_K, TENSOR_TYPE_Q5_K,
        TENSOR_TYPE_Q6_K, TENSOR_TYPE_Q8_K, TENSOR_TYPE_IQ2_XXS, TENSOR_TYPE_IQ2_XS,
        TENSOR_TYPE_IQ3_XXS, TENSOR_TYPE_IQ1_S, TENSOR_TYPE_IQ4_NL, TENSOR_TYPE_IQ3_S,
        TENSOR_TYPE_IQ2_S, TENSOR_TYPE_IQ4_XS, TENSOR_TYPE_I8, TENSOR_TYPE_I16,
        TENSOR_TYPE_I32, TENSOR_TYPE_I64, TENSOR_TYPE_F64, TENSOR_TYPE_IQ1_M,
        TENSOR_TYPE_BF16, TENSOR_TYPE_TQ1_0, TENSOR_TYPE_TQ2_0, TENSOR_TYPE_MXFP4,
        TENSOR_TYPE_NVFP4, TENSOR_TYPE_Q1_0, TENSOR_TYPE_Q2_0, TENSOR_TYPE_F8_E4M3,
        TENSOR_TYPE_PTQ1_0, TENSOR_TYPE_UNKNOWN, TENSOR_TYPE_NAMES,
        LOCANO_FLAG_DLL_LOADED, LOCANO_FLAG_ORIGINAL_DLL_LOADED,
        LOCANO_FLAG_EXPORTS_RESOLVED, LOCANO_FLAG_PROBE_INITIALIZED,
        LOCANO_FLAG_IPC_SERVER_RUNNING, LOCANO_FLAG_IPC_CLIENT_CONNECTED,
        LOCANO_FLAG_HANDSHAKE_COMPLETED, LOCANO_FLAG_INTERCEPTION_OBSERVED,
        LOCANO_FLAG_TENSOR_CAPTURE_ENABLED, LOCANO_FLAG_TENSOR_EVENTS_RECEIVED,
        LOCANO_FLAG_INIT_FAILED, FLAG_NAMES,
        STATE_UNINITIALIZED, STATE_INITIALIZING, STATE_READY, STATE_STOPPING,
        STATE_STOPPED, STATE_FAILED, STATE_NAMES,
        CAP_TENSOR_PAYLOAD, CAP_DIAGNOSTICS, CAP_CAPTURE_CONFIG,
        IPC_HEADER_SIZE, IPC_HEADER_FORMAT,
        ProbeIPCError, ProbeProtocolError, ProbeConfigurationError,
        ProbeConnectionError, IpcHeader, ProbeHello, ProbeCaptureStatus,
        ProbeDiagnostics, LocanoTensorEvent, parse_server_header,
        validate_capture_config, validate_op_filter,
    )
    from ipc_client_core import (  # type: ignore
        ProbeIPCClient, ConnectionResult, OperationResult, ClientStatus,
        format_win32_error,
    )

log = logging.getLogger(__name__)


class ProbeManager:
    """Bounded-memory event buffer and lifecycle helper around ProbeIPCClient."""

    def __init__(self, client: Optional[ProbeIPCClient] = None,
                 max_events: int = 1000) -> None:
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self._client = client if client is not None else ProbeIPCClient()
        self._events_lock = threading.Lock()
        self._callback_lock = threading.Lock()
        self._max_events = max_events
        self._events: deque[LocanoTensorEvent] = deque(maxlen=max_events)
        self._callback: Optional[Callable[[LocanoTensorEvent], None]] = None
        self._callback_errors = 0
        self._client.set_callback(self._on_event)

    @property
    def client(self) -> ProbeIPCClient:
        return self._client

    @property
    def connected(self) -> bool:
        return self._client.connected

    @property
    def max_events(self) -> int:
        return self._max_events

    @property
    def callback_errors(self) -> int:
        with self._events_lock:
            return self._callback_errors

    def set_max_events(self, max_events: int) -> None:
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        with self._events_lock:
            self._events = deque(self._events, maxlen=max_events)
            self._max_events = max_events

    @property
    def events(self) -> list[LocanoTensorEvent]:
        with self._events_lock:
            return list(self._events)

    def set_event_callback(self, callback: Optional[Callable[[LocanoTensorEvent], None]]) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        with self._callback_lock:
            self._callback = callback

    def _on_event(self, event: LocanoTensorEvent) -> None:
        with self._events_lock:
            self._events.append(event)
        with self._callback_lock:
            callback = self._callback
        if callback is not None:
            try:
                callback(event)
            except Exception as exc:
                with self._events_lock:
                    self._callback_errors += 1
                log.warning("ProbeManager event callback raised %s: %s",
                            type(exc).__name__, exc)

    def connect(self, timeout_ms: Optional[int] = None) -> ConnectionResult:
        return self._client.connect(timeout_ms=timeout_ms)

    def disconnect(self, graceful: bool = True) -> OperationResult:
        return self._client.disconnect(graceful=graceful)

    def configure_capture(self, **kwargs: Any) -> OperationResult:
        return self._client.configure_capture(**kwargs)

    def request_diagnostics(self, timeout_ms: Optional[int] = None) -> OperationResult:
        return self._client.request_diagnostics(timeout_ms=timeout_ms)

    def heartbeat(self, timeout_ms: Optional[int] = None) -> OperationResult:
        return self._client.heartbeat(timeout_ms=timeout_ms)

    def get_status(self) -> ClientStatus:
        return self._client.get_status()

    def get_capture_status(self) -> dict[str, Any]:
        """Return real native capture counters (or an explicit unavailable marker)."""
        diag_result = self._client.request_diagnostics()
        if diag_result.success and diag_result.diagnostics is not None:
            diag = diag_result.diagnostics
            return {
                "available": True,
                "connected": True,
                "source": "diagnostics",
                "tensors_captured": min(diag.tensor_events_generated, 0x7FFFFFFF),
                "events_dropped": min(diag.tensor_events_dropped, 0x7FFFFFFF),
                "pending_events": min(diag.pending_events, 0x7FFFFFFF),
                "events_sent": diag.tensor_events_sent,
                "events_generated": diag.tensor_events_generated,
                "capture_enabled": int(diag.has_flag(LOCANO_FLAG_TENSOR_CAPTURE_ENABLED)),
            }
        status = self._client.get_last_capture_status()
        if status is not None:
            return {
                "available": True,
                "connected": self._client.connected,
                "source": "last_status",
                "tensors_captured": status.tensors_captured,
                "events_dropped": status.events_dropped,
                "pending_events": status.pending_events,
                "events_sent": status.events_sent,
                "events_generated": status.events_generated,
                "capture_enabled": int(status.capture_enabled),
            }
        return {
            "available": False,
            "connected": False,
            "source": "unavailable",
            "tensors_captured": 0,
            "events_dropped": 0,
            "pending_events": 0,
            "events_sent": 0,
            "events_generated": 0,
            "capture_enabled": 0,
        }

    def shutdown(self) -> OperationResult:
        return self._client.shutdown()

    def get_recent_events(self, limit: int = 100) -> list[LocanoTensorEvent]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if limit == 0:
            return []
        with self._events_lock:
            snapshot = list(self._events)
        return snapshot[-limit:]

    def clear_events(self) -> None:
        with self._events_lock:
            self._events.clear()

    def is_available(self) -> bool:
        """Check pipe availability without leaving a connection open."""
        if self._client.connected:
            return True
        result = self._client.connect()
        if not result.success:
            return False
        self._client.disconnect(graceful=False)
        return True


# ---------------------------------------------------------------------------
# Global manager (thread-safe lazy singleton)
# ---------------------------------------------------------------------------

_probe_manager: Optional[ProbeManager] = None
_probe_manager_lock = threading.Lock()


def get_probe_manager() -> ProbeManager:
    global _probe_manager
    with _probe_manager_lock:
        if _probe_manager is None:
            _probe_manager = ProbeManager()
        return _probe_manager


def shutdown_probe() -> None:
    global _probe_manager
    with _probe_manager_lock:
        manager = _probe_manager
        _probe_manager = None
    if manager is not None:
        manager.shutdown()
