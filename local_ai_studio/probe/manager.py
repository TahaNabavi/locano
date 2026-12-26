"""Locano Probe integration manager.

Owns the lifetime of the connection between the desktop application and the
native Locano Probe running inside llama-server:

1. Detect when llama-server starts and its proxy DLL initialises the named pipe.
2. Connect to the Locano Probe named pipe using :class:`ProbeIPCClient`.
3. Complete and validate Hello/HelloAck handshake before any other operation.
4. Retrieve diagnostics and verify probe identity.
5. Optionally (user opt-in) send ``CaptureConfig`` and wait for ``CaptureStatus``.
6. Forward real :class:`LocanoTensorEvent` payloads to the UI via a Qt signal.
7. Retry failed connections with bounded exponential backoff.
8. Recover after server restarts; disconnect cleanly on shutdown.

Canonical states (strictly ordered):

    PROBE_NOT_FOUND → PROXY_LOADED → PROBE_INITIALIZING → PROBE_READY →
    IPC_CONNECTING → IPC_CONNECTED → HANDSHAKE_COMPLETED →
    CAPTURE_DISABLED → CAPTURE_ENABLING → CAPTURE_ENABLED → CAPTURING_TENSORS

A successful ``CreateFileW`` call only proves the pipe was opened -- it does
NOT prove the IPC handshake completed. Capture configuration and diagnostics
requests are rejected until ``HANDSHAKE_COMPLETED`` is reached.

Legacy aliases (DISCONNECTED, CONNECTING, PIPE_CONNECTED, HANDSHAKE_WAITING,
CAPTURE_CONFIGURING) map onto the canonical states for backwards compatibility.

The native IPC server supports one active client at a time, so this manager is
the single owner of the pipe connection. The UI, diagnostics script and any
other component must not open a second pipe client concurrently.

All Qt signals are emitted on the UI thread (queued connection) so subscribers
can update widgets directly. All blocking Win32 pipe I/O runs on worker threads.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

from PySide6.QtCore import QObject, QTimer, Signal

from native.python.ipc_client import (
    ProbeIPCClient,
    ProbeManager,
    OperationResult,
    LocanoTensorEvent,
    PIPE_NAME,
)

log = logging.getLogger("locano.probe.manager")

# ---------------------------------------------------------------------------
# Canonical connection / capture states
# ---------------------------------------------------------------------------

PROBE_NOT_FOUND = "PROBE_NOT_FOUND"
PROXY_LOADED = "PROXY_LOADED"
PROBE_INITIALIZING = "PROBE_INITIALIZING"
PROBE_READY = "PROBE_READY"
IPC_CONNECTING = "IPC_CONNECTING"
IPC_CONNECTED = "IPC_CONNECTED"
HANDSHAKE_COMPLETED = "HANDSHAKE_COMPLETED"
CAPTURE_DISABLED = "CAPTURE_DISABLED"
CAPTURE_ENABLING = "CAPTURE_ENABLING"
CAPTURE_ENABLED = "CAPTURE_ENABLED"
CAPTURING_TENSORS = "CAPTURING_TENSORS"

# Legacy aliases kept for callers/tests written against the first state model.
DISCONNECTED = PROBE_NOT_FOUND
CONNECTING = IPC_CONNECTING
PIPE_CONNECTED = IPC_CONNECTED
HANDSHAKE_WAITING = IPC_CONNECTED
CAPTURE_CONFIGURING = CAPTURE_ENABLING

ALL_STATES = (
    PROBE_NOT_FOUND,
    PROXY_LOADED,
    PROBE_INITIALIZING,
    PROBE_READY,
    IPC_CONNECTING,
    IPC_CONNECTED,
    HANDSHAKE_COMPLETED,
    CAPTURE_DISABLED,
    CAPTURE_ENABLING,
    CAPTURE_ENABLED,
    CAPTURING_TENSORS,
)

# States in which the IPC pipe is open and owned by this manager.
_PIPE_OPEN_STATES = (
    IPC_CONNECTED,
    HANDSHAKE_COMPLETED,
    CAPTURE_DISABLED,
    CAPTURE_ENABLING,
    CAPTURE_ENABLED,
    CAPTURING_TENSORS,
)

# States after a completed Hello/HelloAck handshake.
_HANDSHAKEN_STATES = _PIPE_OPEN_STATES[1:]

# States where a connection attempt is already in flight.
_IN_FLIGHT_STATES = (IPC_CONNECTING, IPC_CONNECTED, CAPTURE_ENABLING)

# Conservative capture defaults.
DEFAULT_MAX_TENSOR_BYTES = 4096
DEFAULT_MAX_PENDING_EVENTS = 1000
DEFAULT_MAX_TPS = 0  # 0 = unlimited / native default

# Handshake timeout (seconds). Bounded so a stalled handshake cannot block
# the application indefinitely.
HANDSHAKE_TIMEOUT_S = 10.0

# Approximate GGML block sizes (elements per block, bytes per block) used only
# to classify a captured payload as complete or partial. Never used to invent
# payload data.
_GGML_BLOCK_SIZES: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "F64": (1, 8),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "I64": (1, 8),
    "Q4_0": (32, 18),
    "Q4_1": (32, 20),
    "Q5_0": (32, 22),
    "Q5_1": (32, 24),
    "Q8_0": (32, 34),
    "Q8_1": (32, 36),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ4_NL": (32, 18),
    "IQ4_XS": (256, 136),
    "IQ3_S": (256, 110),
    "IQ3_XXS": (256, 98),
    "IQ2_S": (256, 82),
    "IQ2_XS": (256, 74),
    "IQ2_XXS": (256, 66),
    "IQ1_S": (256, 50),
    "TQ1_0": (256, 54),
    "TQ2_0": (256, 66),
}


def _estimate_tensor_bytes(nelements: int, type_name: str) -> Optional[int]:
    spec = _GGML_BLOCK_SIZES.get(str(type_name or "").upper())
    if spec is None or nelements <= 0:
        return None
    block_elems, block_bytes = spec
    blocks = (nelements + block_elems - 1) // block_elems
    return blocks * block_bytes


def _state_label(state: str) -> str:
    return state.replace("_", " ").title()


# ---------------------------------------------------------------------------
# Probe integration manager
# ---------------------------------------------------------------------------


class ProbeIntegrationManager(QObject):
    """Bridge between llama-server's Locano Proxy DLL and Neural Studio UI."""

    # Emitted whenever the high-level probe state changes. Payload is the new
    # canonical state string.
    state_changed = Signal(str)

    # Emitted on structured lifecycle events. Payload is a dict.
    log_message = Signal(object)

    # Emitted when diagnostics are received from the native probe.
    diagnostics_received = Signal(object)

    # Emitted when a CaptureStatus acknowledgement arrives. Payload is a dict.
    capture_status_received = Signal(object)

    # Emitted periodically with the authoritative live counter snapshot,
    # including native dropped/rate-limited counts. Payload is a dict.
    counters_updated = Signal(object)

    # Emitted for every real TensorEvent received over the pipe. Payload is a
    # dict built from the LocanoTensorEvent including the raw captured bytes
    # under ``capture_data`` (bounded by capture_size <= 4096).
    tensor_event_received = Signal(object)

    # Emitted on errors. Payload is (component, message).
    error = Signal(str, str)

    # Emitted when the connection to the pipe is lost. Payload is the reason.
    disconnected = Signal(str)

    # ------------------------------------------------------------------ init

    def __init__(
        self,
        pipe_name: str = PIPE_NAME,
        parent: Optional[QObject] = None,
        client_factory: Optional[Callable[[str], ProbeIPCClient]] = None,
        handshake_timeout_s: float = HANDSHAKE_TIMEOUT_S,
    ) -> None:
        super().__init__(parent)
        self._pipe_name = pipe_name
        self._client_factory = client_factory or (lambda pn: ProbeIPCClient(pipe_name=pn))
        self._handshake_timeout_s = handshake_timeout_s
        self._client: Optional[ProbeIPCClient] = None
        self._manager: Optional[ProbeManager] = None

        # All state transitions go through _state_lock.
        self._state_lock = threading.RLock()
        self._state = PROBE_NOT_FOUND
        self._pid: Optional[int] = None
        self._proxy_sha256: Optional[str] = None
        self._original_sha256: Optional[str] = None
        self._hello: Optional[object] = None
        self._diagnostics: Optional[object] = None
        self._last_capture_status: Optional[dict] = None

        # Capture configuration (opt-in, disabled by default).
        self._capture_enabled = False
        self._capture_acknowledged = False
        self._capture_config: dict = {}

        # Event counters (authoritative; never recomputed from a capped UI ring).
        self._events_received = 0
        self._cpu_events = 0
        self._cuda_events = 0
        self._bytes_received = 0
        self._events_dropped = 0
        self._events_generated = 0
        self._events_sent = 0
        self._capture_errors = 0
        self._last_event_timestamp: Optional[float] = None
        self._last_event_name: Optional[str] = None

        # Connection retry (bounded exponential backoff).
        self._retry_delay_s = 1.0
        self._max_retry_delay_s = 30.0
        self._next_retry_at = 0.0

        # Monitor timer (runs on the Qt GUI thread).
        self._monitor_timer = QTimer(self)
        self._monitor_timer.setInterval(1000)
        self._monitor_timer.setSingleShot(False)
        self._monitor_timer.timeout.connect(self._tick)

        # Guard against concurrent connection attempts.
        self._connect_lock = threading.Lock()
        self._connect_in_flight = False
        self._stats_in_flight = False
        self._closing = False

        # Server lifecycle hooks (set by the controller).
        self._get_server_pid: Optional[Callable[[], Optional[int]]] = None

        self._emit_log("ProbeIntegrationManager initialized", component="probe",
                       operation="init", detail="capture disabled by default")
        self._set_state(PROBE_NOT_FOUND)

    # ------------------------------------------------------------------ public API

    def state(self) -> str:
        with self._state_lock:
            return self._state

    def pid(self) -> Optional[int]:
        with self._state_lock:
            return self._pid

    def connected(self) -> bool:
        with self._state_lock:
            st = self._state
            mgr = self._manager
        return st in _PIPE_OPEN_STATES and mgr is not None and mgr.connected

    def handshake_completed(self) -> bool:
        with self._state_lock:
            return self._state in _HANDSHAKEN_STATES

    def capture_enabled(self) -> bool:
        with self._state_lock:
            return self._capture_enabled and self._capture_acknowledged

    def is_capturing(self) -> bool:
        with self._state_lock:
            return self._state == CAPTURING_TENSORS

    def set_server_lifecycle(
        self,
        get_pid: Callable[[], Optional[int]],
    ) -> None:
        """Register a callback so the manager tracks the llama-server process."""
        self._get_server_pid = get_pid

    def enable_capture(
        self,
        *,
        capture_cpu: bool = True,
        capture_cuda: bool = True,
        max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
        max_pending_events: int = DEFAULT_MAX_PENDING_EVENTS,
        max_tensors_per_second: int = DEFAULT_MAX_TPS,
        name_filter: str = "",
        op_filter: str = "",
    ) -> OperationResult:
        """Opt-in: send CaptureConfig(enabled=true) and wait for CaptureStatus.

        Rejected unless the IPC handshake has completed. Returns success only
        when the native probe acknowledges the configuration.
        """
        with self._state_lock:
            if not self.handshake_completed():
                return OperationResult(
                    False, "handshake not completed",
                    error_message="Cannot enable capture before IPC handshake",
                )
            if self._capture_enabled and self._capture_acknowledged:
                return OperationResult(True, "capture already enabled")
            self._capture_config = {
                "enabled": True,
                "capture_cpu": capture_cpu,
                "capture_cuda": capture_cuda,
                "max_tensor_bytes": max_tensor_bytes,
                "max_pending_events": max_pending_events,
                "max_tensors_per_second": max_tensors_per_second,
                "name_filter": name_filter,
                "op_filter": op_filter,
            }
            self._capture_acknowledged = False
            self._set_state(CAPTURE_ENABLING)
            mgr = self._manager

        self._emit_log("Enabling tensor capture", component="probe",
                       operation="configure_capture",
                       detail=f"cpu={capture_cpu} cuda={capture_cuda} max_bytes={max_tensor_bytes}")

        if mgr is None:
            with self._state_lock:
                self._capture_enabled = False
                self._capture_acknowledged = False
                self._capture_errors += 1
                self._set_state(CAPTURE_DISABLED)
            return OperationResult(False, "manager not initialised",
                                   error_message="ProbeManager not initialised")

        result = mgr.configure_capture(
            enabled=True,
            max_tensors_per_second=max_tensors_per_second,
            max_tensor_bytes=max_tensor_bytes,
            max_pending_events=max_pending_events,
            name_filter=name_filter,
            op_filter=op_filter,
            capture_cpu=capture_cpu,
            capture_cuda=capture_cuda,
        )

        with self._state_lock:
            if result.success:
                self._capture_enabled = True
                self._capture_acknowledged = True
                status = getattr(result, "status", None)
                status_dict = None
                if status is not None:
                    status_dict = {
                        "tensors_captured": int(getattr(status, "tensors_captured", 0) or 0),
                        "events_dropped": int(getattr(status, "events_dropped", 0) or 0),
                        "capture_enabled": bool(getattr(status, "capture_enabled", False)),
                        "pending_events": int(getattr(status, "pending_events", 0) or 0),
                        "events_sent": int(getattr(status, "events_sent", 0) or 0),
                        "events_generated": int(getattr(status, "events_generated", 0) or 0),
                    }
                    self._last_capture_status = status_dict
                    self._events_dropped = max(self._events_dropped, status_dict["events_dropped"])
                    self._events_generated = max(self._events_generated, status_dict["events_generated"])
                    self._events_sent = max(self._events_sent, status_dict["events_sent"])
                self._set_state(CAPTURE_ENABLED)
            else:
                self._capture_enabled = False
                self._capture_acknowledged = False
                self._capture_errors += 1
                self._set_state(CAPTURE_DISABLED)

        if result.success:
            if status_dict is not None:
                self.capture_status_received.emit(dict(status_dict))
            self._emit_log("Capture configuration acknowledged", component="probe",
                           operation="configure_capture", detail="capture enabled")
        else:
            self._emit_log("Capture configuration rejected", component="probe",
                           operation="configure_capture",
                           detail=getattr(result, "error_message", "") or getattr(result, "message", ""))
            self.error.emit("capture_config",
                            getattr(result, "error_message", "") or getattr(result, "message", ""))
        return result

    def disable_capture(self) -> OperationResult:
        """Disable tensor capture (opt-out)."""
        with self._state_lock:
            was_enabled = self._capture_enabled and self._capture_acknowledged
            self._capture_enabled = False
            self._capture_acknowledged = False
            target = CAPTURE_DISABLED if self.handshake_completed() else PROBE_NOT_FOUND
            self._set_state(target)
            mgr = self._manager

        if not was_enabled and mgr is None:
            return OperationResult(True, "capture already disabled")

        status_dict = None
        if mgr is not None and self.handshake_completed():
            result = mgr.configure_capture(
                enabled=False,
                max_tensors_per_second=0,
                max_tensor_bytes=DEFAULT_MAX_TENSOR_BYTES,
                max_pending_events=DEFAULT_MAX_PENDING_EVENTS,
                capture_cpu=False,
                capture_cuda=False,
            )
            if not result.success:
                self._emit_log("Capture disable failed", component="probe",
                               operation="configure_capture",
                               detail=getattr(result, "error_message", "") or getattr(result, "message", ""))
                return result
            status = getattr(result, "status", None)
            if status is not None:
                status_dict = {
                    "tensors_captured": int(getattr(status, "tensors_captured", 0) or 0),
                    "events_dropped": int(getattr(status, "events_dropped", 0) or 0),
                    "capture_enabled": bool(getattr(status, "capture_enabled", False)),
                    "pending_events": int(getattr(status, "pending_events", 0) or 0),
                    "events_sent": int(getattr(status, "events_sent", 0) or 0),
                    "events_generated": int(getattr(status, "events_generated", 0) or 0),
                }
                with self._state_lock:
                    self._last_capture_status = status_dict
                    self._events_dropped = max(self._events_dropped, status_dict["events_dropped"])
                    self._events_generated = max(self._events_generated, status_dict["events_generated"])
                    self._events_sent = max(self._events_sent, status_dict["events_sent"])
        else:
            result = OperationResult(True, "capture already disabled")

        self._emit_log("Tensor capture disabled", component="probe",
                       operation="configure_capture", detail="capture disabled by user")
        if status_dict is None:
            status_dict = {
                "tensors_captured": 0,
                "events_dropped": 0,
                "capture_enabled": False,
                "pending_events": 0,
                "events_sent": 0,
                "events_generated": 0,
            }
        self.capture_status_received.emit(dict(status_dict))
        return OperationResult(True, "capture disabled")

    def request_diagnostics(self, timeout_ms: Optional[int] = 5000) -> OperationResult:
        """Request probe diagnostics.

        Rejected unless the IPC handshake has completed.
        """
        with self._state_lock:
            if not self.handshake_completed():
                return OperationResult(
                    False, "handshake not completed",
                    error_message="Cannot request diagnostics before IPC handshake",
                )
            mgr = self._manager
        if mgr is None:
            return OperationResult(False, "manager not initialised",
                                   error_message="ProbeManager not initialised")
        return mgr.request_diagnostics(timeout_ms=timeout_ms)

    def start(self) -> None:
        """Begin monitoring for the probe and auto-connect when available."""
        with self._state_lock:
            if self._monitor_timer.isActive():
                return
            self._closing = False
            self._next_retry_at = 0.0
        self._monitor_timer.start()
        self._tick()  # immediate first attempt
        self._emit_log("Probe monitor started", component="probe", operation="start")

    def stop(self) -> None:
        """Stop monitoring and disconnect cleanly."""
        with self._state_lock:
            self._closing = True
            self._connect_in_flight = False
        self._monitor_timer.stop()
        self._disconnect_locked()
        with self._state_lock:
            self._pid = None
            self._capture_enabled = False
            self._capture_acknowledged = False
            self._capture_config = {}
        self._set_state(PROBE_NOT_FOUND)
        self._emit_log("Probe monitor stopped", component="probe", operation="stop")

    def _counters_snapshot_locked(self) -> dict:
        """Authoritative counter snapshot; caller must hold ``_state_lock``."""
        return {
            "events_received": self._events_received,
            "cpu_events": self._cpu_events,
            "cuda_events": self._cuda_events,
            "bytes_received": self._bytes_received,
            "events_dropped": self._events_dropped,
            "events_generated": self._events_generated,
            "events_sent": self._events_sent,
            "capture_errors": self._capture_errors,
            "last_event_timestamp": self._last_event_timestamp,
            "last_event_name": self._last_event_name,
        }

    def get_status(self) -> dict:
        """Return a serialisable snapshot of the current probe/runtime state."""
        with self._state_lock:
            st = self._state
            pid = self._pid
            capture = self._capture_enabled and self._capture_acknowledged
            handshake = self.handshake_completed()
            capture_status = dict(self._last_capture_status) if self._last_capture_status else None
            counters = self._counters_snapshot_locked()
            mgr = self._manager
        client_status = mgr.get_status() if mgr else None
        return {
            "state": st,
            "pid": pid,
            "connected": self.connected(),
            "handshake_completed": handshake,
            "capture_enabled": capture,
            "capturing": self.is_capturing(),
            **counters,
            "capture_status": capture_status,
            "client": client_status.to_dict() if client_status else None,
        }

    def _poll_capture_stats(self, mgr: ProbeManager) -> None:
        """Worker: poll native diagnostics for authoritative capture counters."""
        try:
            status = mgr.get_capture_status()
            if not isinstance(status, dict) or not status.get("available"):
                return
            with self._state_lock:
                dropped = int(status.get("events_dropped", 0) or 0)
                generated = int(status.get("events_generated", 0) or 0)
                sent = int(status.get("events_sent", 0) or 0)
                self._events_dropped = max(self._events_dropped, dropped)
                self._events_generated = max(self._events_generated, generated)
                self._events_sent = max(self._events_sent, sent)
                prev = self._last_capture_status or {}
                merged = dict(prev)
                merged.update({
                    "tensors_captured": int(status.get("tensors_captured", 0) or 0),
                    "events_dropped": self._events_dropped,
                    "capture_enabled": bool(status.get("capture_enabled", prev.get("capture_enabled", False))),
                    "pending_events": int(status.get("pending_events", 0) or 0),
                    "events_sent": self._events_sent,
                    "events_generated": self._events_generated,
                })
                self._last_capture_status = merged
                snapshot = self._counters_snapshot_locked()
                snapshot["pending_events"] = merged["pending_events"]
            self.counters_updated.emit(snapshot)
        except Exception as exc:  # pragma: no cover - defensive worker
            log.debug("Probe capture stats poll failed: %s", exc)
        finally:
            with self._state_lock:
                self._stats_in_flight = False

    def get_recent_events(self, limit: int = 100) -> list:
        mgr = self._manager
        if mgr is None:
            return []
        events = mgr.get_recent_events(limit=limit)
        return [self._event_to_dict(e) for e in events]

    # ------------------------------------------------------------------ monitor tick

    def _tick(self) -> None:
        """Periodic monitor: connect when server is up, disconnect when down."""
        if self._closing:
            return
        # Serialize connection attempts: never start a new one while one is in flight.
        if not self._connect_lock.acquire(blocking=False):
            return
        try:
            self._tick_locked()
        finally:
            self._connect_lock.release()

    def _tick_locked(self) -> None:
        """Tick body (called with _connect_lock held)."""
        pid = None
        if self._get_server_pid is not None:
            try:
                pid = self._get_server_pid()
            except Exception as exc:  # pragma: no cover - defensive
                self._record_error("probe", f"failed to read server PID: {exc}")

        with self._state_lock:
            current_pid = self._pid
            state = self._state
            mgr = self._manager
            in_flight = self._connect_in_flight

        if pid is None:
            # Server not running: ensure we are disconnected.
            if current_pid is not None or state != PROBE_NOT_FOUND or mgr is not None:
                self._disconnect_locked()
                with self._state_lock:
                    self._pid = None
                    self._capture_enabled = False
                    self._capture_acknowledged = False
                self._set_state(PROBE_NOT_FOUND)
            return

        # Server is running. (Re)connect if needed.
        if in_flight or state in _IN_FLIGHT_STATES:
            # Already in-flight; let it finish.
            return

        needs_reconnect = (
            pid != current_pid
            or mgr is None
            or not mgr.connected
            or state not in _HANDSHAKEN_STATES
        )
        if not needs_reconnect:
            # Periodically refresh authoritative counters (dropped events,
            # pending queue) while capture is active. Runs on a worker thread
            # so the GUI thread is never blocked by pipe I/O.
            with self._state_lock:
                want_stats = (
                    self._capture_enabled
                    and not self._stats_in_flight
                    and mgr is not None
                )
                if want_stats:
                    self._stats_in_flight = True
            if want_stats and mgr is not None:
                threading.Thread(
                    target=self._poll_capture_stats,
                    args=(mgr,),
                    name="locano-probe-stats",
                    daemon=True,
                ).start()
            return

        # Clean up any stale/disconnected client before making a new attempt.
        if mgr is not None or self._client is not None:
            was_handshaken = state in _HANDSHAKEN_STATES
            self._disconnect_locked()
            with self._state_lock:
                self._capture_enabled = False
                self._capture_acknowledged = False
                self._capture_config = {}
            if was_handshaken:
                self._set_state(PROBE_READY)
                self.disconnected.emit("probe connection closed")

        if time.monotonic() < self._next_retry_at:
            return
        self._connect_to_probe(pid)

    # ------------------------------------------------------------------ connection

    def _connect_to_probe(self, pid: int) -> None:
        """Attempt to connect to the probe pipe for the given server PID."""
        with self._state_lock:
            if self._closing:
                return
            self._pid = pid
            self._connect_in_flight = True
            # Fresh connection/session: reset per-session event counters.
            self._events_received = 0
            self._cpu_events = 0
            self._cuda_events = 0
            self._bytes_received = 0
            self._events_dropped = 0
            self._events_generated = 0
            self._events_sent = 0
            self._capture_errors = 0
            self._last_event_timestamp = None
            self._last_event_name = None
            self._last_capture_status = None
        self._set_state(PROXY_LOADED)
        self._emit_log("Connecting to Locano Probe pipe", component="probe",
                       pid=pid, operation="connect",
                       detail=f"pipe={self._pipe_name}")

        def work() -> None:
            try:
                self._do_connect(pid)
            except Exception as exc:  # never let the worker die silently
                self._fail_connect(f"unexpected connect error: {exc}")

        threading.Thread(target=work, name="locano-probe-connect", daemon=True).start()

    def _do_connect(self, pid: int) -> None:
        """Execute the full connection sequence on a worker thread."""
        # ---- Phase 0: Proxy/probe initialising -----------------------------
        self._set_state(PROBE_INITIALIZING)

        try:
            client = self._client_factory(self._pipe_name)
        except Exception as exc:
            self._fail_connect(f"cannot create IPC client: {exc}")
            return

        # ---- Phase 1: Open the named pipe --------------------------------
        pipe_result = client.open_pipe(timeout_ms=int(self._handshake_timeout_s * 1000 * 0.7))
        if not pipe_result.success:
            self._fail_connect(
                f"pipe open failed: {pipe_result.error_message or pipe_result.message}",
                client=client,
            )
            return

        # The pipe is served by the native proxy inside llama-server, so a
        # successful open proves the proxy's probe IPC server reached READY.
        self._set_state(PROBE_READY)
        self._emit_log("Native probe pipe available", component="probe", pid=pid,
                       operation="open_pipe", detail=f"pipe={self._pipe_name}")

        self._set_state(IPC_CONNECTING)
        self._emit_log("Named pipe opened", component="probe", pid=pid,
                       operation="open_pipe", detail=f"pipe={self._pipe_name}")
        self._set_state(IPC_CONNECTED)

        # ---- Phase 2: Wait for Hello/HelloAck handshake -------------------
        handshake_result = client.wait_for_handshake(
            timeout_ms=int(self._handshake_timeout_s * 1000 * 0.3)
        )
        if not handshake_result.success:
            self._fail_connect(
                f"handshake failed: {handshake_result.error_message or handshake_result.message}",
                client=client,
            )
            return

        hello = handshake_result.hello
        hello_pid = getattr(hello, "pid", None) if hello is not None else None
        if hello_pid is not None and pid is not None and int(hello_pid) != int(pid):
            self._fail_connect(
                f"probe PID mismatch: hello.pid={hello_pid}, server pid={pid}",
                client=client,
            )
            return

        # ---- Phase 3: Create ProbeManager (event callback) BEFORE marking
        #             handshake completed so that HANDSHAKE_COMPLETED implies
        #             manager availability. --------------------------------
        try:
            mgr = ProbeManager(client=client, max_events=1000)
            mgr.set_event_callback(self._on_tensor_event)
        except Exception as exc:
            self._fail_connect(f"cannot create ProbeManager: {exc}", client=client)
            return

        with self._state_lock:
            self._hello = hello
            self._pid = hello_pid if hello_pid is not None else pid
            self._client = client
            self._manager = mgr

        self._emit_log("IPC handshake completed", component="probe",
                       pid=self._pid, operation="handshake",
                       detail=f"probe={getattr(hello, 'probe_version', '?')} "
                              f"commit={getattr(hello, 'source_commit', '?')}")
        self._set_state(HANDSHAKE_COMPLETED)

        # ---- Phase 4: Retrieve diagnostics (synchronously on this worker) --
        self._request_diagnostics_sync(client)

        with self._state_lock:
            self._retry_delay_s = 1.0
            self._next_retry_at = 0.0
            still_same = self._client is client and not self._closing
            self._connect_in_flight = False
            # A caller may already have enabled capture as soon as
            # HANDSHAKE_COMPLETED became visible; never clobber that state.
            transition_to_disabled = (
                still_same and self._state == HANDSHAKE_COMPLETED
            )
        if not still_same:
            return

        if transition_to_disabled:
            self._set_state(CAPTURE_DISABLED)
            detail = "handshake complete, capture disabled"
        else:
            detail = "handshake complete"
        self._emit_log("Probe ready", component="probe", pid=self._pid,
                       operation="connect", detail=detail)

    def _fail_connect(self, reason: str, client: Optional[ProbeIPCClient] = None) -> None:
        """Record a connection failure, clean up, and schedule a retry."""
        self._record_error("probe", reason)
        self._emit_log("Connection failed", component="probe", operation="connect", detail=reason)

        if client is not None:
            try:
                client.disconnect(graceful=False)
            except Exception:
                pass

        with self._state_lock:
            # Only clear references if they still point at our candidate.
            if client is None or self._client is client:
                self._client = None
                self._manager = None
            self._pid = None
            self._capture_enabled = False
            self._capture_acknowledged = False
            self._connect_in_flight = False
            delay = min(self._retry_delay_s, self._max_retry_delay_s)
            self._retry_delay_s = min(self._max_retry_delay_s, self._retry_delay_s * 2.0)
            self._next_retry_at = time.monotonic() + delay
        self._set_state(PROBE_NOT_FOUND)

    def _request_diagnostics_sync(self, client: ProbeIPCClient) -> bool:
        """Request diagnostics on the current worker thread."""
        try:
            result = client.request_diagnostics(timeout_ms=5000)
            if result.success and result.diagnostics is not None:
                diag = result.diagnostics
                with self._state_lock:
                    self._diagnostics = diag
                    self._proxy_sha256 = getattr(diag, "proxy_sha256", None)
                    self._original_sha256 = getattr(diag, "original_sha256", None)
                    diag_pid = getattr(diag, "pid", None)
                if diag_pid is not None and self._pid is not None and int(diag_pid) != int(self._pid):
                    self._record_error(
                        "probe",
                        f"diagnostics PID mismatch: diagnostics.pid={diag_pid}, server pid={self._pid}",
                    )
                    return False
                self.diagnostics_received.emit(diag.to_dict())
                self._emit_log("Diagnostics received", component="probe",
                               pid=self._pid, operation="diagnostics",
                               detail=f"state={getattr(diag, 'state_name', '?')} "
                                      f"flags={','.join(getattr(diag, 'active_flags', []) or [])}")
                return True
            self._record_error(
                "probe",
                f"diagnostics failed: {getattr(result, 'error_message', '') or getattr(result, 'message', '')}",
            )
            return False
        except Exception as exc:  # pragma: no cover - defensive
            self._record_error("probe", f"diagnostics exception: {exc}")
            return False

    # ------------------------------------------------------------------ event delivery

    def _on_tensor_event(self, event: LocanoTensorEvent) -> None:
        """Callback invoked by ProbeIPCClient on the reader thread.

        Parses the event and forwards it to the UI thread via a Qt signal.
        Never raises; exceptions are logged and counted.
        """
        try:
            event_dict = self._event_to_dict(event)
        except Exception as exc:  # never let a parse error kill the reader
            with self._state_lock:
                self._capture_errors += 1
            self._record_error("tensor_event", f"failed to parse TensorEvent: {exc}")
            self._emit_log("Tensor parsing failure", component="tensor_event",
                           operation="parse", detail=str(exc))
            self.error.emit("tensor_event", f"failed to parse TensorEvent: {exc}")
            return

        with self._state_lock:
            self._events_received += 1
            backend = (event_dict.get("backend") or "").upper()
            if backend == "CPU":
                self._cpu_events += 1
            elif backend.startswith("CUDA"):
                self._cuda_events += 1
            self._bytes_received += int(event_dict.get("capture_size", 0) or 0)
            self._last_event_timestamp = time.time()
            self._last_event_name = event_dict.get("name")
            if event_dict.get("payload_status") == "failed":
                self._capture_errors += 1
            if self._state == CAPTURE_ENABLED:
                self._set_state(CAPTURING_TENSORS)

        self.tensor_event_received.emit(event_dict)

    @staticmethod
    def _event_to_dict(event: LocanoTensorEvent) -> dict:
        raw = getattr(event, "capture_data", b"") or b""
        if isinstance(raw, memoryview):
            raw = raw.tobytes()
        elif isinstance(raw, bytearray):
            raw = bytes(raw)
        elif not isinstance(raw, bytes):
            raw = bytes(raw)
        capture_size = int(getattr(event, "capture_size", 0) or 0)
        type_name = getattr(event, "type_name", "") or ""
        nelements = int(getattr(event, "nelements", 0) or 0)
        total_bytes = _estimate_tensor_bytes(nelements, type_name)
        size_matches = capture_size == len(raw)
        if not size_matches:
            payload_status = "failed"
        elif capture_size == 0:
            payload_status = "metadata_only"
        elif total_bytes is not None and capture_size >= total_bytes:
            payload_status = "complete"
        else:
            payload_status = "partial"
        return {
            "version": getattr(event, "version", 0),
            "timestamp_us": getattr(event, "timestamp_us", 0),
            "timestamp_s": ((getattr(event, "timestamp_us", 0) or 0) / 1_000_000.0)
                           if getattr(event, "timestamp_us", 0) else None,
            "tensor_id": getattr(event, "tensor_id", 0),
            "op": getattr(event, "op", -1),
            "type": getattr(event, "type", -1),
            "type_name": type_name,
            "ndim": getattr(event, "ndim", 0),
            "nelements": nelements,
            "dims": list(getattr(event, "dims", []) or []),
            "name": getattr(event, "name", ""),
            "backend": getattr(event, "backend", ""),
            "layer_index": getattr(event, "layer_index", -1),
            "capture_size": capture_size,
            "payload_bytes": len(raw),
            "total_bytes": total_bytes,
            "payload_status": payload_status,
            "size_matches": size_matches,
            "capture_data": raw,
        }

    # ------------------------------------------------------------------ disconnect

    def _disconnect_locked(self) -> None:
        """Close the pipe connection."""
        with self._state_lock:
            mgr = self._manager
            client = self._client
            self._manager = None
            self._client = None
        if mgr is not None:
            try:
                mgr.shutdown()
            except Exception:
                pass
        if client is not None:
            try:
                client.disconnect(graceful=False)
            except Exception:
                pass

    def disconnect(self) -> None:
        """Public: disconnect from the probe pipe."""
        with self._state_lock:
            self._closing = True
        self._monitor_timer.stop()
        self._disconnect_locked()
        with self._state_lock:
            self._pid = None
            self._capture_enabled = False
            self._capture_acknowledged = False
            self._capture_config = {}
        self._set_state(PROBE_NOT_FOUND)
        self.disconnected.emit("client disconnect")

    # ------------------------------------------------------------------ internal helpers

    def _set_state(self, state: str) -> None:
        with self._state_lock:
            if self._state == state:
                return
            old = self._state
            self._state = state
            pid = self._pid
        self._emit_log(f"State {old} -> {state}", component="probe",
                       operation="state_transition", detail=f"pid={pid}")
        self.state_changed.emit(state)

    def _record_error(self, component: str, message: str) -> None:
        self._emit_log(message, component=component, operation="error", detail=message)
        self.error.emit(component, message)

    def _emit_log(self, message: str, *, component: str, pid: Optional[int] = None,
                  operation: str = "", detail: str = "") -> None:
        if pid is None:
            with self._state_lock:
                pid = self._pid
        self.log_message.emit({
            "timestamp": time.time(),
            "component": component,
            "pid": pid,
            "state": self.state(),
            "connection": "connected" if self.connected() else "disconnected",
            "operation": operation,
            "detail": detail,
            "message": message,
        })
