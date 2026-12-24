"""Core Windows named-pipe client for locano_probe (protocol v1).

See ``ipc_client.py`` for the public entry point and ProbeManager wrapper.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import logging
import os
import struct
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

try:  # package import (native.python.ipc_client) and flat import both work
    from .locano_ipc_protocol import (
        PIPE_NAME, PROTOCOL_VERSION, MAGIC, IPC_HEADER_FORMAT, IPC_HEADER_SIZE,
        MSG_HELLO, MSG_HELLO_ACK, MSG_TENSOR_EVENT, MSG_CAPTURE_CONFIG,
        MSG_CAPTURE_STATUS, MSG_SHUTDOWN, MSG_HEARTBEAT, MSG_DIAGNOSTICS,
        MAX_PAYLOAD_SIZE, MAX_CAPTURE_BYTES, MAX_PENDING_EVENTS,
        MAX_TENSORS_PER_SECOND, MAX_NAME_FILTER_BYTES, MAX_OP_FILTER_BYTES,
        ProbeIPCError, ProbeProtocolError, ProbeConfigurationError,
        ProbeConnectionError, IpcHeader, ProbeHello, ProbeCaptureStatus,
        ProbeDiagnostics, LocanoTensorEvent, parse_server_header,
        validate_capture_config,
    )
except ImportError:  # pragma: no cover - direct import from native/python
    from locano_ipc_protocol import (  # type: ignore
        PIPE_NAME, PROTOCOL_VERSION, MAGIC, IPC_HEADER_FORMAT, IPC_HEADER_SIZE,
        MSG_HELLO, MSG_HELLO_ACK, MSG_TENSOR_EVENT, MSG_CAPTURE_CONFIG,
        MSG_CAPTURE_STATUS, MSG_SHUTDOWN, MSG_HEARTBEAT, MSG_DIAGNOSTICS,
        MAX_PAYLOAD_SIZE, MAX_CAPTURE_BYTES, MAX_PENDING_EVENTS,
        MAX_TENSORS_PER_SECOND, MAX_NAME_FILTER_BYTES, MAX_OP_FILTER_BYTES,
        ProbeIPCError, ProbeProtocolError, ProbeConfigurationError,
        ProbeConnectionError, IpcHeader, ProbeHello, ProbeCaptureStatus,
        ProbeDiagnostics, LocanoTensorEvent, parse_server_header,
        validate_capture_config,
    )

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_EXISTING = 3
FILE_FLAG_OVERLAPPED = 0x40000000
INFINITE = 0xFFFFFFFF
WAIT_OBJECT_0 = 0
WAIT_FAILED = 0xFFFFFFFF

ERROR_FILE_NOT_FOUND = 2
ERROR_ACCESS_DENIED = 5
ERROR_INVALID_HANDLE = 6
ERROR_INVALID_DATA = 13
ERROR_BAD_LENGTH = 24
ERROR_GEN_FAILURE = 31
ERROR_BROKEN_PIPE = 109
ERROR_SEM_TIMEOUT = 121
ERROR_PIPE_BUSY = 231
ERROR_NO_DATA = 232
ERROR_PIPE_NOT_CONNECTED = 233
ERROR_IO_PENDING = 997
ERROR_OPERATION_ABORTED = 995
ERROR_NOT_FOUND = 1168
ERROR_TIMEOUT = 1460
ERROR_NOT_CONNECTED = 2250

INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", wt.DWORD),
        ("OffsetHigh", wt.DWORD),
        ("hEvent", wt.HANDLE),
    ]


def format_win32_error(code: int) -> str:
    if not code:
        return "The operation completed successfully."
    try:
        exc = ctypes.WinError(int(code))
        text = getattr(exc, "strerror", None) or str(exc)
        return str(text).strip()
    except Exception:
        return f"Win32 error {code}"


@dataclass
class ConnectionResult:
    success: bool
    pipe_name: str
    handshake_completed: bool = False
    hello: Optional[ProbeHello] = None
    win32_error: int = 0
    error_message: str = ""
    elapsed_ms: float = 0.0
    already_connected: bool = False

    def __bool__(self) -> bool:
        return self.success

    @property
    def ok(self) -> bool:
        return self.success


@dataclass
class OperationResult:
    success: bool
    message: str = ""
    win32_error: int = 0
    error_message: str = ""
    status: Optional[ProbeCaptureStatus] = None
    diagnostics: Optional[ProbeDiagnostics] = None

    def __bool__(self) -> bool:
        return self.success

    @property
    def ok(self) -> bool:
        return self.success


@dataclass
class ClientStatus:
    connected: bool
    handshake_completed: bool
    reader_alive: bool
    pipe_name: str
    hello: Optional[ProbeHello]
    last_capture_status: Optional[ProbeCaptureStatus]
    last_diagnostics: Optional[ProbeDiagnostics]
    last_error_code: int
    last_error_message: str
    last_disconnect_reason: str
    connections_attempted: int
    connections_succeeded: int
    handshakes_completed: int
    handshake_failures: int
    disconnects: int
    messages_sent: int
    messages_received: int
    bytes_sent: int
    bytes_received: int
    events_received: int
    callback_errors: int
    malformed_events: int
    protocol_errors: int
    read_errors: int
    write_errors: int

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["hello"] = asdict(self.hello) if self.hello else None
        result["last_capture_status"] = (
            asdict(self.last_capture_status) if self.last_capture_status else None
        )
        result["last_diagnostics"] = (
            self.last_diagnostics.to_dict() if self.last_diagnostics else None
        )
        return result


class _Connection:
    def __init__(self, handle: int, stop_handle: int, read_event: int,
                 write_event: int, generation: int) -> None:
        self.handle: int = handle
        self.stop_handle: int = stop_handle
        self.read_event: int = read_event
        self.write_event: int = write_event
        self.generation = generation
        self.stop_event = threading.Event()
        self.handshake_event = threading.Event()
        self.write_lock = threading.Lock()
        self.io_cond = threading.Condition()
        self.io_users = 0
        self.close_pending = False
        self.resources_closed = False
        self.close_error = 0
        self.hello_received = False
        self.hello: Optional[ProbeHello] = None
        self.handshake_completed = False
        self.established = False
        self.handshake_counted = False
        self.handshake_error: tuple[int, str] = (0, "")
        self.reader_thread: Optional[threading.Thread] = None
        self.disconnect_counted = False


class ProbeIPCClient:
    """Thread-safe client for the locano_probe named-pipe server."""

    def __init__(self, pipe_name: str = PIPE_NAME, timeout_ms: int = 5000) -> None:
        if not isinstance(pipe_name, str) or not pipe_name:
            raise ValueError("pipe_name must be a non-empty string")
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms < 0:
            raise ValueError("timeout_ms must be a non-negative integer")
        if not IS_WINDOWS:
            raise ProbeIPCError("ProbeIPCClient requires Windows")

        self.pipe_name = pipe_name
        self.timeout_ms = timeout_ms
        self._state_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._reply_cond = threading.Condition()
        self._connect_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._callback_lock = threading.Lock()
        self._callback: Optional[Callable[[LocanoTensorEvent], None]] = None
        self._connection: Optional[_Connection] = None
        self._last_connection: Optional[_Connection] = None
        self._generation = 0
        self._last_capture_status: Optional[ProbeCaptureStatus] = None
        self._last_diagnostics: Optional[ProbeDiagnostics] = None
        self._capture_status_seq = 0
        self._diagnostics_seq = 0
        self._heartbeat_seq = 0
        self._last_disconnect_reason = ""
        self._stats: dict[str, int] = {
            "connections_attempted": 0,
            "connections_succeeded": 0,
            "handshakes_completed": 0,
            "handshake_failures": 0,
            "disconnects": 0,
            "messages_sent": 0,
            "messages_received": 0,
            "bytes_sent": 0,
            "bytes_received": 0,
            "events_received": 0,
            "callback_errors": 0,
            "malformed_events": 0,
            "protocol_errors": 0,
            "read_errors": 0,
            "write_errors": 0,
            "last_error_code": 0,
            "events_received_by_python": 0,
        }
        self._last_error_message = ""
        self._load_win32()

    # ------------------------------------------------------------------
    # Win32 bindings (use_last_error=True so errors are never stale)
    # ------------------------------------------------------------------

    def _load_win32(self) -> None:
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._CreateFileW = self._k32.CreateFileW
        self._CreateFileW.restype = wt.HANDLE
        self._CreateFileW.argtypes = [
            wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE,
        ]
        self._WaitNamedPipeW = self._k32.WaitNamedPipeW
        self._WaitNamedPipeW.restype = wt.BOOL
        self._WaitNamedPipeW.argtypes = [wt.LPCWSTR, wt.DWORD]
        self._CreateEventW = self._k32.CreateEventW
        self._CreateEventW.restype = wt.HANDLE
        self._CreateEventW.argtypes = [wt.LPVOID, wt.BOOL, wt.BOOL, wt.LPCWSTR]
        self._SetEvent = self._k32.SetEvent
        self._SetEvent.restype = wt.BOOL
        self._SetEvent.argtypes = [wt.HANDLE]
        self._ResetEvent = self._k32.ResetEvent
        self._ResetEvent.restype = wt.BOOL
        self._ResetEvent.argtypes = [wt.HANDLE]
        self._CloseHandle = self._k32.CloseHandle
        self._CloseHandle.restype = wt.BOOL
        self._CloseHandle.argtypes = [wt.HANDLE]
        self._ReadFile = self._k32.ReadFile
        self._ReadFile.restype = wt.BOOL
        self._ReadFile.argtypes = [
            wt.HANDLE, wt.LPVOID, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.POINTER(OVERLAPPED),
        ]
        self._WriteFile = self._k32.WriteFile
        self._WriteFile.restype = wt.BOOL
        self._WriteFile.argtypes = [
            wt.HANDLE, wt.LPCVOID, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.POINTER(OVERLAPPED),
        ]
        self._GetOverlappedResult = self._k32.GetOverlappedResult
        self._GetOverlappedResult.restype = wt.BOOL
        self._GetOverlappedResult.argtypes = [
            wt.HANDLE, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(wt.DWORD), wt.BOOL,
        ]
        self._CancelIoEx = self._k32.CancelIoEx
        self._CancelIoEx.restype = wt.BOOL
        self._CancelIoEx.argtypes = [wt.HANDLE, ctypes.POINTER(OVERLAPPED)]
        self._WaitForMultipleObjects = self._k32.WaitForMultipleObjects
        self._WaitForMultipleObjects.restype = wt.DWORD
        self._WaitForMultipleObjects.argtypes = [
            wt.DWORD, ctypes.POINTER(wt.HANDLE), wt.BOOL, wt.DWORD,
        ]

    # ------------------------------------------------------------------
    # Stats/helpers
    # ------------------------------------------------------------------

    def _inc_stats(self, **increments: int) -> None:
        with self._stats_lock:
            for key, value in increments.items():
                self._stats[key] = self._stats.get(key, 0) + value

    def _record_error(self, code: int, message: str) -> None:
        with self._stats_lock:
            self._stats["last_error_code"] = int(code)
            self._last_error_message = message

    def _connection_snapshot(self) -> tuple[Optional[_Connection], bool, bool, Optional[ProbeHello]]:
        with self._state_lock:
            conn = self._connection
            if conn is None:
                return None, False, False, None
            alive = bool(conn.reader_thread and conn.reader_thread.is_alive())
            return conn, (conn.handshake_completed and not conn.stop_event.is_set()), alive, conn.hello

    def _is_current(self, conn: _Connection) -> bool:
        with self._state_lock:
            return self._connection is conn and not conn.stop_event.is_set()

    def _count_handshake_success(self, conn: _Connection) -> None:
        """Count a successful handshake exactly once per connection."""
        with self._state_lock:
            if conn.handshake_counted:
                return
            conn.handshake_counted = True
        self._inc_stats(connections_succeeded=1, handshakes_completed=1)

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    @property
    def connected(self) -> bool:
        _, connected, _, _ = self._connection_snapshot()
        return connected

    @property
    def handshake_completed(self) -> bool:
        return self.connected

    @property
    def reader_alive(self) -> bool:
        _, _, alive, _ = self._connection_snapshot()
        return alive

    @property
    def hello(self) -> Optional[ProbeHello]:
        with self._state_lock:
            return self._connection.hello if self._connection else None

    def open_pipe(self, timeout_ms: Optional[int] = None) -> ConnectionResult:
        """Open the named pipe and start the IPC reader thread.

        Returns when the pipe handle is opened and the reader thread is running.
        Does NOT wait for the Hello/HelloAck handshake. Use
        :meth:`wait_for_handshake` to complete the handshake.

        The returned :class:`ConnectionResult` has ``handshake_completed=False``
        because the handshake has not yet occurred at this stage.
        """
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0:
            raise ValueError("timeout_ms must be a non-negative integer")

        with self._connect_lock:
            t0 = time.perf_counter()
            deadline = t0 + (timeout / 1000.0)

            with self._state_lock:
                existing = self._connection
                existing_ready = bool(
                    existing is not None
                    and existing.handshake_completed
                    and not existing.stop_event.is_set()
                )
                existing_hello = existing.hello if existing_ready else None
            if existing_ready:
                return ConnectionResult(
                    success=True, pipe_name=self.pipe_name,
                    handshake_completed=True, hello=existing_hello,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    already_connected=True,
                )
            if existing is not None and not existing.stop_event.is_set():
                # Another caller just opened this pipe and its Hello/HelloAck
                # handshake is still in flight. Wait for it instead of tearing
                # it down (which would break concurrent connect() callers).
                remaining_s = max(0.0, deadline - time.monotonic())
                existing.handshake_event.wait(remaining_s)
                with self._state_lock:
                    ok = bool(
                        self._connection is existing
                        and existing.handshake_completed
                        and not existing.stop_event.is_set()
                    )
                    hello = existing.hello if ok else None
                    still_handshaking = bool(
                        self._connection is existing
                        and not existing.handshake_event.is_set()
                    )
                if ok:
                    return ConnectionResult(
                        success=True, pipe_name=self.pipe_name,
                        handshake_completed=True, hello=hello,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        already_connected=True,
                    )
                if still_handshaking:
                    msg = "timed out waiting for in-flight Hello/HelloAck handshake"
                    self._record_error(ERROR_TIMEOUT, msg)
                    return ConnectionResult(
                        False, self.pipe_name, False, None, ERROR_TIMEOUT, msg,
                        (time.perf_counter() - t0) * 1000.0,
                    )
            if existing is not None:
                self.disconnect(graceful=False)

            self._inc_stats(connections_attempted=1)
            handle: Optional[int] = None
            open_error = 0
            try:
                while True:
                    raw = self._CreateFileW(
                        self.pipe_name,
                        GENERIC_READ | GENERIC_WRITE,
                        0, None, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, None,
                    )
                    err = ctypes.get_last_error() if raw in (None, INVALID_HANDLE_VALUE) else 0
                    if raw not in (None, INVALID_HANDLE_VALUE):
                        handle = int(raw)
                        break
                    open_error = err or ERROR_GEN_FAILURE
                    if open_error == ERROR_PIPE_BUSY:
                        remaining_ms = int((deadline - time.monotonic()) * 1000)
                        if remaining_ms <= 0:
                            msg = f"timed out waiting for busy pipe {self.pipe_name}"
                            self._record_error(open_error, msg)
                            return ConnectionResult(
                                False, self.pipe_name, False, None, open_error, msg,
                                (time.perf_counter() - t0) * 1000.0,
                            )
                        if not self._WaitNamedPipeW(self.pipe_name, remaining_ms):
                            werr = ctypes.get_last_error() or ERROR_SEM_TIMEOUT
                            if werr in (ERROR_SEM_TIMEOUT, ERROR_TIMEOUT):
                                werr = ERROR_TIMEOUT
                                msg = f"timed out waiting for pipe {self.pipe_name}"
                            else:
                                msg = (
                                    f"WaitNamedPipeW failed ({werr}: "
                                    f"{format_win32_error(werr)})"
                                )
                            self._record_error(werr, msg)
                            return ConnectionResult(
                                False, self.pipe_name, False, None, werr, msg,
                                (time.perf_counter() - t0) * 1000.0,
                            )
                        continue
                    if open_error == ERROR_FILE_NOT_FOUND:
                        msg = (
                            f"probe pipe {self.pipe_name} not found "
                            "(is locano_probe.dll initialized in the target process?)"
                        )
                    elif open_error == ERROR_ACCESS_DENIED:
                        msg = f"access denied opening probe pipe {self.pipe_name}"
                    else:
                        msg = (
                            f"CreateFileW failed ({open_error}: "
                            f"{format_win32_error(open_error)})"
                        )
                    self._record_error(open_error, msg)
                    return ConnectionResult(
                        False, self.pipe_name, False, None, open_error, msg,
                        (time.perf_counter() - t0) * 1000.0,
                    )
            except Exception as exc:  # never leak ctypes call failures
                msg = f"unexpected error opening probe pipe: {exc}"
                self._record_error(ERROR_GEN_FAILURE, msg)
                return ConnectionResult(
                    False, self.pipe_name, False, None, ERROR_GEN_FAILURE, msg,
                    (time.perf_counter() - t0) * 1000.0,
                )

            stop_handle = self._CreateEventW(None, True, False, None)
            if stop_handle in (None, INVALID_HANDLE_VALUE):
                stop_err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                self._CloseHandle(handle)
                msg = f"CreateEventW(stop) failed ({stop_err}: {format_win32_error(stop_err)})"
                self._record_error(stop_err, msg)
                return ConnectionResult(
                    False, self.pipe_name, False, None, stop_err, msg,
                    (time.perf_counter() - t0) * 1000.0,
                )
            read_handle = self._CreateEventW(None, True, False, None)
            if read_handle in (None, INVALID_HANDLE_VALUE):
                stop_err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                self._CloseHandle(stop_handle)
                self._CloseHandle(handle)
                msg = f"CreateEventW(read) failed ({stop_err}: {format_win32_error(stop_err)})"
                self._record_error(stop_err, msg)
                return ConnectionResult(
                    False, self.pipe_name, False, None, stop_err, msg,
                    (time.perf_counter() - t0) * 1000.0,
                )
            write_handle = self._CreateEventW(None, True, False, None)
            if write_handle in (None, INVALID_HANDLE_VALUE):
                stop_err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                self._CloseHandle(read_handle)
                self._CloseHandle(stop_handle)
                self._CloseHandle(handle)
                msg = f"CreateEventW(write) failed ({stop_err}: {format_win32_error(stop_err)})"
                self._record_error(stop_err, msg)
                return ConnectionResult(
                    False, self.pipe_name, False, None, stop_err, msg,
                    (time.perf_counter() - t0) * 1000.0,
                )
            handle = int(handle)
            stop_handle = int(stop_handle)
            read_handle = int(read_handle)
            write_handle = int(write_handle)

            with self._state_lock:
                self._generation += 1
                conn = _Connection(handle, stop_handle, read_handle, write_handle,
                                   self._generation)
                conn.reader_thread = threading.Thread(
                    target=self._reader_loop, args=(conn,),
                    name=f"locano-ipc-reader-{conn.generation}", daemon=True,
                )
                self._connection = conn
                self._last_connection = None
            try:
                conn.reader_thread.start()
            except Exception as exc:
                with self._state_lock:
                    if self._connection is conn:
                        self._connection = None
                self._request_close_resources(conn)
                msg = f"failed to start IPC reader thread: {exc}"
                self._record_error(ERROR_GEN_FAILURE, msg)
                return ConnectionResult(
                    False, self.pipe_name, False, None, ERROR_GEN_FAILURE, msg,
                    (time.perf_counter() - t0) * 1000.0,
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log.info(
                "Named pipe opened pipe=%s pid=%s",
                self.pipe_name, os.getpid(),
            )
            # Pipe is open but handshake has not completed yet.
            return ConnectionResult(
                True, self.pipe_name, False, None, 0, "",
                elapsed_ms,
                already_connected=False,
            )

    def wait_for_handshake(
        self, timeout_ms: Optional[int] = None, *, fresh_connection: bool = False,
    ) -> ConnectionResult:
        """Wait for the Hello/HelloAck handshake to complete.

        Must be called after :meth:`open_pipe` succeeded. Blocks until the
        reader thread receives MSG_HELLO and sends MSG_HELLO_ACK, or until the
        timeout expires.

        On success, the returned :class:`ConnectionResult` has
        ``handshake_completed=True`` and includes the parsed ``hello``.
        On failure, the connection is closed and the result carries the error.
        """
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0:
            raise ValueError("timeout_ms must be a non-negative integer")

        t0 = time.perf_counter()
        deadline = t0 + (timeout / 1000.0)

        with self._state_lock:
            conn = self._connection
            if conn is None:
                # The reader may have already exited (for example on a
                # protocol error) before wait_for_handshake was entered.
                last = self._last_connection
                if last is not None and last.handshake_error[0]:
                    herr = last.handshake_error
                    self._last_connection = None
                    self._inc_stats(handshake_failures=1)
                    self._record_error(herr[0], herr[1])
                    return ConnectionResult(
                        False, self.pipe_name, False, None, herr[0], herr[1],
                        (time.perf_counter() - t0) * 1000.0,
                    )
                msg = "no open pipe connection; call open_pipe() first"
                self._record_error(ERROR_NOT_CONNECTED, msg)
                return ConnectionResult(
                    False, self.pipe_name, False, None, ERROR_NOT_CONNECTED, msg,
                    0.0,
                )
            already_handshaken = bool(conn.handshake_completed and not conn.stop_event.is_set())
            hello = conn.hello if already_handshaken else None
        if already_handshaken:
            self._count_handshake_success(conn)
            return ConnectionResult(
                True, self.pipe_name, True, hello, 0, "",
                (time.perf_counter() - t0) * 1000.0,
                already_connected=not fresh_connection,
            )

        remaining = max(0.0, deadline - time.monotonic())
        got_event = conn.handshake_event.wait(remaining)
        with self._state_lock:
            success = (
                self._connection is conn and conn.handshake_completed
                and not conn.stop_event.is_set()
            )
            hello = conn.hello
            herr = conn.handshake_error

        if success:
            self._count_handshake_success(conn)
            log.info(
                "IPC handshake completed pipe=%s pid=%s probe=%s commit=%s",
                self.pipe_name, hello.pid if hello else "?",
                hello.probe_version if hello else "?",
                hello.source_commit if hello else "?",
            )
            return ConnectionResult(
                True, self.pipe_name, True, hello, 0, "",
                (time.perf_counter() - t0) * 1000.0,
            )

        self._inc_stats(handshake_failures=1)
        if not got_event:
            err = ERROR_TIMEOUT
            msg = "timed out waiting for Hello/HelloAck handshake"
        elif herr and herr[0]:
            err, msg = herr[0], herr[1] or format_win32_error(herr[0])
        else:
            err = ERROR_BROKEN_PIPE
            msg = "connection closed during handshake"
        self._record_error(err, msg)
        log.warning("IPC handshake failed (%s: %s)", err, msg)
        self.disconnect(graceful=False)
        return ConnectionResult(
            False, self.pipe_name, False, hello, err, msg,
            (time.perf_counter() - t0) * 1000.0,
        )

    def connect(self, timeout_ms: Optional[int] = None) -> ConnectionResult:
        """Open the pipe and complete the Hello/HelloAck handshake.

        Convenience wrapper around :meth:`open_pipe` followed by
        :meth:`wait_for_handshake`. The timeout is split proportionally
        between the two phases.
        """
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0:
            raise ValueError("timeout_ms must be a non-negative integer")

        # Split the timeout: 70% for pipe open, 30% for handshake.
        pipe_timeout = max(100, int(timeout * 0.70))
        handshake_timeout = max(100, timeout - pipe_timeout)

        pipe_result = self.open_pipe(timeout_ms=pipe_timeout)
        if not pipe_result.success or pipe_result.already_connected:
            return pipe_result

        handshake_result = self.wait_for_handshake(
            timeout_ms=handshake_timeout, fresh_connection=True
        )
        return handshake_result

    def disconnect(self, graceful: bool = True, timeout_ms: Optional[int] = None) -> OperationResult:
        """Close the current connection, cancel pending I/O, join reader and cleanup."""
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0:
            raise ValueError("timeout_ms must be a non-negative integer")

        with self._state_lock:
            conn = self._connection
            if conn is None:
                return OperationResult(True, "already disconnected")
            had_handshake = conn.handshake_completed and not conn.stop_event.is_set()
            self._connection = None

        graceful_note = ""
        if graceful and had_handshake:
            send_timeout = min(timeout, 1000) if timeout else 1000
            ok, werr, wmsg = self._send_on_connection(
                conn, MSG_SHUTDOWN, b"", timeout_ms=send_timeout
            )
            if not ok:
                graceful_note = f"; graceful Shutdown send failed ({werr}: {wmsg})"

        conn.stop_event.set()
        try:
            self._SetEvent(conn.stop_handle)
        except Exception:
            pass
        with self._state_lock:
            if not conn.handshake_event.is_set():
                if conn.handshake_error[0] == 0:
                    conn.handshake_error = (
                        ERROR_OPERATION_ABORTED, "disconnect called during handshake"
                    )
                conn.handshake_event.set()
        with self._reply_cond:
            self._reply_cond.notify_all()

        reader = conn.reader_thread
        current = threading.current_thread()
        alive = bool(reader and reader.is_alive())
        if reader is not None and reader is not current and alive:
            join_s = max(0.1, min(2.0, timeout / 1000.0))
            reader.join(join_s)
            alive = reader.is_alive()

        self._request_close_resources(conn)
        if alive and reader is not current:
            msg = "reader thread did not terminate after cancellation"
            self._record_error(ERROR_TIMEOUT, msg)
            return OperationResult(False, msg, ERROR_TIMEOUT, msg)
        close_err = conn.close_error
        if close_err:
            msg = f"CloseHandle failed ({close_err}: {format_win32_error(close_err)})"
            self._record_error(close_err, msg)
            return OperationResult(False, "disconnected with close error" + graceful_note,
                                   close_err, msg)

        with self._stats_lock:
            self._last_disconnect_reason = graceful_note or "normal disconnect"
        return OperationResult(True, "disconnected" + graceful_note)

    def shutdown(self) -> OperationResult:
        """Gracefully send Shutdown (closes connection only) and disconnect."""
        return self.disconnect(graceful=True)

    def close(self) -> OperationResult:
        return self.disconnect(graceful=True)

    # ------------------------------------------------------------------
    # Message send / receive
    # ------------------------------------------------------------------

    def _acquire_io(self, conn: _Connection) -> bool:
        with conn.io_cond:
            if conn.resources_closed or conn.stop_event.is_set():
                return False
            conn.io_users += 1
            return True

    def _release_io(self, conn: _Connection) -> None:
        close_now = False
        with conn.io_cond:
            conn.io_users -= 1
            if conn.io_users == 0 and conn.close_pending and not conn.resources_closed:
                conn.resources_closed = True
                close_now = True
            conn.io_cond.notify_all()
        if close_now:
            self._close_resources_now(conn)

    def _request_close_resources(self, conn: _Connection) -> None:
        close_now = False
        with conn.io_cond:
            conn.close_pending = True
            if conn.io_users == 0 and not conn.resources_closed:
                conn.resources_closed = True
                close_now = True
            conn.io_cond.notify_all()
        if close_now:
            self._close_resources_now(conn)

    def _close_resources_now(self, conn: _Connection) -> None:
        # Only one path can reach here because resources_closed transitions
        # False -> True under conn.io_cond.
        for attr in ("handle", "stop_handle", "read_event", "write_event"):
            value = getattr(conn, attr, None)
            if not value:
                continue
            setattr(conn, attr, 0)
            try:
                if not self._CloseHandle(value) and not conn.close_error:
                    conn.close_error = ctypes.get_last_error() or ERROR_GEN_FAILURE
            except Exception:
                if not conn.close_error:
                    conn.close_error = ERROR_GEN_FAILURE

    def _cancel_overlapped(self, handle: int, ov: OVERLAPPED) -> None:
        try:
            if not self._CancelIoEx(handle, ctypes.byref(ov)):
                err = ctypes.get_last_error()
                if err not in (ERROR_NOT_FOUND, ERROR_INVALID_HANDLE):
                    log.debug("CancelIoEx returned %s", err)
        except Exception:
            pass
        done = wt.DWORD(0)
        try:
            self._GetOverlappedResult(
                handle, ctypes.byref(ov), ctypes.byref(done), True
            )
        except Exception:
            pass

    def _send_on_connection(
        self, conn: _Connection, msg_type: int, payload: bytes,
        timeout_ms: Optional[int] = None,
    ) -> tuple[bool, int, str]:
        if len(payload) > MAX_PAYLOAD_SIZE:
            return False, ERROR_BAD_LENGTH, "payload exceeds protocol maximum"
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0:
            raise ValueError("timeout_ms must be a non-negative integer")
        try:
            header = struct.pack(
                IPC_HEADER_FORMAT, MAGIC, PROTOCOL_VERSION, msg_type, len(payload)
            )
            data = header + payload
            with conn.write_lock:
                if not self._acquire_io(conn):
                    err = (ERROR_OPERATION_ABORTED if conn.stop_event.is_set()
                           else ERROR_INVALID_HANDLE)
                    msg = "connection is closing or closed"
                    return False, err, msg
                try:
                    handle = conn.handle
                    offset = 0
                    while offset < len(data):
                        chunk = data[offset:]
                        buf = ctypes.create_string_buffer(chunk)
                        ov = OVERLAPPED()
                        ov.hEvent = conn.write_event
                        self._ResetEvent(conn.write_event)
                        written = wt.DWORD(0)
                        ok = self._WriteFile(
                            handle, buf, len(chunk),
                            ctypes.byref(written), ctypes.byref(ov),
                        )
                        if not ok:
                            err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                            if err != ERROR_IO_PENDING:
                                self._inc_stats(write_errors=1)
                                msg = (
                                    f"WriteFile failed ({err}: "
                                    f"{format_win32_error(err)}, type={msg_type})"
                                )
                                self._record_error(err, msg)
                                return False, err, msg
                            waits = (wt.HANDLE * 2)(conn.stop_handle, conn.write_event)
                            w = self._WaitForMultipleObjects(
                                2, waits, False, timeout
                            )
                            if w == WAIT_OBJECT_0:
                                self._cancel_overlapped(handle, ov)
                                self._inc_stats(write_errors=1)
                                msg = "connection closed while writing"
                                self._record_error(ERROR_OPERATION_ABORTED, msg)
                                return False, ERROR_OPERATION_ABORTED, msg
                            if w == WAIT_OBJECT_0 + 1:
                                if not self._GetOverlappedResult(
                                    handle, ctypes.byref(ov),
                                    ctypes.byref(written), False,
                                ):
                                    err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                                    self._inc_stats(write_errors=1)
                                    msg = (
                                        f"WriteFile completion failed ({err}: "
                                        f"{format_win32_error(err)}, type={msg_type})"
                                    )
                                    self._record_error(err, msg)
                                    return False, err, msg
                            elif w == 0xFFFFFFFF:
                                err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                                self._cancel_overlapped(handle, ov)
                                self._inc_stats(write_errors=1)
                                msg = f"WaitForMultipleObjects failed ({err})"
                                self._record_error(err, msg)
                                return False, err, msg
                            else:
                                self._cancel_overlapped(handle, ov)
                                self._inc_stats(write_errors=1)
                                msg = f"timed out writing IPC message type={msg_type}"
                                self._record_error(ERROR_TIMEOUT, msg)
                                return False, ERROR_TIMEOUT, msg
                        if written.value == 0 or written.value > len(chunk):
                            err = (ERROR_NO_DATA if written.value == 0
                                   else ERROR_INVALID_DATA)
                            self._inc_stats(write_errors=1)
                            msg = f"WriteFile wrote {written.value} of {len(chunk)} bytes"
                            self._record_error(err, msg)
                            return False, err, msg
                        offset += written.value
                finally:
                    self._release_io(conn)
            self._inc_stats(messages_sent=1, bytes_sent=len(data))
            return True, 0, ""
        except Exception as exc:
            self._inc_stats(write_errors=1)
            msg = f"exception sending IPC message type {msg_type}: {exc}"
            self._record_error(ERROR_GEN_FAILURE, msg)
            return False, ERROR_GEN_FAILURE, msg

    def _read_exact(self, conn: _Connection, size: int) -> tuple[Optional[bytes], int]:
        if size < 0 or size > MAX_PAYLOAD_SIZE:
            return None, ERROR_BAD_LENGTH
        if not self._acquire_io(conn):
            return None, (ERROR_OPERATION_ABORTED if conn.stop_event.is_set()
                          else ERROR_INVALID_HANDLE)
        try:
            handle = conn.handle
            buf_out = bytearray()
            while len(buf_out) < size:
                if conn.stop_event.is_set():
                    return None, ERROR_OPERATION_ABORTED
                remaining = size - len(buf_out)
                buf = ctypes.create_string_buffer(remaining)
                ov = OVERLAPPED()
                ov.hEvent = conn.read_event
                self._ResetEvent(conn.read_event)
                got = wt.DWORD(0)
                ok = self._ReadFile(
                    handle, buf, remaining, ctypes.byref(got), ctypes.byref(ov)
                )
                if not ok:
                    err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                    if err != ERROR_IO_PENDING:
                        if conn.stop_event.is_set() and err in (
                            ERROR_INVALID_HANDLE, ERROR_OPERATION_ABORTED
                        ):
                            return None, ERROR_OPERATION_ABORTED
                        return None, err
                    waits = (wt.HANDLE * 2)(conn.stop_handle, conn.read_event)
                    w = self._WaitForMultipleObjects(2, waits, False, INFINITE)
                    if w == WAIT_OBJECT_0:
                        self._cancel_overlapped(handle, ov)
                        return None, ERROR_OPERATION_ABORTED
                    if w != WAIT_OBJECT_0 + 1:
                        err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                        self._cancel_overlapped(handle, ov)
                        return None, err
                    if not self._GetOverlappedResult(
                        handle, ctypes.byref(ov), ctypes.byref(got), False
                    ):
                        err = ctypes.get_last_error() or ERROR_GEN_FAILURE
                        if conn.stop_event.is_set() and err in (
                            ERROR_OPERATION_ABORTED, ERROR_BROKEN_PIPE,
                            ERROR_PIPE_NOT_CONNECTED, ERROR_INVALID_HANDLE,
                        ):
                            return None, ERROR_OPERATION_ABORTED
                        return None, err
                if got.value == 0:
                    return None, (ERROR_OPERATION_ABORTED if conn.stop_event.is_set()
                                  else ERROR_BROKEN_PIPE)
                if got.value > remaining:
                    return None, ERROR_INVALID_DATA
                buf_out += buf.raw[:got.value]
                self._inc_stats(bytes_received=got.value)
            return bytes(buf_out), 0
        finally:
            self._release_io(conn)

    def _reader_loop(self, conn: _Connection) -> None:
        reason = "connection closed"
        last_err = ERROR_BROKEN_PIPE
        try:
            while not conn.stop_event.is_set():
                hdr_bytes, err = self._read_exact(conn, IPC_HEADER_SIZE)
                if hdr_bytes is None:
                    last_err = err or ERROR_BROKEN_PIPE
                    if conn.stop_event.is_set():
                        reason = "client disconnect"
                        last_err = ERROR_OPERATION_ABORTED
                    else:
                        self._inc_stats(read_errors=1)
                        reason = f"read failed ({last_err}: {format_win32_error(last_err)})"
                        self._record_error(last_err, reason)
                    break
                try:
                    header = parse_server_header(hdr_bytes)
                except ProbeProtocolError as exc:
                    self._inc_stats(protocol_errors=1)
                    last_err = ERROR_INVALID_DATA
                    reason = f"protocol error: {exc}"
                    self._record_error(last_err, reason)
                    log.warning("locano_probe protocol error: %s", exc)
                    break

                payload = b""
                if header.payload_size:
                    payload_bytes, perr = self._read_exact(conn, header.payload_size)
                    if payload_bytes is None:
                        last_err = perr or ERROR_BROKEN_PIPE
                        if conn.stop_event.is_set():
                            reason = "client disconnect"
                            last_err = ERROR_OPERATION_ABORTED
                        else:
                            self._inc_stats(read_errors=1)
                            reason = f"read failed ({last_err}: {format_win32_error(last_err)})"
                            self._record_error(last_err, reason)
                        break
                    payload = payload_bytes
                self._inc_stats(messages_received=1)

                try:
                    if header.msg_type == MSG_HELLO:
                        if conn.hello_received:
                            raise ProbeProtocolError("duplicate Hello message")
                        hello = ProbeHello.from_bytes(payload)
                        if hello.protocol_version != PROTOCOL_VERSION:
                            raise ProbeProtocolError(
                                f"probe speaks protocol {hello.protocol_version}, "
                                f"client requires {PROTOCOL_VERSION}"
                            )
                        if PROTOCOL_VERSION < hello.min_client_version:
                            raise ProbeProtocolError(
                                f"probe requires client version >= {hello.min_client_version}"
                            )
                        ok, werr, wmsg = self._send_on_connection(conn, MSG_HELLO_ACK, b"")
                        if not ok:
                            with self._state_lock:
                                if not conn.handshake_event.is_set():
                                    conn.handshake_error = (werr, f"failed to send HelloAck: {wmsg}")
                                    conn.handshake_event.set()
                            last_err = werr
                            reason = f"HelloAck send failed ({werr}: {wmsg})"
                            break
                        with self._state_lock:
                            conn.hello_received = True
                            conn.hello = hello
                            conn.handshake_completed = True
                            conn.established = True
                            conn.handshake_event.set()
                        log.debug("locano_probe handshake completed with PID %s", hello.pid)
                    elif header.msg_type == MSG_TENSOR_EVENT:
                        if not conn.handshake_completed:
                            raise ProbeProtocolError("TensorEvent received before handshake")
                        try:
                            event = LocanoTensorEvent.from_bytes(payload)
                        except ProbeProtocolError as exc:
                            self._inc_stats(malformed_events=1)
                            self._record_error(ERROR_INVALID_DATA, f"malformed TensorEvent: {exc}")
                            log.warning("Dropping malformed TensorEvent: %s", exc)
                            continue
                        self._inc_stats(events_received=1)
                        events_received_by_python = 0
                        with self._callback_lock:
                            cb = self._callback
                        if cb is not None:
                            try:
                                cb(event)
                                events_received_by_python = 1
                            except Exception as exc:
                                self._inc_stats(callback_errors=1)
                                self._record_error(ERROR_GEN_FAILURE, f"callback raised {type(exc).__name__}: {exc}")
                                log.warning("Tensor event callback raised %s: %s", type(exc).__name__, exc)
                        if events_received_by_python:
                            self._inc_stats(events_received_by_python=events_received_by_python)
                    elif header.msg_type == MSG_CAPTURE_STATUS:
                        try:
                            status = ProbeCaptureStatus.from_bytes(payload)
                        except ProbeProtocolError as exc:
                            self._inc_stats(malformed_events=1)
                            self._record_error(ERROR_INVALID_DATA, f"malformed CaptureStatus: {exc}")
                            log.warning("Dropping malformed CaptureStatus: %s", exc)
                            continue
                        with self._reply_cond:
                            self._last_capture_status = status
                            self._capture_status_seq += 1
                            self._reply_cond.notify_all()
                    elif header.msg_type == MSG_DIAGNOSTICS:
                        try:
                            diagnostics = ProbeDiagnostics.from_bytes(payload)
                        except ProbeProtocolError as exc:
                            self._inc_stats(malformed_events=1)
                            self._record_error(ERROR_INVALID_DATA, f"malformed Diagnostics: {exc}")
                            log.warning("Dropping malformed Diagnostics: %s", exc)
                            continue
                        with self._reply_cond:
                            self._last_diagnostics = diagnostics
                            self._diagnostics_seq += 1
                            self._reply_cond.notify_all()
                    elif header.msg_type == MSG_HEARTBEAT:
                        with self._reply_cond:
                            self._heartbeat_seq += 1
                            self._reply_cond.notify_all()
                    elif header.msg_type == MSG_SHUTDOWN:
                        reason = "server requested connection close"
                        last_err = ERROR_OPERATION_ABORTED
                        break
                    else:  # parse_server_header already rejects unknown types
                        raise ProbeProtocolError(f"unexpected message type {header.msg_type}")
                except ProbeProtocolError as exc:
                    self._inc_stats(protocol_errors=1)
                    last_err = ERROR_INVALID_DATA
                    reason = f"protocol error: {exc}"
                    self._record_error(last_err, reason)
                    with self._state_lock:
                        if not conn.handshake_event.is_set():
                            conn.handshake_error = (last_err, reason)
                            conn.handshake_event.set()
                    log.warning("locano_probe protocol/handshake error: %s", exc)
                    break
        except Exception as exc:  # defensive: reader must never crash noisily
            last_err = ERROR_GEN_FAILURE
            reason = f"reader exception: {type(exc).__name__}: {exc}"
            self._record_error(last_err, reason)
            log.exception("Unexpected exception in IPC reader thread")
        finally:
            self._on_reader_exit(conn, reason, last_err)

    def _on_reader_exit(self, conn: _Connection, reason: str, err: int) -> None:
        self._request_close_resources(conn)
        with self._state_lock:
            if not conn.handshake_event.is_set():
                if conn.handshake_error[0] == 0:
                    conn.handshake_error = (err or ERROR_BROKEN_PIPE, reason)
                conn.handshake_event.set()
            if self._connection is conn:
                self._connection = None
                self._last_connection = conn
            count_disconnect = conn.established and not conn.disconnect_counted
            if count_disconnect:
                conn.disconnect_counted = True
        if count_disconnect:
            self._inc_stats(disconnects=1)
        with self._stats_lock:
            self._last_disconnect_reason = reason
        with self._reply_cond:
            self._reply_cond.notify_all()
        if count_disconnect and not conn.stop_event.is_set():
            log.info("locano_probe connection ended: %s", reason)

    # ------------------------------------------------------------------
    # Callback and request/response APIs
    # ------------------------------------------------------------------

    def set_callback(self, callback: Optional[Callable[[LocanoTensorEvent], None]]) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        with self._callback_lock:
            self._callback = callback

    def _wait_seq(self, conn: _Connection, read_seq: Callable[[], int], start_seq: int,
                  timeout_ms: int, description: str) -> tuple[bool, int, str]:
        deadline = time.monotonic() + timeout_ms / 1000.0
        with self._reply_cond:
            while read_seq() <= start_seq:
                if not self._is_current(conn):
                    return False, ERROR_BROKEN_PIPE, f"connection closed while waiting for {description}"
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, ERROR_TIMEOUT, f"timed out waiting for {description}"
                self._reply_cond.wait(remaining)
        return True, 0, ""

    def configure_capture(
        self,
        enabled: bool = True,
        max_tensors_per_second: int = 0,
        max_tensor_bytes: int = 4096,
        max_pending_events: int = 1000,
        name_filter: str = "",
        op_filter: str = "",
        capture_cpu: bool = True,
        capture_cuda: bool = True,
        timeout_ms: Optional[int] = None,
    ) -> OperationResult:
        """Validate and apply a capture configuration, waiting for CaptureStatus."""
        payload = validate_capture_config(
            enabled=enabled,
            max_tensors_per_second=max_tensors_per_second,
            max_tensor_bytes=max_tensor_bytes,
            max_pending_events=max_pending_events,
            name_filter=name_filter,
            op_filter=op_filter,
            capture_cpu=capture_cpu,
            capture_cuda=capture_cuda,
        )
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0:
            raise ValueError("timeout_ms must be a non-negative integer")

        with self._request_lock:
            conn, connected, _, _ = self._connection_snapshot()
            if conn is None or not connected:
                return OperationResult(False, "not connected", ERROR_NOT_CONNECTED,
                                       "not connected to locano_probe pipe")
            with self._reply_cond:
                start_seq = self._capture_status_seq
            ok, err, msg = self._send_on_connection(conn, MSG_CAPTURE_CONFIG, payload)
            if not ok:
                return OperationResult(False, f"failed to send CaptureConfig: {msg}", err, msg)
            ok, err, msg = self._wait_seq(
                conn, lambda: self._capture_status_seq, start_seq, timeout, "CaptureStatus"
            )
            if not ok:
                return OperationResult(False, msg, err, msg)
            with self._reply_cond:
                status = self._last_capture_status
            return OperationResult(True, "capture configuration applied", 0, "", status=status)

    def request_diagnostics(self, timeout_ms: Optional[int] = None) -> OperationResult:
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0:
            raise ValueError("timeout_ms must be a non-negative integer")
        with self._request_lock:
            conn, connected, _, _ = self._connection_snapshot()
            if conn is None or not connected:
                return OperationResult(False, "not connected", ERROR_NOT_CONNECTED,
                                       "not connected to locano_probe pipe")
            with self._reply_cond:
                start_seq = self._diagnostics_seq
            ok, err, msg = self._send_on_connection(conn, MSG_DIAGNOSTICS, b"")
            if not ok:
                return OperationResult(False, f"failed to send Diagnostics request: {msg}", err, msg)
            ok, err, msg = self._wait_seq(
                conn, lambda: self._diagnostics_seq, start_seq, timeout, "Diagnostics response"
            )
            if not ok:
                return OperationResult(False, msg, err, msg)
            with self._reply_cond:
                diagnostics = self._last_diagnostics
            return OperationResult(True, "diagnostics received", 0, "", diagnostics=diagnostics)

    def get_diagnostics(self, timeout_ms: Optional[int] = None) -> OperationResult:
        return self.request_diagnostics(timeout_ms=timeout_ms)

    def heartbeat(self, timeout_ms: Optional[int] = None) -> OperationResult:
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0:
            raise ValueError("timeout_ms must be a non-negative integer")
        with self._request_lock:
            conn, connected, _, _ = self._connection_snapshot()
            if conn is None or not connected:
                return OperationResult(False, "not connected", ERROR_NOT_CONNECTED,
                                       "not connected to locano_probe pipe")
            with self._reply_cond:
                start_seq = self._heartbeat_seq
            ok, err, msg = self._send_on_connection(conn, MSG_HEARTBEAT, b"")
            if not ok:
                return OperationResult(False, f"failed to send Heartbeat: {msg}", err, msg)
            ok, err, msg = self._wait_seq(
                conn, lambda: self._heartbeat_seq, start_seq, timeout, "Heartbeat reply"
            )
            if not ok:
                return OperationResult(False, msg, err, msg)
            return OperationResult(True, "heartbeat acknowledged")

    def get_last_capture_status(self) -> Optional[ProbeCaptureStatus]:
        with self._reply_cond:
            return self._last_capture_status

    def get_last_diagnostics(self) -> Optional[ProbeDiagnostics]:
        with self._reply_cond:
            return self._last_diagnostics

    def get_status(self) -> ClientStatus:
        with self._state_lock:
            conn = self._connection
            connected = bool(conn and conn.handshake_completed and not conn.stop_event.is_set())
            handshake = connected
            alive = bool(conn and conn.reader_thread and conn.reader_thread.is_alive())
            hello = conn.hello if conn else None
        with self._stats_lock:
            stats = dict(self._stats)
            last_error_message = self._last_error_message
            disconnect_reason = self._last_disconnect_reason
        with self._reply_cond:
            last_status = self._last_capture_status
            last_diag = self._last_diagnostics
        return ClientStatus(
            connected=connected,
            handshake_completed=handshake,
            reader_alive=alive,
            pipe_name=self.pipe_name,
            hello=hello,
            last_capture_status=last_status,
            last_diagnostics=last_diag,
            last_error_code=stats["last_error_code"],
            last_error_message=last_error_message,
            last_disconnect_reason=disconnect_reason,
            connections_attempted=stats["connections_attempted"],
            connections_succeeded=stats["connections_succeeded"],
            handshakes_completed=stats["handshakes_completed"],
            handshake_failures=stats["handshake_failures"],
            disconnects=stats["disconnects"],
            messages_sent=stats["messages_sent"],
            messages_received=stats["messages_received"],
            bytes_sent=stats["bytes_sent"],
            bytes_received=stats["bytes_received"],
            events_received=stats["events_received"],
            callback_errors=stats["callback_errors"],
            malformed_events=stats["malformed_events"],
            protocol_errors=stats["protocol_errors"],
            read_errors=stats["read_errors"],
            write_errors=stats["write_errors"],
        )

    @property
    def last_error(self) -> tuple[int, str]:
        with self._stats_lock:
            return self._stats["last_error_code"], self._last_error_message
