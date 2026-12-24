"""Tests for the hardened locano_probe Python IPC client.

These tests run against a real Win32 named-pipe server implemented with ctypes
in this file (unique pipe name per test), so overlapped I/O, cancellation,
handshake framing and reconnection are exercised for real.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import struct
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows named pipes required")

from native.python import locano_ipc_protocol as proto  # noqa: E402
from native.python import ipc_client_core as core  # noqa: E402
from native.python.ipc_client import (  # noqa: E402
    ProbeIPCClient,
    ProbeManager,
    ConnectionResult,
    OperationResult,
    ClientStatus,
    LocanoTensorEvent,
    ProbeHello,
    ProbeDiagnostics,
    ProbeCaptureStatus,
    ProbeProtocolError,
    ProbeConfigurationError,
    parse_server_header,
    validate_capture_config,
)

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

PIPE_ACCESS_DUPLEX = 0x00000003
FILE_FLAG_FIRST_PIPE_INSTANCE = 0x00080000
PIPE_TYPE_BYTE = 0x00000000
PIPE_READMODE_BYTE = 0x00000000
PIPE_WAIT = 0x00000000
PIPE_REJECT_REMOTE_CLIENTS = 0x00000008
ERROR_PIPE_CONNECTED = 535
ERROR_NO_DATA = 232
ERROR_BROKEN_PIPE = 109
ERROR_PIPE_NOT_CONNECTED = 233
ERROR_FILE_NOT_FOUND = 2
ERROR_OPERATION_ABORTED = 995
ERROR_TIMEOUT = 1460


def _bind(name, restype, argtypes):
    fn = getattr(kernel32, name)
    fn.restype = restype
    fn.argtypes = argtypes
    return fn


_CreateNamedPipeW = _bind(
    "CreateNamedPipeW", wt.HANDLE,
    [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.LPVOID],
)
_ConnectNamedPipe = _bind("ConnectNamedPipe", wt.BOOL, [wt.HANDLE, wt.LPVOID])
_DisconnectNamedPipe = _bind("DisconnectNamedPipe", wt.BOOL, [wt.HANDLE])
_ReadFile = _bind(
    "ReadFile", wt.BOOL,
    [wt.HANDLE, wt.LPVOID, wt.DWORD, ctypes.POINTER(wt.DWORD), wt.LPVOID],
)
_WriteFile = _bind(
    "WriteFile", wt.BOOL,
    [wt.HANDLE, wt.LPCVOID, wt.DWORD, ctypes.POINTER(wt.DWORD), wt.LPVOID],
)
_FlushFileBuffers = _bind("FlushFileBuffers", wt.BOOL, [wt.HANDLE])
_CloseHandle = _bind("CloseHandle", wt.BOOL, [wt.HANDLE])
_OpenThread = _bind("OpenThread", wt.HANDLE, [wt.DWORD, wt.BOOL, wt.DWORD])
_CancelSynchronousIo = _bind("CancelSynchronousIo", wt.BOOL, [wt.HANDLE])
THREAD_TERMINATE = 0x0001
_CreateFileW = _bind(
    "CreateFileW", wt.HANDLE,
    [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE],
)
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


def unique_pipe_name(tag: str) -> str:
    return rf"\\.\pipe\locano_probe_test_{tag}_{os.getpid()}_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Wire payload builders
# ---------------------------------------------------------------------------

def pad_field(value: str, size: int) -> bytes:
    raw = value.encode("utf-8")
    assert len(raw) < size
    return raw + b"\x00" + b"\x00" * (size - len(raw) - 1)


def build_hello(
    *,
    protocol_version: int = 1,
    min_client_version: int = 1,
    pid: int | None = None,
    capabilities: int = 7,
    max_payload_size: int = 65536,
    max_capture_bytes: int = 4096,
    probe_version: str = "1.1.0",
    source_commit: str = "test-commit",
) -> bytes:
    if pid is None:
        pid = os.getpid()
    return struct.pack(
        "<iiiIii32s64s",
        protocol_version, min_client_version, pid, capabilities,
        max_payload_size, max_capture_bytes,
        probe_version.encode("utf-8"), source_commit.encode("utf-8"),
    )


def build_capture_status(
    captured: int = 0, dropped: int = 0, enabled: int = 1, pending: int = 0,
    sent: int = 0, generated: int = 0,
) -> bytes:
    return struct.pack("<iiiiQQ", captured, dropped, enabled, pending, sent, generated)


DIAG_COUNTER_NAMES = [
    "init_attempts", "init_failures", "original_dll_load_failures",
    "exports_resolved", "exports_missing", "required_exports_total",
    "optional_exports_total", "ipc_connection_attempts",
    "ipc_connections_accepted", "ipc_disconnects",
    "ipc_handshake_failures", "ipc_handshakes_completed",
    "ipc_server_errors", "ipc_start_failures", "ipc_messages_sent",
    "ipc_messages_received", "ipc_read_failures", "ipc_write_failures",
    "ipc_invalid_messages", "ipc_bytes_sent", "ipc_bytes_received",
    "interception_export_calls", "interception_tensor_get_calls",
    "interception_callback_ask_calls", "interception_callback_exec_calls",
    "tensor_events_generated", "tensor_events_sent",
    "tensor_events_dropped", "tensor_capture_failures", "pending_events",
]
assert len(DIAG_COUNTER_NAMES) == 30


def build_diagnostics(**overrides) -> bytes:
    state = overrides.pop("state", proto.STATE_READY)
    flags = overrides.pop("flags", 0x1FF)
    strings = {
        "log_path": r"C:\tmp\locano-probe.log",
        "proxy_path": r"C:\tmp\locano_probe.dll",
        "proxy_sha256": "a" * 64,
        "original_path": r"C:\tmp\ggml-base-orig.dll",
        "original_sha256": "b" * 64,
        "original_version": "1.3.0",
        "build_version": "1.1.0",
        "build_commit": "test-commit",
        "last_error_operation": "",
        "last_error_message": "",
    }
    for key in list(overrides):
        if key in strings:
            strings[key] = overrides.pop(key)
    counters = [0] * 30
    for i, name in enumerate(DIAG_COUNTER_NAMES):
        counters[i] = overrides.pop(name, 0)
    if overrides:
        raise AssertionError(f"unexpected overrides: {sorted(overrides)}")
    fixed = proto.DIAG_FIXED_STRUCT.pack(
        proto.DIAG_FIXED_STRUCT.size + proto.DIAG_STRINGS_STRUCT.size,
        proto.PROTOCOL_VERSION,
        state,
        flags,
        0, 0, os.getpid(), 1234, 0,
        *counters,
    )
    string_bytes = (
        pad_field(strings["log_path"], 1024)
        + pad_field(strings["proxy_path"], 1024)
        + pad_field(strings["proxy_sha256"], 65)
        + pad_field(strings["original_path"], 1024)
        + pad_field(strings["original_sha256"], 65)
        + pad_field(strings["original_version"], 64)
        + pad_field(strings["build_version"], 32)
        + pad_field(strings["build_commit"], 64)
        + pad_field(strings["last_error_operation"], 64)
        + pad_field(strings["last_error_message"], 256)
    )
    payload = fixed + string_bytes
    assert len(payload) == 3962
    return payload


def build_event(
    *,
    tensor_id: int = 1,
    name: str = "blk.0.attn_q.weight",
    backend: str = "CPU",
    capture: bytes = b"\x00\x00\x80\x3f",
    op: int = 7,
    dtype: int = 0,
) -> LocanoTensorEvent:
    return LocanoTensorEvent(
        version=proto.PROTOCOL_VERSION,
        timestamp_us=123456,
        tensor_id=tensor_id,
        op=op,
        type=dtype,
        ndim=4,
        nelements=4,
        dims=[4, 1, 1, 1, 0, 0, 0, 0],
        name=name,
        backend=backend,
        layer_index=0,
        capture_size=len(capture),
        capture_data=capture,
    )


# ---------------------------------------------------------------------------
# Real Win32 named-pipe server for tests
# ---------------------------------------------------------------------------

class FakeProbeServer:
    """Runs ``script(server, connection_index)`` for each accepted connection."""

    def __init__(self, pipe_name: str, script, *, max_connections: int = 16):
        self.pipe_name = pipe_name
        self.script = script
        self.max_connections = max_connections
        self._handle = _CreateNamedPipeW(
            pipe_name,
            PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            max_connections, 65536, 65536, 0, None,
        )
        if self._handle in (None, _INVALID_HANDLE_VALUE):
            raise OSError(ctypes.get_last_error(), "CreateNamedPipeW failed")
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._connected = False
        self.connections_accepted = 0
        self.frames_received: list[tuple[int, bytes]] = []
        self.script_errors: list[BaseException] = []
        self._thread = threading.Thread(
            target=self._run, name=f"fake-probe-server-{uuid.uuid4().hex[:6]}", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            for index in range(self.max_connections):
                if self._stop.is_set():
                    break
                handle = self._handle
                if not handle:
                    break
                connected = _ConnectNamedPipe(handle, None)
                err = ctypes.get_last_error() if not connected else 0
                if not connected and err not in (ERROR_PIPE_CONNECTED, ERROR_NO_DATA):
                    if self._stop.is_set():
                        break
                    continue
                if self._stop.is_set():
                    break
                with self._lock:
                    self._connected = True
                self.connections_accepted += 1
                try:
                    self.script(self, index)
                except BaseException as exc:  # noqa: BLE001 - test server records errors
                    self.script_errors.append(exc)
                with self._lock:
                    self._connected = False
                if self._stop.is_set():
                    break
                try:
                    _DisconnectNamedPipe(handle)
                except Exception:
                    pass
        finally:
            pass

    # -- server-side I/O -------------------------------------------------
    def read_exact(self, size: int) -> bytes | None:
        out = bytearray()
        while len(out) < size:
            if self._stop.is_set():
                return None
            buf = ctypes.create_string_buffer(size - len(out))
            got = wt.DWORD(0)
            ok = _ReadFile(self._handle, buf, size - len(out), ctypes.byref(got), None)
            if not ok or got.value == 0:
                return None
            out += buf.raw[: got.value]
        return bytes(out)

    def recv_frame(self) -> tuple[int, int, int, bytes] | None:
        header = self.read_exact(proto.IPC_HEADER_SIZE)
        if header is None:
            return None
        magic, version, msg_type, size = struct.unpack(proto.IPC_HEADER_FORMAT, header)
        if size > 1_000_000:
            return None
        payload = b""
        if size:
            payload = self.read_exact(size)
            if payload is None:
                return None
        self.frames_received.append((msg_type, payload))
        return magic, version, msg_type, payload

    def send_raw(self, data: bytes, *, flush: bool = True) -> bool:
        offset = 0
        while offset < len(data):
            chunk = data[offset:]
            buf = ctypes.create_string_buffer(chunk)
            written = wt.DWORD(0)
            if not _WriteFile(self._handle, buf, len(chunk), ctypes.byref(written), None):
                return False
            if written.value == 0:
                return False
            offset += written.value
        if flush:
            _FlushFileBuffers(self._handle)
        return True

    def send_frame(self, msg_type: int, payload: bytes = b"", *,
                   magic: int = proto.MAGIC, version: int = proto.PROTOCOL_VERSION) -> bool:
        header = struct.pack(proto.IPC_HEADER_FORMAT, magic, version, msg_type, len(payload))
        return self.send_raw(header + payload)

    def send_hello(self, **kwargs) -> bool:
        return self.send_frame(proto.MSG_HELLO, build_hello(**kwargs))

    def wait_for_type(self, msg_type: int, timeout_s: float = 2.0) -> tuple[int, bytes] | None:
        deadline = time.monotonic() + timeout_s
        # The server thread is sequential; this helper is used only inside
        # scripts to consume frames until the wanted type arrives.
        while time.monotonic() < deadline:
            frame = self.recv_frame()
            if frame is None:
                return None
            if frame[2] == msg_type:
                return frame[2], frame[3]
        return None

    def stop(self) -> None:
        self._stop.set()
        # Cancel any pending synchronous ReadFile/ConnectNamedPipe in the
        # server thread. Calling _DisconnectNamedPipe or CloseHandle while the
        # thread is blocked in synchronous I/O can block indefinitely when the
        # peer is also blocked in ReadFile, so cancel first and only close the
        # handle once the server thread has exited.
        tid = self._thread.ident
        if tid:
            hthread = _OpenThread(THREAD_TERMINATE, False, tid)
            if hthread:
                _CancelSynchronousIo(hthread)
                _CloseHandle(hthread)
        self._thread.join(timeout=1.5)
        if self._thread.is_alive():
            # Wake a thread blocked in ConnectNamedPipe by connecting a dummy
            # client (it then observes _stop and exits).
            dummy = _CreateFileW(
                self.pipe_name, 0xC0000000, 0, None, 3, 0, None
            )
            if dummy not in (None, _INVALID_HANDLE_VALUE):
                _CloseHandle(dummy)
            self._thread.join(timeout=1.5)
        handle = self._handle
        self._handle = None
        if handle and not self._thread.is_alive():
            _CloseHandle(handle)

    def __enter__(self) -> "FakeProbeServer":
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


def standard_script(*, events: list[bytes] | None = None,
                    capture_status: bytes | None = None,
                    on_config=None, close_after_shutdown: bool = True):
    """Normal probe server: Hello -> HelloAck -> Heartbeat/Diag/Config replies."""

    def script(server: FakeProbeServer, index: int) -> None:
        if not server.send_hello():
            return
        ack = server.wait_for_type(proto.MSG_HELLO_ACK)
        if ack is None:
            return
        if events:
            for raw in events:
                server.send_frame(proto.MSG_TENSOR_EVENT, raw)
        while True:
            frame = server.recv_frame()
            if frame is None:
                return
            magic, version, msg_type, payload = frame
            if msg_type == proto.MSG_HEARTBEAT:
                if not server.send_frame(proto.MSG_HEARTBEAT, b""):
                    return
            elif msg_type == proto.MSG_DIAGNOSTICS:
                if not server.send_frame(proto.MSG_DIAGNOSTICS, build_diagnostics()):
                    return
            elif msg_type == proto.MSG_CAPTURE_CONFIG:
                if capture_status is not None:
                    if not server.send_frame(proto.MSG_CAPTURE_STATUS, capture_status):
                        return
                elif on_config is not None:
                    if not on_config(server, payload):
                        return
                else:
                    status = build_capture_status(
                        captured=0, dropped=0, enabled=1, pending=0, sent=0, generated=0
                    )
                    if not server.send_frame(proto.MSG_CAPTURE_STATUS, status):
                        return
            elif msg_type == proto.MSG_SHUTDOWN:
                if close_after_shutdown:
                    return
            else:
                return

    return script


def wait_until(predicate, timeout_s: float = 3.0, interval_s: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


# ---------------------------------------------------------------------------
# Protocol parser tests (pure, no server)
# ---------------------------------------------------------------------------

def test_protocol_struct_sizes_and_parsers():
    assert proto.HELLO_STRUCT.size == 120
    assert proto.CAPTURE_CONFIG_STRUCT.size == 536
    assert proto.CAPTURE_STATUS_STRUCT.size == 32
    assert proto.TENSOR_EVENT_FIXED_STRUCT.size == 304
    assert proto.DIAG_FIXED_STRUCT.size + proto.DIAG_STRINGS_STRUCT.size == 3962

    hello = ProbeHello.from_bytes(build_hello(probe_version="1.1.0", source_commit="abc"))
    assert hello.protocol_version == 1
    assert hello.capabilities == 7
    assert hello.probe_version == "1.1.0"
    assert hello.source_commit == "abc"

    status = ProbeCaptureStatus.from_bytes(build_capture_status(captured=2, dropped=1, enabled=1))
    assert status.tensors_captured == 2 and status.events_dropped == 1 and status.capture_enabled

    diag = ProbeDiagnostics.from_bytes(
        build_diagnostics(flags=0x7F, tensor_events_generated=5, tensor_events_sent=4,
                          pending_events=1, ipc_messages_received=9)
    )
    assert diag.struct_size == 3962
    assert diag.state_name == "READY"
    assert diag.has_flag(proto.LOCANO_FLAG_TENSOR_EVENTS_RECEIVED) is False
    assert diag.health["HANDSHAKE_COMPLETED"] is True
    assert diag.tensor_events_generated == 5
    assert diag.tensor_events_sent == 4
    assert diag.to_dict()["state_name"] == "READY"


@pytest.mark.parametrize(
    "raw, exc_type",
    [
        (b"", ProbeProtocolError),
        (b"x" * 15, ProbeProtocolError),
        (struct.pack("<IIII", 0xDEADBEEF, 1, 0, 0), ProbeProtocolError),
        (struct.pack("<IIII", proto.MAGIC, 2, proto.MSG_HELLO, 120), ProbeProtocolError),
        (struct.pack("<IIII", proto.MAGIC, 1, 999, 0), ProbeProtocolError),
        (struct.pack("<IIII", proto.MAGIC, 1, proto.MSG_HEARTBEAT, 4), ProbeProtocolError),
        (struct.pack("<IIII", proto.MAGIC, 1, proto.MSG_HELLO, 121), ProbeProtocolError),
        (struct.pack("<IIII", proto.MAGIC, 1, proto.MSG_HELLO, 0xFFFFFFFF), ProbeProtocolError),
        (struct.pack("<IIII", proto.MAGIC, 1, proto.MSG_DIAGNOSTICS, 3961), ProbeProtocolError),
    ],
)
def test_parse_server_header_rejects_invalid(raw, exc_type):
    with pytest.raises(exc_type):
        parse_server_header(raw)


def test_parse_server_header_accepts_valid():
    hdr = parse_server_header(struct.pack("<IIII", proto.MAGIC, 1, proto.MSG_HEARTBEAT, 0))
    assert hdr.msg_type == proto.MSG_HEARTBEAT and hdr.payload_size == 0


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p[:10],
        lambda p: p + b"\x00" * 7,
        lambda p: struct.pack("<i", 2) + p[4:],                 # bad version
        lambda p: p[:4] + struct.pack("<q", -1) + p[12:],       # negative timestamp
        lambda p: p[:12] + struct.pack("<q", -5) + p[20:],      # negative tensor_id
        lambda p: p[:20] + struct.pack("<i", -3) + p[24:],      # negative op
        lambda p: p[:28] + struct.pack("<i", 9) + p[32:],       # bad ndim
        lambda p: p[:40] + struct.pack("<q", -1) + p[48:],      # negative dims[0]
        lambda p: p[:72] + struct.pack("<q", 5) + p[80:],       # non-zero dims[4] (unused)
        lambda p: p[:104] + b"A" * 128 + p[232:],               # name without NUL terminator
        lambda p: p[:232] + b"B" * 64 + p[296:],                # backend without NUL terminator
        lambda p: p[:296] + struct.pack("<i", -2) + p[300:],    # layer_index < -1
        lambda p: p[:300] + struct.pack("<i", 4097) + p[304:],  # capture_size too large
        lambda p: p[:300] + struct.pack("<i", -1) + p[304:],    # negative capture_size
        lambda p: p[:300] + struct.pack("<i", 4) + p[304:304],  # capture_size 4 but only fixed payload bytes
    ],
)
def test_locano_tensor_event_from_bytes_rejects_malformed(mutator):
    good = build_event().to_bytes()
    assert len(good) == proto.MAX_SCHEDULER_TENSOR_EVENT
    bad = mutator(good)
    with pytest.raises(ProbeProtocolError):
        LocanoTensorEvent.from_bytes(bad)


def test_locano_tensor_event_roundtrip_and_types():
    ev = build_event(tensor_id=42, name="blk.0.attn_q.weight", capture=b"\x01\x02\x03\x04")
    wire = ev.to_bytes()
    assert len(wire) == 4400
    parsed = LocanoTensorEvent.from_bytes(wire)
    assert parsed.tensor_id == 42
    assert parsed.name == "blk.0.attn_q.weight"
    assert parsed.backend == "CPU"
    assert parsed.capture_size == 4
    assert parsed.capture_data == b"\x01\x02\x03\x04"
    assert parsed.version == 1

    # Fixed 304+capture_size form is also accepted.
    fixed = wire[:304] + wire[304:308]
    parsed2 = LocanoTensorEvent.from_bytes(fixed)
    assert parsed2.capture_data == b"\x01\x02\x03\x04"

    # Length mismatch for the compact form is rejected.
    with pytest.raises(ProbeProtocolError):
        LocanoTensorEvent.from_bytes(wire[:400])

    q4 = build_event(dtype=proto.TENSOR_TYPE_Q4_K)
    assert q4.type_name == "Q4_K"

    with pytest.raises(ProbeProtocolError):
        LocanoTensorEvent.from_bytes(b"\x00" * 100)


def test_validate_capture_config_rules():
    payload = validate_capture_config(
        enabled=True, max_tensors_per_second=100, max_tensor_bytes=4096,
        max_pending_events=10000, name_filter="blk.0", op_filter="1, 2,3",
        capture_cpu=True, capture_cuda=False,
    )
    assert len(payload) == 536
    unpacked = proto.CAPTURE_CONFIG_STRUCT.unpack(payload)
    assert unpacked[0] == 1 and unpacked[7] == 0
    assert unpacked[4].rstrip(b"\x00") == b"blk.0"

    invalid_cases = [
        dict(enabled=1),
        dict(capture_cpu=1),
        dict(capture_cuda="yes"),
        dict(max_tensors_per_second=-1),
        dict(max_tensors_per_second=1_000_001),
        dict(max_tensors_per_second=True),
        dict(max_tensor_bytes=-1),
        dict(max_tensor_bytes=4097),
        dict(max_pending_events=0),
        dict(max_pending_events=10001),
        dict(name_filter="x" * 256),
        dict(name_filter="bad\x00name"),
        dict(name_filter=b"bytes"),
        dict(op_filter="x" * 256),
        dict(op_filter="1,"),
        dict(op_filter=",1"),
        dict(op_filter="1,,2"),
        dict(op_filter="abc"),
        dict(op_filter="1.5"),
        dict(op_filter="1000001"),
        dict(op_filter="1\x002"),
    ]
    base = dict(
        enabled=True, max_tensors_per_second=0, max_tensor_bytes=0,
        max_pending_events=1, name_filter="", op_filter="",
        capture_cpu=True, capture_cuda=True,
    )
    for case in invalid_cases:
        merged = dict(base)
        merged.update(case)
        with pytest.raises(ProbeConfigurationError, match="."):
            validate_capture_config(**merged)

    # max_pending_events upper bound is 10000 (the wire field is int32).
    validate_capture_config(**{**base, "max_pending_events": 10000})
    # op_filter empty is allowed; whitespace around tokens is allowed.
    validate_capture_config(**{**base, "op_filter": " 1 , 2 "})


# ---------------------------------------------------------------------------
# Client lifecycle tests against a real named pipe
# ---------------------------------------------------------------------------

def test_connect_handshake_heartbeat_config_diagnostics_and_status():
    cfg_payloads = []

    def on_config(server, payload):
        cfg_payloads.append(payload)
        status = build_capture_status(captured=1, dropped=0, enabled=1, pending=0,
                                      sent=0, generated=1)
        return server.send_frame(proto.MSG_CAPTURE_STATUS, status)

    with FakeProbeServer(unique_pipe_name("basic"),
                         standard_script(on_config=on_config)) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=3000)
        assert not client.connected
        result = client.connect()
        assert isinstance(result, ConnectionResult)
        assert result.success and bool(result) and result.ok
        assert result.handshake_completed
        assert result.win32_error == 0 and result.error_message == ""
        assert result.already_connected is False
        assert isinstance(result.hello, ProbeHello)
        assert result.hello.pid == os.getpid()
        assert result.hello.probe_version == "1.1.0"
        assert client.connected and client.handshake_completed and client.reader_alive
        assert client.hello == result.hello

        # Second connect while connected returns metadata, no new attempt.
        again = client.connect()
        assert again.success and again.already_connected
        assert again.hello == result.hello

        hb = client.heartbeat(timeout_ms=2000)
        assert isinstance(hb, OperationResult) and hb.success and hb.ok
        assert hb.win32_error == 0

        diag_res = client.request_diagnostics(timeout_ms=2000)
        assert diag_res.success and diag_res.diagnostics is not None
        assert diag_res.diagnostics.state_name == "READY"
        assert diag_res.diagnostics.has_flag(proto.LOCANO_FLAG_HANDSHAKE_COMPLETED)
        assert client.get_last_diagnostics() is diag_res.diagnostics

        cap = client.configure_capture(
            enabled=True, max_tensor_bytes=256, max_pending_events=10,
            name_filter="blk.0", op_filter="7", capture_cuda=False,
        )
        assert cap.success and cap.status is not None
        assert cap.status.capture_enabled is True
        assert cap.status.tensors_captured == 1
        assert len(cfg_payloads) == 1
        assert len(cfg_payloads[0]) == 536

        status = client.get_status()
        assert isinstance(status, ClientStatus)
        assert status.connected and status.handshake_completed and status.reader_alive
        assert status.connections_attempted == 1
        assert status.connections_succeeded == 1
        assert status.handshakes_completed == 1
        assert status.messages_sent >= 3
        assert status.messages_received >= 3
        as_dict = status.to_dict()
        assert as_dict["pipe_name"] == server.pipe_name
        assert as_dict["hello"]["probe_version"] == "1.1.0"

        # Messages observed by the server include HelloAck, Heartbeat,
        # Diagnostics and CaptureConfig.
        types = [t for t, _ in server.frames_received]
        assert proto.MSG_HELLO_ACK in types
        assert proto.MSG_HEARTBEAT in types
        assert proto.MSG_DIAGNOSTICS in types
        assert proto.MSG_CAPTURE_CONFIG in types

        disc = client.disconnect(graceful=True)
        assert disc.success and disc.ok
        assert not client.connected
        assert client.reader_alive is False
        assert wait_until(lambda: server.connections_accepted == 1)
        assert wait_until(lambda: not server._connected, timeout_s=2.0)
        assert not server.script_errors
        # Subsequent operations report explicit not-connected errors.
        not_conn = client.heartbeat()
        assert not not_conn.success
        assert not_conn.win32_error == core.ERROR_NOT_CONNECTED
        assert "not connected" in not_conn.message
        # Idempotent disconnect.
        assert client.disconnect().success


def test_connect_failure_no_pipe_reports_win32_diagnostic():
    pipe = unique_pipe_name("missing")
    client = ProbeIPCClient(pipe_name=pipe, timeout_ms=500)
    result = client.connect()
    assert isinstance(result, ConnectionResult)
    assert result.success is False and not result and not result.ok
    assert result.handshake_completed is False
    assert result.hello is None
    assert result.win32_error == ERROR_FILE_NOT_FOUND
    assert "not found" in result.error_message
    assert "locano_probe" in result.error_message
    assert result.elapsed_ms >= 0
    assert not client.connected
    status = client.get_status()
    assert status.connections_attempted == 1
    assert status.connections_succeeded == 0
    assert status.last_error_code == ERROR_FILE_NOT_FOUND
    assert "not found" in status.last_error_message
    assert client.last_error[0] == ERROR_FILE_NOT_FOUND


def test_connect_handles_invalid_handle_with_fresh_last_error(monkeypatch):
    client = ProbeIPCClient(pipe_name=unique_pipe_name("invalid"), timeout_ms=200)

    def fake_create(*args, **kwargs):
        ctypes.set_last_error(core.ERROR_INVALID_HANDLE)
        return _INVALID_HANDLE_VALUE

    monkeypatch.setattr(client, "_CreateFileW", fake_create)
    result = client.connect()
    assert result.success is False
    assert result.win32_error == core.ERROR_INVALID_HANDLE
    assert "invalid" in result.error_message.lower() or "handle" in result.error_message.lower()
    assert client.get_status().connections_attempted == 1


def test_connect_handshake_timeout_reports_timeout():
    held = threading.Event()

    def script(server, index):
        # Accept and hold the connection without sending Hello.
        held.wait(3.0)

    with FakeProbeServer(unique_pipe_name("timeout"), script) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=150)
        t0 = time.monotonic()
        result = client.connect()
        elapsed = time.monotonic() - t0
        held.set()
        assert result.success is False
        assert result.win32_error == ERROR_TIMEOUT
        assert "timed out" in result.error_message
        assert elapsed < 2.5
        assert not client.connected
        assert client.reader_alive is False
        status = client.get_status()
        assert status.handshake_failures == 1
        assert status.connections_attempted == 1


def test_handshake_protocol_mismatch_and_bad_magic():
    def script(server, index):
        if index == 0:
            server.send_hello(protocol_version=2)
        elif index == 1:
            server.send_hello(min_client_version=2)
        elif index == 2:
            header = struct.pack(proto.IPC_HEADER_FORMAT, 0xDEADBEEF, 1, proto.MSG_HELLO, 120)
            server.send_raw(header + build_hello())
        # wait for client to close
        server.recv_frame()

    with FakeProbeServer(unique_pipe_name("mismatch"), script) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=1000)
        r1 = client.connect()
        assert not r1.success
        assert r1.win32_error == core.ERROR_INVALID_DATA
        assert "protocol" in r1.error_message.lower()
        assert client.get_status().protocol_errors >= 1

        r2 = client.connect()
        assert not r2.success
        assert "requires client version" in r2.error_message or "protocol" in r2.error_message

        r3 = client.connect()
        assert not r3.success
        assert r3.win32_error == core.ERROR_INVALID_DATA
        st = client.get_status()
        assert st.handshake_failures == 3
        assert st.connections_attempted == 3
        assert st.connections_succeeded == 0


def test_malformed_event_and_callback_exception_do_not_kill_reader():
    good1 = build_event(tensor_id=1, name="blk.0.a").to_bytes()
    good2 = build_event(tensor_id=2, name="blk.1.b").to_bytes()
    malformed = bytearray(good1)
    struct.pack_into("<i", malformed, 0, 99)  # bad version inside event payload

    def script(server, index):
        if not server.send_hello():
            return
        if server.wait_for_type(proto.MSG_HELLO_ACK) is None:
            return
        # malformed event, then two valid events
        server.send_frame(proto.MSG_TENSOR_EVENT, bytes(malformed))
        server.send_frame(proto.MSG_TENSOR_EVENT, good1)
        server.send_frame(proto.MSG_TENSOR_EVENT, good2)
        # Then stay alive for heartbeat replies.
        while True:
            frame = server.recv_frame()
            if frame is None:
                return
            if frame[2] == proto.MSG_HEARTBEAT:
                if not server.send_frame(proto.MSG_HEARTBEAT, b""):
                    return
            elif frame[2] == proto.MSG_SHUTDOWN:
                return

    with FakeProbeServer(unique_pipe_name("events"), script) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=2000)
        received = []
        calls = {"n": 0}

        def callback(event):
            calls["n"] += 1
            received.append(event)
            if event.tensor_id == 1:
                raise RuntimeError("callback boom")

        client.set_callback(callback)
        result = client.connect()
        assert result.success

        assert wait_until(lambda: len(received) == 2, timeout_s=3.0)
        assert [e.tensor_id for e in received] == [1, 2]
        assert received[1].name == "blk.1.b"
        assert received[1].capture_size == 4
        assert received[1].capture_data == b"\x00\x00\x80\x3f"

        # Heartbeat still works after malformed payload + callback exception.
        hb = client.heartbeat(timeout_ms=2000)
        assert hb.success
        st = client.get_status()
        assert st.malformed_events == 1
        assert st.events_received == 2
        assert st.callback_errors == 1
        assert st.read_errors == 0
        assert st.reader_alive
        assert client.disconnect(graceful=True).success
        assert wait_until(lambda: not server._connected, timeout_s=2.0)
        assert not server.script_errors


def test_disconnect_while_reader_blocked_then_reconnect():
    def script(server, index):
        if not server.send_hello():
            return
        if server.wait_for_type(proto.MSG_HELLO_ACK) is None:
            return
        # Idle: client will disconnect while the reader is blocked in ReadFile.
        # Read the graceful Shutdown frame (if any) and then end connection.
        while True:
            frame = server.recv_frame()
            if frame is None:
                return
            if frame[2] == proto.MSG_SHUTDOWN:
                return
            if frame[2] == proto.MSG_HEARTBEAT:
                if not server.send_frame(proto.MSG_HEARTBEAT, b""):
                    return

    with FakeProbeServer(unique_pipe_name("reconnect"), script) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=2000)

        for i in range(3):
            result = client.connect()
            assert result.success, f"connect {i} failed: {result.error_message}"
            time.sleep(0.02)
            disc = client.disconnect(graceful=True)
            assert disc.success, f"disconnect {i} failed: {disc.message}"
            assert not client.connected
            assert not client.reader_alive

        # A forced (non-graceful) disconnect does not send Shutdown; the
        # server sees EOF when the client closes its pipe handle.
        result = client.connect()
        assert result.success
        disc = client.disconnect(graceful=False)
        assert disc.success
        assert not client.connected

        # Server must still accept a new connection.
        result = client.connect()
        assert result.success
        assert client.heartbeat().success
        assert client.disconnect(graceful=True).success

        st = client.get_status()
        assert st.connections_attempted == 5
        assert st.connections_succeeded == 5
        assert st.handshakes_completed == 5
        assert st.handshake_failures == 0
        assert st.disconnects >= 4
        assert wait_until(lambda: server.connections_accepted >= 5)
        assert wait_until(lambda: not server._connected, timeout_s=2.0)
        assert not server.script_errors


def test_disconnect_during_connect_handshake():
    held = threading.Event()

    def script(server, index):
        # Accept but never send Hello so the client remains in handshake.
        held.wait(3.0)

    with FakeProbeServer(unique_pipe_name("disc_handshake"), script) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=4000)
        result_box = {}

        def worker():
            result_box["result"] = client.connect()

        thread = threading.Thread(target=worker)
        thread.start()
        # Wait until the client has started the reader thread / handshake.
        assert wait_until(lambda: client.reader_alive, timeout_s=2.0)
        disc = client.disconnect(graceful=False, timeout_ms=1500)
        held.set()
        thread.join(timeout=4.0)
        assert not thread.is_alive()
        assert disc.success, disc.message
        result = result_box["result"]
        assert isinstance(result, ConnectionResult)
        assert not result.success
        assert result.win32_error in (ERROR_OPERATION_ABORTED, core.ERROR_BROKEN_PIPE)
        assert not client.connected
        assert not client.reader_alive


def test_concurrent_connect_is_thread_safe():
    with FakeProbeServer(unique_pipe_name("concurrent"), standard_script()) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=3000)
        results = []
        results_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def worker():
            barrier.wait()
            r = client.connect()
            with results_lock:
                results.append(r)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert len(results) == 6
        assert all(r.success for r in results)
        assert sum(1 for r in results if not r.already_connected) == 1
        assert sum(1 for r in results if r.already_connected) == 5
        st = client.get_status()
        assert st.connections_attempted == 1
        assert st.connections_succeeded == 1
        assert st.handshakes_completed == 1
        assert client.heartbeat().success
        assert client.disconnect(graceful=True).success
        assert wait_until(lambda: server.connections_accepted == 1)
        assert wait_until(lambda: not server._connected, timeout_s=2.0)
        assert not server.script_errors


def test_server_rejects_invalid_config_by_closing_connection():
    def script(server, index):
        if not server.send_hello():
            return
        if server.wait_for_type(proto.MSG_HELLO_ACK) is None:
            return
        # Consume CaptureConfig and drop the connection (simulating native
        # validation failure).
        server.recv_frame()
        return

    with FakeProbeServer(unique_pipe_name("bad_config"), script) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=1000)
        assert client.connect().success
        cap = client.configure_capture(enabled=True, max_tensor_bytes=16)
        assert not cap.success
        assert not cap.ok
        assert "closed" in cap.error_message.lower() or "waiting" in cap.error_message.lower()
        assert wait_until(lambda: not client.connected, timeout_s=2.0)
        # Client-side validation happens before any I/O is attempted.
        with pytest.raises(ProbeConfigurationError):
            client.configure_capture(max_tensor_bytes=4097)


def test_input_validation_on_client_constructor_and_api():
    with pytest.raises(ValueError):
        ProbeIPCClient(pipe_name="")
    with pytest.raises(ValueError):
        ProbeIPCClient(pipe_name=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProbeIPCClient(timeout_ms=-1)
    with pytest.raises(ValueError):
        ProbeIPCClient(timeout_ms=True)

    client = ProbeIPCClient(pipe_name=unique_pipe_name("validate"), timeout_ms=100)
    with pytest.raises(ValueError):
        client.connect(timeout_ms=-5)
    with pytest.raises(ValueError):
        client.disconnect(timeout_ms=-1)
    with pytest.raises(ValueError):
        client.heartbeat(timeout_ms=-1)
    with pytest.raises(TypeError):
        client.set_callback(42)  # type: ignore[arg-type]
    client.set_callback(None)


def test_oversized_client_payload_is_rejected_before_write():
    client = ProbeIPCClient(pipe_name=unique_pipe_name("oversize"), timeout_ms=100)
    dummy = core._Connection(0, 0, 0, 0, 0)
    dummy.stop_event = threading.Event()
    ok, err, msg = client._send_on_connection(
        dummy, proto.MSG_CAPTURE_CONFIG, b"\x00" * (proto.MAX_PAYLOAD_SIZE + 1)
    )
    assert ok is False
    assert err == core.ERROR_BAD_LENGTH
    assert "maximum" in msg


# ---------------------------------------------------------------------------
# ProbeManager / bounded event memory
# ---------------------------------------------------------------------------

def test_probe_manager_bounded_memory_and_callbacks():
    with FakeProbeServer(unique_pipe_name("manager"), standard_script()) as server:
        client = ProbeIPCClient(pipe_name=server.pipe_name, timeout_ms=2000)
        mgr = ProbeManager(client=client, max_events=5)
        assert mgr.max_events == 5
        assert not mgr.connected
        assert mgr.get_recent_events() == []
        assert mgr.get_recent_events(0) == []
        with pytest.raises(ValueError):
            mgr.get_recent_events(-1)
        with pytest.raises(ValueError):
            mgr.set_max_events(0)
        with pytest.raises(ValueError):
            ProbeManager(client=client, max_events=0)

        seen = []
        def cb(event):
            seen.append(event.tensor_id)
            if event.tensor_id % 2 == 0:
                raise ValueError("bad callback")

        mgr.set_event_callback(cb)
        # Feed events through the manager's handler to exercise the bound
        # without requiring 4400-byte traffic for every slot.
        for i in range(12):
            mgr._on_event(build_event(tensor_id=i))
        assert len(mgr.events) == 5
        assert [e.tensor_id for e in mgr.events] == [7, 8, 9, 10, 11]
        assert len(seen) == 12
        assert mgr.callback_errors == 6
        assert mgr.get_recent_events(2)[0].tensor_id == 10
        assert mgr.get_recent_events(100) == mgr.events
        mgr.set_max_events(3)
        assert [e.tensor_id for e in mgr.events] == [9, 10, 11]
        mgr.clear_events()
        assert mgr.events == []

        # Manager connection helpers delegate to the client.
        res = mgr.connect()
        assert res.success and mgr.connected
        assert mgr.heartbeat().success
        cap_res = mgr.configure_capture(enabled=True, max_tensor_bytes=32,
                                        max_pending_events=5)
        assert cap_res.success and cap_res.status is not None
        assert mgr.get_capture_status()["available"] is True
        diag = mgr.request_diagnostics()
        assert diag.success
        assert mgr.disconnect().success
        # Capture status falls back to the last explicit status without
        # pretending to be connected.
        cached = mgr.get_capture_status()
        assert cached["available"] is True
        assert cached["source"] == "last_status"
        assert cached["connected"] is False
        assert mgr.shutdown().success


def test_probe_manager_callback_exception_does_not_break_event_buffer():
    mgr = ProbeManager.__new__(ProbeManager)
    # Build a manager without a real client to test the handler in isolation.
    import collections
    mgr._events_lock = threading.Lock()
    mgr._callback_lock = threading.Lock()
    mgr._max_events = 2
    mgr._events = collections.deque(maxlen=2)
    mgr._callback = lambda ev: (_ for _ in ()).throw(RuntimeError("nope"))
    mgr._callback_errors = 0
    mgr._on_event(build_event(tensor_id=1))
    mgr._on_event(build_event(tensor_id=2))
    assert [e.tensor_id for e in mgr.events] == [1, 2]
    assert mgr.callback_errors == 2


def test_probe_manager_max_pending_events_validation_matches_native():
    # The native header defines LOCANO_PROBE_MAX_PENDING_EVENTS = 10000.
    assert proto.MAX_PENDING_EVENTS == 10000
    validate_capture_config(
        enabled=True, max_tensors_per_second=0, max_tensor_bytes=0,
        max_pending_events=10000, name_filter="", op_filter="",
        capture_cpu=True, capture_cuda=True,
    )
    with pytest.raises(ProbeConfigurationError):
        validate_capture_config(
            enabled=True, max_tensors_per_second=0, max_tensor_bytes=0,
            max_pending_events=10001, name_filter="", op_filter="",
            capture_cpu=True, capture_cuda=True,
        )
