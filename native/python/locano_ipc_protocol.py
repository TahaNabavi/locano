"""Wire protocol definitions and strict parsers for locano_probe (protocol v1).

This module mirrors native/locano_probe/include/locano_probe.h and has no
dependency on Windows so it can be unit-tested on any platform.
"""

from __future__ import annotations

import struct
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Protocol constants (mirror native/locano_probe/include/locano_probe.h)
# ---------------------------------------------------------------------------

PIPE_NAME = r"\\.\pipe\locano_probe"
PROTOCOL_VERSION = 1
MAGIC = 0x4C4F434E  # "LOCN"

MSG_HELLO = 0
MSG_HELLO_ACK = 1
MSG_TENSOR_EVENT = 2
MSG_CAPTURE_CONFIG = 3
MSG_CAPTURE_STATUS = 4
MSG_SHUTDOWN = 5
MSG_HEARTBEAT = 6
MSG_DIAGNOSTICS = 7

MAX_PAYLOAD_SIZE = 65536
MAX_CAPTURE_BYTES = 4096
MAX_PENDING_EVENTS = 10000
MAX_TENSORS_PER_SECOND = 1_000_000
MAX_NAME_FILTER_BYTES = 255
MAX_OP_FILTER_BYTES = 255
MAX_SCHEDULER_TENSOR_EVENT = 4400

IPC_HEADER_FORMAT = "<IIII"
IPC_HEADER_SIZE = 16

# Tensor types (mirrors enum ggml_type / LocanoTensorType at llama.cpp a67758a88)
TENSOR_TYPE_F32 = 0
TENSOR_TYPE_F16 = 1
TENSOR_TYPE_Q4_0 = 2
TENSOR_TYPE_Q4_1 = 3
TENSOR_TYPE_Q5_0 = 6
TENSOR_TYPE_Q5_1 = 7
TENSOR_TYPE_Q8_0 = 8
TENSOR_TYPE_Q8_1 = 9
TENSOR_TYPE_Q2_K = 10
TENSOR_TYPE_Q3_K = 11
TENSOR_TYPE_Q4_K = 12
TENSOR_TYPE_Q5_K = 13
TENSOR_TYPE_Q6_K = 14
TENSOR_TYPE_Q8_K = 15
TENSOR_TYPE_IQ2_XXS = 16
TENSOR_TYPE_IQ2_XS = 17
TENSOR_TYPE_IQ3_XXS = 18
TENSOR_TYPE_IQ1_S = 19
TENSOR_TYPE_IQ4_NL = 20
TENSOR_TYPE_IQ3_S = 21
TENSOR_TYPE_IQ2_S = 22
TENSOR_TYPE_IQ4_XS = 23
TENSOR_TYPE_I8 = 24
TENSOR_TYPE_I16 = 25
TENSOR_TYPE_I32 = 26
TENSOR_TYPE_I64 = 27
TENSOR_TYPE_F64 = 28
TENSOR_TYPE_IQ1_M = 29
TENSOR_TYPE_BF16 = 30
TENSOR_TYPE_TQ1_0 = 34
TENSOR_TYPE_TQ2_0 = 35
TENSOR_TYPE_MXFP4 = 39
TENSOR_TYPE_NVFP4 = 40
TENSOR_TYPE_Q1_0 = 41
TENSOR_TYPE_Q2_0 = 42
TENSOR_TYPE_F8_E4M3 = 43
TENSOR_TYPE_PTQ1_0 = 143
TENSOR_TYPE_UNKNOWN = -1

TENSOR_TYPE_NAMES: dict[int, str] = {
    v: k[len("TENSOR_TYPE_"):]
    for k, v in list(globals().items())
    if k.startswith("TENSOR_TYPE_") and isinstance(v, int)
}

# Health flags (LocanoProbeFlags)
LOCANO_FLAG_DLL_LOADED = 1 << 0
LOCANO_FLAG_ORIGINAL_DLL_LOADED = 1 << 1
LOCANO_FLAG_EXPORTS_RESOLVED = 1 << 2
LOCANO_FLAG_PROBE_INITIALIZED = 1 << 3
LOCANO_FLAG_IPC_SERVER_RUNNING = 1 << 4
LOCANO_FLAG_IPC_CLIENT_CONNECTED = 1 << 5
LOCANO_FLAG_HANDSHAKE_COMPLETED = 1 << 6
LOCANO_FLAG_INTERCEPTION_OBSERVED = 1 << 7
LOCANO_FLAG_TENSOR_CAPTURE_ENABLED = 1 << 8
LOCANO_FLAG_TENSOR_EVENTS_RECEIVED = 1 << 9
LOCANO_FLAG_INIT_FAILED = 1 << 10

FLAG_NAMES: list[tuple[int, str]] = [
    (LOCANO_FLAG_DLL_LOADED, "DLL_LOADED"),
    (LOCANO_FLAG_ORIGINAL_DLL_LOADED, "ORIGINAL_DLL_LOADED"),
    (LOCANO_FLAG_EXPORTS_RESOLVED, "EXPORTS_RESOLVED"),
    (LOCANO_FLAG_PROBE_INITIALIZED, "PROBE_INITIALIZED"),
    (LOCANO_FLAG_IPC_SERVER_RUNNING, "IPC_SERVER_RUNNING"),
    (LOCANO_FLAG_IPC_CLIENT_CONNECTED, "IPC_CLIENT_CONNECTED"),
    (LOCANO_FLAG_HANDSHAKE_COMPLETED, "HANDSHAKE_COMPLETED"),
    (LOCANO_FLAG_INTERCEPTION_OBSERVED, "INTERCEPTION_OBSERVED"),
    (LOCANO_FLAG_TENSOR_CAPTURE_ENABLED, "TENSOR_CAPTURE_ENABLED"),
    (LOCANO_FLAG_TENSOR_EVENTS_RECEIVED, "TENSOR_EVENTS_RECEIVED"),
    (LOCANO_FLAG_INIT_FAILED, "INIT_FAILED"),
]

# Lifecycle states (LocanoProbeState)
STATE_UNINITIALIZED = 0
STATE_INITIALIZING = 1
STATE_READY = 2
STATE_STOPPING = 3
STATE_STOPPED = 4
STATE_FAILED = 5

STATE_NAMES: dict[int, str] = {
    STATE_UNINITIALIZED: "UNINITIALIZED",
    STATE_INITIALIZING: "INITIALIZING",
    STATE_READY: "READY",
    STATE_STOPPING: "STOPPING",
    STATE_STOPPED: "STOPPED",
    STATE_FAILED: "FAILED",
}

CAP_TENSOR_PAYLOAD = 0x0001
CAP_DIAGNOSTICS = 0x0002
CAP_CAPTURE_CONFIG = 0x0004

# Server -> client payload sizes are exact and validated before allocation.
EXPECTED_SERVER_PAYLOAD: dict[int, int] = {
    MSG_HELLO: 120,
    MSG_TENSOR_EVENT: 4400,
    MSG_CAPTURE_STATUS: 32,
    MSG_SHUTDOWN: 0,
    MSG_HEARTBEAT: 0,
    MSG_DIAGNOSTICS: 3962,
}

HELLO_STRUCT = struct.Struct("<iiiIii32s64s")
CAPTURE_STATUS_STRUCT = struct.Struct("<iiiiQQ")
CAPTURE_CONFIG_STRUCT = struct.Struct("<iiii256s256sii")
TENSOR_EVENT_FIXED_STRUCT = struct.Struct("<iqqiiiq8q128s64sii")
DIAG_FIXED_STRUCT = struct.Struct("<iiiIiiIIQ30Q")
DIAG_STRINGS_STRUCT = struct.Struct(
    "<1024s1024s65s1024s65s64s32s64s64s256s"
)

assert IPC_HEADER_SIZE == 16
assert HELLO_STRUCT.size == 120
assert CAPTURE_STATUS_STRUCT.size == 32
assert CAPTURE_CONFIG_STRUCT.size == 536
assert TENSOR_EVENT_FIXED_STRUCT.size == 304
assert DIAG_FIXED_STRUCT.size + DIAG_STRINGS_STRUCT.size == 3962


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ProbeIPCError(Exception):
    """Base error for locano_probe IPC failures."""


class ProbeProtocolError(ProbeIPCError, ValueError):
    """Malformed or incompatible wire data."""


class ProbeConfigurationError(ValueError, ProbeIPCError):
    """Invalid capture configuration supplied by the caller."""


class ProbeConnectionError(ProbeIPCError):
    """Connection lifecycle failure."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_cstr(raw: bytes, fieldname: str) -> str:
    if b"\x00" not in raw:
        raise ProbeProtocolError(f"{fieldname} is not NUL-terminated")
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def _require_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProbeConfigurationError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise ProbeConfigurationError(f"{name} must be in {minimum}..{maximum}")
    return value


def _validate_utf8_field(name: str, value: str, max_bytes: int) -> bytes:
    if not isinstance(value, str):
        raise ProbeConfigurationError(f"{name} must be a string")
    if "\x00" in value:
        raise ProbeConfigurationError(f"{name} must not contain NUL bytes")
    encoded = value.encode("utf-8")
    if len(encoded) > max_bytes:
        raise ProbeConfigurationError(
            f"{name} is {len(encoded)} UTF-8 bytes; maximum is {max_bytes}"
        )
    return encoded


def validate_op_filter(op_filter: str) -> None:
    """Mirror of locano_validate_capture_config op_filter rules."""
    if not isinstance(op_filter, str):
        raise ProbeConfigurationError("op_filter must be a string")
    if "\x00" in op_filter:
        raise ProbeConfigurationError("op_filter must not contain NUL bytes")
    if op_filter.encode("utf-8") and len(op_filter.encode("utf-8")) > MAX_OP_FILTER_BYTES:
        raise ProbeConfigurationError("op_filter exceeds 255 UTF-8 bytes")
    if op_filter == "":
        return
    for token in op_filter.split(","):
        stripped = token.strip(" \t")
        if not stripped:
            raise ProbeConfigurationError("op_filter contains an empty token")
        if not stripped.isascii() or not stripped.isdigit():
            raise ProbeConfigurationError(f"invalid op_filter token: {token!r}")
        value = int(stripped)
        if value > 1_000_000:
            raise ProbeConfigurationError(f"op_filter token out of range: {value}")
    if op_filter.endswith(","):
        raise ProbeConfigurationError("op_filter has a trailing comma")


def validate_capture_config(
    *,
    enabled: bool,
    max_tensors_per_second: int,
    max_tensor_bytes: int,
    max_pending_events: int,
    name_filter: str,
    op_filter: str,
    capture_cpu: bool,
    capture_cuda: bool,
) -> bytes:
    """Validate and pack a LocanoCaptureConfig (536-byte payload)."""
    if not isinstance(enabled, bool):
        raise ProbeConfigurationError("enabled must be a bool")
    if not isinstance(capture_cpu, bool):
        raise ProbeConfigurationError("capture_cpu must be a bool")
    if not isinstance(capture_cuda, bool):
        raise ProbeConfigurationError("capture_cuda must be a bool")
    rate = _require_int("max_tensors_per_second", max_tensors_per_second, 0, MAX_TENSORS_PER_SECOND)
    max_bytes = _require_int("max_tensor_bytes", max_tensor_bytes, 0, MAX_CAPTURE_BYTES)
    max_pending = _require_int("max_pending_events", max_pending_events, 1, MAX_PENDING_EVENTS)
    name_bytes = _validate_utf8_field("name_filter", name_filter, MAX_NAME_FILTER_BYTES)
    op_bytes = _validate_utf8_field("op_filter", op_filter, MAX_OP_FILTER_BYTES)
    validate_op_filter(op_filter)
    return CAPTURE_CONFIG_STRUCT.pack(
        1 if enabled else 0,
        rate,
        max_bytes,
        max_pending,
        name_bytes,
        op_bytes,
        1 if capture_cpu else 0,
        1 if capture_cuda else 0,
    )


# ---------------------------------------------------------------------------
# Header / Hello / Status
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IpcHeader:
    magic: int
    version: int
    msg_type: int
    payload_size: int


def parse_server_header(raw: bytes) -> IpcHeader:
    if len(raw) != IPC_HEADER_SIZE:
        raise ProbeProtocolError(f"header must be {IPC_HEADER_SIZE} bytes")
    magic, version, msg_type, payload_size = struct.unpack(IPC_HEADER_FORMAT, raw)
    if magic != MAGIC:
        raise ProbeProtocolError(f"invalid header magic 0x{magic:08X}")
    if version != PROTOCOL_VERSION:
        raise ProbeProtocolError(
            f"unsupported protocol version {version} (expected {PROTOCOL_VERSION})"
        )
    if payload_size > MAX_PAYLOAD_SIZE:
        raise ProbeProtocolError(f"payload size {payload_size} exceeds limit")
    expected = EXPECTED_SERVER_PAYLOAD.get(msg_type)
    if expected is None:
        raise ProbeProtocolError(f"unknown/unsupported server message type {msg_type}")
    if payload_size != expected:
        raise ProbeProtocolError(
            f"message type {msg_type} has payload size {payload_size}, expected {expected}"
        )
    return IpcHeader(magic, version, msg_type, payload_size)


@dataclass(frozen=True)
class ProbeHello:
    protocol_version: int
    min_client_version: int
    pid: int
    capabilities: int
    max_payload_size: int
    max_capture_bytes: int
    probe_version: str
    source_commit: str

    @classmethod
    def from_bytes(cls, data: bytes) -> "ProbeHello":
        if len(data) != HELLO_STRUCT.size:
            raise ProbeProtocolError(f"Hello payload must be {HELLO_STRUCT.size} bytes")
        (protocol_version, min_client_version, pid, capabilities,
         max_payload_size, max_capture_bytes, probe_version_raw,
         source_commit_raw) = HELLO_STRUCT.unpack(data)
        if protocol_version <= 0 or min_client_version <= 0:
            raise ProbeProtocolError("Hello contains invalid protocol version bounds")
        if max_payload_size <= 0 or max_payload_size > MAX_PAYLOAD_SIZE:
            raise ProbeProtocolError("Hello contains invalid max_payload_size")
        if max_capture_bytes < 0 or max_capture_bytes > MAX_CAPTURE_BYTES:
            raise ProbeProtocolError("Hello contains invalid max_capture_bytes")
        return cls(
            protocol_version=protocol_version,
            min_client_version=min_client_version,
            pid=pid,
            capabilities=capabilities,
            max_payload_size=max_payload_size,
            max_capture_bytes=max_capture_bytes,
            probe_version=_decode_cstr(probe_version_raw, "probe_version"),
            source_commit=_decode_cstr(source_commit_raw, "source_commit"),
        )


@dataclass(frozen=True)
class ProbeCaptureStatus:
    tensors_captured: int
    events_dropped: int
    capture_enabled: bool
    pending_events: int
    events_sent: int
    events_generated: int

    @classmethod
    def from_bytes(cls, data: bytes) -> "ProbeCaptureStatus":
        if len(data) != CAPTURE_STATUS_STRUCT.size:
            raise ProbeProtocolError(
                f"CaptureStatus payload must be {CAPTURE_STATUS_STRUCT.size} bytes"
            )
        captured, dropped, enabled, pending, sent, generated = CAPTURE_STATUS_STRUCT.unpack(data)
        if captured < 0 or dropped < 0 or pending < 0:
            raise ProbeProtocolError("CaptureStatus contains negative counters")
        if enabled not in (0, 1):
            raise ProbeProtocolError("CaptureStatus capture_enabled must be 0 or 1")
        return cls(captured, dropped, bool(enabled), pending, sent, generated)


# ---------------------------------------------------------------------------
# Tensor events
# ---------------------------------------------------------------------------

@dataclass
class LocanoTensorEvent:
    """A captured tensor event from the native probe."""

    version: int
    timestamp_us: int
    tensor_id: int
    op: int
    type: int
    ndim: int
    nelements: int
    dims: list[int] = field(default_factory=list)
    name: str = ""
    backend: str = ""
    layer_index: int = -1
    capture_size: int = 0
    capture_data: bytes = field(default_factory=b"")

    @property
    def type_name(self) -> str:
        return TENSOR_TYPE_NAMES.get(self.type, f"UNKNOWN({self.type})")

    @classmethod
    def from_bytes(cls, data: bytes) -> "LocanoTensorEvent":
        """Parse a 304-byte fixed event or the padded 4400-byte wire event."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ProbeProtocolError("event payload must be bytes-like")
        raw = bytes(data)
        if len(raw) < TENSOR_EVENT_FIXED_STRUCT.size:
            raise ProbeProtocolError(
                f"event data too short: {len(raw)} bytes "
                f"(minimum {TENSOR_EVENT_FIXED_STRUCT.size})"
            )
        values = TENSOR_EVENT_FIXED_STRUCT.unpack_from(raw, 0)
        (version, timestamp_us, tensor_id, op, type_val, ndim, nelements,
         *rest) = values
        dims = list(rest[:8])
        name_raw = rest[8]
        backend_raw = rest[9]
        layer_index = rest[10]
        capture_size = rest[11]

        if version != PROTOCOL_VERSION:
            raise ProbeProtocolError(
                f"tensor event protocol version {version} != {PROTOCOL_VERSION}"
            )
        if timestamp_us < 0 or tensor_id < 0 or nelements < 0:
            raise ProbeProtocolError("tensor event has negative timestamp/id/nelements")
        if op < -1 or type_val < -1:
            raise ProbeProtocolError("tensor event has invalid op/type value")
        if ndim < 0 or ndim > 4:
            raise ProbeProtocolError(f"tensor event ndim {ndim} out of range 0..4")
        for i in range(8):
            if dims[i] < 0:
                raise ProbeProtocolError(f"tensor event has negative dimension dims[{i}]")
            if i >= ndim and dims[i] != 0:
                raise ProbeProtocolError(f"tensor event has non-zero unused dims[{i}]")
        if layer_index < -1:
            raise ProbeProtocolError("tensor event layer_index must be >= -1")
        if capture_size < 0 or capture_size > MAX_CAPTURE_BYTES:
            raise ProbeProtocolError(
                f"tensor event capture_size {capture_size} out of range 0..{MAX_CAPTURE_BYTES}"
            )
        fixed = TENSOR_EVENT_FIXED_STRUCT.size
        min_len = fixed + capture_size
        if len(raw) not in (min_len, MAX_SCHEDULER_TENSOR_EVENT):
            raise ProbeProtocolError(
                f"tensor event payload length {len(raw)} does not match capture_size "
                f"{capture_size} (expected {min_len} or {MAX_SCHEDULER_TENSOR_EVENT})"
            )
        capture_data = raw[fixed:min_len]
        name = _decode_cstr(name_raw, "tensor event name")
        backend = _decode_cstr(backend_raw, "tensor event backend")
        return cls(
            version=version,
            timestamp_us=timestamp_us,
            tensor_id=tensor_id,
            op=op,
            type=type_val,
            ndim=ndim,
            nelements=nelements,
            dims=dims,
            name=name,
            backend=backend,
            layer_index=layer_index,
            capture_size=capture_size,
            capture_data=capture_data,
        )

    def to_bytes(self) -> bytes:
        """Serialize as the fixed 4400-byte wire event (validates fields)."""
        if self.version != PROTOCOL_VERSION:
            raise ProbeProtocolError("invalid event version for serialization")
        if len(self.dims) != 8:
            raise ProbeProtocolError("event dims must contain exactly 8 entries")
        if self.ndim < 0 or self.ndim > 4:
            raise ProbeProtocolError("event ndim out of range")
        if any(d < 0 for d in self.dims):
            raise ProbeProtocolError("event dims must be non-negative")
        if self.capture_size != len(self.capture_data):
            raise ProbeProtocolError("capture_size does not match capture_data length")
        if self.capture_size > MAX_CAPTURE_BYTES:
            raise ProbeProtocolError("capture_data exceeds maximum size")
        if "\x00" in self.name or "\x00" in self.backend:
            raise ProbeProtocolError("event strings must not contain NUL")
        name_raw = self.name.encode("utf-8")
        backend_raw = self.backend.encode("utf-8")
        if len(name_raw) > 127 or len(backend_raw) > 63:
            raise ProbeProtocolError("event name/backend exceeds fixed field size")
        fixed = TENSOR_EVENT_FIXED_STRUCT.pack(
            self.version,
            self.timestamp_us,
            self.tensor_id,
            self.op,
            self.type,
            self.ndim,
            self.nelements,
            *self.dims,
            name_raw,
            backend_raw,
            self.layer_index,
            self.capture_size,
        )
        return fixed + self.capture_data + b"\x00" * (
            MAX_SCHEDULER_TENSOR_EVENT - len(fixed) - len(self.capture_data)
        )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbeDiagnostics:
    struct_size: int
    protocol_version: int
    state: int
    flags: int
    last_error_component: int
    last_error_operation_id: int
    pid: int
    uptime_ms: int
    last_win32_error: int
    init_attempts: int
    init_failures: int
    original_dll_load_failures: int
    exports_resolved: int
    exports_missing: int
    required_exports_total: int
    optional_exports_total: int
    ipc_connection_attempts: int
    ipc_connections_accepted: int
    ipc_disconnects: int
    ipc_handshake_failures: int
    ipc_handshakes_completed: int
    ipc_server_errors: int
    ipc_start_failures: int
    ipc_messages_sent: int
    ipc_messages_received: int
    ipc_read_failures: int
    ipc_write_failures: int
    ipc_invalid_messages: int
    ipc_bytes_sent: int
    ipc_bytes_received: int
    interception_export_calls: int
    interception_tensor_get_calls: int
    interception_callback_ask_calls: int
    interception_callback_exec_calls: int
    tensor_events_generated: int
    tensor_events_sent: int
    tensor_events_dropped: int
    tensor_capture_failures: int
    pending_events: int
    log_path: str
    proxy_path: str
    proxy_sha256: str
    original_path: str
    original_sha256: str
    original_version: str
    build_version: str
    build_commit: str
    last_error_operation: str
    last_error_message: str

    @property
    def state_name(self) -> str:
        return STATE_NAMES.get(self.state, f"UNKNOWN({self.state})")

    def has_flag(self, flag: int) -> bool:
        return bool(self.flags & flag)

    @property
    def health(self) -> dict[str, bool]:
        return {name: bool(self.flags & bit) for bit, name in FLAG_NAMES}

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["state_name"] = self.state_name
        result["active_flags"] = [name for bit, name in FLAG_NAMES if self.flags & bit]
        result["health"] = self.health
        return result

    @classmethod
    def from_bytes(cls, data: bytes) -> "ProbeDiagnostics":
        expected = DIAG_FIXED_STRUCT.size + DIAG_STRINGS_STRUCT.size
        if len(data) != expected:
            raise ProbeProtocolError(
                f"Diagnostics payload must be {expected} bytes, got {len(data)}"
            )
        fixed = DIAG_FIXED_STRUCT.unpack_from(data, 0)
        (struct_size, protocol_version, state, flags, last_error_component,
         last_error_operation_id, pid, uptime_ms, last_win32_error,
         *counters) = fixed
        if struct_size != expected:
            raise ProbeProtocolError(
                f"Diagnostics struct_size {struct_size} != {expected}"
            )
        if protocol_version != PROTOCOL_VERSION:
            raise ProbeProtocolError(
                f"Diagnostics protocol version {protocol_version} != {PROTOCOL_VERSION}"
            )
        if state not in STATE_NAMES:
            raise ProbeProtocolError(f"Diagnostics has unknown state {state}")
        if any(c < 0 for c in counters):
            raise ProbeProtocolError("Diagnostics contains negative counters")
        strings = DIAG_STRINGS_STRUCT.unpack_from(data, DIAG_FIXED_STRUCT.size)
        labels = (
            "log_path", "proxy_path", "proxy_sha256", "original_path",
            "original_sha256", "original_version", "build_version",
            "build_commit", "last_error_operation", "last_error_message",
        )
        decoded = {
            label: _decode_cstr(raw, f"Diagnostics {label}")
            for label, raw in zip(labels, strings)
        }
        counter_names = (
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
            "tensor_events_dropped", "tensor_capture_failures",
            "pending_events",
        )
        return cls(
            struct_size=struct_size,
            protocol_version=protocol_version,
            state=state,
            flags=flags,
            last_error_component=last_error_component,
            last_error_operation_id=last_error_operation_id,
            pid=pid,
            uptime_ms=uptime_ms,
            last_win32_error=last_win32_error,
            **dict(zip(counter_names, counters)),
            **decoded,
        )
