"""Locano Probe IPC Client - Python client for native DLL communication.

Communicates with locano_probe.dll via Windows named pipes.
Protocol version 1.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)

# Protocol constants
PIPE_NAME = r"\\.\pipe\locano_probe"
PROTOCOL_VERSION = 1
MAGIC = 0x4C4F434E  # "LOCN"

# Message types
MSG_HELLO = 0
MSG_HELLO_ACK = 1
MSG_TENSOR_EVENT = 2
MSG_CAPTURE_CONFIG = 3
MSG_CAPTURE_STATUS = 4
MSG_SHUTDOWN = 5
MSG_HEARTBEAT = 6

# Tensor types (mirrors LocanoTensorType in C++)
TENSOR_TYPE_F32 = 0
TENSOR_TYPE_F16 = 1
TENSOR_TYPE_Q4_0 = 2
TENSOR_TYPE_Q4_1 = 3
TENSOR_TYPE_Q5_0 = 6
TENSOR_TYPE_Q5_1 = 7
TENSOR_TYPE_Q8_0 = 8
TENSOR_TYPE_Q16 = 32
TENSOR_TYPE_I32 = 29
TENSOR_TYPE_UNKNOWN = -1

# IPC header (packed, 16 bytes)
IPC_HEADER_FORMAT = "<IIII"
IPC_HEADER_SIZE = 16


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

    @classmethod
    def from_bytes(cls, data: bytes) -> "LocanoTensorEvent":
        """Parse a LocanoTensorEvent from raw bytes."""
        if len(data) < IPC_HEADER_SIZE + 128:  # minimum event size
            raise ValueError(f"Event data too short: {len(data)} bytes")

        # Parse fixed fields
        offset = 0
        version = struct.unpack_from("<i", data, offset)[0]; offset += 4
        timestamp_us = struct.unpack_from("<q", data, offset)[0]; offset += 8
        tensor_id = struct.unpack_from("<q", data, offset)[0]; offset += 8
        op = struct.unpack_from("<i", data, offset)[0]; offset += 4
        type_val = struct.unpack_from("<i", data, offset)[0]; offset += 4
        ndim = struct.unpack_from("<i", data, offset)[0]; offset += 4
        nelements = struct.unpack_from("<q", data, offset)[0]; offset += 8

        dims = []
        for _ in range(8):
            d = struct.unpack_from("<q", data, offset)[0]; offset += 8
            dims.append(d)

        # name[128]
        name_raw = data[offset:offset + 128]; offset += 128
        name = name_raw.split(b"\x00")[0].decode("utf-8", errors="replace")

        # backend[64]
        backend_raw = data[offset:offset + 64]; offset += 64
        backend = backend_raw.split(b"\x00")[0].decode("utf-8", errors="replace")

        layer_index = struct.unpack_from("<i", data, offset)[0]; offset += 4
        capture_size = struct.unpack_from("<i", data, offset)[0]; offset += 4

        capture_data = data[offset:offset + capture_size]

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


class ProbeIPCClient:
    """Client for communicating with locano_probe.dll via named pipe."""

    def __init__(self, pipe_name: str = PIPE_NAME, timeout_ms: int = 5000):
        self.pipe_name = pipe_name
        self.timeout_ms = timeout_ms
        self._pipe: Optional[int] = None
        self._connected = False
        self._lock = threading.Lock()
        self._callback: Optional[Callable[[LocanoTensorEvent], None]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stop_reader = threading.Event()

        # Windows API
        self._kernel32 = ctypes.windll.kernel32
        self._CreateFileW = self._kernel32.CreateFileW
        self._CreateFileW.restype = ctypes.wintypes.HANDLE
        self._CreateFileW.argtypes = [
            ctypes.wintypes.LPCWSTR,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.LPVOID,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.HANDLE,
        ]

        self._CloseHandle = self._kernel32.CloseHandle
        self._CloseHandle.restype = ctypes.wintypes.BOOL
        self._CloseHandle.argtypes = [ctypes.wintypes.HANDLE]

        self._ReadFile = self._kernel32.ReadFile
        self._ReadFile.restype = ctypes.wintypes.BOOL
        self._ReadFile.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.wintypes.LPVOID,
            ctypes.wintypes.DWORD,
            ctypes.POINTER(ctypes.wintypes.DWORD),
            ctypes.wintypes.LPVOID,
        ]

        self._WriteFile = self._kernel32.WriteFile
        self._WriteFile.restype = ctypes.wintypes.BOOL
        self._WriteFile.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.wintypes.LPCVOID,
            ctypes.wintypes.DWORD,
            ctypes.POINTER(ctypes.wintypes.DWORD),
            ctypes.wintypes.LPVOID,
        ]

        self._ConnectNamedPipe = self._kernel32.ConnectNamedPipe
        self._ConnectNamedPipe.restype = ctypes.wintypes.BOOL
        self._ConnectNamedPipe.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.wintypes.LPVOID,
        ]

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> bool:
        """Connect to the probe's named pipe."""
        if self._connected:
            return True

        try:
            self._pipe = self._CreateFileW(
                self.pipe_name,
                0xC0000000,  # GENERIC_READ | GENERIC_WRITE
                0,
                None,
                3,  # OPEN_EXISTING
                0,
                None,
            )
            if self._pipe == -1 or self._pipe is None:
                log.debug("Could not connect to probe pipe (probe may not be loaded)")
                return False

            self._connected = True
            self._stop_reader.clear()
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()
            log.info("Connected to locano_probe IPC pipe")
            return True
        except Exception as exc:
            log.debug(f"IPC connect failed: {exc}")
            self._connected = False
            self._pipe = None
            return False

    def disconnect(self) -> None:
        """Disconnect from the probe."""
        self._stop_reader.set()
        self._connected = False
        if self._pipe is not None:
            try:
                self._CloseHandle(self._pipe)
            except Exception:
                pass
            self._pipe = None

    def _reader_loop(self) -> None:
        """Read messages from the pipe."""
        while not self._stop_reader.is_set() and self._connected:
            header_data = self._read_exact(IPC_HEADER_SIZE)
            if header_data is None:
                break

            magic, version, msg_type, payload_size = struct.unpack(
                IPC_HEADER_FORMAT, header_data
            )

            if magic != MAGIC:
                log.warning(f"Bad magic in IPC message: {hex(magic)}")
                break

            payload = self._read_exact(payload_size) if payload_size > 0 else b""
            if payload is None:
                break

            self._handle_message(msg_type, payload)

        self._connected = False

    def _read_exact(self, size: int) -> Optional[bytes]:
        """Read exactly `size` bytes from the pipe."""
        if self._pipe is None:
            return None
        chunks = []
        remaining = size
        while remaining > 0:
            buf = ctypes.create_string_buffer(remaining)
            read = ctypes.wintypes.DWORD(0)
            ok = self._ReadFile(self._pipe, buf, remaining, ctypes.byref(read), None)
            if not ok or read.value == 0:
                return None
            chunks.append(buf.raw[:read.value])
            remaining -= read.value
        return b"".join(chunks)

    def _handle_message(self, msg_type: int, payload: bytes) -> None:
        """Handle an incoming IPC message."""
        if msg_type == MSG_HELLO:
            log.debug("Received probe hello")
            self._send_message(MSG_HELLO_ACK, b"")
        elif msg_type == MSG_TENSOR_EVENT:
            try:
                event = LocanoTensorEvent.from_bytes(payload)
                if self._callback:
                    self._callback(event)
            except Exception as exc:
                log.error(f"Failed to parse tensor event: {exc}")
        elif msg_type == MSG_CAPTURE_STATUS:
            pass
        elif msg_type == MSG_SHUTDOWN:
            self._connected = False

    def _send_message(self, msg_type: int, payload: bytes) -> bool:
        """Send a message to the probe."""
        if not self._connected or self._pipe is None:
            return False

        header = struct.pack(
            IPC_HEADER_FORMAT,
            MAGIC,
            PROTOCOL_VERSION,
            msg_type,
            len(payload),
        )

        with self._lock:
            try:
                buf = ctypes.create_string_buffer(header + payload)
                written = ctypes.wintypes.DWORD(0)
                ok = self._WriteFile(
                    self._pipe, buf, len(header + payload),
                    ctypes.byref(written), None,
                )
                return ok != 0
            except Exception as exc:
                log.debug(f"IPC send failed: {exc}")
                self._connected = False
                return False

    def set_callback(self, callback: Callable[[LocanoTensorEvent], None]) -> None:
        """Set the callback for tensor events."""
        self._callback = callback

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
    ) -> bool:
        """Send capture configuration to the probe."""
        config = struct.pack(
            "<iiii256s256sii",
            1 if enabled else 0,
            max_tensors_per_second,
            max_tensor_bytes,
            max_pending_events,
            name_filter.encode("utf-8")[:255],
            op_filter.encode("utf-8")[:255],
            1 if capture_cpu else 0,
            1 if capture_cuda else 0,
        )
        return self._send_message(MSG_CAPTURE_CONFIG, config)

    def shutdown(self) -> None:
        """Shutdown the probe connection."""
        self._send_message(MSG_SHUTDOWN, b"")
        self.disconnect()


# ============================================================================
# High-level wrapper for Locano Neural Studio integration
# ============================================================================

class ProbeManager:
    """Manages the probe lifecycle and integrates with Locano's Neural Studio."""

    def __init__(self) -> None:
        self._client = ProbeIPCClient()
        self._events: list[LocanoTensorEvent] = []
        self._max_events = 1000
        self._capabilities: dict[str, Any] = {}
        self._callback: Optional[Callable[[LocanoTensorEvent], None]] = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def events(self) -> list[LocanoTensorEvent]:
        return list(self._events)

    def set_event_callback(self, callback: Callable[[LocanoTensorEvent], None]) -> None:
        """Set a callback for incoming tensor events."""
        self._callback = callback
        self._client.set_callback(self._on_event)

    def _on_event(self, event: LocanoTensorEvent) -> None:
        """Internal event handler."""
        with self._lock():
            self._events.append(event)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events:]
        if self._callback:
            self._callback(event)

    def _lock(self) -> threading.Lock:
        if not hasattr(self, "_events_lock"):
            self._events_lock = threading.Lock()
        return self._events_lock

    def connect(self) -> bool:
        """Connect to the probe."""
        ok = self._client.connect()
        self._connected = ok
        return ok

    def disconnect(self) -> None:
        """Disconnect from the probe."""
        self._client.shutdown()
        self._connected = False

    def configure_capture(self, **kwargs: Any) -> bool:
        """Configure tensor capture."""
        return self._client.configure_capture(**kwargs)

    def get_capture_status(self) -> dict[str, int]:
        """Get capture status from probe."""
        # Would need to implement CaptureStatus response parsing
        return {
            "tensors_captured": len(self._events),
            "events_dropped": 0,
        }

    def shutdown(self) -> None:
        """Shutdown the probe manager."""
        self.disconnect()

    def get_recent_events(self, limit: int = 100) -> list[LocanoTensorEvent]:
        """Get recent tensor events."""
        with self._lock():
            return list(self._events[-limit:])

    def is_available(self) -> bool:
        """Check if the probe is available (DLL loaded and pipe accessible)."""
        return self._client.connect()


# Global instance
_probe_manager: Optional[ProbeManager] = None


def get_probe_manager() -> ProbeManager:
    """Get the global probe manager instance."""
    global _probe_manager
    if _probe_manager is None:
        _probe_manager = ProbeManager()
    return _probe_manager


def shutdown_probe() -> None:
    """Shutdown the global probe manager."""
    global _probe_manager
    if _probe_manager is not None:
        _probe_manager.shutdown()
        _probe_manager = None
