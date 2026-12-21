"""Test helpers: synthetic GGUF files, HTTP servers, wait loops, fake processes."""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from PySide6.QtCore import Qt

# GGUF value type codes (mirrors local_ai_studio.gguf.reader).
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

_SCALAR = {
    T_UINT8: ("<B", 1),
    T_INT8: ("<b", 1),
    T_UINT16: ("<H", 2),
    T_INT16: ("<h", 2),
    T_UINT32: ("<I", 4),
    T_INT32: ("<i", 4),
    T_FLOAT32: ("<f", 4),
    T_BOOL: ("<?", 1),
    T_UINT64: ("<Q", 8),
    T_INT64: ("<q", 8),
    T_FLOAT64: ("<d", 8),
}


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_value(value_type: int, value: Any) -> bytes:
    if value_type == T_STRING:
        return _pack_string(str(value))
    if value_type == T_ARRAY:
        element_type, items = value
        out = struct.pack("<I", element_type) + struct.pack("<Q", len(items))
        for item in items:
            out += _pack_value(element_type, item)
        return out
    fmt, _size = _SCALAR[value_type]
    return struct.pack(fmt, value)


def _infer_type(value: Any) -> tuple[int, Any]:
    if isinstance(value, bool):
        return T_BOOL, value
    if isinstance(value, str):
        return T_STRING, value
    if isinstance(value, int):
        if value < 0:
            return T_INT32, value
        if value <= 0xFFFFFFFF:
            return T_UINT32, value
        return T_UINT64, value
    if isinstance(value, float):
        return T_FLOAT32, value
    if isinstance(value, (list, tuple)):
        if not value:
            return T_ARRAY, (T_UINT32, [])
        element_type, first = _infer_type(value[0])
        if element_type == T_INT32 and first >= 0:
            element_type = T_UINT32
        items = [first] + [_infer_type(item)[1] for item in value[1:]]
        return T_ARRAY, (element_type, items)
    raise TypeError(f"Unsupported GGUF metadata value: {value!r}")


DEFAULT_METADATA: dict[str, Any] = {
    "general.architecture": "qwen2",
    "general.name": "Tiny Test Model",
    "general.size_label": "1.5B",
    "general.file_type": 15,
    "qwen2.context_length": 32768,
    "qwen2.embedding_length": 1536,
    "qwen2.block_count": 28,
    "qwen2.attention.head_count": 12,
    "qwen2.attention.head_count_kv": [2, 2, 2, 2],
    "qwen2.attention.key_length": 128,
    "qwen2.attention.value_length": 128,
    "tokenizer.ggml.model": "gpt2",
}

DEFAULT_TENSORS: list[tuple[str, tuple[int, ...]]] = [
    ("token_embd.weight", (151936, 1536)),
    ("blk.0.attn_q.weight", (1536, 1536)),
]


def write_gguf(
    path: str | Path,
    *,
    version: int = 3,
    metadata: dict[str, Any] | None = None,
    tensors: Iterable[tuple[str, tuple[int, ...]]] | None = None,
    magic: bytes = b"GGUF",
    chat_template: str = "",
    padding: int = 32,
) -> Path:
    """Write a minimal but structurally valid GGUF v2/v3 file for parsing tests.

    Metadata values may be plain Python values or ``(type_code, value)`` tuples.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(DEFAULT_METADATA if metadata is None else metadata)
    if chat_template:
        meta["tokenizer.chat_template"] = chat_template
    tensor_list = list(DEFAULT_TENSORS if tensors is None else tensors)

    out = bytearray()
    out += magic
    out += struct.pack("<I", version)
    out += struct.pack("<Q", len(tensor_list))
    out += struct.pack("<Q", len(meta))
    for key, raw in meta.items():
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], int):
            value_type, value = raw
        else:
            value_type, value = _infer_type(raw)
        out += _pack_string(key)
        out += struct.pack("<I", value_type)
        out += _pack_value(value_type, value)
    for name, dims in tensor_list:
        out += _pack_string(name)
        out += struct.pack("<I", len(dims))
        for dim in dims:
            out += struct.pack("<Q", int(dim))
        out += struct.pack("<I", 0)  # ggml type (F32)
        out += struct.pack("<Q", 0)  # data offset
    out += b"\0" * max(0, padding)
    target.write_bytes(bytes(out))
    return target


def free_port(host: str = "127.0.0.1") -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    last_error: OSError | None = None
    for _attempt in range(50):
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, 0))
            except OSError as exc:  # Windows occasionally hands out a blocked ephemeral port
                last_error = exc
                time.sleep(0.02)
                continue
            return int(sock.getsockname()[1])
    raise AssertionError(f"Could not find a free port on {host}: {last_error}")


def wait_until(
    predicate: Callable[[], bool],
    timeout: float = 8.0,
    interval: float = 0.01,
    message: str = "",
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    if predicate():
        return True
    raise AssertionError(f"Timed out after {timeout:.1f}s waiting for {message or predicate}")


def direct(signal: Any, callback: Callable[..., Any]) -> Any:
    """Connect a Qt signal so the callback runs on the emitting (worker) thread.

    Tests do not run a Qt event loop, so the default queued delivery would drop
    cross-thread signals.
    """
    signal.connect(callback, Qt.ConnectionType.DirectConnection)
    return callback


def make_caps(executable: str, flags: Iterable[str] | None = None, **overrides: Any):
    from local_ai_studio.backends.base import BackendCapabilities

    default_flags = {
        "--model", "-m", "--host", "--port", "-c", "--ctx-size", "-ngl",
        "--gpu-layers", "-t", "--threads", "-np", "--parallel", "-b",
        "--batch-size", "-ub", "--ubatch-size", "-fa", "--flash-attn",
        "-a", "--alias", "-lv", "--verbosity", "--no-webui",
    }
    values = dict(
        backend_id="llama_cpp",
        executable=executable,
        ok=True,
        version="1.2.0-test",
        flags=set(default_flags if flags is None else flags),
        help_text="",
        error="",
        probed_at=time.time(),
    )
    values.update(overrides)
    return BackendCapabilities(**values)


def make_model_file(path: str | Path, size: int = 4096) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"GGUF" + b"\0" * max(0, size - 4))
    return target


def sse(payloads: Iterable[Any], *, done: bool = True) -> bytes:
    """Encode JSON payloads as an SSE response body."""
    lines: list[str] = []
    for payload in payloads:
        if isinstance(payload, str):
            text = payload
        else:
            text = json.dumps(payload)
        lines.append(f"data: {text}\n\n")
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")
