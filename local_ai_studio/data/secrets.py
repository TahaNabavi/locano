"""Secret storage for Hugging Face access tokens.

On Windows, secrets are encrypted with DPAPI (``CryptProtectData``) under the
current user account. Only ciphertext is written to disk, in ``secrets.dat``;
tokens never appear in settings, the database, or logs. On other platforms a
best-effort file with owner-only permissions is used.
"""

from __future__ import annotations

import base64
import ctypes
import json
import logging
import os
import sys
import threading
from ctypes import wintypes
from pathlib import Path

from ..paths import secrets_file

log = logging.getLogger(__name__)

_ENTROPY = b"LocalAIStudio::secrets::v1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01


class SecretStoreError(Exception):
    pass


if sys.platform == "win32":
    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    _crypt32 = ctypes.windll.crypt32
    _kernel32 = ctypes.windll.kernel32
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p
    _crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB), wintypes.LPCWSTR, ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DATA_BLOB),
    ]
    _crypt32.CryptProtectData.restype = wintypes.BOOL
    _crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB), ctypes.POINTER(wintypes.LPWSTR), ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DATA_BLOB),
    ]
    _crypt32.CryptUnprotectData.restype = wintypes.BOOL


def _make_blob(data: bytes) -> tuple["_DATA_BLOB", ctypes.Array[ctypes.c_char]]:
    buffer = ctypes.create_string_buffer(data, len(data))
    blob = _DATA_BLOB(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))
    return blob, buffer


def dpapi_protect(data: bytes) -> bytes:
    if sys.platform != "win32":
        raise SecretStoreError("DPAPI is only available on Windows")
    blob_in, _buf_in = _make_blob(data)
    entropy, _buf_ent = _make_blob(_ENTROPY)
    blob_out = _DATA_BLOB()
    ok = _crypt32.CryptProtectData(
        ctypes.byref(blob_in), "Locano AI Studio", ctypes.byref(entropy),
        None, None, _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(blob_out),
    )
    if not ok:
        raise SecretStoreError("Windows DPAPI encryption failed")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        _kernel32.LocalFree(blob_out.pbData)


def dpapi_unprotect(data: bytes) -> bytes:
    if sys.platform != "win32":
        raise SecretStoreError("DPAPI is only available on Windows")
    blob_in, _buf_in = _make_blob(data)
    entropy, _buf_ent = _make_blob(_ENTROPY)
    blob_out = _DATA_BLOB()
    ok = _crypt32.CryptUnprotectData(
        ctypes.byref(blob_in), None, ctypes.byref(entropy),
        None, None, _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(blob_out),
    )
    if not ok:
        raise SecretStoreError("Windows DPAPI decryption failed (different user or corrupted store)")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        _kernel32.LocalFree(blob_out.pbData)


class SecretStore:
    """Small encrypted key/value store. Values are only ever held in memory."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or secrets_file()
        self._lock = threading.Lock()
        self._cache: dict[str, str] | None = None

    def _load(self) -> dict[str, str]:
        if self._cache is not None:
            return self._cache
        if not self.path.exists():
            self._cache = {}
            return self._cache
        try:
            envelope = json.loads(self.path.read_text(encoding="utf-8"))
            raw = base64.b64decode(envelope["data"])
            plaintext = dpapi_unprotect(raw)
            data = json.loads(plaintext.decode("utf-8"))
            self._cache = data if isinstance(data, dict) else {}
        except Exception as exc:  # corrupted store: fail closed, keep file for inspection
            log.warning("Secret store could not be decrypted: %s", exc)
            self._cache = {}
        return self._cache

    def _flush(self) -> None:
        data = self._cache or {}
        if not data:
            try:
                if self.path.exists():
                    self.path.unlink()
            except OSError:
                pass
            return
        plaintext = json.dumps(data).encode("utf-8")
        envelope = {"v": 1, "scheme": "dpapi", "data": base64.b64encode(dpapi_protect(plaintext)).decode("ascii")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(envelope), encoding="utf-8")
        os.replace(tmp, self.path)

    def set_secret(self, name: str, value: str) -> None:
        with self._lock:
            data = dict(self._load())
            data[name] = value
            self._cache = data
            self._flush()

    def get_secret(self, name: str) -> str | None:
        with self._lock:
            return self._load().get(name)

    def delete_secret(self, name: str) -> None:
        with self._lock:
            data = dict(self._load())
            if name in data:
                del data[name]
                self._cache = data
                self._flush()

    def has_secret(self, name: str) -> bool:
        return bool(self.get_secret(name))

    @staticmethod
    def mask(value: str) -> str:
        if not value:
            return ""
        return "•" * 8 + value[-4:] if len(value) > 8 else "•" * len(value)
