"""Encrypted secret storage tests (real Windows DPAPI round-trip)."""

from __future__ import annotations

import json
import sys

import pytest

from local_ai_studio.data.secrets import SecretStore, SecretStoreError, dpapi_protect, dpapi_unprotect
from local_ai_studio.paths import secrets_file


def test_roundtrip_and_persistence(isolated_home):
    store = SecretStore()
    assert store.path == secrets_file()
    assert store.get_secret("hf_token") is None
    assert store.has_secret("hf_token") is False

    store.set_secret("hf_token", "hf_abcdefghijklmnopqrstuvwxyz")
    assert store.get_secret("hf_token") == "hf_abcdefghijklmnopqrstuvwxyz"
    assert store.has_secret("hf_token") is True
    assert store.path.exists()

    # A fresh instance (new process equivalent) decrypts the same value.
    fresh = SecretStore()
    assert fresh.get_secret("hf_token") == "hf_abcdefghijklmnopqrstuvwxyz"


def test_plaintext_token_is_never_written_to_disk(isolated_home):
    token = "hf_SUPERSECRETTOKEN1234567890"
    store = SecretStore()
    store.set_secret("hf_token", token)
    raw = store.path.read_bytes()
    assert token.encode("utf-8") not in raw
    text = store.path.read_text(encoding="utf-8")
    assert "hf_token" not in text
    envelope = json.loads(text)
    assert envelope["scheme"] == "dpapi"
    assert envelope["v"] == 1


@pytest.mark.skipif(sys.platform != "win32", reason="DPAPI is Windows-only")
def test_dpapi_blob_differs_and_decrypts():
    plain = b"local-ai-studio secret payload"
    blob = dpapi_protect(plain)
    assert blob != plain
    assert dpapi_unprotect(blob) == plain
    with pytest.raises(SecretStoreError):
        dpapi_unprotect(b"not a valid protected blob")


def test_delete_and_overwrite(isolated_home):
    store = SecretStore()
    store.set_secret("a", "one")
    store.set_secret("b", "two")
    store.set_secret("a", "three")
    assert store.get_secret("a") == "three"

    store.delete_secret("a")
    assert store.get_secret("a") is None
    assert store.get_secret("b") == "two"
    store.delete_secret("missing")  # no error

    store.delete_secret("b")
    assert not store.path.exists()
    assert SecretStore().get_secret("b") is None


def test_corrupted_store_fails_closed(isolated_home):
    store = SecretStore()
    store.path.write_text("this is not encrypted json", encoding="utf-8")
    assert store.get_secret("hf_token") is None
    assert store.has_secret("hf_token") is False
    # The file is kept for inspection rather than silently destroyed.
    assert store.path.exists()

    # A new key can be saved afterwards, replacing the corrupt file.
    store.set_secret("hf_token", "fresh")
    assert SecretStore().get_secret("hf_token") == "fresh"


def test_corrupted_ciphertext_fails_closed(isolated_home):
    store = SecretStore()
    store.set_secret("hf_token", "fresh")
    envelope = json.loads(store.path.read_text(encoding="utf-8"))
    envelope["data"] = "AAAA"
    store.path.write_text(json.dumps(envelope), encoding="utf-8")

    fresh = SecretStore()
    assert fresh.get_secret("hf_token") is None


def test_mask():
    assert SecretStore.mask("") == ""
    assert SecretStore.mask("abc") == "•••"
    assert SecretStore.mask("hf_1234567890") == "••••••••7890"
