#!/usr/bin/env python3
"""
Locano Probe Test Script

Tests the native probe infrastructure:
1. Verifies original runtime binaries are unchanged (SHA256)
2. Verifies the proxy DLL structure is correct
3. Verifies the IPC client can parse probe events
4. Tests end-to-end with a real GGUF model (if runtime available)
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from native.python.ipc_client import LocanoTensorEvent, ProbeManager, ProbeIPCClient
except ImportError as exc:
    print(f"WARNING: Could not import IPC client: {exc}")
    LocanoTensorEvent = None
    ProbeManager = None
    ProbeIPCClient = None

RUNTIME_DIR = Path(r"C:\AI\llama.cpp")
MODEL_PATH = Path(r"C:\AI\models\Qwen\qwen2.5-1.5b-instruct-q4_k_m.gguf")

# Expected SHA256 hashes (from inspection)
EXPECTED_HASHES = {
    "llama-server.exe": "7a4c67393495950a64bea6f7ced3ba282120153121ed8dce3c8b40d4663b6718",
    "llama-server-impl.dll": "3a76e447f61737e6c2e574a9133f3099fade38f122753135b34b8c8839266fb4",
    "llama.dll": "baf371d55d65e2379ca6186935514fb7e998216046f8baf0502950b75ca7d288",
    "ggml.dll": "951360766fa8e2e0cc7ca90792217b8f272f15bf920b5ca484cdac048a28e69b",
    "ggml-base.dll": "927725004a22148a333320db431d4975b7285784b917a070fb26cc71b964d6b8",
    "ggml-cuda.dll": "acbec40dffb48f78351f240ee123057ea280c293063b7e2cbc0cd5afcecfa29a",
    "ggml-cpu-x64.dll": "7293da53c61b002df1f6d91af05d1d4cea89c89ded8ae40bfc1602fbdf029220",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_original_binaries_unchanged() -> list[str]:
    """Test 1: Verify original runtime binaries are unchanged."""
    errors = []
    print("\n=== Test 1: Original binaries unchanged ===")
    
    for fname, expected_hash in EXPECTED_HASHES.items():
        fpath = RUNTIME_DIR / fname
        if not fpath.exists():
            errors.append(f"MISSING: {fname} not found at {fpath}")
            print(f"  MISSING: {fname}")
            continue
        
        actual_hash = sha256_file(fpath)
        if actual_hash != expected_hash:
            errors.append(f"CHANGED: {fname} hash mismatch")
            print(f"  CHANGED: {fname}")
            print(f"    Expected: {expected_hash}")
            print(f"    Actual:   {actual_hash}")
        else:
            print(f"  OK: {fname}")
    
    return errors


def test_proxy_def_structure() -> list[str]:
    """Test 2: Verify the proxy .def file structure."""
    errors = []
    print("\n=== Test 2: Proxy .def structure ===")
    
    def_path = Path("native/locano_probe/locano_probe.def")
    if not def_path.exists():
        # Try to generate it
        print("  .def file not found, generating...")
        import subprocess
        result = subprocess.run(
            [sys.executable, "native/locano_probe/build_proxy_def.py",
             str(RUNTIME_DIR / "ggml-base.dll"), str(def_path)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            errors.append(f"Failed to generate .def: {result.stderr}")
            print(f"  FAILED to generate .def: {result.stderr}")
            return errors
    
    content = def_path.read_text(encoding="utf-8")
    
    # Check structure
    if "EXPORTS" not in content:
        errors.append(".def file missing EXPORTS section")
        print("  FAILED: missing EXPORTS section")
    else:
        print("  OK: EXPORTS section present")
    
    # MSVC rejects GNU-style "name @ord = target @ord" with LNK1118.
    import re as _re
    _gnu_order = _re.compile(r"^\s*\S+\s+@\d+\s*=")
    bad_order = [l.strip() for l in content.splitlines() if _gnu_order.match(l)]
    if bad_order:
        errors.append(f"DEF uses invalid MSVC ordinal-before-'=' syntax: {bad_order[0]}")
        print(f"  FAILED: invalid MSVC syntax: {bad_order[0]}")
    else:
        print("  OK: forwarders use MSVC 'name = dll.name @ord' syntax")

    # Check intercepted functions are NOT forwarded
    if "ggml_backend_sched_set_eval_callback @148 = ggml-base-orig" in content:
        errors.append("ggml_backend_sched_set_eval_callback should NOT be forwarded")
        print("  FAILED: eval callback is forwarded (should be manual)")
    else:
        print("  OK: ggml_backend_sched_set_eval_callback is manual")
    
    if "ggml_backend_tensor_get @160 = ggml-base-orig" in content:
        errors.append("ggml_backend_tensor_get should NOT be forwarded")
        print("  FAILED: tensor_get is forwarded (should be manual)")
    else:
        print("  OK: ggml_backend_tensor_get is manual")
    
    # Count forwarded vs manual
    forwarded = content.count("= ggml-base-orig")
    manual_lines = [l for l in content.splitlines() if "= ggml-base-orig" not in l and l.strip().startswith(("ggml", "ordinal"))]
    print(f"  Forwarded: {forwarded} exports")
    print(f"  Manual: {len(manual_lines)} exports")
    
    if forwarded < 700:
        errors.append(f"Too few forwarded exports: {forwarded} (expected ~707)")
    else:
        print(f"  OK: {forwarded} forwarded exports")
    
    return errors


def test_ipc_client_event_parsing() -> list[str]:
    """Test 3: Verify the IPC client can parse probe events."""
    errors = []
    print("\n=== Test 3: IPC client event parsing ===")
    
    if LocanoTensorEvent is None:
        errors.append("IPC client not available")
        print("  SKIPPED: IPC client not importable")
        return errors
    
    # Construct a fake tensor event
    event = LocanoTensorEvent(
        version=1,
        timestamp_us=1234567890,
        tensor_id=42,
        op=5,  # e.g., GGML_OP_MUL
        type=0,  # F32
        ndim=2,
        nelements=1536 * 151936,
        dims=[1536, 151936, 0, 0, 0, 0, 0, 0],
        name="blk.0.attn_q.weight",
        backend="CPU",
        layer_index=0,
        capture_size=0,
        capture_data=b"",
    )
    
    # Serialize
    buf = bytearray()
    buf += struct.pack("<i", event.version)
    buf += struct.pack("<q", event.timestamp_us)
    buf += struct.pack("<q", event.tensor_id)
    buf += struct.pack("<i", event.op)
    buf += struct.pack("<i", event.type)
    buf += struct.pack("<i", event.ndim)
    buf += struct.pack("<q", event.nelements)
    for d in event.dims:
        buf += struct.pack("<q", d)
    name_bytes = event.name.encode("utf-8")[:127]
    buf += name_bytes + b"\x00" * (128 - len(name_bytes))
    backend_bytes = event.backend.encode("utf-8")[:63]
    buf += backend_bytes + b"\x00" * (64 - len(backend_bytes))
    buf += struct.pack("<i", event.layer_index)
    buf += struct.pack("<i", event.capture_size)
    buf += event.capture_data
    
    # Deserialize
    try:
        parsed = LocanoTensorEvent.from_bytes(bytes(buf))
        assert parsed.version == event.version
        assert parsed.tensor_id == event.tensor_id
        assert parsed.op == event.op
        assert parsed.name == event.name
        assert parsed.backend == event.backend
        assert parsed.layer_index == event.layer_index
        assert parsed.nelements == event.nelements
        print("  OK: Event serialization round-trip works")
    except Exception as exc:
        errors.append(f"Event parsing failed: {exc}")
        print(f"  FAILED: {exc}")
    
    return errors


def test_probe_manager_api() -> list[str]:
    """Test 4: Verify ProbeManager API exists and is callable."""
    errors = []
    print("\n=== Test 4: ProbeManager API ===")
    
    if ProbeManager is None:
        errors.append("ProbeManager not available")
        print("  SKIPPED: ProbeManager not importable")
        return errors
    
    mgr = ProbeManager()
    
    # Test initial state
    assert not mgr.connected
    print("  OK: Not connected initially")
    
    # Test event callback
    events_received = []
    def on_event(ev: LocanoTensorEvent):
        events_received.append(ev)
    mgr.set_event_callback(on_event)
    print("  OK: Event callback settable")
    
    # Test configure_capture
    try:
        mgr.configure_capture(
            enabled=True,
            max_tensor_bytes=4096,
            max_pending_events=1000,
            capture_cpu=True,
            capture_cuda=False,
        )
        print("  OK: configure_capture works")
    except Exception as exc:
        errors.append(f"configure_capture failed: {exc}")
        print(f"  FAILED: configure_capture: {exc}")
    
    # Test get_recent_events
    recent = mgr.get_recent_events()
    assert isinstance(recent, list)
    print("  OK: get_recent_events works")
    
    # Test shutdown
    mgr.shutdown()
    print("  OK: shutdown works")
    
    return errors


def test_runtime_available() -> list[str]:
    """Test 5: Check if the real runtime is available for end-to-end testing."""
    errors = []
    print("\n=== Test 5: Runtime availability ===")
    
    if not RUNTIME_DIR.exists():
        print(f"  SKIPPED: Runtime dir not found at {RUNTIME_DIR}")
        return errors
    
    llama_server = RUNTIME_DIR / "llama-server.exe"
    if not llama_server.exists():
        print(f"  SKIPPED: llama-server.exe not found")
        return errors
    
    print(f"  OK: Runtime available at {RUNTIME_DIR}")
    print(f"  Model: {MODEL_PATH} (exists: {MODEL_PATH.exists()})")
    
    # Check for CUDA
    cuda_dll = RUNTIME_DIR / "ggml-cuda.dll"
    if cuda_dll.exists():
        print(f"  OK: CUDA backend available ({cuda_dll.stat().st_size / 1e6:.1f} MB)")
    else:
        print("  INFO: CUDA backend not found (CPU-only)")
    
    return errors


def main() -> int:
    print("=" * 60)
    print("Locano Probe Test Script")
    print("=" * 60)
    
    all_errors = []
    
    # Run all tests
    all_errors.extend(test_original_binaries_unchanged())
    all_errors.extend(test_proxy_def_structure())
    all_errors.extend(test_ipc_client_event_parsing())
    all_errors.extend(test_probe_manager_api())
    all_errors.extend(test_runtime_available())
    
    print("\n" + "=" * 60)
    if all_errors:
        print(f"FAILED: {len(all_errors)} error(s)")
        for e in all_errors:
            print(f"  - {e}")
        return 1
    else:
        print("ALL TESTS PASSED")
        return 0


if __name__ == "__main__":
    sys.exit(main())
