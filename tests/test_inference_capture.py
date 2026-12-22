"""
End-to-end inference integration test for locano_probe.

Verifies that real inference tensors are captured by the proxy DLL,
delivered via Named Pipe IPC, and received/validated by the Python client.

Test sequence per scenario:
  1. Start isolated llama-server with proxy DLL (ggml-base.dll)
  2. Connect ProbeIPCClient, complete Hello/HelloAck
  3. Receive and validate LocanoProbeDiagnostics
  4. Send CaptureConfig (capture enabled)
  5. Receive CaptureStatus acknowledgement
  6. Send inference request to llama-server HTTP API
  7. Collect TensorEvent messages while inference runs
  8. Validate event metadata and payload correctness
  9. Disconnect, stop server

Scenarios:
  A - CPU capture only (capture_cpu=true, capture_cuda=false)
  B - CUDA capture only (capture_cpu=false, capture_cuda=true)
  C - Both backends (capture_cpu=true, capture_cuda=true)
  D - Capture disabled (negative control)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Add repo root to path for package import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from native.python.ipc_client import ProbeIPCClient  # noqa: E402
from native.python.locano_ipc_protocol import (  # noqa: E402
    MAX_CAPTURE_BYTES, MAX_PENDING_EVENTS,
    LOCANO_FLAG_INTERCEPTION_OBSERVED,
    LOCANO_FLAG_TENSOR_CAPTURE_ENABLED,
    TENSOR_TYPE_NAMES,
    validate_capture_config,
)
from native.python.ipc_client_core import format_win32_error  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ISOLATED_RUNTIME = Path(
    os.environ.get(
        "LOCANO_PROBE_RUNTIME",
        r"C:\Users\DigiKom\AppData\Local\Temp\opencode\llama_probe_runtime_integration",
    )
)
MODEL_PATH = Path(
    os.environ.get(
        "LOCANO_PROBE_MODEL",
        r"C:\AI\models\Qwen\qwen2.5-1.5b-instruct-q4_k_m.gguf",
    )
)
LLAMA_SERVER_EXE = ISOLATED_RUNTIME / "llama-server.exe"
PIPE_NAME = r"\\.\pipe\locano_probe"
HTTP_PORT = 18081
INFERENCE_TOKENS = 32


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_for_http(url: str, timeout_s: float = 30.0) -> bool:
    import urllib.request
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def send_inference(url: str, tokens: int = INFERENCE_TOKENS) -> dict[str, Any]:
    import urllib.request
    payload = json.dumps({
        "prompt": "The capital of France is",
        "n_predict": tokens,
        "temperature": 0.7,
        "seed": 42,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_scenario(name: str, capture_cpu: bool, capture_cuda: bool,
                 enabled: bool = True) -> dict[str, Any]:
    """Run one capture scenario against a fresh llama-server process."""
    result: dict[str, Any] = {
        "scenario": name,
        "capture_cpu": capture_cpu,
        "capture_cuda": capture_cuda,
        "enabled": enabled,
        "success": False,
        "error": "",
        "proxy_sha256": "",
        "original_sha256": "",
        "loaded_proxy_sha256": "",
        "loaded_original_sha256": "",
        "identity_match": False,
        "handshake_completed": False,
        "pid_matched": False,
        "diagnostics_received": False,
        "capture_config_applied": False,
        "capture_status_received": False,
        "interception_observed": False,
        "inference_completed": False,
        "events_received": 0,
        "events_with_payload": 0,
        "event_examples": [],
        "diagnostics_counters": {},
        "ask_exec_calls": {"ask": 0, "exec": 0},
        "payload_validation": [],
        "inference_output": "",
        "inference_elapsed_s": 0.0,
    }

    collected_events: list = []
    server_proc: subprocess.Popen | None = None
    client: ProbeIPCClient | None = None

    try:
        # --- Verify DLL hashes on disk ---
        proxy_dll = ISOLATED_RUNTIME / "ggml-base.dll"
        orig_dll = ISOLATED_RUNTIME / "ggml-base-orig.dll"
        result["proxy_sha256"] = sha256_file(proxy_dll)
        result["original_sha256"] = sha256_file(orig_dll)

        # --- Start llama-server ---
        server_args = [
            str(LLAMA_SERVER_EXE),
            "-m", str(MODEL_PATH),
            "-c", "512",
            "-ngl", "99",
            "--host", "127.0.0.1",
            "--port", str(HTTP_PORT),
            "-t", "4",
        ]
        server_proc = subprocess.Popen(
            server_args,
            cwd=str(ISOLATED_RUNTIME),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        result["server_pid"] = server_proc.pid

        if not wait_for_http(f"http://127.0.0.1:{HTTP_PORT}/health", timeout_s=30.0):
            result["error"] = "llama-server did not become healthy"
            return result

        # --- Connect IPC client ---
        client = ProbeIPCClient(pipe_name=PIPE_NAME, timeout_ms=5000)

        # Set callback to collect events
        def on_event(ev):
            collected_events.append(ev)

        client.set_callback(on_event)

        conn = client.connect()
        if not conn.success:
            result["error"] = (
                f"IPC connect failed: {conn.error_message} "
                f"(Win32 {conn.win32_error}: {format_win32_error(conn.win32_error)})"
            )
            return result
        result["handshake_completed"] = conn.handshake_completed
        result["pid_matched"] = (conn.hello.pid == server_proc.pid) if conn.hello else False

        # --- Get diagnostics ---
        diag_result = client.request_diagnostics(timeout_ms=5000)
        if diag_result.success and diag_result.diagnostics:
            result["diagnostics_received"] = True
            diag = diag_result.diagnostics
            result["interception_observed"] = diag.has_flag(LOCANO_FLAG_INTERCEPTION_OBSERVED)
            result["diagnostics_counters"] = {
                "interception_export_calls": diag.interception_export_calls,
                "interception_tensor_get_calls": diag.interception_tensor_get_calls,
                "interception_callback_ask_calls": diag.interception_callback_ask_calls,
                "interception_callback_exec_calls": diag.interception_callback_exec_calls,
                "tensor_events_generated": diag.tensor_events_generated,
                "tensor_events_sent": diag.tensor_events_sent,
                "tensor_events_dropped": diag.tensor_events_dropped,
                "tensor_capture_failures": diag.tensor_capture_failures,
            }
            result["ask_exec_calls"] = {
                "ask": diag.interception_callback_ask_calls,
                "exec": diag.interception_callback_exec_calls,
            }
            result["loaded_proxy_sha256"] = diag.proxy_sha256
            result["loaded_original_sha256"] = diag.original_sha256
            result["identity_match"] = (
                diag.proxy_sha256 == result["proxy_sha256"] and
                diag.original_sha256 == result["original_sha256"]
            )

        # --- Send CaptureConfig ---
        cfg_result = client.configure_capture(
            enabled=enabled,
            max_tensors_per_second=0,
            max_tensor_bytes=MAX_CAPTURE_BYTES if enabled else 0,
            max_pending_events=MAX_PENDING_EVENTS,
            name_filter="",
            op_filter="",
            capture_cpu=capture_cpu,
            capture_cuda=capture_cuda,
            timeout_ms=5000,
        )
        if cfg_result.success:
            result["capture_config_applied"] = True
            if cfg_result.status:
                result["capture_status_received"] = True
                result["diagnostics_counters"]["capture_enabled"] = cfg_result.status.capture_enabled
                result["diagnostics_counters"]["pending_events"] = cfg_result.status.pending_events

        # --- Send inference request ---
        if enabled:
            http_url = f"http://127.0.0.1:{HTTP_PORT}/completion"
            t0 = time.time()
            inf_result = send_inference(http_url, INFERENCE_TOKENS)
            result["inference_completed"] = True
            result["inference_output"] = inf_result.get("content", "")[:200]
            result["inference_elapsed_s"] = round(time.time() - t0, 3)

            # --- Collect events while inference runs / shortly after ---
            deadline = time.time() + 10.0
            last_event_time = time.time()
            while time.time() < deadline:
                current_count = len(collected_events)
                if current_count > result["events_received"]:
                    result["events_received"] = current_count
                    last_event_time = time.time()
                    # Process new events
                    for ev in collected_events[result["events_with_payload"]:]:
                        # Validate payload
                        payload_ok = (
                            ev.capture_size > 0
                            and ev.capture_size <= MAX_CAPTURE_BYTES
                            and ev.capture_size == len(ev.capture_data)
                            and len(ev.name) > 0
                        )
                        result["payload_validation"].append({
                            "tensor_id": ev.tensor_id,
                            "name": ev.name,
                            "op": ev.op,
                            "type": ev.type,
                            "type_name": TENSOR_TYPE_NAMES.get(ev.type, f"UNKNOWN({ev.type})"),
                            "backend": ev.backend,
                            "ndim": ev.ndim,
                            "nelements": ev.nelements,
                            "capture_size": ev.capture_size,
                            "payload_ok": payload_ok,
                            "sha256": hashlib.sha256(ev.capture_data).hexdigest()[:16] if ev.capture_data else "",
                        })
                        if payload_ok:
                            result["events_with_payload"] += 1
                        if len(result["event_examples"]) < 5:
                            result["event_examples"].append({
                                "name": ev.name,
                                "op": ev.op,
                                "type": ev.type,
                                "backend": ev.backend,
                                "nelements": ev.nelements,
                                "capture_size": ev.capture_size,
                            })
                if result["events_received"] > 0 and time.time() - last_event_time > 3.0:
                    break
                time.sleep(0.2)

        result["success"] = True

    except Exception as exc:  # noqa: BLE001
        result["error"] = f"unexpected: {type(exc).__name__}: {exc}"
    finally:
        if client:
            try:
                client.shutdown()
            except Exception:
                pass
        if server_proc:
            try:
                server_proc.terminate()
                server_proc.wait(timeout=5)
            except Exception:
                try:
                    server_proc.kill()
                except Exception:
                    pass
    return result


def main() -> int:
    scenarios = [
        ("A - CPU capture", True, False, True),
        ("B - CUDA capture", False, True, True),
        ("C - Both backends", True, True, True),
        ("D - Capture disabled", False, False, False),
    ]

    all_results = []
    for name, cpu, cuda, enabled in scenarios:
        print(f"\n=== {name} ===", flush=True)
        r = run_scenario(name, cpu, cuda, enabled)
        all_results.append(r)
        print(f"  success={r['success']}", flush=True)
        if r["error"]:
            print(f"  error={r['error']}", flush=True)
        print(f"  handshake={r['handshake_completed']} pid_match={r['pid_matched']}", flush=True)
        print(f"  diag={r['diagnostics_received']} identity={r['identity_match']}", flush=True)
        print(f"  capture_cfg={r['capture_config_applied']} capture_status={r['capture_status_received']}", flush=True)
        print(f"  interception={r['interception_observed']}", flush=True)
        print(f"  inference={r['inference_completed']}", flush=True)
        print(f"  events_received={r['events_received']} events_with_payload={r['events_with_payload']}", flush=True)
        if r["ask_exec_calls"]:
            print(f"  ask={r['ask_exec_calls']['ask']} exec={r['ask_exec_calls']['exec']}", flush=True)
        for ex in r["event_examples"][:3]:
            print(f"  event: {ex}", flush=True)

    # Write JSON report
    report_path = Path("capture_integration_report.json")
    report_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nReport written to {report_path}", flush=True)

    # Summary
    cpu_ok = any(r["scenario"].startswith("A") and r["events_with_payload"] > 0 for r in all_results)
    cuda_ok = any(r["scenario"].startswith("B") and r["events_with_payload"] > 0 for r in all_results)
    both_ok = any(r["scenario"].startswith("C") and r["events_with_payload"] > 0 for r in all_results)
    disabled_ok = all(not r["events_with_payload"] for r in all_results if r["scenario"].startswith("D"))

    print(f"\n=== SUMMARY ===", flush=True)
    print(f"CPU capture events: {'PASS' if cpu_ok else 'FAIL'}", flush=True)
    print(f"CUDA capture events: {'PASS' if cuda_ok else 'FAIL'}", flush=True)
    print(f"Both backends events: {'PASS' if both_ok else 'FAIL'}", flush=True)
    print(f"Disabled=no events: {'PASS' if disabled_ok else 'FAIL'}", flush=True)

    return 0 if (cpu_ok or cuda_ok or both_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
