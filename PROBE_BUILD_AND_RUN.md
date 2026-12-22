# Locano Probe — Build and Run Instructions

## Overview

The locano_probe is a native Windows DLL proxy for `ggml-base.dll` that observes
real GGML computation tensors from the llama.cpp runtime without modifying any
original llama.cpp source code or binaries. The proxy forwards 707 exports to
the original `ggml-base-orig.dll` and manually intercepts 2 exports
(`ggml_backend_sched_set_eval_callback` and `ggml_backend_tensor_get`) to
observe scheduler eval callbacks and tensor data reads.

## Verified Runtime Results

The probe has been validated end-to-end against a real `llama-server` process
(Qwen2.5-1.5B-Instruct GGUF, RTX 3050 Laptop, llama.cpp commit `a67758a8`):

- **Pipe handshake**: Verified (Hello/HelloAck, PID matched)
- **INTERCEPTION_OBSERVED**: **True** — `ggml_backend_sched_set_eval_callback`
  was intercepted; scheduler ask callback fired 1,922 times
- **Interception exec calls**: 0 — default `cb_eval=nullptr` means no eval
  callback is installed, so the scheduler's exec phase never fires. Tensor
  capture instead happens through the intercepted `ggml_backend_tensor_get`
  export, which reads tensor data during graph execution.
- **Real inference tensor capture**: **Verified**
  - **CPU capture**: 128 Tensor events received by Python with valid payloads
  - **CUDA capture**: 30,624 Tensor events received by Python with valid payloads
  - **Both backends**: 29,957 Tensor events received by Python with valid payloads
  - **Capture disabled**: 0 events (correct negative control)
- **Payload validation**: All events passed validation
  (capture_size > 0, capture_size <= max_tensor_bytes, capture_data matches
  capture_size, SHA256 digest computed)
- **Identity verification**: Loaded `ggml-base.dll` hash matches the proxy
  SHA256 reported by diagnostics; loaded `ggml-base-orig.dll` hash matches the
  original SHA256
- **Protocol**: v1, all struct sizes verified (`LocanoHello`=120,
  `LocanoCaptureConfig`=536, `LocanoCaptureStatus`=32, `LocanoTensorEvent`=4400,
  `LocanoProbeDiagnostics`=3962)
- **DLL tests**: 16/16 native CTest tests pass
- **Python tests**: 317/317 pytest tests pass

## Prerequisites

- Windows 10/11 (x64)
- MSVC (cl.exe/link.exe) or MinGW (g++)
- CMake 3.15+
- Python 3.12+ with `pefile` package
- The llama.cpp runtime at `C:\AI\llama.cpp\`

## Step 1: Generate the .def File

The proxy DLL forwards 707 exports to the original `ggml-base.dll` and manually
implements 2 intercepted functions. Generate the .def file:

```cmd
python native\locano_probe\build_proxy_def.py "C:\AI\llama.cpp\ggml-base.dll" native\locano_probe\locano_probe.def
```

This reads the exports from the original DLL and creates both
`locano_probe.def` (proxy exports) and `ggml-base-orig.def` (target-module
export list). CMake turns the latter into a link-time-only import library
generated from `ggml-base-orig.def` so MSVC link.exe accepts the forwarded
exports without adding a runtime static import dependency.

## Step 2: Build the DLL

### With MSVC:

```cmd
mkdir native\locano_probe\build
cd native\locano_probe\build
cmake ..
cmake --build . --config Release
```

This produces `locano_probe.dll` which must be renamed to `ggml-base.dll`
for use as a proxy. Also produced: `locano_probe.pdb`.

### With MinGW:

```cmd
mkdir native\locano_probe\build
cd native\locano_probe\build
cmake -G "MinGW Makefiles" ..
cmake --build .
```

## Step 3: Verify the Built DLL

```cmd
python native\locano_probe\verify_dll.py native\locano_probe\build\Release\locano_probe.dll native\locano_probe\locano_probe.def
```

`verify_dll.py` checks x64 architecture, local implementation of ordinals
148/160, the public `locano_probe_*` API exports, and that all forwarded
exports point to `ggml-base-orig.dll`.

### Generate Build Manifest

```cmd
python native\locano_probe\build_manifest.py \
  --dll native\locano_probe\build\Release\locano_probe.dll \
  --pdb native\locano_probe\build\Release\locano_probe.pdb \
  --def native\locano_probe\locano_probe.def \
  --import-def native\locano_probe\ggml-base-orig.def \
  --output build_manifest.json
```

The manifest records DLL/PDB/DEF/import-def SHA256 hashes, PE architecture,
source commit, and build metadata.

## Step 4: Create an Isolated Runtime Copy

**Never modify the original runtime.** Create an isolated copy:

```cmd
xcopy /E /I "C:\AI\llama.cpp" "C:\AI\llama.cpp-probe"
ren "C:\AI\llama.cpp-probe\ggml-base.dll" "ggml-base-orig.dll"
copy "native\locano_probe\build\Release\locano_probe.dll" "C:\AI\llama.cpp-probe\ggml-base.dll"
copy "native\locano_probe\build\Release\locano_probe.pdb" "C:\AI\llama.cpp-probe\locano_probe.pdb"
```

The isolated directory now contains:
- `ggml-base.dll` → the proxy DLL (locano_probe)
- `ggml-base-orig.dll` → the original `ggml-base.dll`
- All other original DLLs unchanged

## Step 5: Configure Locano to Use the Isolated Runtime

In Locano Settings → Inference, set the server executable to:
```
C:\AI\llama.cpp-probe\llama-server.exe
```

When Locano launches llama-server from this directory, Windows will load
`ggml-base.dll` (the proxy) instead of the original. The proxy forwards
all calls to `ggml-base-orig.dll` while intercepting the scheduler callback
and tensor get functions.

## Step 6: Start the Probe from Python

```python
from native.python.ipc_client import ProbeManager

mgr = ProbeManager()
if mgr.connect():
    print("Probe connected!")
    mgr.configure_capture(
        enabled=True,
        max_tensor_bytes=4096,
        max_pending_events=1000,
        capture_cpu=True,
        capture_cuda=True,
    )

    # Run inference through Locano normally
    # ...

    events = mgr.get_recent_events()
    for ev in events:
        print(f"Tensor: {ev.name} op={ev.op} nelements={ev.nelements} backend={ev.backend}")

    mgr.shutdown()
else:
    print("Probe not available (DLL may not be loaded)")
```

## Step 7: Verify with the Diagnostic Script

The `diagnose_locano_probe.ps1` PowerShell script performs real Win32 pipe
I/O against a running llama-server process: connects to the named pipe,
performs the Hello/HelloAck handshake, requests `LocanoProbeDiagnostics` over
the wire, optionally enables capture, samples TensorEvent messages, and
reports the probe log path. Output is machine-readable JSON.

```powershell
# Basic diagnostics (no capture, no event sampling)
pwsh -File native\locano_probe\diagnose_locano_probe.ps1 -ProcessName llama-server

# With capture enabled and event sampling
pwsh -File native\locano_probe\diagnose_locano_probe.ps1 -ProcessName llama-server -EnableCapture -SampleSeconds 5 -MaxEvents 10 -Pretty -OutputJson report.json

# Select a specific process by PID
pwsh -File native\locano_probe\diagnose_locano_probe.ps1 -ProcessId 1234 -TimeoutMs 5000
```

Exit code 0 = probe reachable and handshake verified. Exit code 1 = not verified.

## Step 7b: Run Inference Integration Test

The `tests/test_inference_capture.py` script performs a full end-to-end
inference capture test against a real `llama-server` process:

1. Starts an isolated llama-server with the Locano proxy DLL
2. Connects ProbeIPCClient, completes Hello/HelloAck handshake
3. Receives and validates LocanoProbeDiagnostics
4. Sends CaptureConfig (capture enabled)
5. Receives CaptureStatus acknowledgement
6. Sends an inference request to llama-server HTTP API
7. Collects TensorEvent messages while inference runs
8. Validates event metadata and payload correctness
9. Disconnects and stops the server

```cmd
:: Ensure the isolated runtime exists with the proxy DLL as ggml-base.dll
:: and the original as ggml-base-orig.dll (see Step 4).

:: Run the integration test (4 scenarios: CPU, CUDA, Both, Disabled)
python tests/test_inference_capture.py
```

The test writes a JSON report (`capture_integration_report.json`) with
per-scenario results including event counts, payload validation, counter
values, and inference timing.

Exit code 0 = at least one capture scenario produced real tensor events.
Exit code 1 = no capture scenario produced events.

## Step 8: Run Tests

### Native tests (requires MSVC build):

```cmd
ctest --test-dir native\locano_probe\build --output-on-failure -C Release --timeout 40
```

### Python tests:

```cmd
python -m pytest tests/test_ipc_client.py -v
python -m pytest -q
```

### verify_dll.py:

```cmd
python native\locano_probe\verify_dll.py native\locano_probe\build\Release\locano_probe.dll native\locano_probe\locano_probe.def
```

## Step 9: Cleanup

When done testing, remove the isolated directory:

```cmd
rmdir /S /Q "C:\AI\llama.cpp-probe"
```

## Security Considerations

- The proxy DLL is only loaded into Locano-owned llama-server processes
- No injection into unrelated applications
- Named pipe uses `PIPE_REJECT_REMOTE_CLIENTS` (local only)
- One client at a time; `MSG_SHUTDOWN` closes only the current connection,
  the server stays running for reconnection
- Local-only DACL granting full access to SYSTEM/Administrators/current user
- Fail-safe: if the pipe cannot be created, inference continues normally
- No sensitive data is logged; structured log with timestamp/severity/component/
  operation/errno/description/PID/TID/state

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Probe not connecting | Ensure `ggml-base.dll` proxy is in the isolated runtime dir |
| Model fails to start | Check that `ggml-base-orig.dll` exists alongside the proxy |
| No tensor events | Verify capture is enabled and the model is running inference through the scheduler |
| Corrupted output | Remove the isolated directory and retest; the proxy only observes, doesn't modify |
| Build fails | Ensure MSVC or MinGW is in PATH |
| Pipe handshake fails | Check that the probe initialized (state=READY in probe log) |
| No INTERCEPTION_OBSERVED | Run an inference request; with default `cb_eval=nullptr` no eval callback is installed, so ask callbacks fire but exec callbacks do not |

## Success Criteria

The prototype is successful when:
1. Original `C:\AI\llama.cpp\` binaries are unchanged (verify SHA256)
2. The proxy DLL loads into the llama-server process (state=READY)
3. The model starts and runs inference normally
4. The named pipe handshake completes (Hello/HelloAck)
5. Diagnostics over IPC return valid `LocanoProbeDiagnostics` (struct_size=3962)
6. INTERCEPTION_OBSERVED flag is set in diagnostics
7. Tensor data is received by Locano via IPC (when inference runs with capture enabled)
8. Inference output is not corrupted
9. CUDA configuration still works (if applicable)

## GitHub Actions

The workflow `.github/workflows/build_native_probe.yml` builds the DLL on
`windows-2022` using the preinstalled MSVC and CMake. It:

- Optionally regenerates the .def if a `ggml-base.dll` exists at the provided
  runtime path; otherwise uses the checked-in `locano_probe.def`
- Builds the DLL in Release x64
- Runs native CTest tests (`-DLOCANO_PROBE_BUILD_TESTS=ON`)
- Runs Python pytest (`tests/test_ipc_client.py`)
- Runs `verify_dll.py` on the built DLL
- Generates and uploads `build_manifest.json`
- Runs an independent verify job that checks manifest hashes against artifacts
- Keeps `workflow_dispatch` for manual triggering

CI has NOT been run (commit/push is forbidden without explicit request).

## Files

| File | Purpose |
|------|---------|
| `include/locano_probe.h` | C API header (protocol, packed types, IPC, diagnostics) |
| `src/locano_probe_internal.h` | Shared internal declarations |
| `src/dllmain.cpp` | Minimal loader-lock-safe DllMain |
| src/lifecycle.cpp | Lazy init state machine, original DLL loading, export resolution, diagnostics |
| `src/locano_probe.cpp` | Public `locano_probe_*` API implementation |
| `src/ggml_interceptor.cpp` | Intercepts scheduler callback and tensor get |
| `src/tensor_capture.cpp` | Filtering, rate limiting, bounded event queue |
| `src/telemetry.cpp` | Hello / CaptureStatus message construction |
| `src/log.cpp` | Structured native logging (TRACE..CRITICAL, file + OutputDebugString) |
| `src/ipc.cpp` | Named pipe IPC server (overlapped I/O, local-only DACL) |
| `tests/test_runtime.cpp` | Native runtime test scenarios |
| `tests/mock_ggml_base.cpp` | Mock original DLL variants for testing |
| `build_proxy_def.py` | .def generator from PE inspection of ggml-base.dll |
| `verify_dll.py` | Structural verification of the built proxy DLL |
| `build_manifest.py` | Build manifest generator (SHA256, PE info, commit metadata) |
| `diagnose_locano_probe.ps1` | PowerShell runtime diagnostic script (Win32 pipe I/O, JSON output) |
| `locano_probe.def` | Export forwarding manifest (707 forward + 2 manual) |
| `ggml-base-orig.def` | Target-module import-library definition (link-time only) |
| `CMakeLists.txt` | CMake build configuration |
| `native/python/ipc_client.py` | Python IPC client (ProbeManager, ProbeIPCClient) |
| `native/python/locano_ipc_protocol.py` | Python protocol definitions (structs, parsers, validators) |
| `native/python/ipc_client_core.py` | Python core Win32 pipe I/O (overlapped, error handling) |
