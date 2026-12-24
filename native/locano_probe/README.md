# locano_probe - Native GGML Instrumentation DLL

## Overview

`locano_probe` is a native Windows DLL that acts as a proxy for `ggml-base.dll`
from the llama.cpp runtime. It observes real GGML computation tensors without
modifying any original llama.cpp source code or binaries.

## Verified Runtime Results

Validated end-to-end against a real `llama-server` process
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
  SHA256; loaded `ggml-base-orig.dll` hash matches the original SHA256
- **DLL tests**: 16/16 native CTest tests pass
- **Python tests**: 317/317 pytest tests pass

## Architecture

The probe uses **Approach B: DLL Proxy** for `ggml-base.dll`:

```
Isolated Runtime Directory:
  llama-server.exe          (unchanged)
  llama-server-impl.dll     (unchanged)
  llama.dll                 (unchanged)
  ggml.dll                  (unchanged)
  ggml-base.dll             <-- PROXY DLL (locano_probe.dll renamed)
  ggml-base-orig.dll        <-- original ggml-base.dll (renamed)
  ggml-cuda.dll             (unchanged)
  ggml-cpu-x64.dll          (unchanged)
```

When llama-server loads `ggml-base.dll`, Windows loads the proxy instead.
The proxy:

1. **Forwards 707 of 709 exports** to `ggml-base-orig.dll` via module
   definition file export forwarding (`name = ggml-base-orig.name @ordinal`).
   MSVC link.exe validates these forwarders against a link-time-only import
   library (`ggml-base-orig.lib`) generated from `ggml-base-orig.def`; it
   creates no static import dependency on the target DLL.
2. **Manually implements 2 intercepted functions**:
   - `ggml_backend_sched_set_eval_callback` (ordinal 148) - chains the
     scheduler eval callback to observe tensor computation events.
   - `ggml_backend_tensor_get` (ordinal 160) - passes through tensor data reads
     and is used by the interceptor to capture tensor payloads.
3. Exports the public `locano_probe_*` C API via `__declspec(dllexport)`.

## Interception Design

- `ggml_backend_sched_set_eval_callback` is intercepted at call site
  `llama-context.cpp:2123` (passes `cparams.cb_eval`, default `nullptr`) and
  `tools/mtmd/mtmd-subcontext.cpp:113`.
- A per-scheduler wrapper chains the original ask result but returns `true`
  when capture is enabled/matches, preserving the original callback.
- Records metadata on ask/exec and captures payload on exec via the original
  `ggml_backend_tensor_get`.
- Separate counters for export/setter calls, tensor_get calls, ask callbacks,
  exec callbacks.
- Scheduler semantics: callback installed -> scheduler asks per node; batches
  nodes where ask returns true; syncs backend after batch; calls exec callback
  only for nodes where ask was true; exec returning false breaks graph compute.

## ABI

Uses exact upstream `ggml_tensor` layout vendored in `src/ggml_abi.h` with
`static_assert`s, not guessed offsets. Exact size 336, verified offsets:
`type` 0, `buffer` 8, `ne[4]` 16, `nb[4]` 48, `op` 80, `op_params` 84,
`flags` 148, `src` 152, `view_src` 232, `view_offs` 240, `data` 248,
`name` 256, `extra` 320, `padding` 328.

## Protocol

Protocol version 1. Magic `0x4C4F434E` ("LOCN"). Packed 16-byte frame header
(magic, version, msg_type, payload_size). Message types:
Hello(0), HelloAck(1), Heartbeat(2), CaptureConfig(3), CaptureStatus(4),
Shutdown(5), Diagnostics(7).

Fixed structs:
- `LocanoHello` = 120 bytes
- `LocanoCaptureConfig` = 536 bytes
- `LocanoCaptureStatus` = 32 bytes
- `LocanoTensorEvent` = 4400 bytes (304 fixed + 4096 capture)
- `LocanoProbeDiagnostics` = 3962 bytes

`LOCANO_PROBE_MAX_PENDING_EVENTS` = 10000; validation range 1..10000.

## Building

### Prerequisites

- Windows 10/11 (x64)
- MSVC (Visual Studio 2019 or later) or MinGW
- CMake 3.18+
- Python 3.12+ (for .def generation and verification)
- `pefile` Python package

### Build with CMake (MSVC)

```cmd
:: Optional: regenerate both .def files from a real ggml-base.dll
python native\locano_probe\build_proxy_def.py "C:\AI\llama.cpp\ggml-base.dll" native\locano_probe\locano_probe.def

:: Configure and build (CMake creates ggml-base-orig.lib for forwarder validation)
cmake -S native/locano_probe -B native/locano_probe/build -A x64 -DCMAKE_BUILD_TYPE=Release
cmake --build native/locano_probe/build --config Release
```

This produces:
- `native/locano_probe/build/Release/locano_probe.dll`
- `native/locano_probe/build/Release/locano_probe.pdb`

For deployment the built DLL is installed under the filename expected by
llama.cpp: `ggml-base.dll`. The original runtime DLL is renamed to
`ggml-base-orig.dll` and kept beside it. See [`PROBE_BUILD_AND_RUN.md`](../../PROBE_BUILD_AND_RUN.md)
and [`docs/DLL_INSTALLATION.md`](../../docs/DLL_INSTALLATION.md).

### Verify the built DLL

```cmd
python native\locano_probe\verify_dll.py native\locano_probe\build\Release\locano_probe.dll native\locano_probe\locano_probe.def
```

### Native tests

```cmd
cmake -S native/locano_probe -B native/locano_probe/build -A x64 -DCMAKE_BUILD_TYPE=Release -DLOCANO_PROBE_BUILD_TESTS=ON
cmake --build native/locano_probe/build --config Release
ctest --test-dir native/locano_probe/build --output-on-failure -C Release --timeout 40
```

## Deployment

1. Create an isolated copy of the llama.cpp runtime (never modify the original):

   ```cmd
   xcopy /E /I "C:\AI\llama.cpp" "C:\AI\llama.cpp-probe"
   ren "C:\AI\llama.cpp-probe\ggml-base.dll" "ggml-base-orig.dll"
   copy "native\locano_probe\build\Release\locano_probe.dll" "C:\AI\llama.cpp-probe\ggml-base.dll"
   copy "native\locano_probe\build\Release\locano_probe.pdb" "C:\AI\llama.cpp-probe\locano_probe.pdb"
   ```

2. Configure Locano to use the isolated runtime (Settings -> Inference ->
   Server executable/path).

3. Run inference through Locano normally. The probe captures tensor events and
   delivers them via the named pipe (client: `native/python/ipc_client.py`).

4. (Optional) Run the PowerShell diagnostic script against a running
   llama-server process:

   ```powershell
   pwsh -File native\locano_probe\diagnose_locano_probe.ps1 -ProcessName llama-server -SampleSeconds 5 -MaxEvents 10
   ```

## GitHub Actions

The workflow `.github/workflows/build_native_probe.yml` builds the DLL on
`windows-2022` using the preinstalled MSVC and CMake. It builds the DLL,
runs native CTest tests, runs Python pytest, runs `verify_dll.py`, generates
and uploads `build_manifest.json`, and runs an independent verify job. Keeps
`workflow_dispatch` for manual triggering.

CI has NOT been run (commit/push is forbidden without explicit request).

## CUDA / Backend Limitations

- The probe reports fused CUDA/backend limitations honestly.
- With default `cb_eval=nullptr`, scheduler ask callbacks fire but exec
  callbacks do not; no tensor events are generated without inference running.
- CUDA tensor capture requires GPU-to-CPU copy; capture config supports
  `capture_cpu` and `capture_cuda` flags but actual CUDA tensor payload capture
  depends on inference running through the intercepted scheduler.

## Files

| File | Purpose |
|------|---------|
| `include/locano_probe.h` | C API header (protocol, packed types, IPC, diagnostics) |
| `src/locano_probe_internal.h` | Shared internal declarations |
| `src/dllmain.cpp` | Minimal loader-lock-safe DllMain |
| `src/lifecycle.cpp` | Lazy init state machine, original DLL loading, export resolution, diagnostics |
| `src/locano_probe.cpp` | Public `locano_probe_*` API implementation |
| `src/ggml_interceptor.cpp` | Intercepts scheduler callback and tensor get |
| `src/tensor_capture.cpp` | Capture config/filtering/rate limit/bounded queue |
| `src/telemetry.cpp` | Hello / CaptureStatus message construction |
| `src/log.cpp` | Structured native logging (TRACE..CRITICAL) |
| `src/ipc.cpp` | Named pipe IPC server (overlapped I/O, local-only DACL) |
| `tests/test_runtime.cpp` | Native runtime test scenarios |
| `tests/mock_ggml_base.cpp` | Mock original DLL variants for testing |
| `build_proxy_def.py` | .def generator from PE inspection of ggml-base.dll |
| `verify_dll.py` | Structural verification of the built proxy DLL |
| `build_manifest.py` | Build manifest generator |
| `diagnose_locano_probe.ps1` | PowerShell runtime diagnostic script |
| `locano_probe.def` | Export forwarding manifest (707 forward + 2 manual) |
| `ggml-base-orig.def` | Target-module import-library definition (link-time only) |
| `CMakeLists.txt` | CMake build configuration |
| `native/python/ipc_client.py` | Python IPC client |
| `native/python/locano_ipc_protocol.py` | Python protocol definitions |
| `native/python/ipc_client_core.py` | Python core Win32 pipe I/O |
