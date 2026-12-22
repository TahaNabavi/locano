# Locano Probe — Native GGML Instrumentation DLL

## Overview

The Locano Probe is a native Windows DLL that observes real GGML computation
tensors from the llama.cpp runtime without modifying any original source code
or binaries.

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
  ggml-base.dll             <-- PROXY DLL (locano_probe)
  ggml-base-orig.dll        <-- original ggml-base.dll (renamed)
  ggml-cuda.dll             (unchanged)
  ggml-cpu-x64.dll          (unchanged)
```

When llama-server loads `ggml-base.dll`, Windows loads our proxy instead.
The proxy:

1. Forwards 707 of 709 exports to `ggml-base-orig.dll`
2. Manually implements `ggml_backend_sched_set_eval_callback` (ord 148)
3. Manually implements `ggml_backend_tensor_get` (ord 160)

The intercepted eval callback chains to the original callback and captures
tensor metadata (name, op, dimensions, type, backend) on each tensor
evaluation. Captured events are sent to Locano via a Windows named pipe.

## Requirements

- Windows x64
- MSVC or MinGW C++ compiler
- CMake 3.15+
- Python 3.12+ (for IPC client and .def generation)
- `pefile` Python package

## Files

| File | Purpose |
|------|---------|
| `include/locano_probe.h` | C API header (protocol, types, IPC) |
| `src/dllmain.cpp` | DLL entry point, loads original DLL |
| `src/lifecycle.cpp` | Lazy init state machine, export resolution, diagnostics |
| `src/locano_probe.cpp` | Public C API implementation |
| `src/ggml_interceptor.cpp` | Intercepted ggml exports |
| `src/tensor_capture.cpp` | Capture filtering, rate limiting, queue |
| `src/telemetry.cpp` | Telemetry message construction |
| `src/log.cpp` | Structured native logging |
| `src/ipc.cpp` | Named pipe IPC server |
| `locano_probe.def` | Export forwarding manifest (checked in) |
| `ggml-base-orig.def` | Target-module import-library definition (checked in) |
| `build_proxy_def.py` | .def file generator from PE inspection |
| `verify_dll.py` | Structural verification of the built DLL |
| `build_manifest.py` | Build manifest generator |
| `diagnose_locano_probe.ps1` | PowerShell runtime diagnostic script |
| `CMakeLists.txt` | CMake build configuration |
| `python/ipc_client.py` | Python IPC client for Locano |
| `python/locano_ipc_protocol.py` | Python protocol definitions |
| `python/ipc_client_core.py` | Python core Win32 pipe I/O |
| `PROBE_BUILD_AND_RUN.md` | Build and run instructions |
| `RUNTIME_INSPECTION_REPORT.md` | Binary inspection results |

## Build

```cmd
# Generate .def file
python native\locano_probe\build_proxy_def.py "C:\AI\llama.cpp\ggml-base.dll" native\locano_probe\locano_probe.def

# Build with CMake
mkdir native\locano_probe\build
cd native\locano_probe\build
cmake ..
cmake --build . --config Release
```

## Usage

See `PROBE_BUILD_AND_RUN.md` for detailed instructions.

## Success Criteria

The probe is successful when all of the following are true:
1. Original llama.cpp binaries remain unchanged (SHA256 verified)
2. The proxy DLL loads into the llama-server process (state=READY)
3. The model starts and runs inference normally
4. The named pipe handshake completes (Hello/HelloAck)
5. Diagnostics over IPC return valid `LocanoProbeDiagnostics` (struct_size=3962)
6. INTERCEPTION_OBSERVED flag is set in diagnostics
7. Tensor data is received by Locano via IPC (when inference runs with capture enabled)
8. Inference output is not corrupted
9. CUDA configuration still works (if applicable)

## CUDA / Backend Limitations

- The probe reports fused CUDA/backend limitations honestly.
- With default `cb_eval=nullptr`, scheduler ask callbacks fire but exec
  callbacks do not; no tensor events are generated without inference running.

## License

Internal Locano project.
