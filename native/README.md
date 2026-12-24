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

The probe uses **Approach B: DLL Proxy** for `ggml-base.dll`. The end-to-end data
flow is:

```text
Locano Desktop
      |
      v
Server Manager
      |
      v
llama-server
      |
      v
Locano Proxy DLL   (installed as ggml-base.dll)
      |
      v
Original GGML DLL  (renamed to ggml-base-orig.dll)
      |
      v
Probe Telemetry
      |
      v
Named Pipe IPC     (local only, one client at a time)
      |
      v
Python Probe Integration  (native/python/ipc_client.py)
      |
      v
Neural Studio      (Tensor Events, counters, diagnostics)
```

### Proxy DLL loading and forwarding

When `llama-server` loads `ggml-base.dll`, Windows loads the Locano proxy instead.
The proxy:

1. **Forwards 707 of 709 exports** to `ggml-base-orig.dll` via module-definition
   export forwarding (`name = ggml-base-orig.name @ordinal`). A link-time-only
   import library is generated from `ggml-base-orig.def` so the linker accepts the
   forwarders; this adds **no runtime import dependency** on the original DLL.
2. **Manually implements 2 intercepted exports**:
   - `ggml_backend_sched_set_eval_callback` (ordinal 148)
   - `ggml_backend_tensor_get` (ordinal 160)
3. Exports the public `locano_probe_*` C API (init, shutdown, configure capture,
   capture status, state, diagnostics).

### Native initialization lifecycle

Initialization is lazy and happens outside the loader lock:

- `DllMain` only disables thread-library calls and records the module handle.
- On the first intercepted export call (or an explicit `locano_probe_init`), the
  proxy loads `ggml-base-orig.dll` from the same directory as itself, resolves the
  required exports, validates the PE is x64, computes SHA256 identities of both the
  proxy and the original, and starts the named-pipe IPC server.
- The original DLL is loaded dynamically in `DllMain`-adjacent startup, never
  statically imported, so the proxy works with the user's own compatible runtime.

### Named Pipe protocol

- Protocol version 1, magic `0x4C4F434E` ("LOCN").
- Packed 16-byte frame header (magic, version, message type, payload size).
- Message types: Hello(0), HelloAck(1), Heartbeat(2), CaptureConfig(3),
  CaptureStatus(4), Shutdown(5), Diagnostics(7).
- The pipe is local-only (`PIPE_REJECT_REMOTE_CLIENTS`), one client at a time, with
  a local-only DACL.

### Handshake

The Python side connects to the pipe and completes a Hello/HelloAck handshake,
verifying that the probe PID matches the `llama-server` process PID. Diagnostics and
capture configuration are only accepted after the handshake completes.

### Diagnostics

`LocanoProbeDiagnostics` (3962 bytes) reports probe state, PID, the SHA256 of the
loaded proxy and original DLLs, active flags (including
`INTERCEPTION_OBSERVED`), and interception counters (export/setter calls,
tensor_get calls, ask/exec callbacks). Diagnostics are fetched over the pipe after
the handshake.

### Capture configuration

Capture is opt-in and disabled by default. `CaptureConfig` enables/disables capture
and sets:

- `capture_cpu` / `capture_cuda` — which backends to observe.
- `max_tensor_bytes` — per-tensor payload size limit (default 4096).
- `max_pending_events` — bounded event queue depth.
- `max_tensors_per_second` — rate limit (0 = unlimited/native default).
- `name_filter` / `op_filter` — optional name and op filters.

The probe replies with `CaptureStatus` (capture enabled, events generated/sent/
dropped, pending events). Capture state transitions:
`CAPTURE_DISABLED → CAPTURE_ENABLING → CAPTURE_ENABLED → CAPTURING_TENSORS`.

### CPU / CUDA capture behavior

Tensor metadata (name, op, dimensions, type, backend) and payload are captured on
tensor reads during graph execution via the intercepted `ggml_backend_tensor_get`.
- CPU events come from CPU tensor reads.
- CUDA events require a GPU-to-CPU copy and depend on inference running through the
  intercepted scheduler.
- With the default llama.cpp configuration (`cb_eval == nullptr`), scheduler ask
  callbacks fire but exec callbacks do not; capture occurs through tensor reads,
  not eval callbacks.

### Event flow

Captured events flow:
`ggml_interceptor.cpp` (tensor read) → `tensor_capture.cpp` (filtering, rate
limiting, bounded queue) → `telemetry.cpp` / `ipc.cpp` (named pipe) →
`native/python/ipc_client.py` (ProbeIPCClient / ProbeManager) →
`local_ai_studio/probe/manager.py` (Qt signals) → **Neural Studio** (Tensor Events
tab, counter tiles, probe state pill).

Events are delivered asynchronously; inference is never blocked by capture.

### Payload size limits, rate limiting and queue limits

- Each captured payload is capped at `max_tensor_bytes`. Larger tensors are
  captured as **partial** payloads (truncated); very small or empty captures are
  `metadata only`. Payload status (`Complete` / `Partial (truncated)` /
  `Metadata only` / `Mismatch/failed`) is computed from the real captured size
  versus the estimated full size — never invented.
- Rate limiting (`max_tensors_per_second`) and a bounded pending-event queue
  (`max_pending_events`, validated 1..10000) prevent capture from blocking or
  overwhelming inference. Overflow drops the oldest events and increments the
  `events_dropped` counter.

### Reconnection

The Python `ProbeIntegrationManager` monitors the `llama-server` process. When the
server stops, the manager disconnects and resets to `PROBE_NOT_FOUND`; when the
server (and its proxy) starts again, it reconnects, re-performs the handshake and
re-enters `CAPTURE_DISABLED`. One client at a time owns the pipe; `MSG_SHUTDOWN`
closes only the current connection while the server stays running for reconnection.

### Static GGUF metadata vs runtime tensor observations

- **Static model architecture** (layers, parameters, quantization, tensor names and
  shapes) is read from the GGUF file header by Locano's GGUF reader and shown in
  Neural Studio's Architecture tabs. It does not require the Probe or a running
  server.
- **Runtime tensor observations** (live payloads, CPU/CUDA backend, capture size,
  event counters) come only from the Locano Probe during inference and require a
  proxy-backed `llama-server` with capture enabled. The two sources are kept
  separate and each carries its own provenance.

### Troubleshooting

| Problem | Likely cause |
| --- | --- |
| Probe not connecting | `ggml-base-orig.dll` missing or misnamed beside the proxy. |
| Model fails to start | Proxy/original mismatch or wrong architecture; restore `ggml-base-orig.dll` → `ggml-base.dll`. |
| No tensor events | Capture disabled, or no inference running through the scheduler. |
| Handshake fails | Probe did not reach `READY`; check the probe log. |
| Payloads partial | Tensor exceeds `max_tensor_bytes`; expected by design. |
| Pipe cannot be created | Inference continues normally (fail-safe); capture unavailable until fixed. |

The probe log is written to `locano-probe-<pid>.log` next to the DLL, falling back
to `%LOCALAPPDATA%\Locano\logs\locano-probe-<pid>.log`.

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
- **Protocol**: v1, all struct sizes verified (`LocanoHello`=120,
  `LocanoCaptureConfig`=536, `LocanoCaptureStatus`=32, `LocanoTensorEvent`=4400,
  `LocanoProbeDiagnostics`=3962)
- **DLL tests**: 16/16 native CTest tests pass
- **Python tests**: 317/317 pytest tests pass

## Requirements

- Windows 10/11 (x64)
- MSVC (cl.exe/link.exe) or MinGW (g++)
- CMake 3.15+
- Python 3.12+ with `pefile` package
- The llama.cpp runtime at `C:\AI\llama.cpp\`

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
