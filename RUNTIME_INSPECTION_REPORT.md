# Locano Probe — Runtime Inspection Report

This document records the binary inspection of the installed llama.cpp runtime
used by Locano, performed as part of the Native DLL Instrumentation Proof of
Concept.

## Runtime Directory

`C:\AI\llama.cpp\`

## Binary Inventory

| File | Size (bytes) | SHA256 | Machine |
|------|-------------|--------|---------|
| llama-server.exe | 10,240 | 7a4c6739... | x64 (AMD64) |
| llama-server-impl.dll | 10,650,112 | 3a76e447... | x64 (AMD64) |
| llama.dll | 4,687,360 | baf371d5... | x64 (AMD64) |
| ggml.dll | 78,848 | 95136076... | x64 (AMD64) |
| ggml-base.dll | 889,856 | 92772500... | x64 (AMD64) |
| ggml-cuda.dll | 835,443,712 | acbec40d... | x64 (AMD64) |
| ggml-cpu-x64.dll | 1,001,472 | 7293da53... | x64 (AMD64) |
| ggml-base.dll | 889,856 | 92772500... | x64 (AMD64) |
| libomp.dll | 856,064 | — | x64 (AMD64) |
| mtmd.dll | 3,505,664 | — | x64 (AMD64) |

## DLL Dependency Chain

```
llama-server.exe
  └── llama-server-impl.dll
        ├── llama-common.dll (263 imports)
        ├── llama.dll (81 imports)
        ├── mtmd.dll (69 imports)
        └── ggml-base.dll (4 imports)
        └── WS2_32.dll (networking)

llama.dll
  ├── ggml.dll (8 imports)
  └── ggml-base.dll (320 imports)

ggml.dll
  └── ggml-base.dll (9 imports)

ggml-cuda.dll
  ├── ggml-base.dll (50 imports)
  ├── cudart64_12.dll (64 imports)
  ├── cublas64_12.dll (14 imports)
  ├── cublasLt64.dll (12 imports)
  └── nvcuda.dll (11 imports)

ggml-cpu-x64.dll
  └── ggml-base.dll (72 imports)
```

## Key Findings

### 1. No Extension Points Exist

There is **no plugin or extension mechanism** in the installed binaries:
- No `llama_server_register_plugin` or similar
- No `ggml_register_callback` for general computation observation
- No delay-loaded imports that could be hijacked
- No COM/ActiveX registration

### 2. `ggml-base.dll` is the Computation Core

`ggml-base.dll` (889,856 bytes, 709 exports) contains all GGML computation
functions including:
- Tensor creation, manipulation, and destruction
- All GGML operations (add, mul, matmul, attention, etc.)
- Backend scheduler functions
- Tensor data transfer functions

### 3. Scheduler Callback Exports — CONFIRMED PRESENT

The following scheduler functions are exported by `ggml-base.dll`:

| Function | Ordinal | Address | Status |
|----------|---------|---------|--------|
| `ggml_backend_sched_new` | 142 | 0x180029840 | Exported |
| `ggml_backend_sched_free` | 132 | 0x18002a190 | Exported |
| `ggml_backend_sched_graph_compute` | 140 | 0x18002ace0 | Exported |
| `ggml_backend_sched_graph_compute_async` | 141 | 0x18002ad90 | Exported |
| **`ggml_backend_sched_set_eval_callback`** | **148** | **0x18002bf20** | **Exported** |
| `ggml_backend_sched_set_copy_callback` | 147 | 0x18002bf60 | Exported |
| `ggml_backend_sched_set_realloc_callback` | 149 | 0x18002bfa0 | Exported |
| `ggml_backend_sched_set_tensor_backend` | 150 | 0x18002c210 | Exported |
| `ggml_backend_tensor_get` | 160 | 0x180020740 | Exported |
| `ggml_backend_tensor_get_async` | 163 | 0x180020570 | Exported |
| `ggml_backend_tensor_copy` | 157 | 0x180023ce0 | Exported |

### 4. No Custom llama.cpp Build Required

The standard llama.cpp build already exports:
- `ggml_backend_sched_set_eval_callback` — for observing scheduler evaluation
- `ggml_backend_tensor_get` — for reading tensor data from CPU buffers

No native modifications are required.

### 5. CUDA Backend

`ggml-cuda.dll` (835 MB) exports 11 CUDA backend functions. CUDA tensor data
resides on the GPU and must be copied via `cudaMemcpyAsync` or
`ggml_backend_tensor_get_async` before CPU access.

## Feasibility Assessment

### Approach A: Companion DLL

**Not viable as-is.** A DLL placed next to an executable is not automatically
loaded by Windows. There is no extension point in llama-server.exe to load a
companion DLL.

### Approach B: DLL Proxy — VIABLE

**Viable.** `ggml-base.dll` can be proxied:
1. Copy the runtime to an isolated directory
2. Rename `ggml-base.dll` → `ggml-base-orig.dll`
3. Create proxy `ggml-base.dll` that:
   - Forwards all 707 non-intercepted exports to `ggml-base-orig.dll`
   - Manually implements `ggml_backend_sched_set_eval_callback` (ord 148)
   - Manually implements `ggml_backend_tensor_get` (ord 160)
4. Locano launches llama-server from the isolated directory

The proxy intercepts the eval callback to observe tensor computation events
and captures real tensor data via `ggml_backend_tensor_get`.

### Approach C: Controlled Process Instrumentation

**Viable but more complex.** Locano could launch a copy of llama-server with
DLL injection via `CreateProcess` + `CREATE_SUSPENDED` + `CreateRemoteThread`
+ `LoadLibrary`. This requires process identity validation and careful
cleanup.

## Recommended Approach

**Approach B (DLL Proxy for ggml-base.dll)** is recommended because:
1. No DLL injection required (Windows loads by name)
2. Original binaries remain completely untouched
3. All GGML computation passes through ggml-base.dll
4. Scheduler callback and tensor get are both exported
5. Transparent to the application

## Build Requirements

- MSVC (cl.exe/link.exe) or MinGW (g++)
- CMake 3.15+
- Python 3.12+ (for .def generation and IPC client)
- pefile Python package

## Limitations

1. **CUDA tensor capture**: Requires `cudaMemcpyAsync` or
   `ggml_backend_tensor_get_async` to copy GPU data to CPU before reading.
   The proxy must handle synchronization correctly.

2. **Tensor name/op offsets**: The ctypes prototype reads tensor name at
   offset 0 and op at offset 0x50 from the `ggml_tensor` struct. These
   offsets are based on the ggml.h header layout and must match the
   actual compiled struct layout.

3. **Performance**: The eval callback is called on every tensor evaluation.
   Capture must be rate-limited and use bounded queues to avoid blocking
   inference.

4. **No source modification**: Cannot add logging inside GGML operations.
   Observation is limited to what the exported API surface provides.

## Files

- `native/locano_probe/include/locano_probe.h` — C API header
- `native/locano_probe/src/locano_probe.cpp` — Proxy DLL implementation
- `native/locano_probe/locano_probe.def` — Export forwarding (707 forwarded, 2 manual)
- `native/locano_probe/build_proxy_def.py` — .def file generator
- `native/locano_probe/CMakeLists.txt` — CMake build
- `native/python/ipc_client.py` — Python IPC client
- `PROBE_BUILD_AND_RUN.md` — Build and run instructions
- `test_probe.py` — Test script
