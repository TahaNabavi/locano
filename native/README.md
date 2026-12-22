# Locano Probe — Native GGML Instrumentation DLL

## Overview

The Locano Probe is a native Windows DLL that observes real GGML computation
tensors from the llama.cpp runtime without modifying any original source code
or binaries.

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
| `src/locano_probe.cpp` | Public C API implementation |
| `src/ggml_interceptor.cpp` | Intercepted ggml exports |
| `src/tensor_capture.cpp` | Capture filtering, rate limiting, queue |
| `src/telemetry.cpp` | Telemetry message construction |
| `src/ipc.cpp` | Named pipe IPC server |
| `locano_probe.def` | Export forwarding manifest (checked in) |
| `ggml-base-orig.def` | Target-module import-library definition (checked in) |
| `build_proxy_def.py` | .def file generator from PE inspection |
| `verify_dll.py` | Structural verification of the built DLL |
| `CMakeLists.txt` | CMake build configuration |
| `python/ipc_client.py` | Python IPC client for Locano |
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
2. The proxy DLL loads into the llama-server process
3. The model starts and runs inference normally
4. At least one real intermediate tensor is captured with actual data
5. Tensor data is received by Locano via IPC
6. Inference output is not corrupted
7. CUDA configuration still works (if applicable)

## Limitations

- No C++ compiler available on this development machine; DLL must be built separately
- Tensor struct offsets (name at 0, op at 0x50) are based on ggml.h header layout
- CUDA tensor capture requires GPU-to-CPU copy via `cudaMemcpyAsync`
- Callback frequency requires rate limiting to avoid performance impact

## License

Internal Locano project.
