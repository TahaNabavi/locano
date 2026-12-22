# locano_probe - Native GGML Instrumentation DLL

## Overview

`locano_probe` is a native Windows DLL that acts as a proxy for `ggml-base.dll`
from the llama.cpp runtime. It observes real GGML computation tensors without
modifying any original llama.cpp source code or binaries.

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
   - `ggml_backend_tensor_get` (ordinal 160) - passes through tensor data reads.
3. Exports the public `locano_probe_*` C API via `__declspec(dllexport)`.

The intercepted eval callback runs after the original callback and captures
tensor metadata (name, op, type, backend) on the EXEC phase (`ask == false`).
Captured events are delivered to Locano via the Windows named pipe
`\\.\pipe\locano_probe` (protocol v1, packed 16-byte header, packed
`LocanoTensorEvent` matching `native/python/ipc_client.py`).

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

The generator writes `locano_probe.def` (proxy exports) and
`ggml-base-orig.def` (target-module export list). CMake runs `lib.exe /DEF:`
on the latter to produce a link-time import library so MSVC link.exe accepts
the `ggml-base-orig.*` forwarders; no runtime import is added.

This produces:
- `native/locano_probe/build/Release/locano_probe.dll`
- `native/locano_probe/build/Release/locano_probe.pdb`

### Verify the built DLL

```cmd
python native\locano_probe\verify_dll.py native\locano_probe\build\Release\locano_probe.dll native\locano_probe\locano_probe.def
```

`verify_dll.py` checks x64 architecture, local implementation of ordinals
148/160, the six `locano_probe_*` API exports, and that all 707 forwarded
exports point to `ggml-base-orig.dll`. It is a structural check only: it does
not prove the proxy works at runtime.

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

## GitHub Actions

The workflow `.github/workflows/build_native_probe.yml` builds the DLL on
`windows-2022` using the preinstalled MSVC and CMake. It:

- Optionally regenerates the .def if a `ggml-base.dll` exists at the provided
  runtime path; otherwise uses the checked-in `locano_probe.def`
- Builds the DLL in the selected configuration (Release x64 by default)
- Runs `verify_dll.py` in the build job and again in an independent verify job
  against the uploaded artifact
- Uploads DLL, PDB, .def file, and build logs as artifacts

The workflow is manually triggerable via `workflow_dispatch`.

## Limitations

- No C++ compiler available on the development machine; DLL must be built via
  CI or on a machine with MSVC/MinGW
- Tensor struct offsets (name at 0, op at 0x50, type at 0x68, nelements at 0x80)
  are heuristics based on the ggml.h layout and have NOT been validated against
  the live binary in this environment
- `ggml_backend_tensor_get` currently forwards only; tensor payload capture is
  not implemented (metadata capture happens via the eval callback)
- CUDA tensor capture requires GPU-to-CPU copy; not implemented
- The eval callback is called on every tensor evaluation; capture is
  rate-limited and uses a bounded queue to avoid blocking inference
- Compilation success is not proof that the proxy works at runtime; runtime
  validation requires loading it in an isolated runtime copy

## Files

| File | Purpose |
|------|---------|
| `include/locano_probe.h` | C API header (protocol, packed types, IPC) |
| `src/locano_probe_internal.h` | Shared internal declarations |
| `src/dllmain.cpp` | DLL entry point, loads original DLL, resolves exports |
| `src/locano_probe.cpp` | Public `locano_probe_*` API implementation |
| `src/ggml_interceptor.cpp` | Intercepts scheduler callback and tensor get |
| `src/tensor_capture.cpp` | Filtering, rate limiting, bounded event queue |
| `src/telemetry.cpp` | Hello / CaptureStatus message construction |
| `src/ipc.cpp` | Named pipe IPC server (overlapped I/O) |
| `tests/test_probe.cpp` | Optional unit tests (`-DLOCANO_PROBE_BUILD_TESTS=ON`) |
| `build_proxy_def.py` | .def generator from PE inspection of ggml-base.dll |
| `verify_dll.py` | Structural verification of the built proxy DLL |
| `locano_probe.def` | Export forwarding manifest (707 forward + 2 manual) |
| `ggml-base-orig.def` | Target-module import-library definition (link-time only) |
| `CMakeLists.txt` | CMake build configuration |
