# Locano Probe — Build and Run Instructions

## Overview

The locano_probe is a native DLL proxy for ggml-base.dll that observes real
GGML computation tensors from the llama.cpp runtime without modifying any
original binaries.

## Prerequisites

- Windows 10/11 (x64)
- MSVC (cl.exe/link.exe) or MinGW (g++)
- CMake 3.15+
- Python 3.12+ with `pefile` package
- The llama.cpp runtime at `C:\AI\llama.cpp\`

## Step 1: Generate the .def File

The proxy DLL forwards 707 exports to the original ggml-base.dll and manually
implements 2 intercepted functions. Generate the .def file:

```cmd
python native\locano_probe\build_proxy_def.py "C:\AI\llama.cpp\ggml-base.dll" native\locano_probe\locano_probe.def
```

This reads the exports from the original DLL and creates both
`locano_probe.def` (proxy exports) and `ggml-base-orig.def` (target-module
export list). CMake turns the latter into a link-time-only import library so
MSVC link.exe accepts the forwarded exports without adding a runtime import
dependency.

## Step 2: Build the DLL

### With MSVC:

```cmd
mkdir native\locano_probe\build
cd native\locano_probe\build
cmake ..
cmake --build . --config Release
```

This produces `locano_probe.dll` which must be renamed to `ggml-base.dll`
for use as a proxy.

### With MinGW:

```cmd
mkdir native\locano_probe\build
cd native\locano_probe\build
cmake -G "MinGW Makefiles" ..
cmake --build .
```

## Step 3: Create an Isolated Runtime Copy

**Never modify the original runtime.** Create an isolated copy:

```cmd
xcopy /E /I "C:\AI\llama.cpp" "C:\AI\llama.cpp-probe"
ren "C:\AI\llama.cpp-probe\ggml-base.dll" "ggml-base-orig.dll"
copy "native\locano_probe\build\Release\locano_probe.dll" "C:\AI\llama.cpp-probe\ggml-base.dll"
```

The isolated directory now contains:
- `ggml-base.dll` → the proxy DLL (locano_probe)
- `ggml-base-orig.dll` → the original ggml-base.dll
- All other original DLLs unchanged

## Step 4: Configure Locano to Use the Isolated Runtime

In Locano Settings → Inference, set the server executable to:
```
C:\AI\llama.cpp-probe\llama-server.exe
```

When Locano launches llama-server from this directory, Windows will load
`ggml-base.dll` (the proxy) instead of the original. The proxy forwards
all calls to `ggml-base-orig.dll` while intercepting the scheduler callback
and tensor get functions.

## Step 5: Start the Probe from Python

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

## Step 6: Verify Capture

Run a short inference prompt through Locano. Check that:

1. The original `C:\AI\llama.cpp\` directory is unchanged
2. The model starts normally in the isolated runtime
3. The probe captures tensor events (check Python output)
4. The generated output is not corrupted
5. CUDA still works (if configured)

## Step 7: Cleanup

When done testing, remove the isolated directory:

```cmd
rmdir /S /Q "C:\AI\llama.cpp-probe"
```

## Security Considerations

- The proxy DLL is only loaded into Locano-owned llama-server processes
- No injection into unrelated applications
- Named pipe uses `PIPE_REJECT_REMOTE_CLIENTS` (local only)
- No administrative privileges required
- Fail-safe: if the pipe cannot be created, inference continues normally

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Probe not connecting | Ensure `ggml-base.dll` proxy is in the isolated runtime dir |
| Model fails to start | Check that `ggml-base-orig.dll` exists alongside the proxy |
| No tensor events | Verify capture is enabled and the model is running inference |
| Corrupted output | Remove the isolated directory and retest; the proxy only observes, doesn't modify |
| Build fails | Ensure MSVC or MinGW is in PATH |

## Success Criteria

The prototype is successful when:
1. Original `C:\AI\llama.cpp\` binaries are unchanged (verify SHA256)
2. The proxy DLL loads into the llama-server process
3. The model starts and runs inference normally
4. At least one real intermediate tensor is captured
5. Tensor data is received by Locano via IPC
6. Inference output is not corrupted
7. CUDA configuration still works (if applicable)
