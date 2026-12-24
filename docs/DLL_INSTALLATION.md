# Locano Probe DLL — Installation Tutorial

This tutorial walks an ordinary Windows user through installing, verifying and
rolling back the Locano Probe DLL. No C++ knowledge is required.

The Locano Probe is optional. Locano works fully without it; you only need it for
real-time tensor capture in **Neural Studio**.

## Prerequisites

- The compiled Probe package from GitHub Releases:
  - `Locano-Probe-Windows-x64.zip` (contains `ggml-base.dll`, `manifest.json`,
    `SHA256SUMS.txt`, `INSTALL.md`)
  - `Locano-Probe-SHA256.txt` (package checksums)
- A working llama.cpp runtime folder containing `llama-server.exe` and
  `ggml-base.dll` (the folder Locano points to in **Settings → Inference**).

**Important:** never modify your only copy of the runtime. Always work on an
isolated copy.

---

## Step 1 — Locate llama.cpp

Find the folder that contains both:

```
llama-server.exe
ggml-base.dll
```

This is the folder you selected in Locano **Settings → Inference** (or the default
discovered path, for example `C:\AI\llama.cpp`).

If you are unsure, run `llama-server.exe --version` in a terminal from that folder
to confirm it is a real llama.cpp server before continuing.

---

## Step 2 — Back up the original DLL

Never overwrite your only copy of `ggml-base.dll`. Make an isolated copy of the
entire runtime folder and work there.

In PowerShell, from the folder containing `llama-server.exe`:

```powershell
# Create an isolated copy of the runtime (never touch the original)
$source = "C:\AI\llama.cpp"          # change to your runtime folder
$destination = "C:\AI\llama.cpp-probe"

if (Test-Path $destination) { Remove-Item -Recurse -Force $destination }
Copy-Item -Path $source -Destination $destination -Recurse
```

The isolated folder now contains the same files as your original runtime, including
`ggml-base.dll`. Keep your original folder untouched so you can roll back at any time.

---

## Step 3 — Rename the original DLL

Inside the isolated folder, rename the original runtime DLL:

```powershell
# Inside C:\AI\llama.cpp-probe
Rename-Item -Path "ggml-base.dll" -NewName "ggml-base-orig.dll"
```

Keep `ggml-base-orig.dll` in the same folder as `llama-server.exe`. The Locano proxy
loads the original from this exact location under this exact name.

Verify the folder now contains:

```
llama-server.exe
ggml-base-orig.dll   (renamed original)
<all other original DLLs>
```

---

## Step 4 — Install the Locano Proxy

Copy the downloaded Locano Proxy DLL into the isolated runtime folder using the
filename llama.cpp expects:

```powershell
# Change these paths to match your Downloads folder and extracted package
$proxy = "C:\Users\You\Downloads\Locano-Probe\ggml-base.dll"
$destination = "C:\AI\llama.cpp-probe\ggml-base.dll"

Copy-Item -Path $proxy -Destination $destination -Force
```

The proxy DLL must be named **`ggml-base.dll`** so that llama-server loads it in
place of the original. Do not leave it named `locano_probe.dll`.

The isolated folder now contains:

```
llama-server.exe
ggml-base.dll        <-- Locano proxy (renamed from locano_probe.dll)
ggml-base-orig.dll   <-- original runtime DLL
locano_probe.pdb     <-- optional, if you downloaded the symbols
<all other original DLLs>
```

---

## Step 5 — Verify installation

1. In Locano, go to **Settings → Inference** and set the server executable to the
   isolated copy:

   ```
   C:\AI\llama.cpp-probe\llama-server.exe
   ```

2. Load a model and start the server (**Server** page → Start).

3. Verify:

   - **llama-server starts** — the Server page shows the server running.
   - **Proxy DLL is loaded** — Neural Studio probe state pill reaches
     `Proxy loaded` → `Native ready` → `Handshake complete`.
   - **Original DLL is loaded** — probe diagnostics report identity verified
     (loaded `ggml-base.dll` hash matches the proxy; `ggml-base-orig.dll` matches
     the original).
   - **IPC becomes available** — probe state pill shows `Connected (capture off)`.
   - **Probe handshake succeeds** — Hello/HelloAck completes and process identity
     matches.
   - **Process identity matches** — diagnostics PID matches the server PID.

### Where the Probe log is stored

The probe writes a structured log to `locano-probe-<pid>.log` next to the DLL
(for example `C:\AI\llama.cpp-probe\locano-probe-1234.log`), falling back to
`%LOCALAPPDATA%\Locano\logs\locano-probe-<pid>.log`. Use it to diagnose failures.

### Common failure signs

- Probe stays at `Proxy not found` — `ggml-base-orig.dll` is missing or misnamed.
- Model fails to start — the original DLL was not renamed correctly, or the proxy
  and original have mismatched architectures.
- Handshake fails — the proxy initialized but the named pipe is not reachable;
  check the probe log.

---

## Step 6 — Enable capture

Capture is **disabled by default**. Nothing is captured unless you enable it.

1. Open **Neural Studio** (Ctrl+7).
2. Confirm the probe state pill shows the probe is connected.
3. Turn on **Capture tensors**.
4. Select **CPU** and/or **CUDA** capture and set the payload size limit
   (default 4096 bytes per tensor).
5. Run inference in **Chat** or **Playground**.
6. Open the **Tensor Events** tab — real captured payloads appear most-recent first.

Payloads larger than the configured size limit are captured as **Partial
(truncated)**; this is expected and shown in the payload status column.

To stop capturing, turn the toggle off. Captured events remain in the bounded UI
history (most recent 200).

---

## Step 7 — Restore the original runtime

To stop using the Probe and restore the original runtime:

1. Stop llama-server in Locano (**Server** page → Stop) and unload the model.
2. Turn off **Capture tensors** in Neural Studio.
3. Remove the proxy DLL:

   ```powershell
   Remove-Item -Path "C:\AI\llama.cpp-probe\ggml-base.dll"
   ```

4. Restore the original file to its expected name:

   ```powershell
   Rename-Item -Path "C:\AI\llama.cpp-probe\ggml-base-orig.dll" -NewName "ggml-base.dll"
   ```

5. Point Locano back at your original runtime folder in **Settings → Inference**.

The folder is back to:

```
llama-server.exe
ggml-base.dll        <-- original runtime restored
<all other original DLLs>
```

The runtime behaves exactly as before the Probe was installed.

---

## Important compatibility warning

The DLL is a binary proxy tied to a specific GGML export and ABI set. It is built
for **Windows x64** against a specific llama.cpp/GGML revision (recorded in the
package `manifest.json`).

- Use a supported llama.cpp build. Do not expect compatibility with arbitrary
  llama.cpp versions.
- The proxy does **not** replace or modify your original `ggml-base.dll`; it works
  alongside it as `ggml-base-orig.dll`.
- If the runtime is incompatible (for example wrong export set or wrong machine
  type), the proxy fails safely: inference continues without capture. Restore the
  original DLL (Step 7) and use a supported build.

Do not bundle or distribute the original upstream `ggml-base.dll` — users keep the
original DLL belonging to their own compatible llama.cpp runtime.
