# Locano Probe — User Guide

The Locano Probe is an **optional** native Windows DLL that observes real GGML
computation tensors from the llama.cpp runtime during inference and delivers them
to Locano's Neural Studio. You do **not** need it to run Locano.

This guide is for ordinary Windows users. It explains what the Probe does, which
features need it, how to install and verify it, and how to restore the original
runtime. Build/compile instructions are kept separate in
[`PROBE_BUILD_AND_RUN.md`](../PROBE_BUILD_AND_RUN.md).

---

## What the Probe does

Locano launches `llama-server.exe` from a llama.cpp build you supply. Inside that
process, llama.cpp uses `ggml-base.dll` for all tensor computation. The Locano Probe
is a proxy for that DLL:

- It is installed **as** `ggml-base.dll` next to `llama-server.exe`.
- The original runtime DLL is renamed to `ggml-base-orig.dll` and kept in the same
  folder.
- The proxy forwards computation to the original DLL and intercepts two exports to
  observe tensor reads during graph execution.
- Captured tensor events are sent to Locano over a Windows named pipe (local only)
  and shown in **Neural Studio → Tensor Events**.

The original llama.cpp files are never modified. If you remove the proxy and rename
the original back, the runtime behaves exactly as before.

---

## Why it is optional

The Probe is only needed for **runtime tensor inspection**. Everything else in
Locano works without it:

| Works without the Probe | Needs the Probe |
| --- | --- |
| Model discovery and GGUF metadata | Real-time captured tensor payloads in Neural Studio |
| Chat and Playground inference | CPU / CUDA tensor event stream |
| Server start/stop and logs | Capture counters and status reporting |
| Downloads from Hugging Face | Per-tensor op, backend, size and layer info |
| Performance metrics (CPU/RAM/GPU/VRAM) | |

Capture is **disabled by default**. Nothing is captured unless you explicitly enable
the **Capture tensors** toggle in Neural Studio.

---

## Which features need it

- **Neural Studio → Tensor Events** — real GGML tensor payloads captured during
  inference (name, op, type, backend, elements, capture size, layer).
- **Capture counters** — events received, CPU/CUDA split, bytes captured, dropped
  events.
- **Probe diagnostics** — process identity, DLL SHA256, interception state.

Static model architecture (layers, parameters, quantization) comes from the GGUF
file header and does **not** need the Probe or a running server.

---

## Compatible runtime requirements

- Windows 10 or Windows 11, 64-bit (x64).
- A user-supplied `llama-server.exe` from a CPU or CUDA build of llama.cpp, with
  its DLLs (including `ggml-base.dll`) in the same folder.
- The proxy DLL is a binary proxy tied to a specific GGML export/ABI set. Use a
  supported llama.cpp build. It is **not** guaranteed compatible with every
  llama.cpp version.
- CUDA capture requires a CUDA-enabled llama.cpp build and a compatible NVIDIA
  driver; CPU capture works with a CPU build.

Locano does not bundle llama.cpp, `llama-server.exe`, CUDA libraries or models.

---

## How to install it

The Probe is distributed prebuilt from GitHub Releases — you do not compile C++.

1. Download `Locano-Probe-Windows-x64.zip` and `Locano-Probe-SHA256.txt` from the
   [GitHub Releases](https://github.com/TahaNabavi/locano/releases) page.
2. Verify the SHA-256 checksum of the zip against `Locano-Probe-SHA256.txt` before
   extracting.
3. Extract the zip. It contains:

   | File | Purpose |
   | --- | --- |
   | `ggml-base.dll` | The Locano proxy DLL (installed under this filename) |
   | `manifest.json` | Build manifest: version, commit, architecture, SHA-256, export verification |
   | `SHA256SUMS.txt` | Checksums inside the package |
   | `INSTALL.md` | Package installation notes |

4. Follow the step-by-step tutorial in [`docs/DLL_INSTALLATION.md`](DLL_INSTALLATION.md),
   which covers: backing up the runtime, renaming the original DLL to
   `ggml-base-orig.dll`, installing the proxy as `ggml-base.dll`, verifying
   installation, enabling capture, and rolling back.

**Never overwrite your only copy of `ggml-base.dll`.** Always work on an isolated
copy of the llama.cpp runtime folder.

---

## How to verify that it loaded

1. Start llama-server through Locano (**Settings → Inference** points at the runtime
   folder containing the proxy `ggml-base.dll`).
2. Open **Neural Studio**. The probe state pill in the header should progress through
   `Proxy loaded` → `Native ready` → `Handshake complete` → `Connected (capture off)`.
3. Capture diagnostics over IPC: the probe reports whether the loaded `ggml-base.dll`
   hash matches the proxy and whether `ggml-base-orig.dll` matches the original.
4. The probe log is written to `locano-probe-<pid>.log` next to the DLL, falling back
   to `%LOCALAPPDATA%\Locano\logs\locano-probe-<pid>.log`.

If the probe does not connect, check that `ggml-base-orig.dll` exists beside the
proxy and that the runtime folder is writable.

---

## How to enable capture

1. Open **Neural Studio** (Ctrl+7).
2. Confirm the probe state pill shows the probe is connected (handshake complete).
3. Turn on **Capture tensors**. The toggle only works once the probe is connected.
4. Choose CPU and/or CUDA capture and set the payload size limit (default 4096 bytes
   per tensor).
5. Run inference through Chat or Playground.
6. Watch **Tensor Events** — real captured payloads appear most-recent first, capped
   at the most recent 200 events.

Capture is disabled by default. Captured payloads may be **partial** (truncated) when
the tensor is larger than the configured size limit; this is by design and the
payload status column shows `Partial (truncated)` or `Metadata only`.

---

## How to interpret CPU / CUDA events

- **Backend** column shows `CPU` or `CUDA0` (the CUDA backend device).
- Events are only generated while inference runs through the scheduler and capture
  is enabled. With the default llama.cpp configuration no eval callback is installed,
  so capture occurs through tensor-data reads during graph execution.
- CPU events come from CPU tensor reads; CUDA events require a GPU-to-CPU copy and
  depend on inference running through the intercepted scheduler.
- `Events dropped` counts rate-limited or queue-overflowed events (bounded queue,
  never blocks inference).

---

## Why some payloads are partial

The capture size is bounded (default 4096 bytes per tensor). When a tensor's full
payload exceeds the limit, only the first bytes are captured and the payload status
is `Partial (truncated)`. Very small tensors may be captured fully (`Complete`);
empty captures show `Metadata only`. Payload status is never invented — it is
computed from the real captured size versus the estimated full size.

---

## How to restore the original runtime

1. Stop llama-server in Locano (Server page → Stop, or unload the model).
2. Remove the proxy `ggml-base.dll` from the runtime folder.
3. Rename `ggml-base-orig.dll` back to `ggml-base.dll`.
4. Point Locano back at your original (unmodified) runtime folder in
   **Settings → Inference**.

The runtime then behaves exactly as it did before the Probe was installed.

---

## Compatibility warning

The DLL is a binary proxy tied to a specific GGML export and ABI set. It is built
for Windows x64 against a specific llama.cpp/GGML revision. Do not use it with an
unsupported or arbitrary llama.cpp build. If the runtime is incompatible, the proxy
fails safely (inference continues without capture) — restore the original DLL and
use a supported build.

See [`docs/DLL_INSTALLATION.md`](DLL_INSTALLATION.md) for the full rollback procedure
and known compatibility limitations.
