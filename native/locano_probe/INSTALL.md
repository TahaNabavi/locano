# Locano Probe — Install

The Locano Probe is an optional native DLL that captures real GGML tensor payloads
during llama.cpp inference for inspection in Locano Neural Studio. It is not
required to run Locano.

## What is in this package

| File | Purpose |
| --- | --- |
| `ggml-base.dll` | The Locano proxy DLL, installed under the filename expected by llama.cpp |
| `manifest.json` | Build manifest: version, commit, architecture, SHA-256, export verification |
| `SHA256SUMS.txt` | Checksums for the files in this package |
| `locano_probe.pdb` | (optional) Debugging symbols |

## Installation (Windows)

1. Back up your llama.cpp runtime folder — never modify your only copy of
   `ggml-base.dll`. Work on an isolated copy.
2. In the copy, rename the original `ggml-base.dll` to `ggml-base-orig.dll`.
3. Copy this package's `ggml-base.dll` (the Locano proxy) into the same folder.
4. In Locano **Settings → Inference**, point the server executable at the isolated
   copy's `llama-server.exe`.
5. Start the server, open **Neural Studio**, enable **Capture tensors**, then run
   inference.

## Rollback

Stop the server, remove the proxy `ggml-base.dll`, rename `ggml-base-orig.dll`
back to `ggml-base.dll`, and point Locano at your original runtime folder.

## Compatibility

The proxy is a binary DLL for Windows x64 tied to a specific llama.cpp/GGML export
set (see `manifest.json`). Use a supported llama.cpp build. If the runtime is
incompatible, restore the original DLL (above) and use a supported build.

The original `ggml-base.dll` belonging to your runtime is **not** included and must
not be replaced by this package — keep it as `ggml-base-orig.dll`.

Full tutorial: [`docs/DLL_INSTALLATION.md`](https://github.com/TahaNabavi/locano/blob/main/docs/DLL_INSTALLATION.md)
