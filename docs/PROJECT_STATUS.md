# Project status

Locano AI Studio v1.2.0 is feature-complete for local model management, runtime
orchestration, download, chat, playback and server management on Windows x64. The core
application and its packaged build have been verified on a real Windows 11 desktop.

The optional **Locano Probe** (a native GGML proxy DLL for real-time tensor capture)
is verified against a compatible llama.cpp runtime and distributed separately through
GitHub Releases — see [Optional Locano Probe installation](PROBE_INSTALLATION.md).

**Neural Studio** (model architecture inspection and live-inference visualization)
is under active development. The GGUF architecture, component tree, 3D graph, live
inference metrics, token inspector and real tensor events work, but several panels
— attention matrices, hidden activations and live MoE routing — are not exposed by
llama.cpp's standard HTTP API and are intentionally reported as unavailable. See
[Neural Studio development status](#neural-studio-development-status).

## Verified capabilities (real Windows desktop)

- Native DLL proxy loading, original GGML DLL forwarding, named-pipe IPC, Hello/HelloAck
  handshake, probe diagnostics, process-identity verification
- CPU and CUDA tensor capture, capture enabled/disabled, payload validation,
  rate limiting, queue overflow handling, bounded UI event history
- Event delivery from Python to Qt and Neural Studio, capture counters and status
  reporting, server restart and reconnection, settings persistence, asynchronous
  capture controls

## Limitations

- Some Neural Studio visualizations are incomplete. Architecture Explorer and the
  3D architecture visualization are not yet production-ready.
- Attention matrices are not guaranteed to be available through the standard
  llama.cpp inference path.
- MoE routing requires an actual MoE model and supported runtime instrumentation.
- Captured tensor payloads may be partial because of configured size limits.
- Current verified GPU support is Windows x64 with a compatible llama.cpp runtime.

See [Limitations and notes](LIMITATIONS.md) for the full list of known limitations.

## Roadmap

The following items are possible future work, not commitments or shipped features.
Nothing in this list is available in v1.2.0 unless stated otherwise.

- **Internal identifier alignment** — update the remaining internal identifiers (the
  Python package `local_ai_studio`, environment variables prefixed `LOCAL_AI_STUDIO_` and
  the default data directory `%APPDATA%\LocalAIStudio`) to Locano, with a migration path
  for existing data.
- **Additional backends** — the `BackendAdapter` interface is designed so other local
  engines can be added; only llama.cpp ships today. Remote OpenAI-compatible endpoints
  would also need an endpoint-resolution layer that is not implemented yet.
- **Math rendering** — proper typesetting for LaTeX-style math in chat replies; today
  display math is shown as a labelled source block.
- **Cross-platform support** — non-Windows fallbacks exist in parts of the code, but the
  secret store, tray behaviour, startup registration and packaging target Windows and
  other platforms are untested.
- **Code signing** — Windows packages are unsigned; a code-signing certificate and
  SmartScreen reputation are not configured. CI/CD builds and tag-driven releases are
  automated with GitHub Actions (see [`docs/CI_CD.md`](CI_CD.md)).

## Neural Studio development status

**Neural Studio is under development.** It is intentionally not presented as a
finished or production-ready feature set.

- **Verified:** GGUF architecture from real model bytes, component tree, 3D neural
  graph, live inference metrics (TTFT, tok/s), token inspector, static MoE structure
  from GGUF metadata, and real tensor events from the Locano Probe.
- **Incomplete / experimental:** Architecture Explorer and the 3D architecture
  visualization are not yet production-ready.
- **Not available through the standard llama.cpp HTTP path:** attention matrices,
  hidden activations and live MoE routing. These panels report "unsupported" honestly
  and stay ready for a future backend; no data is fabricated.
- **Model-dependent:** MoE routing requires an actual MoE model and supported runtime
  instrumentation.

Neural Studio remains usable — the capture toggle, Probe telemetry and all working
inspection features stay available. A visible "Under Development" badge appears next to
the Neural Studio entry in the sidebar, and a warning banner shows at the top of the
Neural Studio page.
