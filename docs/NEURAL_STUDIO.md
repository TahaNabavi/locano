# Neural Studio

Neural Studio is the model-inspection and live-inference visualization workspace
inside Locano. It is deliberately **technically honest**: it renders real model
structure from GGUF bytes, real inference events from the running server, and
real telemetry from the host — and it reports anything the backend cannot expose
as "unsupported/unavailable" instead of inventing values.

## Layout

The feature lives in `local_ai_studio/neural/` (backend-independent core) plus
the UI page `local_ai_studio/ui/pages/neural.py` and its graph canvas
`local_ai_studio/ui/pages/neural_graph.py`.

```
local_ai_studio/neural/
├── __init__.py        public surface
├── types.py           backend-independent dataclasses + protocols
├── capability.py      capability detection (/props, /tokenize, logprobs probe)
├── architecture.py    GGUF architecture builder + runtime telemetry merger
├── events.py          inference event hub + observer adapter
├── metrics.py         telemetry snapshot helpers
└── adapters/
    ├── __init__.py
    └── llama_cpp.py   llama.cpp (GGUF on disk + HTTP server) adapter
```

## Backend-independent data interfaces (`neural/types.py`)

All types are plain, JSON-serialisable dataclasses or `typing.Protocol`s, so any
backend can speak the same language without the UI depending on a concrete
implementation.

| Type | Purpose |
|------|---------|
| `CapabilityFlags` | What a backend can actually do (detected, not assumed) |
| `ArchitectureMetadata` | Structural model description from real GGUF bytes |
| `TensorComponent` | One graph node (embedding, attention, FFN, MoE, output…) |
| `RequestStart` | Emitted when a generation request begins |
| `TokenEvent` | One observed token (ID, logprob, prompt vs generated) |
| `InferenceEvent` | Union-shaped event-bus payload |
| `InferenceLifecycle` | Protocol backends implement to feed real inference |
| `InferenceMetrics` | Per-request performance metrics (TTFT, tok/s, …) |
| `TelemetrySnapshot` | Point-in-time CPU/RAM/GPU/VRAM sample |
| `AttentionData` | One real attention matrix (or unavailable reason) |
| `ActivationData` | One hidden-state / layer-output snapshot (or unavailable) |
| `MoERoutingData` | Per-layer MoE routing observation |

Every value carries an `EvidenceKind` — `structural` (real model bytes),
`inferred` (derived from metadata/naming), `runtime` (live event/sample), or
`unsupported` (backend cannot produce it). The UI renders each kind differently
and never derives a number where evidence is missing.

## Capability detection (`neural/capability.py`)

`NeuralStudioCapabilities` merges:

1. **GGUF metadata from disk** (no server needed): architecture, context length,
   block count, heads, expert counts, tensor layout. Sets
   `architecture_metadata`, `tensor_layout`, and static `moe_routing`.
2. **Live server probes** (`/props`, `/tokenize`): sets `token_ids`,
   `prompt_token_count`, `architecture_metadata`. `/tokenize` is probed once at
   startup with a short timeout; failure is recorded as an error, not a crash.

Standard llama.cpp HTTP does **not** expose attention matrices, hidden states,
layer outputs, or MoE routing. Those flags stay `False` with an honest reason,
and the corresponding panels show an explicit "Unsupported" explanation. A
separate opt-in `probe_logprobs()` runs a minimal generation with `logprobs` +
`top_logprobs` to confirm probability support — it is never run automatically
because it triggers server-side logprob work.

## Architecture extraction (`gguf/reader.py` + `neural/architecture.py`)

`parse_gguf` now collects real tensor descriptors (names + GGML dims) up to
50,000 tensors, grouped by role and layer via `classify_tensor()` /
`summarize_tensor_layout()`. Recognised roles:

- embedding, output, output_norm, position
- attn_q / attn_k / attn_v / attn_output (+ q/k norms, post-attn norm)
- attn_norm, ffn_norm
- ffn_gate / ffn_up / ffn_down
- moe_router, moe_expert_ffn
- ssm, other

`GgufInfo` gained `feed_forward_lengths`, `expert_used_count`,
`expert_shared_count`, `tensors`, and `tensor_layout`. New fields flow into
`ModelEntry` / DB via `metadata_json` (no schema migration).

`ArchitectureBuilder` turns `GgufInfo` into `ArchitectureMetadata` with real
tensor evidence. `RuntimeTelemetryMerger` overlays live per-layer telemetry and
MoE routing on the static architecture, keeping sources separate.

## Inference event pipeline

`StreamRunner` already emits `started` / `event` / `finished` / `failed` on a
worker thread. Neural Studio adds an optional `observer` argument (`InferenceLifecycle`
protocol) called from `_notify_observer`, which the runner wraps in try/except so
visualization can never break inference.

The page wires `InferenceObserver(ctx.neural_hub, kind=..., model=...)` into both
`chat.py` and `playground.py` runners. Events flow:

```
StreamRunner (worker thread) -> InferenceObserver -> InferenceEventHub
                              -> Qt signal (UI thread) -> subscribers
```

The hub lives on `AppContext.neural_hub`. Subscriptions are cleaned up on model
unload (`_on_server_stopped` -> `hub.unsubscribe_all()`) so no observers
outlive a model/runner, and the event bus never leaks.

Logprobs and token IDs are **opt-in**: `StreamRunner`/`InferenceClient` accept
`logprobs`/`top_logprobs` and forward them in the request payload only when set.
Normal chat/playground payloads are byte-for-byte unchanged (existing payload
tests stay green). Streamed `logprobs`/`token_ids` events are parsed from chunks
only when the server actually sends them.

## UI page (`ui/pages/neural.py`)

Tabs:

1. **Architecture** — custom-painted, zoomable, layer-windowed graph
   (`neural_graph.py`). Structural nodes are solid fill; runtime telemetry is a
   pulsing border; inferred hints are dashed; unsupported is dotted. Click a
   node to inspect its role, layer, dimension hint, tensors and evidence kind.
   Large models are handled with a layer window selector and columnar layout.
2. **Live Inference** — TTFT, tok/s, prompt/generated token counts from real
   `InferenceMetrics`, a sliding tok/s chart, and a recent-requests table.
3. **Token Inspector** — input/generated tokens, IDs (when `/tokenize` +
   streamed IDs exist), logprobs (when the server sends them), special-token
   flags, generation order. The original response text is preserved.
4. **Attention Lab** — layer/head selection and heatmap scaffold. With llama.cpp
   it reports "Unsupported (llama.cpp HTTP)" because attention matrices are not
   exposed; the interface stays ready for a future backend.
5. **Activations** — hidden-state / layer-output scaffold, same honest
   unsupported treatment.
6. **Mixture of Experts** — static MoE structure (expert count, active/token)
   from GGUF, separate from runtime routing (unsupported until a backend
   exposes it).

A capability banner at the top reports which data sources are available, so the
user is never misled about what is real vs unavailable. While the real backend
probe is in flight, the banner shows skeleton capability tiles and a probing bar;
when it settles, the status pill reads `Detected`, `Limited` or `Unavailable`.

## Registration

The page is registered in:
- `ui/main_window.py` — `_NAV_MAIN` (Ctrl+7) + `pages` dict
- `config/models.py` — `"neural"` added to `default_page` Literal
- `ui/pages/settings.py` — `"neural"` added to `_DEFAULT_PAGES`
- `app.py` — `"neural"` added to the smoke-test page list
- `tests/test_app_smoke.py` — page loop updated

## Performance & reliability

- No huge tensor transfer to the UI: only names, dims, roles and cheap summaries
  cross the boundary; attention matrices are never pulled wholesale.
- Nothing blocks the UI: GGUF parse runs on the library scan worker; inference
  events arrive on the runner thread and are re-emitted via a Qt signal.
- Cleanup: hub subscriptions cleared on model unload/shutdown; runners are
  `deleteLater()`ed after finishing.
- Graceful unsupported handling: missing capabilities show an explicit
  explanation, never a fabricated value.
- Inference is never degraded: observer hooks are non-blocking and swallow
  exceptions; logprobs/token IDs are opt-in.

## Testing

- `tests/test_neural.py` — tensor classification, layout summarization, GGUF
  `tensor_layout`, architecture builder (dense + MoE), stream logprob/token-id
  parsing, capability flags, event hub subscribe/publish/unsubscribe.
- Existing `tests/test_gguf.py` and `tests/test_inference.py` extended to cover
  tensor layout, `expert_used_count`, `feed_forward_lengths`, logprobs and
  token_ids events.
- Full suite: `python -m pytest -q` (435 tests, 434 passed and 1 optional real-backend test skipped by default). UI smoke:
  `python -m local_ai_studio --smoke-test --smoke-out <dir>`.

## Remaining work / limitations

- llama.cpp standard HTTP exposes no attention matrices, hidden activations, or
  MoE routing. Those panels show honest "Unsupported" explanations and keep a
  clean interface for future backends.
- Token boundaries / special-token flags are derived heuristics, not measured;
  they are labelled as inferred.
- `logprobs` requires an opt-in server request; they are not collected for
  ordinary chat/playground turns unless explicitly enabled.
- The architecture graph is a custom QPainter canvas (no QtCharts dependency);
  it handles large models via layer windowing but very large graphs may still
  benefit from further aggregation.
