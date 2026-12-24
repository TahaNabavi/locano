# Category 02 Final Report: Resource Intelligence & Smart Scheduling

## Overview

Category 02 (Resource Intelligence & Smart Scheduling) is now fully implemented, tested, and integrated with the `RuntimeOrchestrator`. This is a real hardware-connected Resource Monitoring Engine with per-instance attribution, memory estimation with pre-launch reports, budgets, a Smart Resource Scheduler, alerts, bounded history, persistence, UI, and tests — no visual-only or fake monitoring.

**Total test results:** 434 passed, 1 skipped (optional real llama.cpp integration, not executed). All 52 new Category 02 tests pass.

---

## 1. Monitoring Architecture

### Components

| Component | File | Responsibility |
|---|---|---|
| `ResourceMonitorService` | `services/resource_monitor.py` | QObject service attaching to `SystemMonitor.sample_ready`; builds global + per-instance attributed snapshots; runs alerts, history, persistence |
| `ProcessTreeSampler` | `services/resource_monitor.py` | Efficient process-tree CPU/RAM inspection with PID de-duplication; USS/private memory |
| `AlertEvaluator` | `services/resource_monitor.py` | Thresholds, sudden increases, budget violations, estimation failure alerts with dedupe cooldown |
| `GpuProvider` contract | `services/gpu_providers.py` | Vendor-agnostic GPU telemetry interface (initialize/read/read_power/per_process_memory/shutdown) |
| `NvidiaGpuProvider` | `services/gpu_providers.py` | Wraps existing `GpuReader` (NVML preferred, nvidia-smi fallback); optional power; per-process GPU memory |
| `UnavailableGpuProvider` | `services/gpu_providers.py` | No-op provider when no GPU telemetry available; all metrics marked unavailable |
| `GpuProviderRegistry` | `services/gpu_providers.py` | Extensible ordered registry for AMD/Intel providers |
| `ResourceScheduler` | `runtime/scheduler.py` | Admission (accepted/accepted_with_warning/queued/rejected), priority queue, idle unload |
| `BudgetEvaluator` / `InstanceBudget` | `runtime/budgets.py` | Soft budget evaluation vs config and measured usage |
| `MemoryEstimator` | `services/memory_estimator.py` | GGUF metadata inspection, architecture-aware KV cache, pre-launch reports |
| `ResourceRepository` | `runtime/persistence.py` | SQLite CRUD for budgets, policies, thresholds, alerts, bounded history |

### Data Flow

```
SystemMonitor (worker thread)
    └─ sample_ready (DirectConnection) ─┐
                                        ▼
                            ResourceMonitorService.process_sample()
                                        ├─ ProcessTreeSampler (per-instance CPU/RAM)
                                        ├─ GPU provider (system-wide + per-process VRAM)
                                        ├─ AlertEvaluator (thresholds, budget violations)
                                        ├─ Bounded history (global + per-instance)
                                        ├─ Persistence buffer (SQLite, flushed periodically)
                                        └─ snapshot_ready signal → UI + Orchestrator
```

### Thread Safety

- All shared state guarded by `threading.RLock`
- GPU provider initialization and queries isolated from runtime errors/processes
- Monitor failures are caught and logged; sampling never blocked by monitor issues
- Qt `DirectConnection` to orchestrator's `_on_resource_snapshot` (runs on sampler thread)
- UI connections use Qt queued delivery (thread-safe widget updates)

---

## 2. Hardware APIs / Providers

### GpuProvider Contract

```python
class GpuProvider:
    vendor: str
    provider_name: str
    def initialize() -> GpuCapabilities
    def read() -> GpuProviderReading          # util, temp, power, vram_used/total
    def read_power() -> float | None          # watts
    def per_process_memory() -> GpuProcessMemory  # pid -> bytes mapping
    def shutdown() -> None
```

### NVIDIA Provider (`NvidiaGpuProvider`)

- **Primary:** NVML via existing `GpuReader` (`_mode == "nvml"`)
- **Fallback:** `nvidia-smi --query-compute-apps=pid,used_memory` for per-process memory
- **Power:** `nvmlDeviceGetPowerUsage` (only when NVML binding exposes it)
- **Capabilities:** `GpuCapabilities` reports `supports_utilization`, `supports_temperature`, `supports_power`, `supports_vram`, `supports_per_process_memory` with explicit `per_process_reason`
- **No hard NVIDIA dependency:** if NVML/nvidia-smi unavailable, falls to `UnavailableGpuProvider`

### Extensibility

- `GpuProviderRegistry.register(name, factory)` — ordered; first available provider wins
- `default_gpu_provider_registry()` registers `"nvidia"` only; AMD/Intel can be added by registering new factories
- `UnavailableGpuProvider` guarantees all metrics are explicitly unavailable (never fabricated)

---

## 3. GPU Vendors

| Vendor | Provider | Status | Per-Process VRAM | Power | Temp |
|---|---|---|---|---|---|
| NVIDIA | `NvidiaGpuProvider` | Implemented (NVML + nvidia-smi) | Yes (NVML or smi) | Yes (NVML only) | Yes |
| AMD | — | Extensible via registry | Not implemented | Not implemented | Not implemented |
| Intel | — | Extensible via registry | Not implemented | Not implemented | Not implemented |
| None/Unknown | `UnavailableGpuProvider` | Implemented | No | No | No |

### Metrics Available (NVIDIA, NVML mode)

- GPU utilization % (system-wide)
- GPU temperature °C
- GPU power draw W (NVML only)
- VRAM used/total bytes
- Per-process GPU memory bytes (NVML compute/graphics processes or nvidia-smi)
- System-wide GPU utilization is **never** presented as per-model GPU utilization

### Metrics Unavailable (marked explicitly)

- Any sensor the driver does not expose → `SOURCE_UNAVAILABLE`, value `None`
- Per-process GPU memory when driver doesn't expose it → `SOURCE_UNAVAILABLE` with reason
- GPU entirely absent → all GPU fields `None`/zero, `gpu_available=False`

---

## 4. Actual Metrics Available

### Global Resource Sample (`GlobalResourceSample`)

| Field | Source | Provenance |
|---|---|---|
| `cpu_percent` | psutil | measured |
| `cpu_logical_count` | psutil | measured |
| `cpu_frequency_mhz` | psutil / fallback | measured / unavailable |
| `cpu_temp_c` | psutil sensors | measured / unavailable |
| `ram_total / ram_used / ram_percent` | psutil | measured |
| `ram_available` | computed (total - used) | measured |
| `gpu_util` | GPU provider | measured / unavailable |
| `gpu_temp` | GPU provider | measured / unavailable |
| `gpu_power_w` | GPU provider | measured / unavailable |
| `vram_used / vram_total / vram_percent` | GPU provider | measured / unavailable |
| `gpu_name / gpu_vendor / gpu_backend / gpu_provider` | GPU provider | measured / unavailable |
| `active_requests` | SystemMonitor | measured |
| `gen_tps` | SystemMonitor | measured |
| `instances[].*` | ProcessTreeSampler + GPU provider | attributed / unavailable |

### Per-Instance Sample (`InstanceResourceSample`)

| Field | Source | Provenance |
|---|---|---|
| `pid` / `child_pids` | ProcessTreeSampler | measured |
| `cpu_percent` (normalized across logical CPUs) | ProcessTreeSampler | attributed |
| `ram_working_set_bytes` | RSS summed (root + de-duped children) | attributed |
| `ram_private_bytes` | USS / Windows private | attributed or estimated |
| `gpu_memory_bytes` | Driver per-process query | attributed / unavailable |
| `gpu_device` | spec or provider device name | attributed |
| `active_requests` | activity provider | measured |
| `budget_evaluations` | BudgetEvaluator | computed |
| `error` | inspection failures | — |

### Provenance Labels

- `measured` — direct hardware/OS reading (system CPU/RAM/GPU)
- `attributed` — process-tree derived (per-instance CPU/RAM/GPU memory)
- `estimated` — fallback (e.g., Windows private bytes when USS unavailable)
- `unavailable` — sensor/driver does not expose the metric

---

## 5. Attribution Limits

1. **CPU attribution:** Sum of `cpu_percent` across root + all children, normalized by logical CPU count. May slightly exceed 100% on very bursty workloads due to psutil sampling; clamped to [0, 100].
2. **GPU attribution:** Only from driver per-process queries (NVML `nvmlDeviceGetComputeRunningProcesses` / `nvmlDeviceGetGraphicsRunningProcesses`, or `nvidia-smi`). System-wide GPU utilization is **never** divided among instances.
3. **No double-counting:** Children de-duplicated by PID; root + children each counted once.
4. **Dead/missing processes:** Marked `alive=False`, all metrics `None`/`SOURCE_UNAVAILABLE`.
5. **No per-instance GPU utilization:** Only per-process GPU *memory* is attributed; GPU compute % remains system-wide only.

---

## 6. Memory Estimation Method

### `inspect_gguf()` — Real GGUF Metadata Parsing

- Parses GGUF v2/v3 header, metadata key/value pairs, tensor descriptors
- Uses `local_ai_studio.gguf.reader.parse_gguf()` (no third-party dependencies)
- Small mtime/size cache (32 entries) to avoid re-parsing unchanged files
- Invalid/non-GGUF files produce explicit errors, never fabricated metadata

### Memory Estimate Components (`estimate_memory()`)

| Component | Method |
|---|---|
| **Weights** | GGUF `file_size`, split proportionally by `offload_fraction` (GPU layers / total layers) |
| **KV Cache** | `architecture_kv_cache_bytes()` — per-layer KV heads (GQA/MQA), key/value dims, context size, KV type byte table, sliding-window half-local heuristic, MLA compressed-latent detection |
| **Compute Buffers** | Scale with ubatch/batch/embedding/heads/vocab/flash_attn |
| **Runtime Overhead** | 256 MiB GPU + 2% weights (GPU), 96 MiB + 1% weights (CPU) |
| **Safety Margin** | Configurable % (default 12%) added to VRAM and RAM |

### KV Cache Byte Table

| Type | Bytes/Element | Recognized |
|---|---|---|
| f32 | 4.0 | Yes |
| f16 / bf16 | 2.0 | Yes |
| q8_0 | 34/32 | Yes |
| q5_0 | 22/32 | Yes |
| q5_1 | 24/32 | Yes |
| q4_0 / iq4_nl | 18/32 | Yes |
| q4_1 | 20/32 | Yes |
| Unknown | 2.0 (assumed f16) | No (warning) |

### Pre-Launch Report (`build_prelaunch_report` / `PreLaunchReport`)

- Compares estimated VRAM/RAM vs available (minus reserved)
- Budget compatibility check via `BudgetEvaluator`
- Warnings + recommendations (never auto-changes config)
- `metadata_available` / `insufficient_metadata_reason` fields
- `approximate=True` always; `to_dict()` available
- **Low-confidence fallback:** file-size-based estimate when GGUF metadata unavailable; explicitly labeled

### What Estimation Does NOT Do

- Does not modify runtime configuration automatically
- Does not claim hard VRAM caps (VRAM is never hard-capped)
- Does not guarantee exact allocations (all numbers approximate)

---

## 7. Smart Scheduler

### Admission Decisions (`AdmissionDecision`)

| Outcome | Meaning |
|---|---|
| `accepted` | Fits resources and budgets without warnings |
| `accepted_with_warning` | Allowed; soft budget/config/telemetry caveats |
| `queued` | Insufficient resources; waits in priority queue |
| `rejected` | Unsafe/impossible (verification unmet, exceeds total capacity, queue full/disabled) |

### Queue

- Priority queue sorted by `(priority_rank, requested_at, instance_id)`
- Priorities: `critical` (0) > `high` (1) > `normal` (2) > `low` (3)
- Bounded size (`max_queue_size`, default 32)
- Bounded retries (`max_retries`, default 3; `retry_delay_s` base)
- Re-evaluation on resource release (queue drain worker)
- Cancel, pop, position tracking

### Idle Unload Policies (`IdleUnloadPolicy`)

| Mode | Behavior |
|---|---|
| `disabled` | Never auto-unload |
| `idle_timeout` | Unload after `idle_seconds` without activity |
| `when_resources_needed` | Unload after `idle_seconds` AND when queue waiting or resource pressure |

### Guards

- **Never unload during active inference:** `active_by_instance` from `InferenceTracker`; conservative fallback (global active requests or idle lifecycle state + negligible CPU)
- **Protected instances:** `protected_instances` list, `protect_primary` (primary instance), `priority == "critical"`
- **Active guard window:** `active_guard_seconds` + `active_cpu_percent` threshold
- Re-check right before unloading (race-free)

### Integration with Orchestrator

- `_do_launch` evaluates admission after model file check, before port selection
- Queued → `InstanceStatus.QUEUED`, drain worker re-evaluates on stop/fail/restart/resource release
- `stop_instance` cancels queue entry; `remove_instance` cancels queue; restart clears queue entry
- `restart_instance` preserves QUEUED status via `_preserve_restart`

---

## 8. Budgets

### `InstanceBudget` (per-instance, soft)

| Field | Default | Meaning |
|---|---|---|
| `max_ram_bytes` | None | Soft limit on attributed working set |
| `soft_vram_bytes` | None | Soft limit on attributed GPU memory (never hard-capped) |
| `max_context_length` | None | Soft max context tokens |
| `cpu_threads` | None | Soft max CPU threads |
| `gpu_offload` | None | Soft max GPU layers (-1 = no limit, 0 = no offload) |
| `min_free_system_memory_bytes` | None | Preferred free system RAM |
| `priority` | "normal" | critical/high/normal/low |
| `protected` | False | Never auto-unload |

### `GlobalResourcePolicy` (machine-wide)

| Field | Default |
|---|---|
| `max_vram_utilization_percent` | 90 |
| `max_ram_utilization_percent` | 90 |
| `reserved_free_vram_bytes` | 512 MiB |
| `reserved_free_ram_bytes` | 1 GiB |
| `max_active_instances` | 4 |
| `default_safety_margin_percent` | 12 |
| `enforce_admission` | True |
| `allow_queue` | True |
| `require_verified_estimate` | False |

### Separation of Concerns

- **Soft budgets** → policy targets, scheduler inputs, alert triggers
- **Configured launch limits** → spec fields (context_size, threads, gpu_layers)
- **Measured usage** → actual process-tree attribution
- **Scheduler admission** → separate decision using estimates + policies
- **VRAM is never hard-capped** — explicitly stated in UI, docs, and code comments

---

## 9. Alerts

### Alert Types

| Type | Trigger | Severity |
|---|---|---|
| `high_usage` (vram/ram) | Utilization >= threshold | warning / critical (>=97%) |
| `low_available` (ram/vram) | Available < threshold | warning / critical (<50% of threshold) |
| `gpu_pressure` (util/temp) | GPU util/temp >= threshold | warning |
| `sudden_increase` (system/instance) | Jump >= 25pp | warning |
| `budget_violation` | Soft budget exceeded | warning/critical |
| `estimation_failed` | GGUF metadata unavailable | warning |

### Alert Fields

`severity`, `resource`, `kind`, `instance_id`, `message`, `actual`, `threshold`, `unit`, `suggestion`, `dedupe_key`, `ts`, `id`, `acknowledged`

### Deduplication

- Cooldown per `dedupe_key` (default 60s)
- Same alert not re-emitted within cooldown window
- `publish_alert()` for out-of-band alerts (e.g., estimation failure)

### Configurability

- All thresholds configurable via `AlertThresholds`
- Persisted in `resource_settings` table
- UI `PoliciesDialog` → "Alert thresholds" tab

---

## 10. Bounded History

| Scope | Structure | Bound |
|---|---|---|
| Global samples | `deque[GlobalResourceSample]` | `history_max_samples` (default 3600) |
| Per-instance samples | `dict[str, deque[InstanceResourceSample]]` | `per_instance_history_max` per instance (default 900) |
| Alerts | `deque[Alert]` | `max_alert_history` (default 200) |
| Events | `deque[dict]` | 300 entries |
| Persisted history | SQLite `resource_history` | Pruned by `history_retention_s` (default 1800s) + `max_rows` |

### `history_summary()`

- Averages: CPU%, RAM%, VRAM%, GPU util
- Peaks: CPU%, RAM%, VRAM%, GPU util, GPU temp
- Per-instance peaks: CPU%, RAM working set, GPU memory
- Sample count, retention window, persistence status

---

## 11. Persistence

### Schema v3 (`SCHEMA_VERSION = 3`)

New tables: `runtime_budgets`, `resource_settings`, `resource_alerts`, `resource_history` + indexes

Migration: `_MIGRATION_3` applied for version < 3; backward compatible with v1/v2

### What's Persisted

- Global resource policy
- Per-instance budgets
- Monitoring settings
- Alert thresholds
- Scheduler policy
- Idle unload policy
- Alerts (with ack state)
- Bounded history samples and events

### Safety

- Settings reads do **not** write (no write on read)
- Safe defaults for all values
- No unexpected overwrite (ON CONFLICT upsert for budgets/policies)
- Existing migration test updated from version 2 → 3

---

## 12. UI: Resource Monitoring Panel

### `ResourceMonitorPanel` (`local_ai_studio/ui/pages/resource_panel.py`)

Embedded in `RuntimePage` as a Card after the overview tabs.

| Tab | Contents |
|---|---|
| **Live monitor** | CPU/RAM/GPU/VRAM tiles, real-time line charts (CPU %, RAM %, GPU util, VRAM %), provenance notes |
| **Instances & budgets** | Per-instance table (CPU, RAM working set, RAM private, GPU memory, device, active reqs), detail view with provenance, Edit budget / Clear budget / Pre-launch estimate buttons |
| **Alerts & queue** | Alerts table (time, severity, resource, instance, actual, threshold, message), Acknowledge/Clear buttons; Queue table (position, instance, priority, attempts, waiting, reason), Cancel selected |
| **History & events** | Sample count, averages/peaks, per-instance peaks, event log |

### Dialogs

| Dialog | Purpose |
|---|---|
| `BudgetDialog` | Edit soft RAM/VRAM/context/threads/offload/min-free/priority/protection for one instance |
| `PoliciesDialog` | Global policy, scheduler, idle unload, alert thresholds (4 tabs) |
| Pre-launch report dialog | Read-only text report (estimate breakdown, fit comparison, budget eval, warnings, recommendations) |

### Design Principles

- Only functional controls (no disabled/placeholder buttons)
- All values labeled with provenance (measured/attributed/estimated/unavailable)
- Clear empty/loading/error states
- GPU metrics marked unavailable when no provider
- Preserves existing `RuntimePage` layout, `_rows`, `tiles`, `_detail_values`, `copy_endpoint_btn`, `logs_card`

### RuntimePage Integration

- `overview()` now includes `"queued"` count
- `_refresh_overview()` total sub-line shows `stopped · queued · unknown`
- `resource_panel` instance attribute on `RuntimePage`
- `runtime/__init__.py` exports all Category 02 symbols

---

## 13. Orchestrator Integration

### New Signals

| Signal | Payload |
|---|---|
| `admission_changed` | `(instance_id, decision_dict)` |
| `queue_changed` | `queue_summaries()` |
| `resource_policy_changed` | `scheduler.status_summary()` |
| `resource_action` | `(action_type, instance_id, reason)` |

### New APIs

- `attach_resource_monitor(monitor)`, `set_activity_provider(provider)`
- `set_budget()`, `get_budget()`, `delete_budget()`, `budgets()`
- `set_global_policy()`, `global_policy()`
- `set_scheduler_policy()`, `scheduler_policy()`
- `set_idle_unload_policy()`, `idle_unload_policy()`
- `prelaunch_report(instance_id)`, `last_admission(instance_id)`
- `queue_state()`, `cancel_queued(instance_id)`, `reevaluate_queue()`
- `resource_scheduler` property

### Controller Wiring (`controller.py`)

- Creates `resource_repo` + `resource_monitor` with instance/budget/activity providers
- Seeds/persists monitoring settings from performance config
- Attaches monitor to runtime; sets tracker resolver/activity handler
- Settings change updates monitor settings/GPU provider
- Shutdown calls `resource_monitor.close()`

---

## 14. Test Results

### New Category 02 Tests: `tests/test_resource_monitoring.py` — **52 passed**

| Category | Tests |
|---|---|
| GPU providers | 6 (unavailable, fake capabilities, no per-process, init error isolation, disabled default) |
| Process tree attribution | 4 (dedup, dead process, no PID, source labels) |
| Memory estimation | 7 (real GGUF, insufficient metadata fallback, file not found, GQA/MQA, sliding window, quantization, pre-launch report, no-GPU unverified) |
| Budget evaluator | 4 (config violations, measured violations, no limits, defaults) |
| Priority/coercion | 1 (coerce_priority/priority_rank) |
| Admission decisions | 5 (accepted, queued, rejected verification, rejected queue disabled, accepted with warning) |
| Queue | 4 (priority ordering, cancel/pop, bounded retry, max size) |
| Idle unload | 5 (disabled, protected instances, active-request guard, when_resources_needed, idle duration) |
| Alert evaluator | 5 (high RAM/VRAM, dedupe cooldown, budget violation, estimation failed, sudden increase) |
| Bounded history | 1 (averages/peaks) |
| Persistence/repository | 3 (CRUD+migration v3, settings read no-write) |
| ResourceMonitorService | 4 (unavailable GPU, set/get provider, process sample attribution, alerts+dedupe) |
| Orchestrator integration | 3 (prelaunch+budget+policy, unsafe launch rejected, queue/cancel) |
| UI panel smoke | 1 (renders with RuntimePage) |

### Full Suite: **434 passed, 1 skipped** (optional real llama.cpp integration)

---

## 15. Limitations

1. **No AMD/Intel GPU providers** — registry is extensible but only NVIDIA implemented
2. **No per-instance GPU utilization** — only per-process GPU memory; GPU compute % remains system-wide
3. **Power only on NVML** — nvidia-smi fallback does not provide power
4. **Low-confidence estimation without GGUF metadata** — file-size fallback explicitly labeled; KV cache may be omitted
5. **Idle unload conservative fallback** — without per-instance request tracking, requires idle lifecycle state + negligible CPU (may not unload promptly)
6. **No real hardware testing performed** — all GPU tests use mock providers; no NVIDIA GPU available in CI
7. **CPU temperature may be unavailable** on some platforms/sensor sets
8. **UI panel not tested with real GPU hardware** — empty/unavailable states covered by tests

---

## 16. Remaining Work

1. **Optional:** Execute real hardware/model integration tests (requires `LOCANO_TEST_LLAMA_SERVER` and `LOCANO_TEST_GGUF` env vars with a real Qwen 1.5B GGUF and llama-server)
2. **Optional:** Register AMD/Intel GPU providers in `GpuProviderRegistry` when hardware available
3. **Optional:** Add GPU power via nvidia-smi fallback (currently NVML-only)
4. **Optional:** Consider adding per-instance GPU utilization estimation (explicitly labeled as estimated) if driver support improves
5. **Future:** Distributed inference, hard GPU isolation, Neural Studio redesign are out of scope per Category 02 requirements

---

## Files Changed/Created

### New Files
- `local_ai_studio/ui/pages/resource_panel.py` — ResourceMonitorPanel, BudgetDialog, PoliciesDialog, pre-launch report dialog
- `tests/test_resource_monitoring.py` — 52 Category 02 unit and integration tests

### Modified Files
- `local_ai_studio/runtime/orchestrator.py` — Added `queued` to `overview()`, resource event recording for queue/idle/shutdown, scheduler integration
- `local_ai_studio/runtime/__init__.py` — Exported Category 02 symbols
- `local_ai_studio/ui/pages/runtime.py` — Imported and embedded `ResourceMonitorPanel`, updated `_refresh_overview` with queued count
- `local_ai_studio/services/resource_monitor.py` — Simplified history_summary averages with helper
- `tests/test_runtime.py` — Updated schema version assertions 2→3, added v3 table checks

### Pre-existing (from architecture phase)
- `core/errors.py` — `InsufficientResourcesError`
- `data/database.py` — Schema v3 migration
- `runtime/budgets.py` — Budget data structures + evaluator
- `runtime/persistence.py` — `ResourceRepository`
- `runtime/scheduler.py` — Admission/queue/idle scheduler
- `runtime/state.py` — `QUEUED` state
- `services/gpu_providers.py` — GPU provider contract/NVIDIA/unavailable/registry
- `services/memory_estimator.py` — GGUF inspection, KV/memory estimation, pre-launch reports
- `services/system.py` — `InferenceTracker` per-instance activity
- `controller.py` — Monitor/scheduler/tracker wiring
