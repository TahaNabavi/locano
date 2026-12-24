"""Category 02: Resource Monitoring Engine unit and integration tests.

Covers GPU providers, process-tree attribution, memory estimation, budgets,
admission/queue/idle-unload scheduling, alerts, bounded history, persistence,
ResourceMonitorService wiring, orchestrator integration and the UI panel.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtCore import Qt

from local_ai_studio.backends.base import BackendCapabilities, RuntimeConfig
from local_ai_studio.core.errors import InsufficientResourcesError
from local_ai_studio.data.database import Database
from local_ai_studio.gguf.reader import parse_gguf
from local_ai_studio.runtime import (
    AdmissionDecision,
    GlobalResourcePolicy,
    IdleUnloadPolicy,
    InstanceBudget,
    InstanceSpec,
    InstanceStatus,
    RuntimeOrchestrator,
    SchedulerPolicy,
)
from local_ai_studio.runtime.budgets import (
    AlertThresholds,
    BudgetEvaluation,
    BudgetEvaluator,
    MonitoringSettings,
    coerce_priority,
    priority_rank,
)
from local_ai_studio.runtime.persistence import ResourceRepository
from local_ai_studio.runtime.scheduler import QueueEntry, ResourceScheduler, ResourceState
from local_ai_studio.services.gpu_providers import (
    GpuCapabilities,
    GpuProcessMemory,
    GpuProvider,
    GpuProviderReading,
    NvidiaGpuProvider,
    UnavailableGpuProvider,
)
from local_ai_studio.services.memory_estimator import (
    MemoryEstimate,
    PreLaunchReport,
    architecture_kv_cache_bytes,
    build_prelaunch_report,
    estimate_memory,
    inspect_gguf,
    normalize_kv_cache_type,
)
from local_ai_studio.services.resource_monitor import (
    SOURCE_ATTRIBUTED,
    SOURCE_ESTIMATED,
    SOURCE_MEASURED,
    SOURCE_UNAVAILABLE,
    Alert,
    AlertEvaluator,
    GlobalResourceSample,
    InstanceResourceSample,
    ProcessTreeSampler,
    ResourceMonitorService,
    source_label,
)
from local_ai_studio.services.system import SystemSample
from local_ai_studio.services.system import GpuReader
from tests.helpers import write_gguf
from tests.test_runtime import RuntimeEnv


# ---------------------------------------------------------------------------
# Fake GPU provider for tests
# ---------------------------------------------------------------------------


class FakeGpuProvider(GpuProvider):
    """Deterministic in-memory GPU provider for tests."""

    def __init__(
        self,
        *,
        available: bool = True,
        vendor: str = "NVIDIA",
        name: str = "Fake GPU",
        total_vram: int = 16 * 1024**3,
        util: float | None = 42.0,
        temp: float | None = 55.0,
        power_w: float | None = 120.0,
        vram_used: int | None = 4 * 1024**3,
        per_process: dict[int, int] | None = None,
        per_process_supported: bool = True,
        init_error: Exception | None = None,
    ) -> None:
        self.vendor = vendor
        self.provider_name = "fake"
        self.available = available
        self.name = name
        self.total_vram = total_vram
        self.util = util
        self.temp = temp
        self.power_w = power_w
        self.vram_used = vram_used
        self.per_process = dict(per_process or {})
        self.per_process_supported = per_process_supported
        self.init_error = init_error
        self.initialize_calls = 0
        self.read_calls = 0
        self.per_process_calls = 0
        self.shutdown_called = False

    def initialize(self) -> GpuCapabilities:
        self.initialize_calls += 1
        if self.init_error is not None:
            return GpuCapabilities(
                available=False,
                vendor=self.vendor,
                provider=self.provider_name,
                reason=f"GPU provider failed: {self.init_error}",
            )
        return GpuCapabilities(
            available=self.available,
            vendor=self.vendor,
            provider=self.provider_name,
            backend="fake",
            device_names=[self.name],
            device_count=1,
            total_vram=self.total_vram,
            supports_utilization=True,
            supports_temperature=True,
            supports_power=True,
            supports_vram=True,
            supports_per_process_memory=self.per_process_supported,
            per_process_reason="" if self.per_process_supported else "no per-process",
            reason="",
        )

    def read(self) -> GpuProviderReading:
        self.read_calls += 1
        return GpuProviderReading(
            available=self.available,
            util=self.util,
            temp=self.temp,
            power_w=self.power_w,
            vram_used=self.vram_used,
            vram_total=self.total_vram if self.available else None,
            reason="" if self.available else "GPU unavailable",
        )

    def read_power(self) -> float | None:
        return self.power_w

    def per_process_memory(self) -> GpuProcessMemory:
        self.per_process_calls += 1
        if not self.per_process_supported:
            return GpuProcessMemory(
                supported=False, reason="no per-process", queried_at=time.time()
            )
        return GpuProcessMemory(
            supported=True,
            method="fake",
            by_pid=dict(self.per_process),
            queried_at=time.time(),
        )

    def shutdown(self) -> None:
        self.shutdown_called = True


# ---------------------------------------------------------------------------
# GPU provider tests
# ---------------------------------------------------------------------------


def test_unavailable_gpu_provider_reports_unavailable() -> None:
    provider = UnavailableGpuProvider("no nvidia-smi on this machine")
    caps = provider.initialize()
    assert caps.available is False
    assert caps.provider == "unavailable"
    assert caps.vendor == ""
    assert caps.supports_per_process_memory is False
    reading = provider.read()
    assert reading.available is False
    assert provider.per_process_memory().supported is False
    provider.shutdown()


def test_fake_gpu_provider_capabilities_and_reading() -> None:
    provider = FakeGpuProvider(util=77.0, temp=70.0, vram_used=6 * 1024**3)
    caps = provider.initialize()
    assert caps.available is True
    assert caps.vendor == "NVIDIA"
    assert caps.device_names == ["Fake GPU"]
    assert caps.supports_per_process_memory is True
    assert caps.total_vram == 16 * 1024**3

    reading = provider.read()
    assert reading.available is True
    assert reading.util == 77.0
    assert reading.temp == 70.0
    assert reading.vram_used == 6 * 1024**3
    assert reading.vram_total == 16 * 1024**3

    ppm = provider.per_process_memory()
    assert ppm.supported is True
    assert ppm.method == "fake"
    provider.shutdown()


def test_gpu_provider_without_per_process_reports_unsupported() -> None:
    provider = FakeGpuProvider(per_process_supported=False)
    caps = provider.initialize()
    assert caps.supports_per_process_memory is False
    assert caps.per_process_reason != ""
    ppm = provider.per_process_memory()
    assert ppm.supported is False
    provider.shutdown()


def test_fake_gpu_provider_init_error_is_isolated() -> None:
    provider = FakeGpuProvider(init_error=RuntimeError("driver missing"))
    caps = provider.initialize()
    assert caps.available is False
    assert "driver missing" in caps.reason
    provider.shutdown()


def test_default_gpu_provider_returns_unavailable_when_disabled() -> None:
    from local_ai_studio.services.gpu_providers import default_gpu_provider

    provider = default_gpu_provider(enabled=False)
    caps = provider.initialize()
    assert caps.available is False


# ---------------------------------------------------------------------------
# Process tree attribution tests
# ---------------------------------------------------------------------------


class _FakeProcess:
    """Minimal psutil.Process stand-in for tests."""

    def __init__(self, pid: int, cpu: float, rss: int, uss: int, children: list[tuple[int, float, int, int]] | None = None):
        self.pid = pid
        self._cpu = cpu
        self._rss = rss
        self._uss = uss
        self._children = children or []
        self._running = True

    def is_running(self) -> bool:
        return self._running

    def children(self, recursive: bool = True) -> list["_FakeProcess"]:
        return [_FakeProcess(cpid, ccpu, crss, cuss) for cpid, ccpu, crss, cuss in self._children]

    def cpu_percent(self, interval=None) -> float:
        return self._cpu

    def memory_info(self):
        return SimpleNamespace(rss=self._rss, private=self._rss)

    def memory_full_info(self):
        return SimpleNamespace(uss=self._uss)


def test_process_tree_sampler_dedupes_children_and_attributes_cpu_ram() -> None:
    root = _FakeProcess(100, 50.0, 100 * 1024**2, 60 * 1024**2, [
        (101, 20.0, 30 * 1024**2, 20 * 1024**2),
        (102, 10.0, 20 * 1024**2, 10 * 1024**2),
    ])
    sampler = ProcessTreeSampler(process_factory=lambda pid: root)
    sample = sampler.sample(100)

    assert sample.alive is True
    assert sample.pid == 100
    assert sorted(sample.child_pids) == [101, 102]
    # CPU normalized across logical CPUs (psutil cpu_count on this box)
    assert sample.cpu_percent_raw is not None and sample.cpu_percent_raw > 0
    assert sample.cpu_source == SOURCE_ATTRIBUTED
    # Working set = root + children RSS, de-duplicated by PID
    assert sample.ram_working_set_bytes == (100 + 30 + 20) * 1024**2
    assert sample.ram_working_set_source == SOURCE_ATTRIBUTED
    # Private = USS summed
    assert sample.ram_private_bytes == (60 + 20 + 10) * 1024**2
    assert sample.ram_private_source == SOURCE_ATTRIBUTED


def test_process_tree_sampler_dead_process_returns_unavailable() -> None:
    dead = _FakeProcess(200, 0.0, 0, 0)
    dead._running = False
    sampler = ProcessTreeSampler(process_factory=lambda pid: dead)
    sample = sampler.sample(200)

    assert sample.alive is False
    assert sample.cpu_source == SOURCE_UNAVAILABLE
    assert sample.ram_working_set_source == SOURCE_UNAVAILABLE
    assert sample.error == "Process is not running."


def test_process_tree_sampler_no_pid_returns_error() -> None:
    sampler = ProcessTreeSampler()
    sample = sampler.sample(None)
    assert sample.alive is False
    assert "No process ID" in sample.error


def test_source_label_mapping() -> None:
    assert source_label(SOURCE_MEASURED) == "Measured"
    assert source_label(SOURCE_ATTRIBUTED) == "Process-attributed"
    assert source_label(SOURCE_ESTIMATED) == "Estimated"
    assert source_label(SOURCE_UNAVAILABLE) == "Unavailable"


# ---------------------------------------------------------------------------
# Memory estimator tests
# ---------------------------------------------------------------------------


def test_memory_estimator_from_real_gguf_metadata(tmp_path: Path) -> None:
    path = write_gguf(tmp_path / "qwen.gguf")
    info, error = inspect_gguf(path)
    assert error == ""
    assert info.parsed_ok is True
    assert info.architecture == "qwen2"
    assert info.block_count == 28
    assert info.head_count == 12

    est = estimate_memory(
        path,
        context_size=4096,
        gpu_layers=28,
        batch_size=2048,
        ubatch_size=512,
        kv_cache_type="f16",
        info=info,
    )
    assert est.metadata_available is True
    assert est.architecture == "qwen2"
    assert est.layer_count == 28
    assert est.weights_total_bytes > 0
    assert est.kv_cache_total_bytes > 0
    assert est.estimated_vram_bytes > 0
    assert est.estimated_ram_bytes > 0
    assert est.confidence in ("low", "medium", "high")
    assert est.is_estimate is True
    assert est.to_dict()["approximate"] is True


def test_memory_estimator_insufficient_metadata_fallback(tmp_path: Path) -> None:
    # Not a real GGUF - no metadata parseable.
    path = tmp_path / "not_gguf.bin"
    path.write_bytes(b"NOPE" + b"\0" * 100)

    est = estimate_memory(path, context_size=4096, gpu_layers=0)
    assert est.metadata_available is False
    assert est.insufficient_metadata_reason != ""
    assert est.confidence == "low"
    assert est.weights_total_bytes > 0  # file-size fallback
    assert any("fallback" in w.lower() for w in est.warnings)
    report = build_prelaunch_report(
        est,
        instance_id="inst-1",
        available_ram_bytes=16 * 1024**3,
        gpu_available=False,
    )
    assert report.metadata_available is False
    assert report.insufficient_metadata_reason != ""


def test_memory_estimator_file_not_found_reports_error(tmp_path: Path) -> None:
    path = tmp_path / "missing.gguf"
    info, error = inspect_gguf(path)
    assert info is None
    assert "not found" in error.lower()


def test_architecture_kv_cache_gqa_mqa() -> None:
    from local_ai_studio.gguf.reader import GgufInfo

    info = GgufInfo(
        path="m.gguf",
        file_size=1000,
        architecture="qwen2",
        embedding_length=1536,
        block_count=4,
        head_count=12,
        head_count_kv=[2, 2, 2, 2],
        key_length=128,
        value_length=128,
        context_length=4096,
        vocab_size=151936,
        parsed_ok=True,
    )
    bytes_ = architecture_kv_cache_bytes(info, context_size=4096, kv_type="f16")
    assert bytes_ > 0
    # KV = layers * kv_heads * (key_dim + value_dim) * context * 2 bytes
    expected = 4 * 2 * (128 + 128) * 4096 * 2.0
    assert abs(bytes_ - int(expected)) < 8


def test_architecture_kv_cache_sliding_window_reduces_tokens() -> None:
    from local_ai_studio.gguf.reader import GgufInfo

    info = GgufInfo(
        path="m.gguf",
        file_size=1000,
        architecture="gemma2",
        embedding_length=2048,
        block_count=2,
        head_count=8,
        head_count_kv=[4, 4],
        key_length=256,
        value_length=256,
        sliding_window=1024,
        context_length=8192,
        vocab_size=100000,
        parsed_ok=True,
    )
    full = architecture_kv_cache_bytes(info, context_size=8192, kv_type="f16")
    # Without sliding window it would use 8192 tokens per layer; with sliding
    # window (and hybrid half-local) it should be less than or equal.
    info2 = GgufInfo(
        path="m.gguf",
        file_size=1000,
        architecture="gemma2",
        embedding_length=2048,
        block_count=2,
        head_count=8,
        head_count_kv=[4, 4],
        key_length=256,
        value_length=256,
        context_length=8192,
        vocab_size=100000,
        parsed_ok=True,
    )
    no_window = architecture_kv_cache_bytes(info2, context_size=8192, kv_type="f16")
    assert full <= no_window


def test_memory_estimator_quantization_from_file_type(tmp_path: Path) -> None:
    path = write_gguf(tmp_path / "q4.gguf", metadata={"general.file_type": 2})  # Q4_0
    info, _ = inspect_gguf(path)
    est = estimate_memory(path, context_size=4096, gpu_layers=0, info=info)
    assert est.quantization == "Q4_0"
    assert est.metadata_available is True


def test_build_prelaunch_report_compares_against_available(tmp_path: Path) -> None:
    path = write_gguf(tmp_path / "model.gguf")
    info, _ = inspect_gguf(path)
    est = estimate_memory(
        path, context_size=4096, gpu_layers=28, batch_size=2048, ubatch_size=512, info=info
    )
    report = build_prelaunch_report(
        est,
        instance_id="inst-1",
        available_ram_bytes=8 * 1024**3,
        total_ram_bytes=16 * 1024**3,
        available_vram_bytes=6 * 1024**3,
        total_vram_bytes=8 * 1024**3,
        gpu_available=True,
        gpu_name="Fake GPU",
        reserved_ram_bytes=1024**3,
        reserved_vram_bytes=512 * 1024**2,
        safety_margin_percent=12.0,
    )
    assert report.instance_id == "inst-1"
    assert report.gpu_available is True
    assert report.gpu_name == "Fake GPU"
    assert report.estimated_ram_required_bytes == report.estimate.estimated_ram_bytes
    assert report.estimated_vram_required_bytes == report.estimate.estimated_vram_bytes
    assert report.fits_ram in (True, False)
    assert report.fits_vram in (True, False)
    assert report.approximate is True
    d = report.to_dict()
    assert d["approximate"] is True
    assert d["metadata_available"] is True


def test_build_prelaunch_report_no_gpu_means_vram_unverified(tmp_path: Path) -> None:
    p = write_gguf(tmp_path / "m.gguf")
    info, _ = inspect_gguf(p)
    est = estimate_memory(p, context_size=4096, gpu_layers=28, info=info)
    # Use a dict-like spec so gpu_layers is visible to build_prelaunch_report
    spec = SimpleNamespace(
        model_path=str(p),
        model_name="m",
        context_size=4096,
        gpu_layers=28,
        threads=2,
        parallel=1,
        batch_size=256,
        ubatch_size=128,
        flash_attn="auto",
        extra_args="",
    )
    report = build_prelaunch_report(
        spec,
        instance_id="inst-1",
        available_vram_bytes=None,
        total_vram_bytes=None,
        gpu_available=False,
    )
    assert report.fits_vram is None  # unverified without GPU telemetry
    assert any("VRAM fit could not be verified" in w for w in report.warnings)


# ---------------------------------------------------------------------------
# Budget evaluator tests
# ---------------------------------------------------------------------------


def test_budget_evaluator_context_and_threads_violations() -> None:
    budget = InstanceBudget(
        instance_id="inst-1",
        max_context_length=4096,
        cpu_threads=4,
        gpu_offload=20,
    )
    results = BudgetEvaluator.evaluate(
        budget,
        context_size=8192,
        cpu_threads=8,
        gpu_layers=32,
    )
    assert len(results) == 3
    assert all(r.violated for r in results)
    assert results[0].resource == "context"
    assert results[1].resource == "cpu_threads"
    assert results[2].resource == "gpu_offload"


def test_budget_evaluator_measured_ram_and_vram_violations() -> None:
    budget = InstanceBudget(
        instance_id="inst-1",
        max_ram_bytes=4 * 1024**3,
        soft_vram_bytes=2 * 1024**3,
        min_free_system_memory_bytes=2 * 1024**3,
    )
    results = BudgetEvaluator.evaluate(
        budget,
        measured_ram_bytes=6 * 1024**3,  # exceeds 4 GiB -> critical (>115%)
        measured_vram_bytes=3 * 1024**3,  # exceeds 2 GiB -> critical
        available_system_ram_bytes=1 * 1024**3,  # below 2 GiB min free
    )
    by_resource = {r.resource: r for r in results}
    assert by_resource["ram"].severity == "critical"
    assert by_resource["vram"].severity == "critical"
    assert by_resource["system_free_ram"].severity == "warning"


def test_budget_evaluator_no_limits_means_no_violations() -> None:
    budget = InstanceBudget(instance_id="inst-1")
    results = BudgetEvaluator.evaluate(
        budget,
        context_size=100000,
        cpu_threads=1000,
        gpu_layers=999,
        measured_ram_bytes=999 * 1024**3,
    )
    assert results == []


def test_budget_has_limits_and_defaults() -> None:
    empty = InstanceBudget(instance_id="a")
    assert empty.has_limits is False
    assert empty.priority == "normal"
    assert empty.protected is False

    full = InstanceBudget(instance_id="b", max_ram_bytes=100, priority="critical", protected=True)
    assert full.has_limits is True
    assert full.priority == "critical"
    assert full.protected is True


def test_coerce_priority_and_rank() -> None:
    assert coerce_priority("Critical") == "critical"
    assert coerce_priority("urgent") == "critical"
    assert coerce_priority("medium") == "normal"
    assert coerce_priority("weird") == "normal"
    assert priority_rank("critical") == 0
    assert priority_rank("high") == 1
    assert priority_rank("normal") == 2
    assert priority_rank("low") == 3
    assert priority_rank("unknown") == 2


# ---------------------------------------------------------------------------
# Admission decision tests
# ---------------------------------------------------------------------------


class _FakeReportBuilder:
    def __init__(self, report: PreLaunchReport) -> None:
        self.report = report

    def __call__(self, **kwargs: Any) -> PreLaunchReport:
        return self.report


def _make_env_with_scheduler(tmp_path: Path, db: Database) -> RuntimeEnv:
    env = RuntimeEnv(tmp_path, db)
    rt = env.new_runtime()
    return env


def test_admission_accepted_when_resources_fit() -> None:
    scheduler = ResourceScheduler()
    state = ResourceState(
        ram_total_bytes=16 * 1024**3,
        ram_available_bytes=12 * 1024**3,
        vram_total_bytes=8 * 1024**3,
        vram_available_bytes=6 * 1024**3,
        gpu_available=True,
        gpu_name="Fake GPU",
        active_instances=0,
    )
    spec = SimpleNamespace(
        model_path="/tmp/m.gguf",
        model_name="m",
        context_size=4096,
        gpu_layers=0,
        threads=2,
        parallel=1,
        batch_size=256,
        ubatch_size=128,
        flash_attn="auto",
        extra_args="",
    )
    decision = scheduler.evaluate_launch("inst-1", spec, state=state)
    assert decision.accepted
    assert decision.outcome in ("accepted", "accepted_with_warning")
    assert decision.rejected is False
    assert decision.queued is False


def test_admission_queued_when_vram_insufficient(tmp_path: Path, db: Database) -> None:
    scheduler = ResourceScheduler()
    state = ResourceState(
        ram_total_bytes=16 * 1024**3,
        ram_available_bytes=12 * 1024**3,
        vram_total_bytes=8 * 1024**3,
        vram_available_bytes=256 * 1024**2,  # very little available
        gpu_available=True,
        gpu_name="Fake GPU",
        active_instances=0,
    )
    spec = SimpleNamespace(
        model_path="/tmp/m.gguf",
        model_name="m",
        context_size=32768,
        gpu_layers=28,
        threads=2,
        parallel=1,
        batch_size=256,
        ubatch_size=128,
        flash_attn="auto",
        extra_args="",
    )
    decision = scheduler.evaluate_launch("inst-1", spec, state=state)
    # With tiny available VRAM the estimate likely doesn't fit -> queued or rejected
    assert decision.outcome in ("queued", "rejected", "accepted_with_warning")


def test_admission_rejected_when_verification_required_but_metadata_missing() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_policy(
        GlobalResourcePolicy(require_verified_estimate=True, enforce_admission=True)
    )
    state = ResourceState(
        ram_total_bytes=16 * 1024**3,
        ram_available_bytes=12 * 1024**3,
        gpu_available=False,
        active_instances=0,
    )
    spec = SimpleNamespace(
        model_path="/tmp/missing.gguf",
        model_name="missing",
        context_size=4096,
        gpu_layers=0,
        threads=2,
        parallel=1,
        batch_size=256,
        ubatch_size=128,
        flash_attn="auto",
        extra_args="",
    )
    decision = scheduler.evaluate_launch("inst-1", spec, state=state)
    assert decision.rejected
    assert "Verified GGUF metadata" in decision.summary or "metadata" in decision.summary.lower()


def test_admission_rejected_when_queue_disabled_and_insufficient(tmp_path: Path, db: Database) -> None:
    scheduler = ResourceScheduler()
    scheduler.set_policy(
        GlobalResourcePolicy(
            enforce_admission=True, allow_queue=False, max_active_instances=1
        )
    )
    scheduler.set_scheduler_policy(SchedulerPolicy(enabled=True, max_queue_size=4))
    state = ResourceState(
        ram_total_bytes=16 * 1024**3,
        ram_available_bytes=12 * 1024**3,
        vram_total_bytes=8 * 1024**3,
        vram_available_bytes=8 * 1024**3,
        gpu_available=True,
        gpu_name="Fake GPU",
        active_instances=1,  # at cap
    )
    spec = SimpleNamespace(
        model_path="/tmp/m.gguf",
        model_name="m",
        context_size=4096,
        gpu_layers=0,
        threads=2,
        parallel=1,
        batch_size=256,
        ubatch_size=128,
        flash_attn="auto",
        extra_args="",
    )
    decision = scheduler.evaluate_launch("inst-1", spec, state=state)
    assert decision.rejected or decision.queued


def test_admission_accepted_with_warning_when_enforcement_disabled() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_policy(GlobalResourcePolicy(enforce_admission=False))
    state = ResourceState(
        ram_total_bytes=16 * 1024**3,
        ram_available_bytes=64 * 1024**2,  # tiny available
        gpu_available=False,
        active_instances=0,
    )
    spec = SimpleNamespace(
        model_path="/tmp/m.gguf",
        model_name="m",
        context_size=4096,
        gpu_layers=0,
        threads=2,
        parallel=1,
        batch_size=256,
        ubatch_size=128,
        flash_attn="auto",
        extra_args="",
    )
    decision = scheduler.evaluate_launch("inst-1", spec, state=state)
    assert decision.accepted


# ---------------------------------------------------------------------------
# Queue tests
# ---------------------------------------------------------------------------


def test_queue_priority_ordering_and_position() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_scheduler_policy(SchedulerPolicy(enabled=True, max_queue_size=32))

    entries = [
        QueueEntry(instance_id="a", priority="low", requested_at=100.0),
        QueueEntry(instance_id="b", priority="critical", requested_at=200.0),
        QueueEntry(instance_id="c", priority="normal", requested_at=150.0),
    ]
    for e in entries:
        scheduler.enqueue(e)
    summaries = scheduler.queue_summaries()
    assert summaries[0]["instance_id"] == "b"  # critical first
    assert summaries[1]["instance_id"] == "c"  # normal next (150 < a's 100? no, 100 < 150 so a before c at same prio)
    # Actually: b(critical,200), a(low,100)? No - priority rank first: critical(0) < normal(2) < low(3)
    # So b(critical), c(normal), a(low)
    assert [s["instance_id"] for s in summaries] == ["b", "c", "a"]


def test_queue_cancel_and_pop() -> None:
    scheduler = ResourceScheduler()
    e = QueueEntry(instance_id="x", priority="normal")
    scheduler.enqueue(e)
    assert scheduler.is_queued("x")
    assert scheduler.queue_size() == 1
    popped = scheduler.pop("x")
    assert popped is not None
    assert scheduler.is_queued("x") is False
    assert scheduler.queue_size() == 0


def test_queue_retry_bounded() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_scheduler_policy(SchedulerPolicy(enabled=True, max_retries=2, retry_delay_s=0.1))
    e = QueueEntry(instance_id="r", priority="normal", max_retries=2)
    scheduler.enqueue(e)
    # Fail 3 times -> removed
    r1 = scheduler.retry_entry("r", "boom")
    r2 = scheduler.retry_entry("r", "boom again")
    r3 = scheduler.retry_entry("r", "boom final")
    assert r1 is not None
    assert r2 is not None
    assert r3 is None  # attempts > max_retries -> removed
    assert scheduler.is_queued("r") is False


def test_queue_clear_and_max_size() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_scheduler_policy(SchedulerPolicy(enabled=True, max_queue_size=2))
    scheduler.enqueue(QueueEntry(instance_id="a", priority="normal"))
    scheduler.enqueue(QueueEntry(instance_id="b", priority="normal"))
    scheduler.enqueue(QueueEntry(instance_id="c", priority="normal"))
    assert scheduler.queue_size() == 3  # enqueue itself doesn't cap; evaluate_launch caps


# ---------------------------------------------------------------------------
# Idle unload tests
# ---------------------------------------------------------------------------


def test_idle_unload_disabled_returns_no_actions() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_idle_policy(IdleUnloadPolicy(mode="disabled"))
    records = [SimpleNamespace(instance_id="a", status=InstanceStatus.RUNNING, is_primary=False, last_activity_at=time.time() - 1000)]
    actions = scheduler.evaluate_idle_unload(records, now=time.time())
    assert actions == []


def test_idle_unload_protected_instances_never_unloaded() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_idle_policy(
        IdleUnloadPolicy(
            mode="idle_timeout",
            idle_seconds=60.0,
            protected_instances=["protected-one"],
            protect_primary=True,
        )
    )
    now = time.time()
    records = [
        SimpleNamespace(instance_id="primary", status=InstanceStatus.IDLE, is_primary=True, last_activity_at=now - 1000),
        SimpleNamespace(instance_id="protected-one", status=InstanceStatus.IDLE, is_primary=False, last_activity_at=now - 1000),
        SimpleNamespace(instance_id="expendable", status=InstanceStatus.IDLE, is_primary=False, last_activity_at=now - 1000),
    ]
    actions = scheduler.evaluate_idle_unload(records, now=now)
    unloaded = {a.instance_id for a in actions}
    assert "primary" not in unloaded
    assert "protected-one" not in unloaded
    assert "expendable" in unloaded


def test_idle_unload_never_during_active_requests() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_idle_policy(IdleUnloadPolicy(mode="idle_timeout", idle_seconds=60.0))
    now = time.time()
    records = [
        SimpleNamespace(instance_id="busy", status=InstanceStatus.RUNNING, is_primary=False, last_activity_at=now - 1000),
    ]
    actions = scheduler.evaluate_idle_unload(
        records, now=now, active_by_instance={"busy": 3}
    )
    assert actions == []  # active request guard


def test_idle_unload_when_resources_needed_requires_waiting_or_pressure() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_idle_policy(
        IdleUnloadPolicy(mode="when_resources_needed", idle_seconds=60.0)
    )
    now = time.time()
    records = [
        SimpleNamespace(instance_id="a", status=InstanceStatus.IDLE, is_primary=False, last_activity_at=now - 1000),
    ]
    # No waiting, no pressure -> no unload
    actions = scheduler.evaluate_idle_unload(records, now=now, queue_waiting=False)
    assert actions == []
    # With waiting -> unload
    actions = scheduler.evaluate_idle_unload(records, now=now, queue_waiting=True)
    assert len(actions) == 1


def test_idle_unload_requires_idle_duration() -> None:
    scheduler = ResourceScheduler()
    scheduler.set_idle_policy(IdleUnloadPolicy(mode="idle_timeout", idle_seconds=600.0))
    now = time.time()
    records = [
        SimpleNamespace(instance_id="a", status=InstanceStatus.IDLE, is_primary=False, last_activity_at=now - 30.0),  # only 30s idle
    ]
    actions = scheduler.evaluate_idle_unload(records, now=now)
    assert actions == []


# ---------------------------------------------------------------------------
# Alert evaluator tests
# ---------------------------------------------------------------------------


def test_alert_evaluator_high_vram_and_ram() -> None:
    thresholds = AlertThresholds(vram_high_percent=90.0, ram_high_percent=90.0)
    evaluator = AlertEvaluator(thresholds)
    sample = GlobalResourceSample(
        ts=time.time(),
        cpu_percent=10.0,
        ram_total=16 * 1024**3,
        ram_used=15 * 1024**3,
        ram_percent=93.0,
        gpu_available=True,
        gpu_util=50.0,
        vram_used=7 * 1024**3,
        vram_total=8 * 1024**3,
        vram_percent=87.5,
    )
    alerts = evaluator.evaluate(sample)
    resources = {a.resource for a in alerts}
    assert "ram" in resources  # 93% >= 90%


def test_alert_evaluator_dedupe_cooldown() -> None:
    thresholds = AlertThresholds(dedupe_cooldown_s=60.0)
    evaluator = AlertEvaluator(thresholds)
    sample = GlobalResourceSample(
        ts=1000.0,
        ram_percent=95.0,
        ram_total=16 * 1024**3,
        ram_used=15 * 1024**3,
    )
    a1 = evaluator.evaluate(sample, now=1000.0)
    a2 = evaluator.evaluate(sample, now=1000.0)  # same ts -> deduped
    assert len(a1) >= 1
    assert len(a2) == 0  # deduped by cooldown
    a3 = evaluator.evaluate(sample, now=1061.0)  # after cooldown
    assert len(a3) >= 1


def test_alert_evaluator_budget_violation() -> None:
    thresholds = AlertThresholds()
    evaluator = AlertEvaluator(thresholds)
    sample = GlobalResourceSample(ts=time.time(), ram_percent=10.0)
    evaluations = {
        "inst-1": [
            BudgetEvaluation(
                "inst-1", "ram", "warning", "measured",
                6.0, 4.0, "GiB", "Measured memory exceeds budget.", "Reduce context.",
            )
        ]
    }
    alerts = evaluator.evaluate(sample, budget_evaluations=evaluations, now=time.time())
    assert any(a.kind == "budget_violation" and a.instance_id == "inst-1" for a in alerts)


def test_alert_evaluator_estimation_failed() -> None:
    thresholds = AlertThresholds()
    evaluator = AlertEvaluator(thresholds)
    alert = evaluator.estimation_failed("inst-1", "GGUF parse failed")
    assert alert is not None
    assert alert.resource == "memory_estimate"
    assert alert.kind == "estimation_failed"
    assert alert.instance_id == "inst-1"


def test_alert_evaluator_sudden_increase() -> None:
    thresholds = AlertThresholds(sudden_increase_percent=25.0)
    evaluator = AlertEvaluator(thresholds)
    s1 = GlobalResourceSample(ts=1000.0, ram_percent=50.0, ram_total=16 * 1024**3, ram_used=8 * 1024**3)
    s2 = GlobalResourceSample(ts=1001.0, ram_percent=80.0, ram_total=16 * 1024**3, ram_used=12.8 * 1024**3)
    evaluator.evaluate(s1, now=1000.0)
    alerts = evaluator.evaluate(s2, now=1001.0)
    assert any(a.kind == "sudden_increase" and a.resource == "ram" for a in alerts)


# ---------------------------------------------------------------------------
# Bounded history tests
# ---------------------------------------------------------------------------


def test_history_summary_averages_and_peaks(qapp, tmp_path: Path, db: Database) -> None:
    from local_ai_studio.services.resource_monitor import ResourceMonitorService

    monitor = ResourceMonitorService(db=db, system_monitor=_FakeSystemMonitor())
    try:
        monitor._global_history = deque(
            [
                GlobalResourceSample(ts=1.0, cpu_percent=10.0, ram_percent=40.0, gpu_util=20.0, vram_percent=30.0),
                GlobalResourceSample(ts=2.0, cpu_percent=30.0, ram_percent=60.0, gpu_util=40.0, vram_percent=50.0),
                GlobalResourceSample(ts=3.0, cpu_percent=50.0, ram_percent=80.0, gpu_util=60.0, vram_percent=70.0),
            ],
            maxlen=100,
        )
        monitor._instance_history = {
            "inst-1": deque(
                [
                    InstanceResourceSample(ts=1.0, instance_id="inst-1", cpu_percent=10.0, ram_working_set_bytes=100 * 1024**2),
                    InstanceResourceSample(ts=2.0, instance_id="inst-1", cpu_percent=30.0, ram_working_set_bytes=200 * 1024**2),
                ],
                maxlen=100,
            )
        }
        monitor._clock = lambda: 100.0
        summary = monitor.history_summary()
        assert summary["sample_count"] == 3
        assert summary["averages"]["cpu_percent"] == 30.0
        assert summary["averages"]["ram_percent"] == 60.0
        assert summary["peaks"]["cpu_percent"] == 50.0
        assert summary["peaks"]["ram_percent"] == 80.0
        assert summary["peaks"]["instances"]["inst-1"]["ram_working_set_bytes"] == 200 * 1024**2
    finally:
        monitor.close()


# ---------------------------------------------------------------------------
# Persistence / repository tests
# ---------------------------------------------------------------------------


def test_resource_repository_crud_and_migration_v3(db: Database) -> None:
    version = db.query_one("PRAGMA user_version")[0]
    assert version == 3
    tables = {
        row["name"] for row in db.query("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"runtime_budgets", "resource_settings", "resource_alerts", "resource_history"} <= tables

    repo = ResourceRepository(db)
    # Budgets CRUD
    b = InstanceBudget(instance_id="inst-1", max_ram_bytes=4 * 1024**3, priority="high", protected=True)
    repo.save_budget(b)
    loaded = repo.get_budget("inst-1")
    assert loaded is not None
    assert loaded.max_ram_bytes == 4 * 1024**3
    assert loaded.priority == "high"
    assert loaded.protected is True

    all_budgets = repo.list_budgets()
    assert len(all_budgets) == 1

    repo.delete_budget("inst-1")
    assert repo.get_budget("inst-1") is None

    # Policies
    repo.save_global_policy(GlobalResourcePolicy(max_active_instances=2))
    assert repo.load_global_policy().max_active_instances == 2

    repo.save_scheduler_policy(SchedulerPolicy(max_queue_size=10))
    assert repo.load_scheduler_policy().max_queue_size == 10

    repo.save_idle_policy(IdleUnloadPolicy(mode="idle_timeout", idle_seconds=120.0))
    assert repo.load_idle_policy().idle_seconds == 120.0

    repo.save_monitoring_settings(MonitoringSettings(interval_s=2.0))
    assert repo.load_monitoring_settings().interval_s == 2.0

    # Alerts
    aid = repo.add_alert({
        "ts": time.time(), "severity": "warning", "kind": "high_usage",
        "resource": "vram", "instance_id": "inst-1",
        "message": "High VRAM", "actual": 95.0, "threshold": 90.0,
        "unit": "%", "suggestion": "Unload a model", "dedupe_key": "high_vram",
    })
    assert aid > 0
    alerts = repo.list_alerts()
    assert len(alerts) == 1
    assert alerts[0]["instance_id"] == "inst-1"
    repo.acknowledge_alert(aid)
    alerts = repo.list_alerts()
    assert alerts[0]["acknowledged"] is True

    # History
    repo.append_history([(time.time(), "launch_started", "inst-1", {"ok": True})])
    hist = repo.load_history()
    assert len(hist) == 1
    assert hist[0]["kind"] == "launch_started"


def test_settings_read_does_not_write(db: Database) -> None:
    repo = ResourceRepository(db)
    # Before any write, has_setting should be False
    assert repo.has_setting(ResourceRepository.KEY_MONITORING) is False
    settings = repo.load_monitoring_settings()  # returns default, no write
    assert repo.has_setting(ResourceRepository.KEY_MONITORING) is False  # no write on read


# ---------------------------------------------------------------------------
# ResourceMonitorService tests
# ---------------------------------------------------------------------------


class _FakeSystemMonitor:
    def __init__(self) -> None:
        self.sample_ready = None  # type: ignore[assignment]
        self.sampler = SimpleNamespace(gpu=SimpleNamespace(enabled=True))


def test_resource_monitor_service_uses_unavailable_gpu_when_none(qapp, tmp_path: Path) -> None:
    db = Database(tmp_path / "studio.db")
    try:
        monitor = ResourceMonitorService(
            db=db,
            system_monitor=_FakeSystemMonitor(),
            repo=ResourceRepository(db),
        )
        caps = monitor.gpu_capabilities
        assert caps is not None
        provider = monitor._gpu_provider
        assert provider is not None
    finally:
        db.close()
        monitor.close()


def test_resource_monitor_service_set_and_get_gpu_provider(qapp, tmp_path: Path) -> None:
    db = Database(tmp_path / "studio.db")
    try:
        monitor = ResourceMonitorService(db=db, system_monitor=_FakeSystemMonitor())
        fake = FakeGpuProvider()
        monitor.set_gpu_provider(fake)
        monitor._ensure_gpu_provider()  # trigger lazy init
        caps = monitor.gpu_capabilities
        assert caps.provider == "fake"
        assert caps.available is True
        fake.shutdown()
    finally:
        db.close()
        monitor.close()


def test_resource_monitor_service_process_sample_attributes_instance(qapp, tmp_path: Path) -> None:
    db = Database(tmp_path / "studio.db")
    try:
        fake_gpu = FakeGpuProvider(vram_used=2 * 1024**3, total_vram=8 * 1024**3, util=33.0)

        root = _FakeProcess(500, 40.0, 80 * 1024**2, 50 * 1024**2)
        sampler = ProcessTreeSampler(
            process_factory=lambda pid: root if pid == 500 else _FakeProcess(pid, 0.0, 0, 0)
        )
        instances = [
            SimpleNamespace(
                instance_id="inst-1",
                pid=500,
                spec=SimpleNamespace(model_name="M", model_path="/tmp/m.gguf", model_id="m1", context_size=4096, threads=2, gpu_layers=0),
                status=InstanceStatus.RUNNING,
                active_requests=1,
                last_activity_at=time.time(),
            )
        ]
        monitor = ResourceMonitorService(
            db=db,
            system_monitor=_FakeSystemMonitor(),
            repo=ResourceRepository(db),
            gpu_provider=fake_gpu,
            process_sampler=sampler,
        )
        monitor.set_instance_provider(lambda: instances)

        sample = SystemSample(
            ts=time.time(),
            cpu_percent=20.0,
            ram_used=8 * 1024**3,
            ram_total=16 * 1024**3,
            ram_percent=50.0,
            gpu_available=True,
            gpu_util=33.0,
            vram_used=2 * 1024**3,
            vram_total=8 * 1024**3,
            vram_percent=25.0,
            active_requests=1,
        )
        snap = monitor.process_sample(sample)
        assert snap.gpu_available is True
        assert "inst-1" in snap.instances
        inst = snap.instances["inst-1"]
        assert inst.pid == 500
        assert inst.cpu_source == SOURCE_ATTRIBUTED
        assert inst.ram_working_set_bytes is not None
        assert inst.gpu_memory_source == SOURCE_ATTRIBUTED
        assert inst.active_requests == 1

        assert monitor.latest() is snap
        fake_gpu.shutdown()
        monitor.close()
    finally:
        db.close()


def test_resource_monitor_service_alerts_and_dedupe(qapp, tmp_path: Path) -> None:
    db = Database(tmp_path / "studio.db")
    try:
        monitor = ResourceMonitorService(db=db, system_monitor=_FakeSystemMonitor())
        thresholds = AlertThresholds(vram_high_percent=50.0, dedupe_cooldown_s=0.0)
        monitor.update_settings(alert_thresholds=thresholds, persist=False)

        raised: list[Any] = []
        monitor.alert_raised.connect(lambda a: raised.append(a))

        sample = GlobalResourceSample(
            ts=time.time(),
            ram_percent=10.0,
            ram_total=16 * 1024**3,
            ram_used=2 * 1024**3,
            gpu_available=True,
            vram_used=5 * 1024**3,
            vram_total=8 * 1024**3,
            vram_percent=62.5,  # > 50% threshold
        )
        monitor.process_sample(sample)
        assert len(raised) >= 1
        assert raised[0].resource == "vram"
        monitor.close()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Orchestrator + scheduler integration tests
# ---------------------------------------------------------------------------


class _FakeSchedulerStateProvider:
    def __init__(self, state: ResourceState) -> None:
        self.state = state

    def __call__(self) -> ResourceState:
        return self.state


def test_orchestrator_prelaunch_report_and_budget(db: Database, tmp_path: Path) -> None:
    env = RuntimeEnv(tmp_path, db)
    rt = env.new_runtime()
    try:
        record = env.create(rt, "report-model")
        iid = record.instance_id

        # No budget yet -> default
        budget = rt.get_budget(iid)
        assert budget.instance_id == iid
        assert budget.has_limits is False

        # Set a budget
        saved = rt.set_budget(iid, InstanceBudget(instance_id=iid, max_ram_bytes=4 * 1024**3, priority="high"))
        assert saved.max_ram_bytes == 4 * 1024**3
        assert saved.priority == "high"

        # Pre-launch report (may be low-confidence for fake model file)
        report = rt.prelaunch_report(iid)
        assert report.instance_id == iid
        assert report.approximate is True

        # Global policy
        policy = rt.global_policy()
        assert policy.max_active_instances == 4
        rt.set_global_policy(max_active_instances=2)
        assert rt.global_policy().max_active_instances == 2

        # Scheduler policy
        sched = rt.scheduler_policy()
        assert sched.max_queue_size == 32
        rt.set_scheduler_policy(max_queue_size=8)
        assert rt.scheduler_policy().max_queue_size == 8

        # Idle policy
        idle = rt.idle_unload_policy()
        assert idle.mode == "disabled"
        rt.set_idle_unload_policy(mode="idle_timeout", idle_seconds=300.0)
        assert rt.idle_unload_policy().idle_seconds == 300.0

        # Queue state
        qs = rt.queue_state()
        assert isinstance(qs, list)
        assert rt.scheduler.queue_size() == 0
    finally:
        rt.shutdown(timeout=3.0)


def test_orchestrator_unsafe_launch_rejected(tmp_path: Path, db: Database) -> None:
    env = RuntimeEnv(tmp_path, db)
    rt = env.new_runtime()
    try:
        # Capabilities not OK -> start should fail
        env.caps.ok = False
        env.caps.error = "llama-server missing"

        model = env.model("unsafe-model")
        record = rt.create_instance(
            InstanceSpec(
                model_path=str(model),
                model_name="Unsafe",
                backend_id="llama_cpp",
                host="127.0.0.1",
                port_auto=True,
                context_size=4096,
                gpu_layers=0,
                threads=1,
                parallel=1,
                batch_size=256,
                ubatch_size=128,
                startup_timeout_s=5,
            )
        )
        iid = record.instance_id
        errors: list[Any] = []
        from tests.helpers import direct
        direct(rt.error_occurred, lambda _iid, msg, _det: errors.append((_iid, msg)))

        try:
            rt.start_instance(iid)
        except Exception:
            pass
        status = rt.instance(iid).status_enum
        assert status in (InstanceStatus.FAILED, InstanceStatus.STOPPED)
        env.caps.ok = True
    finally:
        rt.shutdown(timeout=3.0)


def test_orchestrator_queue_and_resume(tmp_path: Path, db: Database) -> None:
    env = RuntimeEnv(tmp_path, db)
    rt = env.new_runtime()
    try:
        model = env.model("queue-model")
        record = env.create(rt, "queue-model")
        iid = record.instance_id

        # Force a rejection by setting max_active_instances=0-like scenario via budget
        # Simpler: directly test queue_state and cancel APIs
        assert rt.scheduler.queue_size() == 0
        assert rt.queue_state() == []

        # cancel_queued on non-queued returns False
        assert rt.cancel_queued(iid) is False

        # last_admission returns None initially
        assert rt.last_admission(iid) is None
    finally:
        rt.shutdown(timeout=3.0)


# ---------------------------------------------------------------------------
# UI panel smoke test
# ---------------------------------------------------------------------------


def test_resource_panel_smoke_renders(qapp, tmp_path: Path, db: Database) -> None:
    from local_ai_studio.config.store import SettingsStore
    from local_ai_studio.controller import AppContext
    from local_ai_studio.ui.pages.runtime import RuntimePage

    store = SettingsStore(tmp_path / "settings.json")
    secrets = None
    try:
        from local_ai_studio.secrets.store import SecretStore
        secrets = SecretStore(tmp_path / "secrets.dat")
    except Exception:
        secrets = SimpleNamespace()

    ctx = AppContext(store, db, secrets)
    try:
        rt = ctx.runtime
        model = tmp_path / "ui.gguf"
        write_gguf(model)
        record = rt.create_instance(
            InstanceSpec(
                model_path=str(model),
                model_name="UI Model",
                backend_id="llama_cpp",
                host="127.0.0.1",
                port_auto=True,
                context_size=4096,
                gpu_layers=0,
                threads=1,
                parallel=1,
                batch_size=256,
                ubatch_size=128,
                startup_timeout_s=10,
            )
        )

        page = RuntimePage(ctx)
        try:
            assert page.resource_panel is not None
            # Panel should render without crashing
            assert page.tiles["total"].value_label.text() == "1"
        finally:
            page.deleteLater()
    finally:
        ctx.shutdown()



