"""Performance sampler, GPU fallbacks, inference tracker and system monitor."""

from __future__ import annotations

import csv
import io
import os
import threading
import time
from types import SimpleNamespace

import pytest

from local_ai_studio.services.system import (
    CSV_HEADER,
    GpuInfo,
    GpuReader,
    GpuReading,
    InferenceTracker,
    SystemMonitor,
    SystemSample,
    SystemSampler,
)
from tests.helpers import direct, wait_until


def _sample(**overrides) -> SystemSample:
    values = dict(
        ts=1_700_000_000.25,
        cpu_percent=12.34,
        ram_used=4 * 1024**3,
        ram_total=16 * 1024**3,
        ram_percent=25.0,
        gpu_available=True,
        gpu_util=42.5,
        gpu_temp=55.0,
        vram_used=2 * 1024**3,
        vram_total=6 * 1024**3,
        vram_percent=33.3,
        server_rss=512 * 1024**2,
        gen_tps=123.456,
        active_requests=1,
    )
    values.update(overrides)
    return SystemSample(**values)


def test_sample_to_dict_roundtrip():
    sample = _sample()
    data = sample.to_dict()
    assert data["cpu_percent"] == 12.34
    assert data["gpu_util"] == 42.5
    assert data["gen_tps"] == 123.456
    assert data["active_requests"] == 1


def test_csv_row_and_header_align():
    sample = _sample()
    row = sample.to_csv_row()
    assert len(row) == len(CSV_HEADER)
    expected_ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(sample.ts)) + ".250"
    assert row[0] == expected_ts
    assert row[1] == "12.3"
    assert row[2] == str(4 * 1024**3)
    assert row[5] == "42.5"
    assert row[6] == "55.0"
    assert row[10] == str(512 * 1024**2)
    assert row[11] == "123.46"
    assert row[12] == "1"

    parsed = list(csv.reader(io.StringIO(",".join(CSV_HEADER) + "\n" + ",".join(row))))
    assert parsed[1][5] == "42.5"
    assert len(parsed[1]) == len(CSV_HEADER)


def test_csv_row_leaves_missing_metrics_blank():
    sample = _sample(
        gpu_available=False, gpu_util=None, gpu_temp=None, vram_used=None,
        vram_total=None, vram_percent=None, server_rss=None, gen_tps=None, active_requests=0,
    )
    row = sample.to_csv_row()
    assert row[5:8] == ["", "", ""]
    assert row[8] == ""
    assert row[9] == ""
    assert row[10] == ""
    assert row[11] == ""
    assert row[12] == "0"


def test_sample_from_db_row_reconstructs_percentages():
    row = {
        "ts": 100.0, "cpu": 10.0, "ram_used": 50, "ram_total": 200,
        "gpu_util": 5.0, "gpu_temp": 40.0, "vram_used": 30, "vram_total": 100,
        "server_rss": 10, "gen_tps": 12.0, "active_requests": 1,
    }
    sample = SystemSample.from_db_row(row)
    assert sample.ram_percent == pytest.approx(25.0)
    assert sample.vram_percent == pytest.approx(30.0)
    assert sample.gpu_available is True

    cpu_only = SystemSample.from_db_row({"ts": 1.0, "cpu": 5.0})
    assert cpu_only.gpu_available is False
    assert cpu_only.vram_used is None
    assert cpu_only.active_requests == 0
    assert cpu_only.ram_percent == 0.0


def test_gpu_reader_disabled_monitoring():
    reader = GpuReader(enabled=False)
    info = reader.initialize()
    assert info.available is False
    assert "disabled" in info.reason.lower()
    reading = reader.read()
    assert reading == GpuReading()
    assert reader.initialize() is info  # cached
    reader.shutdown()


def test_gpu_reader_unavailable_falls_back_cleanly(monkeypatch):
    reader = GpuReader(enabled=True)
    monkeypatch.setattr(reader, "_try_nvml", lambda: False)
    monkeypatch.setattr(reader, "_try_nvidia_smi", lambda: False)
    info = reader.initialize()
    assert info.available is False
    assert info.reason
    assert reader.read() == GpuReading()


def test_gpu_reader_uses_nvml_reading(monkeypatch):
    reader = GpuReader(enabled=True)
    monkeypatch.setattr(reader, "_try_nvml", lambda: True)

    def fake_init():
        reader.info = GpuInfo(available=True, name="Fake GPU", count=1, total_vram=6 * 1024**3, backend="NVML")
        reader._mode = "nvml"
        return reader.info

    monkeypatch.setattr(reader, "initialize", fake_init)

    class FakeHandle:
        pass

    reader._handles = [FakeHandle()]

    class FakeMem:
        used = 2 * 1024**3
        total = 6 * 1024**3

    class FakeNVML:
        NVML_TEMPERATURE_GPU = 0

        @staticmethod
        def nvmlDeviceGetUtilizationRates(handle):
            return SimpleNamespace(gpu=37)

        @staticmethod
        def nvmlDeviceGetTemperature(handle, sensor):
            return 61

        @staticmethod
        def nvmlDeviceGetMemoryInfo(handle):
            return FakeMem()

    reader._nvml = FakeNVML()
    reading = reader.read()
    assert reading.util == 37.0
    assert reading.temp == 61.0
    assert reading.vram_used == 2 * 1024**3
    assert reading.vram_total == 6 * 1024**3


def test_sampler_with_gpu_disabled_returns_real_cpu_and_ram():
    sampler = SystemSampler(monitor_gpu=False)
    try:
        info = sampler.initialize()
        assert info.available is False
        sample = sampler.sample(server_pid=os.getpid(), gen_tps=12.5, active_requests=2)
        assert 0.0 <= sample.cpu_percent <= 100.0
        assert sample.ram_total > 0
        assert 0 < sample.ram_used <= sample.ram_total
        assert 0.0 <= sample.ram_percent <= 100.0
        assert sample.gpu_available is False
        assert sample.gpu_util is None
        assert sample.vram_used is None
        assert sample.server_rss and sample.server_rss > 0
        assert sample.gen_tps == 12.5
        assert sample.active_requests == 2
        assert sample.ts > 0
        assert sampler.free_vram() == (None, None)

        missing = sampler.sample(server_pid=999_999_999)
        assert missing.server_rss is None
    finally:
        sampler.shutdown()


def test_sampler_uses_gpu_reading_and_computes_vram_percent():
    sampler = SystemSampler(monitor_gpu=False)

    class StubGpu:
        info = GpuInfo(available=True, name="Stub", total_vram=8 * 1024**3, backend="NVML")

        def read(self):
            return GpuReading(util=50.0, temp=60.0, vram_used=2 * 1024**3, vram_total=8 * 1024**3)

        def initialize(self):
            return self.info

        def shutdown(self):
            pass

    sampler.gpu = StubGpu()
    sample = sampler.sample()
    assert sample.gpu_available is True
    assert sample.gpu_util == 50.0
    assert sample.gpu_temp == 60.0
    assert sample.vram_percent == pytest.approx(25.0)
    assert sampler.free_vram() == (6 * 1024**3, 8 * 1024**3)


def test_inference_tracker_activity(qapp):
    tracker = InferenceTracker()
    snapshots: list[dict] = []
    direct(tracker.activity_changed, snapshots.append)

    handle = tracker.request_started("chat", "tiny")
    assert tracker.snapshot()["active"] == 1
    assert tracker.snapshot()["kinds"] == {"chat": 1}
    assert tracker.live_tps == 0.0
    assert snapshots[-1]["active"] == 1

    tracker.request_chunk(handle, 5)
    assert tracker.snapshot()["live_tps"] > 0.0
    assert tracker.live_tps > 0.0

    # Unknown handles are ignored for chunks.
    tracker.request_chunk(9999, 10)
    assert tracker.snapshot()["active"] == 1

    result = SimpleNamespace(
        completion_tokens=20,
        prompt_tokens=10,
        tps=80.0,
        prompt_tps=400.0,
        duration_s=0.5,
        ttft_s=0.1,
        cancelled=False,
        error="",
        tokens_estimated=False,
    )
    tracker.request_finished(handle, result)
    snap = tracker.snapshot()
    assert snap["active"] == 0
    assert snap["live_tps"] == 0.0
    assert tracker.live_tps == 0.0
    assert snap["last_result"]["completion_tokens"] == 20
    assert snap["last_result"]["kind"] == "chat"
    assert snap["last_result"]["model"] == "tiny"
    assert snap["last_prompt_tps"] == 400.0
    assert snap["history"][0]["tps"] == 80.0

    # A cancelled request is recorded without changing active count below zero.
    handle2 = tracker.request_started("completion", "tiny")
    tracker.request_finished(handle2, SimpleNamespace(cancelled=True, error=""))
    assert tracker.snapshot()["last_result"]["cancelled"] is True
    assert len(tracker.snapshot()["history"]) == 2


class _StubSampler:
    def __init__(self) -> None:
        self.info = GpuInfo(available=True, name="Stub GPU", reason="")
        self.samples_requested = 0
        self.shutdown_called = False

    def initialize(self):
        return self.info

    def sample(self, *, server_pid=None, gen_tps=None, active_requests=0):
        self.samples_requested += 1
        return SystemSample(
            ts=time.time(),
            cpu_percent=float(self.samples_requested),
            ram_used=100,
            ram_total=200,
            ram_percent=50.0,
            gpu_available=True,
            gpu_util=1.0,
            vram_used=10,
            vram_total=100,
            vram_percent=10.0,
            server_rss=None,
            gen_tps=gen_tps,
            active_requests=active_requests,
        )

    def free_vram(self):
        return (90, 100)

    def shutdown(self):
        self.shutdown_called = True


def test_system_monitor_samples_pause_resume_and_stop(qapp):
    monitor = SystemMonitor(interval_s=0.5, retention_s=60.0, monitor_gpu=True)
    stub = _StubSampler()
    monitor.sampler = stub
    samples: list[SystemSample] = []
    infos: list[GpuInfo] = []
    direct(monitor.sample_ready, samples.append)
    direct(monitor.gpu_info_ready, infos.append)

    monitor.set_pid_provider(lambda: None)
    monitor.start(emit_initial=True)
    try:
        wait_until(lambda: len(samples) >= 1, 5.0, message="first system sample")
        assert infos and infos[0].available is True
        assert monitor.latest() is samples[-1]
        assert monitor.free_vram() == (90, 100)

        monitor.pause()
        assert monitor.paused is True
        time.sleep(0.3)
        count_paused = len(samples)
        time.sleep(0.8)
        assert len(samples) == count_paused

        monitor.resume()
        assert monitor.paused is False
        wait_until(lambda: len(samples) > count_paused, 5.0, message="resumed sampling")

        monitor.set_interval(0.5)
        monitor.set_retention(120.0)
        assert len(monitor.samples()) >= 1
        assert monitor.samples(window_s=60.0)
        assert monitor.samples(window_s=0.0000001) == []
    finally:
        monitor.stop()

    assert stub.shutdown_called is True
