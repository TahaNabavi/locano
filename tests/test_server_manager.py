"""ServerManager lifecycle tests using a fake process and fake health probes."""

from __future__ import annotations

import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from local_ai_studio.backends.base import RuntimeConfig
from local_ai_studio.backends.llama_cpp import LlamaCppBackend
from local_ai_studio.core.errors import BackendError, PortInUseError, ServerStartError
from local_ai_studio.services.server import (
    STATE_ERROR,
    STATE_RUNNING,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_STOPPING,
    HealthResult,
    ServerManager,
    check_port_available,
)
from tests.helpers import direct, free_port, make_caps, make_model_file, wait_until


class FakeStream:
    def __init__(self, lines: list[str]) -> None:
        self._lines = list(lines)
        self.closed = False

    def __iter__(self):
        return iter(self._lines)

    def close(self) -> None:
        self.closed = True


class FakeProc:
    def __init__(self, lines: list[str], *, exit_code: int | None = None) -> None:
        self.pid = 4242
        self.stdout = FakeStream(lines)
        self._exit_code = exit_code
        self.returncode = exit_code
        self.exit_now = threading.Event()
        self.terminated = threading.Event()
        self.killed = False
        self._terminate_code = 0

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        if self.exit_now.is_set():
            self.returncode = 3
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is not None:
            return self.returncode
        if self.terminated.wait(timeout):
            self.returncode = self._terminate_code
            return self.returncode
        if self.exit_now.is_set():
            self.returncode = 3
            return self.returncode
        raise subprocess.TimeoutExpired("llama-server", timeout or 0)

    def terminate(self) -> None:
        self._terminate_code = 0
        self.terminated.set()
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.terminated.set()
        self.returncode = -9


LOG_LINES = [
    "ggml_cuda_init: found 1 CUDA devices:",
    "Device 0: NVIDIA GeForce RTX 3050 6GB Laptop GPU (0000:01:00.0)",
    "llama_model_load: offloaded 20/28 layers to GPU",
    "main: server is listening on http://127.0.0.1:8099",
]


@pytest.fixture()
def exe(tmp_path: Path) -> Path:
    path = tmp_path / "llama-server.exe"
    path.write_bytes(b"fake")
    return path


@pytest.fixture()
def model(tmp_path: Path) -> Path:
    return make_model_file(tmp_path / "model.gguf")


def _runtime(model: Path, port: int, **overrides) -> RuntimeConfig:
    values = dict(
        model_path=str(model),
        model_name="tiny",
        host="127.0.0.1",
        port=port,
        context_size=4096,
        gpu_layers=99,
        parallel=1,
        startup_timeout_s=20,
    )
    values.update(overrides)
    return RuntimeConfig(**values)


def _manager(exe: Path, proc: FakeProc, *, healthy: bool = True, info: dict | None = None):
    calls = {"health": 0}

    def probe_health(url: str, timeout: float) -> HealthResult:
        calls["health"] += 1
        if healthy:
            return HealthResult(True, "ok", 1.5)
        return HealthResult(False, "loading model")

    manager = ServerManager(
        LlamaCppBackend(),
        probe_health=probe_health,
        probe_info=lambda url, timeout: dict(info or {"n_ctx": 4096, "total_slots": 1, "model_id": "tiny"}),
        popen_factory=lambda cmd, **kwargs: proc,
    )
    return manager, calls


def _caps(exe: Path):
    return make_caps(str(exe))


def test_check_port_available():
    port = free_port()
    ok, _reason = check_port_available("127.0.0.1", port)
    assert ok is True

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))
        sock.listen(1)
        ok, reason = check_port_available("127.0.0.1", port)
        assert ok is False
        assert reason


def test_successful_start_parses_logs_and_stops(exe: Path, model: Path):
    proc = FakeProc(LOG_LINES)
    manager, calls = _manager(exe, proc)
    states: list[str] = []
    facts_seen: list[object] = []
    started = threading.Event()
    stopped = threading.Event()
    direct(manager.state_changed, states.append)
    direct(manager.facts_changed, facts_seen.append)
    direct(manager.started, lambda _snapshot: started.set())
    direct(manager.stopped, lambda: stopped.set())

    runtime = _runtime(model, free_port())
    manager.start(runtime, _caps(exe))
    assert started.wait(8.0), f"server did not start (state={manager.state}, logs={manager.logs})"
    assert manager.state == STATE_RUNNING
    facts = manager.facts
    assert facts.pid == 4242
    assert facts.model_name == "tiny"
    assert facts.server_n_ctx == 4096
    assert facts.server_slots == 1
    assert facts.server_model_id == "tiny"
    assert facts.health_ok is True

    wait_until(lambda: manager.facts.gpu_layers == 20, 5.0, message="GPU offload log")
    assert manager.facts.gpu_total_layers == 28
    assert manager.facts.gpu_confirmed is True
    assert manager.facts.gpu_backend == "CUDA"
    assert "RTX 3050" in manager.facts.gpu_device
    assert manager.facts.listening_url == "http://127.0.0.1:8099"
    assert manager.log_counts()[0] >= 0
    kinds = {entry["kind"] for entry in manager.logs}
    assert {"gpu", "gpu_offload", "listening"} <= kinds
    assert any(entry["kind"] == "command" for entry in manager.logs)

    manager.stop()
    assert stopped.wait(8.0), f"server did not stop (state={manager.state})"
    assert manager.state == STATE_STOPPED
    assert STATE_STARTING in states
    assert STATE_RUNNING in states
    assert STATE_STOPPING in states
    assert states[-1] == STATE_STOPPED
    assert manager.facts.pid is None
    assert manager.facts.gpu_confirmed is False
    assert calls["health"] >= 1


def test_start_requires_validated_capabilities(exe: Path, model: Path):
    proc = FakeProc([])
    manager, _ = _manager(exe, proc)
    caps = _caps(exe)
    caps.ok = False
    with pytest.raises(BackendError, match="not been validated"):
        manager.start(_runtime(model, free_port()), caps)


def test_start_requires_existing_executable(exe: Path, model: Path, tmp_path: Path):
    proc = FakeProc([])
    manager, _ = _manager(exe, proc)
    caps = _caps(exe)
    caps.executable = str(tmp_path / "gone.exe")
    with pytest.raises(BackendError, match="not found"):
        manager.start(_runtime(model, free_port()), caps)


def test_start_rejects_port_in_use(exe: Path, model: Path):
    proc = FakeProc([])
    manager, _ = _manager(exe, proc)
    port = free_port()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))
        sock.listen(1)
        with pytest.raises(PortInUseError):
            manager.start(_runtime(model, port), _caps(exe))


def test_early_exit_is_reported(exe: Path, model: Path):
    proc = FakeProc(["error: failed to load model"], exit_code=2)
    manager, _ = _manager(exe, proc)
    failed: list[tuple[str, str]] = []
    direct(manager.failed, lambda message, detail: failed.append((message, detail)))

    manager.start(_runtime(model, free_port()), _caps(exe))
    wait_until(lambda: manager.state == STATE_ERROR, 8.0, message="early exit state")
    wait_until(lambda: bool(failed), 5.0, message="failed signal")
    assert "exited during startup" in failed[0][0]
    assert manager.facts.pid is None
    assert any(entry["level"] == "error" for entry in manager.logs)


def test_startup_timeout_is_reported(exe: Path, model: Path):
    proc = FakeProc([])
    manager, _ = _manager(exe, proc, healthy=False)
    failed: list[tuple[str, str]] = []
    direct(manager.failed, lambda message, detail: failed.append((message, detail)))

    manager.start(_runtime(model, free_port(), startup_timeout_s=5), _caps(exe))
    wait_until(lambda: manager.state == STATE_ERROR, 12.0, message="timeout state")
    assert failed
    assert "did not become healthy" in failed[0][0]
    assert manager.facts.health_ok is False


def test_unexpected_exit_while_running(exe: Path, model: Path):
    proc = FakeProc(LOG_LINES)
    manager, _ = _manager(exe, proc)
    started = threading.Event()
    failed: list[tuple[str, str]] = []
    direct(manager.started, lambda _snapshot: started.set())
    direct(manager.failed, lambda message, detail: failed.append((message, detail)))

    manager.start(_runtime(model, free_port()), _caps(exe))
    assert started.wait(8.0)
    proc.exit_now.set()

    wait_until(lambda: manager.state == STATE_ERROR, 8.0, message="unexpected exit")
    wait_until(lambda: bool(failed), 5.0, message="failed signal")
    assert "unexpectedly" in failed[0][0]
    assert manager.facts.exit_code == 3
    assert any("unexpectedly" in entry["text"] for entry in manager.logs)


def test_cannot_start_twice(exe: Path, model: Path):
    proc = FakeProc(LOG_LINES)
    manager, _ = _manager(exe, proc)
    started = threading.Event()
    direct(manager.started, lambda _snapshot: started.set())
    runtime = _runtime(model, free_port())
    caps = _caps(exe)
    manager.start(runtime, caps)
    assert started.wait(8.0)
    with pytest.raises(ServerStartError, match="already running"):
        manager.start(runtime, caps)
    manager.stop_sync()


def test_stop_when_already_stopped_is_a_noop(exe: Path, model: Path):
    manager, _ = _manager(exe, FakeProc([]))
    stopped: list[bool] = []
    direct(manager.stopped, lambda: stopped.append(True))
    manager.stop()
    assert stopped == []


def test_check_health_when_not_running(exe: Path, model: Path):
    manager, _ = _manager(exe, FakeProc([]))
    results: list[HealthResult] = []
    manager.check_health(results.append)
    assert results and results[0].ok is False
    assert "not running" in results[0].detail


def test_check_health_while_running(exe: Path, model: Path):
    proc = FakeProc(LOG_LINES)
    manager, calls = _manager(exe, proc)
    started = threading.Event()
    direct(manager.started, lambda _snapshot: started.set())
    manager.start(_runtime(model, free_port()), _caps(exe))
    assert started.wait(8.0)

    done = threading.Event()
    results: list[HealthResult] = []

    def callback(result: HealthResult) -> None:
        results.append(result)
        done.set()

    manager.check_health(callback)
    assert done.wait(5.0)
    assert results[0].ok is True
    manager.stop_sync()


def test_restart_without_runtime_raises(exe: Path, model: Path):
    manager, _ = _manager(exe, FakeProc([]))
    with pytest.raises(BackendError, match="no model loaded"):
        manager.restart()


def test_shutdown_stops_and_prevents_start(exe: Path, model: Path):
    proc = FakeProc(LOG_LINES)
    manager, _ = _manager(exe, proc)
    started = threading.Event()
    direct(manager.started, lambda _snapshot: started.set())
    manager.start(_runtime(model, free_port()), _caps(exe))
    assert started.wait(8.0)
    manager.shutdown()
    assert manager.state == STATE_STOPPED
    with pytest.raises(ServerStartError, match="shutting down"):
        manager.start(_runtime(model, free_port()), _caps(exe))


def test_clear_logs(exe: Path, model: Path):
    manager, _ = _manager(exe, FakeProc([]))
    manager._append_log("info", "info", "hello")
    assert manager.logs
    cleared: list[bool] = []
    direct(manager.logs_cleared, lambda: cleared.append(True))
    manager.clear_logs()
    assert manager.logs == []
    assert cleared == [True]
# --------------------------------------------------------------------------- kill port

def test_kill_port_process_no_listener(monkeypatch):
    from local_ai_studio.services.server import kill_port_process

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "")
    monkeypatch.setattr(
        "local_ai_studio.services.server.check_port_available", lambda h, p: (True, "")
    )
    ok, message, pid = kill_port_process("127.0.0.1", 8080)
    assert ok is True
    assert pid is None
    assert "No process found" in message


def test_kill_port_process_terminates_listener(monkeypatch):
    from local_ai_studio.services.server import kill_port_process

    netstat_out = "  TCP    0.0.0.0:8080    0.0.0.0:0              LISTENING       1234\n"
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: netstat_out)

    runs = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: runs.append(a) or type("CompletedProcess", (), {"returncode": 0})(),
    )
    monkeypatch.setattr(
        "local_ai_studio.services.server.check_port_available", lambda h, p: (True, "")
    )
    ok, message, pid = kill_port_process("127.0.0.1", 8080)
    assert ok is True
    assert pid == 1234
    assert runs  # taskkill was invoked
    assert "Killed process 1234" in message


def test_kill_port_process_cannot_free_port(monkeypatch):
    from local_ai_studio.services.server import kill_port_process

    netstat_out = "  TCP    0.0.0.0:8080    0.0.0.0:0              LISTENING       1234\n"
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: netstat_out)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: type("CP", (), {"returncode": 0})())
    monkeypatch.setattr(
        "local_ai_studio.services.server.check_port_available", lambda h, p: (False, "in use")
    )
    ok, message, pid = kill_port_process("127.0.0.1", 8080)
    assert ok is False
    assert pid == 1234
    assert "could not be terminated" in message

