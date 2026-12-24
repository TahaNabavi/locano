"""Unit and integration tests for the multi-model runtime layer.

Integration tests use real ServerManager lifecycle threads with controlled fake
processes and fake health probes. Ownership-recovery tests use real short-lived
OS subprocesses to prove that verified processes are adopted and stopped while
unverified/stale PIDs are never signalled.
"""

from __future__ import annotations

import os
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_ai_studio.backends.base import BackendCapabilities, RuntimeConfig
from local_ai_studio.backends.llama_cpp import LlamaCppBackend
from local_ai_studio.core.errors import (
    BackendError,
    BackendNotConfiguredError,
    PortInUseError,
    ServerStartError,
)
from local_ai_studio.data.database import _MIGRATION_1, Database
from local_ai_studio.runtime import (
    HealthMonitor,
    InstanceRecord,
    InstanceSpec,
    InstanceStatus,
    InvalidTransitionError,
    PortManager,
    RuntimeAdapterRegistry,
    RuntimeInstanceRepository,
    RuntimeLogManager,
    RuntimeOrchestrator,
    can_transition,
    coerce_status,
    status_label,
    status_tone,
    validate_transition,
    verify_process_ownership,
)
from local_ai_studio.runtime import process as process_module
from local_ai_studio.runtime.process import ProcessIdentity
from local_ai_studio.services.server import (
    STATE_ERROR,
    STATE_RUNNING,
    STATE_STOPPED,
    HealthResult,
    ServerManager,
)
from tests.helpers import direct, free_port, make_caps, make_model_file, wait_until


# ============================================================================
# Controlled fakes
# ============================================================================


class FakeStream:
    def __init__(self, lines: list[str]) -> None:
        self._lines = list(lines)
        self.closed = False

    def __iter__(self):
        return iter(self._lines)

    def close(self) -> None:
        self.closed = True


class FakeProc:
    """Minimal subprocess.Popen stand-in with a unique fake PID."""

    _next_pid = 820_000

    def __init__(
        self,
        lines: list[str] | None = None,
        *,
        exit_code: int | None = None,
        pid: int | None = None,
    ) -> None:
        if pid is None:
            FakeProc._next_pid += 1
            pid = FakeProc._next_pid
        self.pid = pid
        self.stdout = FakeStream(list(lines or []))
        self._initial_exit_code = exit_code
        self.returncode = exit_code
        self.exit_now = threading.Event()
        self.terminated = threading.Event()
        self.killed = False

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
            return self.returncode
        if self.exit_now.is_set():
            self.returncode = 3
            return self.returncode
        raise subprocess.TimeoutExpired("llama-server", timeout or 0)

    def terminate(self) -> None:
        self.returncode = 0
        self.terminated.set()

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self.terminated.set()


class FakeHealth:
    """Scriptable per-port health probe shared by every fake ServerManager."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scripts: dict[int, dict[str, Any]] = {}
        self.calls = 0

    @staticmethod
    def _port(url: str) -> int:
        match = re.search(r":(\d+)/", url)
        if not match:
            raise AssertionError(f"Unexpected health URL: {url}")
        return int(match.group(1))

    def script(
        self,
        port: int,
        *,
        ok: bool = True,
        detail: str = "ok",
        responses: list[tuple[bool, str]] | None = None,
    ) -> None:
        with self._lock:
            self._scripts[int(port)] = {
                "ok": ok,
                "detail": detail,
                "responses": list(responses or []),
            }

    def probe(self, url: str, timeout: float) -> HealthResult:
        port = self._port(url)
        with self._lock:
            self.calls += 1
            script = self._scripts.get(port)
            if script and script["responses"]:
                ok, detail = script["responses"].pop(0)
            elif script:
                ok, detail = bool(script["ok"]), str(script["detail"])
            else:
                ok, detail = True, "ok"
        return HealthResult(bool(ok), detail, 0.8)


class ProcFactory:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: deque[FakeProc] = deque()
        self.created: list[FakeProc] = []
        self.commands: list[list[str]] = []

    def enqueue(self, proc: FakeProc) -> FakeProc:
        with self._lock:
            self._queue.append(proc)
        return proc

    def __call__(self, cmd: list[str], **kwargs: Any) -> FakeProc:
        with self._lock:
            self.commands.append(list(cmd))
            proc = self._queue.popleft() if self._queue else FakeProc()
            self.created.append(proc)
            return proc


class RuntimeEnv:
    """Builds RuntimeOrchestrators wired to the controlled fakes."""

    def __init__(self, tmp_path: Path, db: Database) -> None:
        self.tmp_path = tmp_path
        self.db = db
        self.exe = tmp_path / "llama-server.exe"
        self.exe.write_bytes(b"fake executable")
        self.caps = make_caps(str(self.exe))
        self.health = FakeHealth()
        self.factory = ProcFactory()
        self.runtimes: list[RuntimeOrchestrator] = []

    def caps_provider(self, executable: str = "") -> BackendCapabilities:
        return self.caps

    @staticmethod
    def probe_info(url: str, timeout: float) -> dict[str, Any]:
        return {"n_ctx": 4096, "total_slots": 2, "model_id": "fake-model"}

    def new_runtime(
        self,
        *,
        health_interval_s: float = 0.1,
        idle_timeout_s: float = 600.0,
        primary_server: ServerManager | None = None,
    ) -> RuntimeOrchestrator:
        runtime = RuntimeOrchestrator(
            self.db,
            LlamaCppBackend(),
            primary_server=primary_server,
            caps_provider=self.caps_provider,
            probe_health=self.health.probe,
            probe_info=self.probe_info,
            popen_factory=self.factory,
            health_interval_s=health_interval_s,
            idle_timeout_s=idle_timeout_s,
        )
        self.runtimes.append(runtime)
        return runtime

    def model(self, name: str) -> Path:
        return make_model_file(self.tmp_path / f"{name}.gguf")

    def spec(self, model_path: str | Path, **overrides: Any) -> InstanceSpec:
        values: dict[str, Any] = dict(
            model_path=str(model_path),
            model_name=Path(model_path).stem,
            backend_id="llama_cpp",
            host="127.0.0.1",
            port_auto=True,
            context_size=4096,
            gpu_layers=0,
            threads=1,
            parallel=1,
            batch_size=256,
            ubatch_size=128,
            flash_attn="auto",
            startup_timeout_s=10,
        )
        values.update(overrides)
        return InstanceSpec(**values)

    def create(self, runtime: RuntimeOrchestrator, name: str, **overrides: Any) -> InstanceRecord:
        model = self.model(name)
        return runtime.create_instance(self.spec(model, **overrides))

    def close(self) -> None:
        for runtime in reversed(self.runtimes):
            try:
                runtime.shutdown(timeout=2.0)
            except Exception:
                pass


@pytest.fixture()
def env(tmp_path: Path, db: Database):
    environment = RuntimeEnv(tmp_path, db)
    environment.rt = environment.new_runtime()
    try:
        yield environment
    finally:
        environment.close()


# ============================================================================
# State machine
# ============================================================================


def test_state_machine_accepts_valid_and_rejects_invalid_transitions() -> None:
    assert can_transition(InstanceStatus.STOPPED, InstanceStatus.STARTING)
    assert can_transition("starting", "loading")
    assert can_transition("loading", "ready")
    assert can_transition("ready", "running")
    assert can_transition("running", "idle")
    assert can_transition("idle", "running")
    assert can_transition("running", "stopping")
    assert can_transition("stopping", "stopped")
    assert can_transition("failed", "starting")

    assert not can_transition(InstanceStatus.STOPPED, InstanceStatus.RUNNING)
    assert not can_transition(InstanceStatus.STOPPED, InstanceStatus.LOADING)
    assert not can_transition(InstanceStatus.STOPPING, InstanceStatus.RUNNING)
    assert not can_transition(InstanceStatus.FAILED, InstanceStatus.RUNNING)

    target = validate_transition("starting", "loading")
    assert target == InstanceStatus.LOADING
    assert validate_transition("running", "running") == InstanceStatus.RUNNING

    with pytest.raises(InvalidTransitionError) as exc_info:
        validate_transition(InstanceStatus.STOPPED, InstanceStatus.RUNNING)
    assert "stopped" in str(exc_info.value) and "running" in str(exc_info.value)

    assert coerce_status("definitely-not-a-state") == InstanceStatus.UNKNOWN
    assert status_label(InstanceStatus.LOADING) == "Loading model"
    assert status_tone(InstanceStatus.FAILED) == "danger"
    assert status_tone(InstanceStatus.RUNNING) == "success"


# ============================================================================
# Port manager
# ============================================================================


def test_port_manager_allocates_reserves_and_releases() -> None:
    manager = PortManager()
    port = manager.allocate("127.0.0.1", "inst-a")
    assert 1 <= port <= 65535
    assert manager.reserved_by(port) == "inst-a"

    # Another instance cannot claim or be allocated the same reserved port.
    with pytest.raises(PortInUseError, match="reserved"):
        manager.claim("127.0.0.1", port, "inst-b")
    other = manager.allocate("127.0.0.1", "inst-b", preferred=port)
    assert other != port
    assert manager.reserved_by(other) == "inst-b"

    # The owner can re-claim its own reservation.
    assert manager.claim("127.0.0.1", port, "inst-a") == port

    # Releasing with the wrong owner is a no-op.
    manager.release(port, "inst-b")
    assert manager.reserved_by(port) == "inst-a"

    manager.release(port, "inst-a")
    assert manager.reserved_by(port) is None
    manager.claim("127.0.0.1", port, "inst-b")
    assert manager.reserved_by(port) == "inst-b"
    manager.release_instance("inst-b")
    assert manager.reserved_by(port) is None


def test_port_manager_detects_socket_in_use_and_excluded_ports() -> None:
    manager = PortManager()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy = int(sock.getsockname()[1])
        ok, reason = manager.check_available("127.0.0.1", busy)
        assert ok is False and reason
        with pytest.raises(PortInUseError, match="already in use"):
            manager.claim("127.0.0.1", busy, "inst-a")
        chosen = manager.allocate("127.0.0.1", "inst-a", preferred=busy)
        assert chosen != busy
        excluded = {chosen}
        # An excluded free/reserved port must not be offered to another owner.
        assert manager.allocate("127.0.0.1", "inst-b", preferred=chosen, exclude=excluded) != chosen


def test_port_manager_verifies_listener_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    import local_ai_studio.runtime.ports as ports_module

    monkeypatch.setattr(ports_module, "_pid_using_port", lambda host, port: 1111)
    manager = PortManager()

    ok, message = manager.verify_port_owner(
        "127.0.0.1",
        8080,
        1111,
        verifier=lambda pid, exe, model: (True, f"ok {pid}"),
    )
    assert ok is True and "ok 1111" in message

    ok, message = manager.verify_port_owner("127.0.0.1", 8080, 9999)
    assert ok is False and "not the expected PID 9999" in message

    ok, message = manager.verify_port_owner(
        "127.0.0.1",
        8080,
        1111,
        verifier=lambda pid, exe, model: (False, "wrong executable"),
    )
    assert ok is False and "wrong executable" in message

    ok, message = manager.verify_port_owner("127.0.0.1", 8080, None)
    assert ok is False and "No expected process ID" in message

    monkeypatch.setattr(ports_module, "_pid_using_port", lambda host, port: None)
    ok, message = manager.verify_port_owner("127.0.0.1", 8080, 1111)
    assert ok is False and "No process is listening" in message


# ============================================================================
# Persistence / migration
# ============================================================================


def test_database_migrates_v1_schema_to_v2_and_keeps_old_tables(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(path))
    conn.executescript(_MIGRATION_1)
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()

    database = Database(path)
    try:
        version = database.query_one("PRAGMA user_version")[0]
        assert version == 3
        tables = {
            row["name"]
            for row in database.query("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert {"conversations", "meta", "runtime_instances"} <= tables
    finally:
        database.close()

    # Reopening an already-migrated database is idempotent.
    reopened = Database(path)
    try:
        assert reopened.query_one("PRAGMA user_version")[0] == 3
    finally:
        reopened.close()


def test_fresh_database_is_at_schema_v3(db: Database) -> None:
    assert db.query_one("PRAGMA user_version")[0] == 3
    assert db.query_one(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'runtime_instances'"
    )
    tables = {
        row["name"]
        for row in db.query("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert {"runtime_budgets", "resource_settings", "resource_alerts", "resource_history"} <= tables


def test_repository_roundtrip_persists_configuration_and_state(db: Database, tmp_path: Path) -> None:
    repo = RuntimeInstanceRepository(db)
    model = make_model_file(tmp_path / "model.gguf")
    spec = InstanceSpec(
        instance_id="inst-roundtrip",
        model_id="mdl-123",
        model_name="Round Trip",
        model_path=str(model),
        backend_id="llama_cpp",
        executable=str(tmp_path / "llama-server.exe"),
        host="127.0.0.1",
        port=8123,
        port_auto=False,
        context_size=16384,
        gpu_layers=42,
        threads=6,
        parallel=3,
        batch_size=512,
        ubatch_size=256,
        flash_attn="on",
        extra_args="--no-mmap",
        startup_timeout_s=90,
    )
    record = InstanceRecord(
        instance_id=spec.instance_id,
        spec=spec,
        status=InstanceStatus.RUNNING,
        pid=4321,
        started_at=1000.5,
        last_activity_at=1001.5,
        health_ok=True,
        health_detail="ok",
        last_error="",
        launch_args=["llama-server.exe", "--model", str(model), "--port", "8123"],
        owned_process=True,
        is_primary=False,
        created_at=900.0,
        updated_at=950.0,
    )
    repo.save(record)

    loaded = repo.get("inst-roundtrip")
    assert loaded is not None
    assert loaded.status_enum == InstanceStatus.RUNNING
    assert loaded.pid == 4321
    assert loaded.owned_process is True
    assert loaded.is_primary is False
    assert loaded.health_ok is True and loaded.health_status == "healthy"
    assert loaded.launch_args == record.launch_args
    assert loaded.started_at == 1000.5
    assert loaded.spec.context_size == 16384
    assert loaded.spec.gpu_layers == 42
    assert loaded.spec.threads == 6
    assert loaded.spec.parallel == 3
    assert loaded.spec.batch_size == 512
    assert loaded.spec.ubatch_size == 256
    assert loaded.spec.flash_attn == "on"
    assert loaded.spec.extra_args == "--no-mmap"
    assert loaded.spec.startup_timeout_s == 90
    assert loaded.spec.port_auto is False
    assert loaded.spec.host == "127.0.0.1"
    assert loaded.spec.executable.endswith("llama-server.exe")
    assert loaded.api_endpoint == "http://127.0.0.1:8123"

    # Upsert replaces the row instead of duplicating it.
    loaded.status = InstanceStatus.STOPPED
    loaded.pid = None
    loaded.owned_process = False
    loaded.health_ok = None
    repo.save(loaded)
    assert len(repo.list_all()) == 1
    stored = repo.get("inst-roundtrip")
    assert stored is not None
    assert stored.status_enum == InstanceStatus.STOPPED
    assert stored.pid is None
    assert stored.health_status == "unknown"

    repo.delete("inst-roundtrip")
    assert repo.get("inst-roundtrip") is None


# ============================================================================
# Logs
# ============================================================================


def test_log_manager_bounds_each_instance_and_isolates_errors() -> None:
    logs = RuntimeLogManager(per_instance_limit=3, total_limit=5)
    for index in range(4):
        logs.append("a", "info", "stdout", f"a-{index}")
    assert [e["text"] for e in logs.logs("a")] == ["a-1", "a-2", "a-3"]

    logs.append("a", "error", "error", "a failure detail")
    logs.append("a", "warning", "warning", "a warning detail")
    assert logs.counts("a") == (1, 1)
    assert logs.last_error("a") == "a failure detail"

    for index in range(4):
        logs.append("b", "info", "stdout", f"b-{index}")
    assert logs.counts("b") == (0, 0)
    assert logs.last_error("b") == ""
    assert [e["text"] for e in logs.logs("b")] == ["b-1", "b-2", "b-3"]

    # Global ceiling trims the oldest instance, never the newest one's tail.
    assert logs.total_entries() <= 5
    assert [e["text"] for e in logs.logs("b")] == ["b-1", "b-2", "b-3"]
    b_before = logs.logs("b")

    exported = logs.export_text("b")
    assert "b-1" in exported and "b-3" in exported

    logs.clear("b")
    assert logs.logs("b") == []
    assert logs.logs("a") == [] or all("a" in e["text"] for e in logs.logs("a"))
    assert logs.logs("b") == []
    assert logs.counts("b") == (0, 0)
    assert logs.logs("b") != b_before
    assert logs.last_error("a") in ("", "a failure detail")


def test_health_monitor_runs_independent_callbacks_and_shuts_down() -> None:
    monitor = HealthMonitor(idle_tick_s=0.02)
    calls: dict[str, int] = {"a": 0, "b": 0}
    lock = threading.Lock()
    both = threading.Event()

    def make_check(key: str):
        def check(instance_id: str) -> None:
            with lock:
                calls[key] += 1
                if calls["a"] >= 2 and calls["b"] >= 2:
                    both.set()
        return check

    monitor.register("a", 0.05, make_check("a"))
    monitor.register("b", 0.05, make_check("b"))
    try:
        assert both.wait(4.0), f"monitor callbacks did not run: {calls}"
        assert "a" in monitor.registered_ids() and "b" in monitor.registered_ids()
    finally:
        monitor.shutdown()
    assert monitor.registered_ids() == []
    calls_after = dict(calls)
    time.sleep(0.15)
    assert calls == calls_after


# ============================================================================
# Process identity / ownership validation
# ============================================================================


def test_verify_process_ownership_rejects_unrelated_or_reused_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = ProcessIdentity(
        4242,
        True,
        name="python.exe",
        executable="C:/Python311/python.exe",
        cmdline=["C:/Python311/python.exe", "server.py", "--model", "C:/models/other.gguf"],
        create_time=1000.0,
    )
    monkeypatch.setattr(process_module, "inspect_process", lambda pid: identity)

    ok, reason = verify_process_ownership(
        4242, "C:/llama/llama-server.exe", "C:/models/model.gguf", started_at=1000.0
    )
    assert ok is False and "llama-server.exe" in reason

    llama = ProcessIdentity(
        4242,
        True,
        name="llama-server.exe",
        executable="C:/llama/llama-server.exe",
        cmdline=[
            "C:/llama/llama-server.exe",
            "--model",
            "C:/models/model.gguf",
            "--port",
            "8080",
        ],
        create_time=1000.0,
    )
    monkeypatch.setattr(process_module, "inspect_process", lambda pid: llama)
    ok, reason = verify_process_ownership(
        4242, "C:/llama/llama-server.exe", "C:/models/model.gguf", started_at=1000.0
    )
    assert ok is True, reason

    ok, reason = verify_process_ownership(
        4242, "C:/llama/llama-server.exe", "C:/models/different.gguf", started_at=1000.0
    )
    assert ok is False and "model file" in reason

    ok, reason = verify_process_ownership(
        4242, "C:/llama/llama-server.exe", "C:/models/model.gguf", started_at=5000.0
    )
    assert ok is False and "creation time" in reason

    ok, reason = verify_process_ownership(
        4242, "C:\\llama\\llama-server.exe", "C:\\models\\model.gguf", started_at=1000.0
    )
    assert ok is True, reason

    ok, _reason = verify_process_ownership(os.getpid())
    assert ok is False

    dead = ProcessIdentity(4242, False, reason="Process is not running.")
    monkeypatch.setattr(process_module, "inspect_process", lambda pid: dead)
    ok, reason = verify_process_ownership(4242, "C:/llama/llama-server.exe")
    assert ok is False and "not running" in reason

    ok, _reason = verify_process_ownership(None)
    assert ok is False


# ============================================================================
# Adapter contract
# ============================================================================


def test_adapter_registry_exposes_contract_and_gates_execution(
    env: RuntimeEnv, tmp_path: Path
) -> None:
    registry = RuntimeAdapterRegistry(backend=LlamaCppBackend())
    available = {adapter.backend_id: adapter for adapter in registry.available()}
    assert set(available) == {"llama_cpp", "external_openai"}
    assert available["llama_cpp"].supports_process_management is True
    assert available["external_openai"].supports_process_management is False
    assert [a.backend_id for a in registry.available(managed_only=True)] == ["llama_cpp"]

    model = make_model_file(tmp_path / "adapter.gguf")
    spec = InstanceSpec(model_path=str(model), port=8124)
    llama_adapter = registry.get("llama_cpp")
    llama_adapter.validate_spec(spec)
    cmd, build = llama_adapter.build_launch(
        RuntimeConfig(model_path=str(model), port=8124, startup_timeout_s=10), env.caps
    )
    assert cmd[0] == str(env.exe)
    assert "-m" in cmd and str(model) in cmd
    assert isinstance(build.warnings, list)

    not_ok = make_caps(str(env.exe), ok=False, error="missing")
    with pytest.raises(BackendError):
        llama_adapter.build_launch(
            RuntimeConfig(model_path=str(model), port=8124), not_ok
        )

    external = registry.get("external_openai")
    external.validate_spec(InstanceSpec(model_path=str(model), host="127.0.0.1", port=11434))
    assert external.probe("", 1.0).ok is False
    with pytest.raises(BackendError, match="not launched"):
        external.build_launch(
            RuntimeConfig(model_path=str(model), port=11434), env.caps
        )

    with pytest.raises(BackendError, match="Unknown runtime backend"):
        registry.get("does-not-exist")

    # The orchestrator advertises both adapters but only lets managed ones launch.
    backends = {info["backend_id"]: info for info in env.rt.available_backends()}
    assert backends["llama_cpp"]["supports_process_management"] is True
    assert backends["external_openai"]["supports_process_management"] is False
    with pytest.raises(BackendError, match="cannot be created"):
        env.rt.create_instance(
            env.spec(env.model("external"), backend_id="external_openai")
        )


# ============================================================================
# Instance configuration / ports / duplicates
# ============================================================================


def test_create_validates_models_ports_and_duplicate_ids(env: RuntimeEnv) -> None:
    rt = env.rt
    model = env.model("valid")

    with pytest.raises(BackendError, match="Model file not found"):
        rt.create_instance(env.spec(env.tmp_path / "missing.gguf"))

    with pytest.raises(BackendError, match="primary"):
        rt.create_instance(env.spec(model, instance_id="primary"))

    first = rt.create_instance(env.spec(model, model_name="First"))
    second = rt.create_instance(env.spec(model, model_name="Second"))
    assert first.instance_id.startswith("inst-")
    assert second.instance_id != first.instance_id
    assert first.spec.port != second.spec.port
    assert first.status_enum == InstanceStatus.STOPPED
    # Merely configured/stopped instances do not hold live port reservations.
    assert rt.ports.reserved_by(first.spec.port) is None
    assert rt.ports.reserved_by(second.spec.port) is None

    # Explicit duplicate port among managed instances is rejected.
    with pytest.raises(PortInUseError, match="already assigned"):
        rt.create_instance(env.spec(model, port_auto=False, port=first.spec.port))

    # An unrelated listener on the requested port is detected pre-launch.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy = int(sock.getsockname()[1])
        with pytest.raises(PortInUseError, match="already in use"):
            rt.create_instance(env.spec(model, port_auto=False, port=busy))

    # Editing a stopped instance validates the new port too.
    with pytest.raises(PortInUseError, match="already assigned"):
        rt.update_instance(
            second.instance_id, port_auto=False, port=first.spec.port
        )
    updated = rt.update_instance(
        second.instance_id, context_size=8192, parallel=2, extra_args="--no-mmap"
    )
    assert updated.spec.context_size == 8192
    assert updated.spec.parallel == 2
    assert updated.spec.extra_args == "--no-mmap"

    # Duplicate explicit instance IDs are rejected.
    with pytest.raises(BackendError, match="already exists"):
        rt.create_instance(env.spec(model, instance_id=first.instance_id))

    removed_id = second.instance_id
    rt.remove_instance(removed_id)
    assert rt.instance(removed_id) is None
    assert rt.repo.get(removed_id) is None
    assert [r.instance_id for r in rt.instances()] == [first.instance_id]


# ============================================================================
# One-model lifecycle through real ServerManager threads + fake process
# ============================================================================


def test_single_instance_loading_ready_running_logs_and_stop(env: RuntimeEnv) -> None:
    rt = env.rt
    record = env.create(rt, "life", model_name="Lifecycle Model")
    iid = record.instance_id
    port = record.spec.port
    states: list[str] = []
    added: list[str] = []
    cleared: list[str] = []
    direct(rt.status_changed, lambda _iid, state: states.append(state))
    direct(rt.log_added, lambda iid_, _entry: added.append(iid_))
    direct(rt.logs_cleared, lambda iid_: cleared.append(iid_))

    env.health.script(
        port,
        responses=[(False, "Loading model"), (True, "ok")],
    )
    proc = env.factory.enqueue(
        FakeProc(
            [
                "llama_model_load: loading model from file",
                "main: server is listening on http://127.0.0.1:1",
            ]
        )
    )
    rt.start_instance(iid)

    wait_until(
        lambda: (rt.instance(iid) or record).status_enum == InstanceStatus.RUNNING,
        8.0,
        message="instance RUNNING after loading",
    )
    live = rt.instance(iid)
    assert live is not None
    assert {"starting", "loading", "ready", "running"} <= set(states), states
    assert states[-1] == "running"
    assert live.pid == proc.pid
    assert live.health_ok is True
    assert live.owned_process is True
    assert live.started_at
    assert live.last_activity_at
    assert live.launch_args and live.launch_args[0] == str(env.exe)
    assert live.api_endpoint == f"http://127.0.0.1:{port}"
    assert live.log_ref == f"runtime:{iid}"
    assert rt.ports.reserved_by(port) == iid
    assert rt.overview()["running"] >= 1
    assert rt.health_monitor.is_registered(iid)

    # Logs are associated with the instance and include real command/output.
    wait_until(
        lambda: any("llama_model_load" in e["text"] for e in rt.logs(iid)),
        5.0,
        message="stdout log mirrored",
    )
    texts = [entry["text"] for entry in rt.logs(iid)]
    assert any(
        text.startswith("$ ") and record.spec.model_path in text and "--port" in text
        for text in texts
    )
    assert any("Starting runtime instance" in text for text in texts)
    assert all(iid_ == iid for iid_ in added)
    assert cleared and cleared[0] == iid
    export = rt.export_logs(iid)
    assert "llama_model_load" in export and "$ " in export

    # Clear this instance's logs only.
    rt.clear_logs(iid)
    assert rt.logs(iid) == []
    assert rt.log_counts(iid) == (0, 0)

    # Stop: transition to STOPPED, release port/health, keep config for restart.
    rt.stop_instance(iid)
    wait_until(
        lambda: rt.instance(iid).status_enum == InstanceStatus.STOPPED,
        8.0,
        message="instance STOPPED",
    )
    stopped = rt.instance(iid)
    assert stopped.pid is None
    assert stopped.owned_process is False
    assert stopped.health_ok is None
    assert rt.ports.reserved_by(port) is None
    assert not rt.health_monitor.is_registered(iid)
    assert stopped.spec.port == port
    assert proc.terminated.is_set()
    wait_until(
        lambda: any("llama-server stopped" in e["text"] for e in rt.logs(iid)),
        5.0,
        message="stop log captured",
    )
    assert rt.overview()["total"] >= 1


def test_launch_preflight_failure_is_recorded_and_retryable(env: RuntimeEnv) -> None:
    rt = env.rt
    record = env.create(rt, "preflight")
    iid = record.instance_id
    port = record.spec.port
    errors: list[tuple[str, str, str]] = []
    direct(rt.error_occurred, lambda iid_, msg, detail: errors.append((iid_, msg, detail)))

    env.caps.ok = False
    env.caps.error = "llama-server missing"
    try:
        with pytest.raises(BackendNotConfiguredError, match="not ready"):
            rt.start_instance(iid)
    finally:
        env.caps.ok = True

    failed = rt.instance(iid)
    assert failed.status_enum == InstanceStatus.STOPPED
    assert "not ready" in failed.last_error
    assert rt.ports.reserved_by(port) is None
    assert errors and errors[0][0] == iid
    assert any(
        entry["level"] == "error" and "Launch failed" in entry["text"]
        for entry in rt.logs(iid)
    )

    # Retrying after fixing the backend starts normally and clears last_error.
    proc = env.factory.enqueue(FakeProc(["boot ok"]))
    rt.start_instance(iid)
    wait_until(
        lambda: rt.instance(iid).status_enum == InstanceStatus.RUNNING,
        8.0,
        message="retry RUNNING",
    )
    live = rt.instance(iid)
    assert live.pid == proc.pid
    assert live.last_error == ""
    assert not any("Launch failed" in e["text"] for e in rt.logs(iid))
    rt.stop_instance(iid)
    wait_until(lambda: rt.instance(iid).status_enum == InstanceStatus.STOPPED, 8.0)


def test_failed_startup_marks_failed_logs_error_and_can_start_again(
    env: RuntimeEnv,
) -> None:
    rt = env.rt
    record = env.create(rt, "crash-start")
    iid = record.instance_id
    port = record.spec.port
    errors: list[tuple[str, str, str]] = []
    direct(rt.error_occurred, lambda iid_, msg, detail: errors.append((iid_, msg, detail)))

    bad = env.factory.enqueue(
        FakeProc(["error: failed to load model weights"], exit_code=2)
    )
    rt.start_instance(iid)
    wait_until(
        lambda: rt.instance(iid).status_enum == InstanceStatus.FAILED,
        8.0,
        message="failed startup state",
    )
    failed = rt.instance(iid)
    assert failed.pid is None
    assert failed.owned_process is False
    assert failed.exit_code == 2
    assert "exited during startup" in failed.last_error
    assert failed.last_error
    assert "exit code 2" in failed.last_error
    assert rt.ports.reserved_by(port) is None
    assert not rt.health_monitor.is_registered(iid)
    assert errors and errors[-1][0] == iid
    assert "exited during startup" in errors[-1][1]
    wait_until(
        lambda: any(
            entry["level"] == "error" and "exited during startup" in entry["text"]
            for entry in rt.logs(iid)
        ),
        5.0,
        message="startup error log",
    )
    assert bad.terminated.is_set() or bad.poll() is not None

    # Failed instances remain startable; new start clears the failure.
    good = env.factory.enqueue(FakeProc(["good boot"]))
    wait_until(lambda: rt.instance(iid).status_enum == InstanceStatus.FAILED, 5.0)
    rt.start_instance(iid)
    wait_until(
        lambda: rt.instance(iid).status_enum == InstanceStatus.RUNNING,
        8.0,
        message="restart after failure",
    )
    live = rt.instance(iid)
    assert live.pid == good.pid
    assert live.last_error == ""
    assert live.exit_code is None
    assert all("failed to load model weights" not in e["text"] for e in rt.logs(iid))
    rt.stop_instance(iid)
    wait_until(lambda: rt.instance(iid).status_enum == InstanceStatus.STOPPED, 8.0)


# ============================================================================
# Multi-instance integration
# ============================================================================


def test_two_instances_run_independently_and_stop_restart_separately(
    env: RuntimeEnv,
) -> None:
    rt = env.rt
    a = env.create(rt, "alpha", model_name="Alpha")
    b = env.create(rt, "beta", model_name="Beta")
    ia, ib = a.instance_id, b.instance_id
    pa, pb = a.spec.port, b.spec.port
    assert pa != pb

    proc_a = env.factory.enqueue(FakeProc(["alpha-output-line"]))
    proc_b = env.factory.enqueue(FakeProc(["beta-output-line"]))
    # Beta briefly reports a real loading response; Alpha is healthy right away.
    env.health.script(pb, responses=[(False, "Loading model"), (True, "ok")])

    rt.start_instance(ia)
    rt.start_instance(ib)
    wait_until(
        lambda: rt.instance(ia).status_enum == InstanceStatus.RUNNING
        and rt.instance(ib).status_enum == InstanceStatus.RUNNING,
        10.0,
        message="both instances RUNNING",
    )
    live_a, live_b = rt.instance(ia), rt.instance(ib)
    assert live_a.pid == proc_a.pid and live_b.pid == proc_b.pid
    assert live_a.pid != live_b.pid
    assert rt.ports.reserved_by(pa) == ia
    assert rt.ports.reserved_by(pb) == ib
    assert live_a.api_endpoint != live_b.api_endpoint
    overview = rt.overview()
    assert overview["total"] == 2 and overview["running"] == 2

    # Log buffers are isolated per instance.
    wait_until(
        lambda: any("alpha-output-line" in e["text"] for e in rt.logs(ia))
        and any("beta-output-line" in e["text"] for e in rt.logs(ib)),
        5.0,
        message="per-instance logs mirrored",
    )
    a_text = "\n".join(e["text"] for e in rt.logs(ia))
    b_text = "\n".join(e["text"] for e in rt.logs(ib))
    assert "alpha-output-line" in a_text and "beta-output-line" not in a_text
    assert "beta-output-line" in b_text and "alpha-output-line" not in b_text
    assert rt.export_logs(ia) != rt.export_logs(ib)

    # Manual health check on one instance does not affect the other.
    env.health.script(pb, ok=False, detail="simulated unhealthy")
    done = threading.Event()
    results: list[HealthResult] = []

    def callback(result: HealthResult) -> None:
        results.append(result)
        done.set()

    rt.check_health(ib, callback)
    assert done.wait(5.0)
    assert results[0].ok is False and "unhealthy" in results[0].detail
    wait_until(
        lambda: rt.instance(ib).health_ok is False
        and "simulated unhealthy" in rt.instance(ib).health_detail,
        5.0,
        message="beta health updated",
    )
    assert rt.instance(ia).health_ok is True
    assert rt.instance(ia).status_enum == InstanceStatus.RUNNING
    assert rt.instance(ib).status_enum == InstanceStatus.RUNNING
    env.health.script(pb, ok=True, detail="ok")

    # Clearing one instance's logs leaves the other buffer untouched.
    rt.clear_logs(ia)
    assert rt.logs(ia) == []
    assert any("beta-output-line" in e["text"] for e in rt.logs(ib))

    # Stop Alpha only; Beta keeps running with the same PID and port.
    rt.stop_instance(ia)
    wait_until(
        lambda: rt.instance(ia).status_enum == InstanceStatus.STOPPED,
        8.0,
        message="alpha STOPPED",
    )
    assert proc_a.terminated.is_set()
    assert rt.ports.reserved_by(pa) is None
    still_b = rt.instance(ib)
    assert still_b.status_enum == InstanceStatus.RUNNING
    assert still_b.pid == proc_b.pid
    assert rt.ports.reserved_by(pb) == ib
    assert not proc_b.terminated.is_set()
    overview = rt.overview()
    assert overview["running"] == 1 and overview["stopped"] == 1

    # Restart Beta only (with a new fake process); Alpha stays stopped.
    proc_b2 = env.factory.enqueue(FakeProc(["beta-restarted"]))
    rt.restart_instance(ib)
    wait_until(
        lambda: rt.instance(ib).status_enum == InstanceStatus.RUNNING
        and rt.instance(ib).pid == proc_b2.pid,
        10.0,
        message="beta restarted with a new process",
    )
    assert proc_b.terminated.is_set()
    assert not proc_b2.terminated.is_set()
    assert rt.instance(ia).status_enum == InstanceStatus.STOPPED
    assert rt.instance(ib).last_error == ""
    assert not rt.is_restart_pending(ib)
    assert rt.ports.reserved_by(pb) == ib

    rt.stop_instance(ib)
    wait_until(
        lambda: rt.instance(ib).status_enum == InstanceStatus.STOPPED,
        8.0,
        message="beta STOPPED",
    )
    assert rt.ports.reserved_by(pb) is None
    assert rt.overview()["running"] == 0


def test_unexpected_termination_detected_and_isolated(env: RuntimeEnv) -> None:
    rt = env.rt
    a = env.create(rt, "keeper")
    b = env.create(rt, "crasher")
    ia, ib = a.instance_id, b.instance_id
    pb = b.spec.port
    proc_a = env.factory.enqueue(FakeProc(["keeper alive"]))
    proc_b = env.factory.enqueue(FakeProc(["crasher alive"]))
    errors: list[tuple[str, str, str]] = []
    direct(rt.error_occurred, lambda iid_, msg, detail: errors.append((iid_, msg, detail)))

    rt.start_instance(ia)
    rt.start_instance(ib)
    wait_until(
        lambda: rt.instance(ia).status_enum == InstanceStatus.RUNNING
        and rt.instance(ib).status_enum == InstanceStatus.RUNNING,
        10.0,
        message="both running before crash",
    )

    proc_b.exit_now.set()
    wait_until(
        lambda: rt.instance(ib).status_enum == InstanceStatus.FAILED,
        8.0,
        message="crasher FAILED",
    )
    crashed = rt.instance(ib)
    assert "unexpectedly" in crashed.last_error
    assert "exit code 3" in crashed.last_error
    assert crashed.exit_code == 3
    assert crashed.pid is None
    assert crashed.health_ok is False
    assert rt.ports.reserved_by(pb) is None
    assert not rt.health_monitor.is_registered(ib)
    assert any(iid_ == ib and "unexpectedly" in msg for iid_, msg, _ in errors)
    wait_until(
        lambda: any(
            entry["level"] == "error" and "unexpectedly" in entry["text"]
            for entry in rt.logs(ib)
        ),
        5.0,
        message="crash log line",
    )

    # The other instance is unaffected.
    kept = rt.instance(ia)
    assert kept.status_enum == InstanceStatus.RUNNING
    assert kept.pid == proc_a.pid
    assert not proc_a.terminated.is_set()
    assert rt.overview()["failed"] == 1 and rt.overview()["running"] == 1

    # A failed instance can be restarted with a fresh process.
    proc_b2 = env.factory.enqueue(FakeProc(["crasher recovered"]))
    rt.restart_instance(ib)
    wait_until(
        lambda: rt.instance(ib).status_enum == InstanceStatus.RUNNING
        and rt.instance(ib).pid == proc_b2.pid,
        10.0,
        message="crasher restarted",
    )
    assert rt.instance(ib).last_error == ""
    assert rt.instance(ia).status_enum == InstanceStatus.RUNNING

    rt.stop_instance(ia)
    rt.stop_instance(ib)
    wait_until(
        lambda: rt.instance(ia).status_enum == InstanceStatus.STOPPED
        and rt.instance(ib).status_enum == InstanceStatus.STOPPED,
        8.0,
    )


def test_duplicate_start_and_restart_are_prevented(env: RuntimeEnv) -> None:
    rt = env.rt
    record = env.create(rt, "guarded")
    iid = record.instance_id
    proc1 = env.factory.enqueue(FakeProc(["first start"]))

    # Block the first launch inside adapter.build_launch so a second call
    # overlaps while the launching guard is held.
    adapter = rt._adapters.get("llama_cpp")
    original_build = adapter.build_launch
    entered = threading.Event()
    release = threading.Event()

    def blocking_build(runtime, caps):
        entered.set()
        assert release.wait(5.0)
        return original_build(runtime, caps)

    adapter.build_launch = blocking_build  # type: ignore[method-assign]
    outcome: dict[str, Any] = {}

    def first_start() -> None:
        try:
            rt.start_instance(iid)
            outcome["first"] = "ok"
        except Exception as exc:  # pragma: no cover - assertion aid
            outcome["first"] = exc

    thread = threading.Thread(target=first_start)
    thread.start()
    assert entered.wait(5.0)
    with pytest.raises(ServerStartError, match="already starting"):
        rt.start_instance(iid)
    release.set()
    thread.join(5.0)
    assert outcome.get("first") == "ok"
    adapter.build_launch = original_build  # type: ignore[method-assign]

    wait_until(
        lambda: rt.instance(iid).status_enum == InstanceStatus.RUNNING,
        8.0,
        message="first start running",
    )
    assert rt.instance(iid).pid == proc1.pid
    with pytest.raises(ServerStartError, match="already running"):
        rt.start_instance(iid)

    # Only one restart can be pending; the UI disabled state mirrors this.
    proc2 = env.factory.enqueue(FakeProc(["second start"]))
    rt.restart_instance(iid)
    assert rt.is_restart_pending(iid)
    with pytest.raises(ServerStartError, match="restart is already pending"):
        rt.restart_instance(iid)
    wait_until(
        lambda: rt.instance(iid).status_enum == InstanceStatus.RUNNING
        and rt.instance(iid).pid == proc2.pid,
        10.0,
        message="restart completed once",
    )
    assert proc1.terminated.is_set()
    assert not rt.is_restart_pending(iid)
    assert len(env.factory.created) == 2
    rt.stop_instance(iid)
    wait_until(lambda: rt.instance(iid).status_enum == InstanceStatus.STOPPED, 8.0)


def test_idle_state_and_activity_transition(tmp_path: Path, db: Database) -> None:
    environment = RuntimeEnv(tmp_path, db)
    try:
        rt = environment.new_runtime(health_interval_s=0.05, idle_timeout_s=0.3)
        record = environment.create(rt, "idler")
        iid = record.instance_id
        environment.factory.enqueue(FakeProc(["idle test"]))
        rt.start_instance(iid)
        wait_until(
            lambda: rt.instance(iid).status_enum == InstanceStatus.RUNNING,
            8.0,
            message="running before idle",
        )
        wait_until(
            lambda: rt.instance(iid).status_enum == InstanceStatus.IDLE,
            5.0,
            message="RUNNING -> IDLE after inactivity",
        )
        assert rt.overview()["idle"] == 1
        assert rt.instance(iid).health_ok is True

        rt.note_activity(iid)
        wait_until(
            lambda: rt.instance(iid).status_enum == InstanceStatus.RUNNING,
            5.0,
            message="IDLE -> RUNNING on activity",
        )
        assert rt.instance(iid).last_activity_at is not None
        rt.stop_instance(iid)
        wait_until(lambda: rt.instance(iid).status_enum == InstanceStatus.STOPPED, 8.0)
    finally:
        environment.close()


# ============================================================================
# Stale-state recovery / ownership safety (real OS subprocesses)
# ============================================================================


def _spawn_sleeper(*extra_args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", *extra_args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _kill_dummy(proc: subprocess.Popen) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
    except Exception:
        pass


def test_restore_never_reuses_dead_pid_and_never_kills_unrelated_process(
    tmp_path: Path, db: Database
) -> None:
    env = RuntimeEnv(tmp_path, db)
    repo = RuntimeInstanceRepository(db)
    model = env.model("stale")

    dead_spec = env.spec(model, instance_id="inst-dead", port_auto=False, port=free_port())
    repo.save(
        InstanceRecord(
            instance_id="inst-dead",
            spec=dead_spec,
            status=InstanceStatus.READY,
            pid=991_111,
            started_at=time.time(),
            owned_process=True,
        )
    )
    unrelated = _spawn_sleeper()
    unrelated_spec = env.spec(
        model,
        instance_id="inst-unrelated",
        port_auto=False,
        port=free_port(),
        executable=str(tmp_path / "definitely-not-running" / "llama-server.exe"),
    )
    repo.save(
        InstanceRecord(
            instance_id="inst-unrelated",
            spec=unrelated_spec,
            status=InstanceStatus.RUNNING,
            pid=unrelated.pid,
            started_at=time.time(),
            owned_process=True,
        )
    )
    try:
        rt = env.new_runtime()
        dead = rt.instance("inst-dead")
        assert dead is not None
        assert dead.status_enum == InstanceStatus.STOPPED
        assert dead.pid is None
        assert dead.owned_process is False
        assert any(
            entry["level"] == "warning" and "could not be verified" in entry["text"]
            for entry in rt.logs("inst-dead")
        )
        assert repo.get("inst-dead").status_enum == InstanceStatus.STOPPED
        assert repo.get("inst-dead").pid is None

        other = rt.instance("inst-unrelated")
        assert other is not None
        assert other.status_enum == InstanceStatus.STOPPED
        assert other.pid is None
        assert other.owned_process is False
        assert any(
            "No process was touched" in entry["text"]
            for entry in rt.logs("inst-unrelated")
        )
        assert repo.get("inst-unrelated").status_enum == InstanceStatus.STOPPED
        assert repo.get("inst-unrelated").pid is None
        # Never mark persisted active rows as RUNNING and never touch the PID.
        time.sleep(0.3)
        assert unrelated.poll() is None, "restore must not kill an unverified PID"
        assert rt.overview()["running"] == 0
        assert rt.overview()["unknown"] == 0
    finally:
        _kill_dummy(unrelated)
        env.close()


def test_restore_verified_owned_process_becomes_unknown_then_stops_via_restart(
    tmp_path: Path, db: Database
) -> None:
    env = RuntimeEnv(tmp_path, db)
    repo = RuntimeInstanceRepository(db)
    model = env.model("owned")
    port = free_port()
    owned = _spawn_sleeper(str(model))
    try:
        # Give the child a moment so its command line is inspectable.
        time.sleep(0.1)
        spec = env.spec(
            model,
            instance_id="inst-owned",
            port_auto=False,
            port=port,
            executable=sys.executable,
        )
        repo.save(
            InstanceRecord(
                instance_id="inst-owned",
                spec=spec,
                status=InstanceStatus.RUNNING,
                pid=owned.pid,
                started_at=time.time(),
                owned_process=True,
            )
        )

        rt = env.new_runtime()
        restored = rt.instance("inst-owned")
        assert restored is not None
        assert restored.status_enum == InstanceStatus.UNKNOWN
        assert restored.pid == owned.pid
        assert restored.owned_process is True
        assert any(
            entry["level"] == "warning" and "verified" in entry["text"]
            for entry in rt.logs("inst-owned")
        )
        assert repo.get("inst-owned").status_enum == InstanceStatus.UNKNOWN
        assert repo.get("inst-owned").pid == owned.pid
        assert rt.overview()["unknown"] == 1

        # Starting directly is refused while the verified previous process lives.
        with pytest.raises(ServerStartError):
            rt.start_instance("inst-owned")

        # Restart stops the verified previous-session tree, then launches fresh.
        fresh = env.factory.enqueue(FakeProc(["fresh after recovery"]))
        rt.restart_instance("inst-owned")
        wait_until(
            lambda: rt.instance("inst-owned").status_enum == InstanceStatus.RUNNING
            and rt.instance("inst-owned").pid == fresh.pid,
            12.0,
            message="restored instance restarted with a managed process",
        )
        assert owned.wait(timeout=5.0) is not None
        assert rt.instance("inst-owned").owned_process is True
        assert rt.ports.reserved_by(port) == "inst-owned"
        rt.stop_instance("inst-owned")
        wait_until(
            lambda: rt.instance("inst-owned").status_enum == InstanceStatus.STOPPED,
            8.0,
        )
    finally:
        _kill_dummy(owned)
        env.close()


# ============================================================================
# Primary legacy façade bound into the orchestrator
# ============================================================================


def test_primary_server_is_bound_as_stable_primary_instance(
    tmp_path: Path, db: Database
) -> None:
    env = RuntimeEnv(tmp_path, db)
    primary_manager = ServerManager(
        LlamaCppBackend(),
        probe_health=env.health.probe,
        probe_info=env.probe_info,
        popen_factory=env.factory,
    )
    try:
        rt = env.new_runtime(primary_server=primary_manager)
        assert primary_manager.health_interval_s >= 86_000.0
        model = env.model("primary")
        port = free_port()
        runtime_config = RuntimeConfig(
            model_path=str(model),
            model_name="Primary Model",
            host="127.0.0.1",
            port=port,
            context_size=4096,
            gpu_layers=0,
            threads=1,
            parallel=1,
            batch_size=256,
            ubatch_size=128,
            startup_timeout_s=10,
        )
        entry = SimpleNamespace(
            path=str(model), display_name="Primary Model", path_key="mdl-primary"
        )
        proc = env.factory.enqueue(FakeProc(["primary boot"]))
        rt.start_primary(entry, runtime_config, env.caps)
        wait_until(
            lambda: (rt.primary_instance() is not None)
            and rt.primary_instance().status_enum == InstanceStatus.RUNNING,
            8.0,
            message="primary instance RUNNING",
        )
        primary = rt.primary_instance()
        assert primary is not None
        assert primary.instance_id == "primary" and primary.is_primary is True
        assert primary.spec.model_id == "mdl-primary"
        assert primary.pid == proc.pid
        assert primary.api_endpoint == f"http://127.0.0.1:{port}"
        assert primary_manager.state == STATE_RUNNING
        assert rt.ports.reserved_by(port) == "primary"
        assert rt.overview()["running"] == 1
        with pytest.raises(BackendError):
            rt.remove_instance("primary")
        with pytest.raises(ServerStartError):
            rt.start_primary(entry, runtime_config, env.caps)

        rt.stop_instance("primary")
        wait_until(
            lambda: rt.primary_instance().status_enum == InstanceStatus.STOPPED,
            8.0,
            message="primary STOPPED",
        )
        assert primary_manager.state == STATE_STOPPED
        assert rt.ports.reserved_by(port) is None
        assert proc.terminated.is_set()
    finally:
        env.close()
        try:
            primary_manager.shutdown(timeout=1.0)
        except Exception:
            pass


# ============================================================================
# RuntimePage wiring (offscreen Qt, real orchestrator state)
# ============================================================================


def test_runtime_page_renders_real_instances_controls_and_busy_guard(
    tmp_path: Path, qapp: Any
) -> None:
    from local_ai_studio.config.store import SettingsStore
    from local_ai_studio.controller import AppContext
    from local_ai_studio.data.secrets import SecretStore
    from local_ai_studio.ui.pages.runtime import RuntimePage

    store = SettingsStore(tmp_path / "settings.json")
    store.load()
    db = Database(tmp_path / "studio.db")
    secrets = SecretStore(tmp_path / "secrets.dat")
    ctx = AppContext(store, db, secrets)
    page: RuntimePage | None = None
    try:
        rt = ctx.runtime
        assert page is None
        model = make_model_file(tmp_path / "ui-model.gguf")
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
        iid = record.instance_id
        exe = tmp_path / "llama-server.exe"
        exe.write_bytes(b"fake")
        ctx.capabilities = make_caps(str(exe))
        ctx.backend_status_changed.emit(ctx.capabilities)

        page = RuntimePage(ctx)
        assert iid in page._rows
        row = page._rows[iid]
        assert not page.empty_state.isVisible()
        assert page.tiles["total"].value_label.text() == "1"
        assert row.name_label.text() == "UI Model"
        assert row.status_pill.text() == "Stopped"
        assert row.start_btn.isEnabled()
        assert row.restart_btn.isEnabled()
        assert row.stop_btn.isEnabled() is False
        assert row.force_btn.isEnabled() is False
        assert row.unload_btn.isEnabled() is False
        assert row.remove_btn.isEnabled()
        assert page._detail_values["endpoint"].text() == f"http://127.0.0.1:{record.spec.port}"
        assert page.copy_endpoint_btn.isEnabled()
        assert page._detail_values["model"].text().startswith("UI Model")
        assert "context 4,096 tokens" in page._detail_values["configuration"].text()

        # Backend unavailable disables launch controls and explains why.
        ctx.capabilities = make_caps(str(exe), ok=False, error="missing")
        ctx.backend_status_changed.emit(ctx.capabilities)
        assert row.start_btn.isEnabled() is False
        assert "backend is not ready" in row.start_btn.toolTip().lower()
        assert row.restart_btn.isEnabled() is False
        ctx.capabilities = make_caps(str(exe))
        ctx.backend_status_changed.emit(ctx.capabilities)
        assert row.start_btn.isEnabled()

        # The row's View logs action selects the instance for details/logs.
        other = rt.create_instance(
            InstanceSpec(
                model_path=str(model),
                model_name="Second UI Model",
                backend_id="llama_cpp",
                host="127.0.0.1",
                port_auto=True,
                context_size=2048,
                gpu_layers=0,
                threads=1,
                parallel=1,
                batch_size=256,
                ubatch_size=128,
                startup_timeout_s=10,
            )
        )
        assert other.instance_id in page._rows
        assert page.tiles["total"].value_label.text() == "2"
        page._rows[other.instance_id].logs_btn.click()
        assert page._selected_id == other.instance_id
        assert page._detail_values["model"].text().startswith("Second UI Model")
        assert page.logs_card.subtitle_label is not None

        # A re-entrant click while an action is busy is ignored.
        calls: list[str] = []

        def slow_stop(instance_id: str) -> None:
            calls.append(instance_id)
            page._on_stop(instance_id)
            page._on_unload(instance_id)

        rt.stop_instance = slow_stop  # type: ignore[method-assign]
        page._on_stop(iid)
        assert calls == [iid]

        # Removing via the orchestrator updates rows and tiles live.
        rt.remove_instance(other.instance_id)
        assert other.instance_id not in page._rows
        assert page.tiles["total"].value_label.text() == "1"
    finally:
        if page is not None:
            page.deleteLater()
        try:
            ctx.shutdown()
        except Exception:
            pass


# ============================================================================
# Optional real llama-server integration (requires a real GGUF model file)
# ============================================================================


def test_real_llama_cpp_two_instances_when_configured(
    tmp_path: Path, db: Database
) -> None:
    """Runs only when LOCANO_TEST_LLAMA_SERVER and LOCANO_TEST_GGUF are set."""
    exe = os.environ.get("LOCANO_TEST_LLAMA_SERVER", "").strip()
    model = os.environ.get("LOCANO_TEST_GGUF", "").strip()
    if not exe or not model or not Path(exe).is_file() or not Path(model).is_file():
        pytest.skip("Set LOCANO_TEST_LLAMA_SERVER and LOCANO_TEST_GGUF to run real llama.cpp check")

    import httpx

    from local_ai_studio.services.server import _default_probe_health, _default_probe_info

    backend = LlamaCppBackend()
    caps = backend.probe(exe)
    assert caps.ok, caps.error
    rt = RuntimeOrchestrator(
        db,
        backend,
        caps_provider=lambda _executable: caps,
        probe_health=_default_probe_health,
        probe_info=_default_probe_info,
        health_interval_s=0.4,
        idle_timeout_s=60.0,
    )
    try:
        a = rt.create_instance(
            InstanceSpec(
                model_path=model,
                model_name="Tiny A",
                backend_id="llama_cpp",
                host="127.0.0.1",
                port_auto=True,
                context_size=512,
                gpu_layers=0,
                threads=1,
                parallel=1,
                batch_size=256,
                ubatch_size=128,
                startup_timeout_s=60,
            )
        )
        b = rt.create_instance(
            InstanceSpec(
                model_path=model,
                model_name="Tiny B",
                backend_id="llama_cpp",
                host="127.0.0.1",
                port_auto=True,
                context_size=512,
                gpu_layers=0,
                threads=1,
                parallel=1,
                batch_size=256,
                ubatch_size=128,
                startup_timeout_s=60,
            )
        )
        ia, ib = a.instance_id, b.instance_id
        assert a.spec.port != b.spec.port
        rt.start_instance(ia)
        rt.start_instance(ib)
        wait_until(
            lambda: rt.instance(ia).status_enum == InstanceStatus.RUNNING
            and rt.instance(ib).status_enum == InstanceStatus.RUNNING,
            60.0,
            interval=0.1,
            message="real llama-server instances RUNNING",
        )
        live_a, live_b = rt.instance(ia), rt.instance(ib)
        assert live_a.pid and live_b.pid and live_a.pid != live_b.pid
        assert live_a.api_endpoint != live_b.api_endpoint
        assert isinstance(live_a.pid, int) and isinstance(live_b.pid, int)
        with httpx.Client(timeout=3.0) as client:
            for live in (live_a, live_b):
                response = client.get(live.api_endpoint + "/health")
                assert response.status_code == 200, response.text
                models = client.get(live.api_endpoint + "/v1/models")
                assert models.status_code == 200, models.text
                assert models.json().get("data"), models.text

        old_pid = live_b.pid
        rt.restart_instance(ib)
        wait_until(
            lambda: rt.instance(ib).status_enum == InstanceStatus.RUNNING
            and rt.instance(ib).pid not in (None, old_pid),
            60.0,
            interval=0.1,
            message="real llama-server restarted with a new PID",
        )
        assert rt.instance(ia).status_enum == InstanceStatus.RUNNING
        assert rt.instance(ia).pid == live_a.pid
        assert not process_module.is_pid_alive(old_pid)
        with httpx.Client(timeout=3.0) as client:
            assert client.get(rt.instance(ib).api_endpoint + "/health").status_code == 200
            assert client.get(live_a.api_endpoint + "/health").status_code == 200

        rt.stop_instance(ia)
        wait_until(
            lambda: rt.instance(ia).status_enum == InstanceStatus.STOPPED,
            30.0,
            interval=0.1,
            message="first real llama-server stopped",
        )
        assert not process_module.is_pid_alive(live_a.pid)
        assert rt.instance(ib).status_enum == InstanceStatus.RUNNING
        with httpx.Client(timeout=3.0) as client:
            assert client.get(rt.instance(ib).api_endpoint + "/health").status_code == 200
    finally:
        rt.shutdown(timeout=10.0)
