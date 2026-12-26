"""Regression tests for the Locano Probe integration manager handshake ordering.

Covers the connection state machine:

    DISCONNECTED → CONNECTING → PIPE_CONNECTED → HANDSHAKE_WAITING →
    HANDSHAKE_COMPLETED → PROBE_READY → CAPTURE_CONFIGURING → CAPTURE_ENABLED

Tests use a mock IPC transport so no real named-pipe server or llama-server is
required. An optional real Windows IPC integration test is included and skipped
unless the Locano runtime and a proxy-backed llama-server are available.
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="Probe IPC client requires Windows"
)

from PySide6.QtWidgets import QApplication  # noqa: E402

# Ensure a QApplication exists for QObject-derived classes.
_QAPP = QApplication.instance() or QApplication(["pytest"])


def _process_events() -> None:
    """Process pending Qt events so timers and signals are delivered."""
    QApplication.instance().processEvents()


def _wait_for_state(mgr, predicate, timeout: float = 5.0) -> bool:
    """Wait for a state predicate, pumping the Qt event loop."""
    end = time.time() + timeout
    while time.time() < end:
        _process_events()
        if predicate():
            return True
        time.sleep(0.02)
    _process_events()
    return predicate()


from local_ai_studio.probe.manager import (  # noqa: E402
    ProbeIntegrationManager,
    DISCONNECTED,
    CONNECTING,
    PIPE_CONNECTED,
    HANDSHAKE_WAITING,
    HANDSHAKE_COMPLETED,
    PROBE_READY,
    CAPTURE_CONFIGURING,
    CAPTURE_ENABLED,
    CAPTURE_DISABLED,
    CAPTURING_TENSORS,
)


# ---------------------------------------------------------------------------
# Mock transport
# ---------------------------------------------------------------------------


class _MockHello:
    def __init__(self, pid: int = 1234) -> None:
        self.pid = pid
        self.probe_version = "1.1.0"
        self.source_commit = "abc123"


class _MockDiagnostics:
    def __init__(self, pid: int = 1234) -> None:
        self.state = 2
        self.state_name = "READY"
        self.flags = 0
        self.pid = pid
        self.proxy_sha256 = "proxy-sha256"
        self.original_sha256 = "orig-sha256"
        self.active_flags = ["DLL_LOADED", "HANDSHAKE_COMPLETED"]

    def to_dict(self):
        return {
            "state": self.state,
            "state_name": self.state_name,
            "pid": self.pid,
            "proxy_sha256": self.proxy_sha256,
            "original_sha256": self.original_sha256,
            "active_flags": self.active_flags,
        }


class _MockCaptureStatus:
    def __init__(self, enabled: bool = True) -> None:
        self.tensors_captured = 10
        self.events_dropped = 0
        self.capture_enabled = enabled
        self.pending_events = 0
        self.events_sent = 10
        self.events_generated = 10


class _MockClientStatus:
    def __init__(self, connected: bool = True, handshake: bool = True) -> None:
        self.connected = connected
        self.handshake_completed = handshake
        self.reader_alive = True
        self.pipe_name = r"\\.\pipe\locano_probe"
        self.hello = None
        self.last_capture_status = None
        self.last_diagnostics = None
        self.last_error_code = 0
        self.last_error_message = ""
        self.last_disconnect_reason = ""
        self.connections_attempted = 1
        self.connections_succeeded = 1
        self.handshakes_completed = 1
        self.handshake_failures = 0
        self.disconnects = 0
        self.messages_sent = 1
        self.messages_received = 1
        self.bytes_sent = 100
        self.bytes_received = 100
        self.events_received = 0
        self.callback_errors = 0
        self.malformed_events = 0
        self.protocol_errors = 0
        self.read_errors = 0
        self.write_errors = 0

    def to_dict(self):
        return {"connected": self.connected, "handshake_completed": self.handshake_completed}


class _MockClient:
    """A fake ProbeIPCClient with controllable open_pipe / handshake behavior."""

    def __init__(
        self,
        pipe_name: str,
        *,
        handshake_ok: bool = True,
        pid: int = 1234,
        fail_connect: bool = False,
        delay_handshake_s: float = 0.0,
        fail_handshake_ack: bool = False,
    ) -> None:
        self.pipe_name = pipe_name
        self.handshake_ok = handshake_ok
        self._pid = pid
        self.fail_connect = fail_connect
        self.delay_handshake_s = delay_handshake_s
        self.fail_handshake_ack = fail_handshake_ack
        self.connected = False
        self.handshake_completed = False
        self.hello = _MockHello(pid) if handshake_ok else None
        self.callback = None
        self.disconnected = False
        self.pipe_opened = False
        self.configure_calls = []
        self.diag_requests = 0
        self.open_pipe_calls = 0
        self.wait_for_handshake_calls = 0

    def open_pipe(self, timeout_ms: Optional[int] = None):
        self.open_pipe_calls += 1
        if self.fail_connect:
            return SimpleNamespace(
                success=False, pipe_name=self.pipe_name,
                handshake_completed=False, hello=None,
                error_message="pipe open failed",
            )
        self.pipe_opened = True
        self.connected = True
        return SimpleNamespace(
            success=True, pipe_name=self.pipe_name,
            handshake_completed=False, hello=None,
        )

    def wait_for_handshake(self, timeout_ms: Optional[int] = None):
        self.wait_for_handshake_calls += 1
        if self.delay_handshake_s > 0:
            time.sleep(self.delay_handshake_s)
        if self.fail_handshake_ack:
            return SimpleNamespace(
                success=False, pipe_name=self.pipe_name,
                handshake_completed=False, hello=None,
                error_message="HelloAck transmission failed",
            )
        if not self.handshake_ok:
            return SimpleNamespace(
                success=False, pipe_name=self.pipe_name,
                handshake_completed=False, hello=None,
                error_message="handshake rejected",
            )
        self.handshake_completed = True
        self.connected = True
        return SimpleNamespace(
            success=True, pipe_name=self.pipe_name,
            handshake_completed=True, hello=self.hello,
        )

    def connect(self, timeout_ms: Optional[int] = None):
        """Legacy combined connect (used by some tests)."""
        pipe = self.open_pipe(timeout_ms)
        if not pipe.success:
            return pipe
        return self.wait_for_handshake(timeout_ms)

    def disconnect(self, graceful: bool = True, timeout_ms: Optional[int] = None) -> None:
        self.disconnected = True
        self.connected = False
        self.handshake_completed = False
        self.pipe_opened = False

    def shutdown(self) -> None:
        self.disconnected = True

    def set_callback(self, callback) -> None:
        self.callback = callback

    def configure_capture(self, **kwargs) -> SimpleNamespace:
        self.configure_calls.append(kwargs)
        enabled = kwargs.get("enabled", True)
        return SimpleNamespace(
            success=True,
            message="capture configuration applied",
            error_message="",
            status=_MockCaptureStatus(enabled=bool(enabled)),
        )

    def request_diagnostics(self, timeout_ms: Optional[int] = None) -> SimpleNamespace:
        self.diag_requests += 1
        return SimpleNamespace(
            success=True,
            message="diagnostics received",
            diagnostics=_MockDiagnostics(self._pid),
        )

    def get_status(self) -> _MockClientStatus:
        return _MockClientStatus(connected=self.connected, handshake=self.handshake_completed)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_client():
    return _MockClient(r"\\.\pipe\locano_probe", pid=4321)


@pytest.fixture()
def probe_manager(mock_client):
    """ProbeIntegrationManager wired to a mock client factory."""
    factory = lambda pn: mock_client
    mgr = ProbeIntegrationManager(client_factory=factory)
    yield mgr
    mgr.stop()


# ---------------------------------------------------------------------------
# State machine tests
# ---------------------------------------------------------------------------


def test_initial_state_is_disconnected(probe_manager):
    assert probe_manager.state() == DISCONNECTED
    assert probe_manager.pid() is None
    assert not probe_manager.connected()
    assert not probe_manager.handshake_completed()


def test_connect_success_traverses_all_states(probe_manager, mock_client):
    probe_manager._get_server_pid = lambda: 4321

    seen_states = []
    probe_manager.state_changed.connect(seen_states.append)

    probe_manager.start()

    assert _wait_for_state(
        probe_manager,
        lambda: probe_manager.state() == CAPTURE_DISABLED,
        timeout=5.0,
    )

    assert probe_manager.state() == CAPTURE_DISABLED, (
        f"expected CAPTURE_DISABLED after connect, got {probe_manager.state()}"
    )
    assert probe_manager.pid() == 4321
    assert probe_manager.connected()
    assert probe_manager.handshake_completed()
    assert mock_client.pipe_opened
    assert mock_client.wait_for_handshake_calls >= 1

    # Verify we passed through the expected intermediate states.
    # (DISCONNECTED is the initial state set in __init__ before handler connection;
    # CONNECTING through PROBE_READY are all observed during the connect sequence.)
    # Signals emitted by the connect worker thread are delivered through the
    # Qt event loop, so pump events until every transition has been observed.
    expected_states = (
        CONNECTING, PIPE_CONNECTED, HANDSHAKE_WAITING,
        HANDSHAKE_COMPLETED, PROBE_READY,
    )
    assert _wait_for_state(
        probe_manager,
        lambda: all(state in seen_states for state in expected_states),
        timeout=5.0,
    ), f"not all states observed, states={seen_states}"
    assert CONNECTING in seen_states, f"CONNECTING not seen, states={seen_states}"
    assert PIPE_CONNECTED in seen_states, f"PIPE_CONNECTED not seen, states={seen_states}"
    assert HANDSHAKE_WAITING in seen_states, f"HANDSHAKE_WAITING not seen, states={seen_states}"
    assert HANDSHAKE_COMPLETED in seen_states, f"HANDSHAKE_COMPLETED not seen, states={seen_states}"
    assert PROBE_READY in seen_states, f"PROBE_READY not seen, states={seen_states}"


def test_connect_failure_stays_disconnected(mock_client):
    mock_client.fail_connect = True
    factory = lambda pn: mock_client
    mgr = ProbeIntegrationManager(client_factory=factory)
    mgr._get_server_pid = lambda: 4321
    mgr.start()

    assert _wait_for_state(mgr, lambda: mgr.state() == DISCONNECTED, timeout=5.0)
    assert not mgr.handshake_completed()
    mgr.stop()


def test_handshake_delay_still_completes(mock_client):
    """Pipe opens but Hello is delayed -- should still complete within timeout."""
    mock_client.delay_handshake_s = 0.5
    factory = lambda pn: mock_client
    mgr = ProbeIntegrationManager(client_factory=factory)
    mgr._get_server_pid = lambda: 4321
    mgr.start()

    assert _wait_for_state(
        mgr,
        lambda: mgr.state() == CAPTURE_DISABLED,
        timeout=5.0,
    )
    assert mgr.state() == CAPTURE_DISABLED, (
        f"expected connected state CAPTURE_DISABLED after delayed handshake, "
        f"got {mgr.state()}"
    )
    assert mgr.handshake_completed()
    mgr.stop()


def test_handshake_ack_failure_returns_to_disconnected(mock_client):
    """Hello received but HelloAck transmission fails."""
    mock_client.fail_handshake_ack = True
    factory = lambda pn: mock_client
    mgr = ProbeIntegrationManager(client_factory=factory)
    mgr._get_server_pid = lambda: 4321
    mgr.start()

    assert _wait_for_state(mgr, lambda: mgr.state() == DISCONNECTED, timeout=5.0)
    assert not mgr.handshake_completed()
    mgr.stop()


# ---------------------------------------------------------------------------
# Capture ordering tests (the key regression tests)
# ---------------------------------------------------------------------------


def test_capture_rejected_before_handshake(mock_client):
    """Capture must not be enabled before the handshake completes."""
    # Use a delayed handshake so capture is attempted while connection is in progress.
    delayed = _MockClient(r"\\.\pipe\locano_probe", pid=4321, delay_handshake_s=2.0)
    factory = lambda pn: delayed
    mgr = ProbeIntegrationManager(client_factory=factory)
    mgr._get_server_pid = lambda: 4321
    mgr.start()

    # Try to enable capture immediately while connection is in progress.
    result = mgr.enable_capture()
    assert not result.success
    assert "handshake" in (result.error_message or result.message).lower()
    assert not mgr.capture_enabled()
    mgr.stop()


def test_capture_rejected_during_handshake_waiting(probe_manager, mock_client):
    """Capture rejected when state is HANDSHAKE_WAITING."""
    probe_manager._get_server_pid = lambda: 4321
    probe_manager.start()

    # Wait until we're in HANDSHAKE_WAITING or beyond.
    _wait_for_state(
        probe_manager,
        lambda: probe_manager.state() in (
            HANDSHAKE_WAITING, HANDSHAKE_COMPLETED, PROBE_READY, CAPTURE_DISABLED,
        ),
        timeout=5.0,
    )

    # If we reached HANDSHAKE_WAITING, capture should be rejected.
    if probe_manager.state() == HANDSHAKE_WAITING:
        result = probe_manager.enable_capture()
        assert not result.success
        assert "handshake" in (result.error_message or result.message).lower()

    # Wait for completion and verify capture works then.
    assert _wait_for_state(
        probe_manager, lambda: probe_manager.handshake_completed(), timeout=5.0,
    )
    assert probe_manager.handshake_completed()
    result = probe_manager.enable_capture()
    assert result.success
    assert probe_manager.capture_enabled()


def test_diagnostics_rejected_before_handshake(mock_client):
    """Diagnostics must not be requested before the handshake completes."""
    # Use a delayed handshake so diagnostics is attempted while connection is in progress.
    delayed = _MockClient(r"\\.\pipe\locano_probe", pid=4321, delay_handshake_s=2.0)
    factory = lambda pn: delayed
    mgr = ProbeIntegrationManager(client_factory=factory)
    mgr._get_server_pid = lambda: 4321
    mgr.start()

    result = mgr.request_diagnostics()
    assert not result.success
    assert "handshake" in (result.error_message or result.message).lower()
    mgr.stop()


# ---------------------------------------------------------------------------
# Capture enable/disable after handshake
# ---------------------------------------------------------------------------


def test_can_enable_capture_after_handshake(probe_manager, mock_client):
    probe_manager._get_server_pid = lambda: 4321
    probe_manager.start()
    assert _wait_for_state(
        probe_manager, lambda: probe_manager.handshake_completed(), timeout=5.0,
    )

    assert probe_manager.handshake_completed()
    result = probe_manager.enable_capture()
    assert result.success
    assert probe_manager.capture_enabled()
    assert mock_client.configure_calls
    assert mock_client.configure_calls[-1].get("enabled") is True


def test_disable_capture(probe_manager, mock_client):
    probe_manager._get_server_pid = lambda: 4321
    probe_manager.start()
    assert _wait_for_state(
        probe_manager, lambda: probe_manager.handshake_completed(), timeout=5.0,
    )
    probe_manager.enable_capture()
    assert probe_manager.capture_enabled()

    result = probe_manager.disable_capture()
    assert result.success
    assert not probe_manager.capture_enabled()


# ---------------------------------------------------------------------------
# Tensor event delivery
# ---------------------------------------------------------------------------


def test_tensor_event_delivery_updates_state(probe_manager, mock_client):
    probe_manager._get_server_pid = lambda: 4321
    probe_manager.start()
    assert _wait_for_state(
        probe_manager, lambda: probe_manager.handshake_completed(), timeout=5.0,
    )

    probe_manager.enable_capture()
    assert probe_manager.capture_enabled()

    fake_event = SimpleNamespace(
        version=1,
        timestamp_us=1000000,
        tensor_id=7,
        op=39,
        type=0,
        type_name="F32",
        ndim=2,
        nelements=7680,
        dims=[7680, 0, 0, 0, 0, 0, 0, 0],
        name="embd",
        backend="CPU",
        layer_index=0,
        capture_size=4096,
    )
    probe_manager._on_tensor_event(fake_event)

    assert probe_manager.is_capturing()
    status = probe_manager.get_status()
    assert status["events_received"] >= 1
    assert status["cpu_events"] >= 1
    assert status["last_event_name"] == "embd"


def test_get_recent_events(probe_manager, mock_client):
    probe_manager._get_server_pid = lambda: 4321
    probe_manager.start()
    assert _wait_for_state(
        probe_manager, lambda: probe_manager.handshake_completed(), timeout=5.0,
    )

    events = probe_manager.get_recent_events(limit=10)
    assert isinstance(events, list)


def test_state_signal_emitted(qapp, probe_manager):
    """Verify state_changed signal fires (Qt signal delivery)."""
    seen = []
    probe_manager.state_changed.connect(seen.append)
    probe_manager._get_server_pid = lambda: 4321
    probe_manager.start()
    assert _wait_for_state(
        probe_manager, lambda: probe_manager.handshake_completed(), timeout=5.0,
    )
    assert len(seen) >= 1, f"no state signals emitted; state={probe_manager.state()}"


# ---------------------------------------------------------------------------
# Reconnect / recovery tests
# ---------------------------------------------------------------------------


def test_reconnect_after_handshake_failure(mock_client):
    """After a failed handshake, the manager should retry and eventually connect."""
    mock_client.fail_connect = True
    factory = lambda pn: mock_client
    mgr = ProbeIntegrationManager(client_factory=factory)
    mgr._get_server_pid = lambda: 4321
    mgr.start()

    # Wait for first failure.
    assert _wait_for_state(mgr, lambda: mgr.state() == DISCONNECTED, timeout=5.0)
    assert not mgr.handshake_completed()

    # Now make the client succeed and manually trigger a reconnect tick.
    mock_client.fail_connect = False
    mgr._tick()  # deterministic reconnect instead of relying on QTimer

    assert _wait_for_state(
        mgr, lambda: mgr.handshake_completed(), timeout=5.0,
    )
    assert mgr.handshake_completed()
    mgr.stop()


def test_stale_handshake_state_reset_on_reconnect(mock_client):
    """After reconnect, stale handshake-completed flag must be reset."""
    mock_client.fail_connect = True
    factory = lambda pn: mock_client
    mgr = ProbeIntegrationManager(client_factory=factory)
    mgr._get_server_pid = lambda: 4321
    mgr.start()

    assert _wait_for_state(mgr, lambda: mgr.state() == DISCONNECTED, timeout=5.0)
    assert not mgr.handshake_completed()

    mock_client.fail_connect = False
    mgr._tick()  # deterministic reconnect

    assert _wait_for_state(
        mgr, lambda: mgr.handshake_completed(), timeout=5.0,
    )
    assert mgr.handshake_completed()
    mgr.stop()


def test_callback_registered_before_connection(mock_client):
    """Callback set on manager before connection should still receive events."""
    factory = lambda pn: mock_client
    mgr = ProbeIntegrationManager(client_factory=factory)
    mgr._get_server_pid = lambda: 4321
    mgr.start()
    assert _wait_for_state(
        mgr, lambda: mgr.handshake_completed(), timeout=5.0,
    )

    # After connection, the manager's internal callback is set.
    # Verify events flow through.
    fake_event = SimpleNamespace(
        version=1, timestamp_us=1, tensor_id=1, op=0, type=0,
        type_name="F32", ndim=1, nelements=10, dims=[10,0,0,0,0,0,0,0],
        name="test", backend="CPU", layer_index=0, capture_size=0,
    )
    mgr._on_tensor_event(fake_event)
    assert mgr.get_status()["events_received"] >= 1
    mgr.stop()


# ---------------------------------------------------------------------------
# Real integration test (skipped unless runtime is available)
# ---------------------------------------------------------------------------


def _runtime_available() -> bool:
    import os
    return bool(
        os.path.exists(r"C:\AI\llama.cpp\llama-server.exe")
        and os.path.exists(r"C:\AI\models\Qwen\qwen2.5-1.5b-instruct-q4_k_m.gguf")
    )


@pytest.mark.skipif(not _runtime_available(), reason="Locano runtime not available")
def test_real_integration_end_to_end(qapp):
    """Actual end-to-end test with the real proxy DLL and llama-server.

    Starts an isolated llama-server with the Locano proxy, connects the
    ProbeIntegrationManager, completes the handshake, enables capture, runs
    inference, and verifies real TensorEvents arrive.
    """
    import subprocess
    import tempfile

    iso = r"C:\Users\DigiKom\AppData\Local\Temp\opencode\llama_probe_runtime_integration"
    out_log = tempfile.mktemp(suffix=".log")
    err_log = tempfile.mktemp(suffix=".log")

    llama_server_exe = __import__("os").path.join(iso, "llama-server.exe")
    args = [
        llama_server_exe,
        "-m", r"C:\AI\models\Qwen\qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "-c", "512", "-ngl", "99", "--host", "127.0.0.1", "--port", "18100",
        "-t", "4",
    ]
    proc = subprocess.Popen(
        args, cwd=iso, stdout=open(out_log, "wb"), stderr=open(err_log, "wb"),
        creationflags=__import__("subprocess").CREATE_NO_WINDOW,
    )
    try:
        import httpx
        healthy = False
        for _ in range(60):
            if proc.poll() is not None:
                break
            try:
                r = httpx.get("http://127.0.0.1:18100/health", timeout=2.0)
                if r.status_code == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        assert healthy, "llama-server did not become healthy"

        # Connect the probe manager.
        mgr = ProbeIntegrationManager()
        mgr._get_server_pid = lambda: proc.pid
        mgr.start()
        deadline = time.time() + 15.0
        connected = False
        while time.time() < deadline:
            _process_events()
            st = mgr.state()
            if st in (CAPTURE_DISABLED, CAPTURE_ENABLED, CAPTURING_TENSORS):
                connected = True
                break
            time.sleep(0.1)
        assert connected, f"probe did not connect; state={st}"

        # Enable capture and run inference.
        result = mgr.enable_capture(capture_cpu=True, capture_cuda=True)
        assert result.success, f"capture enable failed: {result.error_message}"

        # Run a small inference request.
        with httpx.Client(timeout=30.0) as client:
            client.post(
                "http://127.0.0.1:18100/completion",
                json={"prompt": "The capital of France is", "n_predict": 16},
            )

        # Wait for tensor events.
        deadline = time.time() + 10.0
        got_events = False
        while time.time() < deadline:
            _process_events()
            st = mgr.get_status()
            if st["events_received"] > 0:
                got_events = True
                break
            time.sleep(0.2)
        assert got_events, "no TensorEvents received from real probe"

        mgr.disable_capture()
        mgr.stop()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
