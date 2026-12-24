"""Server process lifecycle management.

Responsibilities:
* validate runtime settings and port availability before spawning anything
* spawn the backend process hidden, stream and classify its logs
* poll the HTTP health endpoint during startup and while running
* detect early exit, unexpected termination and startup timeouts
* stop (terminate → wait → kill) and restart cleanly

All blocking work runs on helper threads; Qt signals carry results back to the
UI thread, so the interface is never blocked by process startup or health I/O.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal

from ..backends.base import BackendAdapter, BackendCapabilities, BuildResult, LogEvent, RuntimeConfig
from ..core.errors import BackendError, PortInUseError, ServerStartError

log = logging.getLogger(__name__)

MAX_LOGS = 4000

STATE_STOPPED = "stopped"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_STOPPING = "stopping"
STATE_ERROR = "error"


@dataclass
class HealthResult:
    ok: bool
    detail: str = ""
    latency_ms: float = 0.0


@dataclass
class ServerFacts:
    state: str = STATE_STOPPED
    pid: int | None = None
    started_at: float | None = None
    runtime: RuntimeConfig | None = None
    backend_id: str = "llama_cpp"
    backend_version: str = ""
    executable: str = ""
    model_name: str = ""
    model_path: str = ""
    alias: str = ""
    context_size: int | None = None
    health_ok: bool | None = None
    health_detail: str = ""
    health_checked_at: float = 0.0
    health_latency_ms: float | None = None
    server_model_id: str = ""
    server_n_ctx: int | None = None
    server_slots: int | None = None
    gpu_backend: str = ""
    gpu_device: str = ""
    gpu_layers: int | None = None
    gpu_total_layers: int | None = None
    gpu_confirmed: bool = False
    listening_url: str = ""
    exit_code: int | None = None
    last_error: str = ""
    start_warnings: tuple[str, ...] = ()
    expose_warning: bool = False

    @property
    def api_base(self) -> str:
        if self.runtime is not None:
            return self.runtime.base_url
        return ""

    @property
    def public_base(self) -> str:
        if self.runtime is not None:
            return self.runtime.public_url
        return ""

    @property
    def uptime_s(self) -> float:
        if self.state == STATE_RUNNING and self.started_at:
            return max(0.0, time.time() - self.started_at)
        return 0.0


def _default_probe_health(url: str, timeout: float = 2.0) -> HealthResult:
    """GET the llama.cpp health endpoint. Never raises."""
    import httpx

    started = time.perf_counter()
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=min(1.0, timeout))) as client:
            response = client.get(url)
        latency = (time.perf_counter() - started) * 1000.0
        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            status = str(payload.get("status", "ok")) if isinstance(payload, dict) else "ok"
            if status == "ok":
                return HealthResult(True, "ok", latency)
            # 503 while loading: {"error": {"message": "Loading model", ...}}
            message = _extract_error_text(payload) or f"status: {status}"
            return HealthResult(False, message, latency)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        message = _extract_error_text(payload) or f"HTTP {response.status_code}"
        return HealthResult(False, message, latency)
    except httpx.TimeoutException:
        return HealthResult(False, "Health check timed out", (time.perf_counter() - started) * 1000.0)
    except httpx.HTTPError as exc:
        return HealthResult(False, f"Cannot reach server ({type(exc).__name__})", (time.perf_counter() - started) * 1000.0)
    except Exception as exc:  # pragma: no cover - defensive
        return HealthResult(False, f"Health check failed: {exc}", (time.perf_counter() - started) * 1000.0)


def _default_probe_info(base_url: str, timeout: float = 3.0) -> dict[str, Any]:
    """Read /props and /v1/models for real server-side facts. Returns {} on failure."""
    import httpx

    info: dict[str, Any] = {}
    try:
        with httpx.Client(timeout=timeout) as client:
            try:
                props = client.get(base_url + "/props")
                if props.status_code == 200:
                    data = props.json()
                    if isinstance(data, dict):
                        settings = data.get("default_generation_settings") or {}
                        if isinstance(settings, dict):
                            n_ctx = settings.get("n_ctx")
                            if isinstance(n_ctx, int):
                                info["n_ctx"] = n_ctx
                        total_slots = data.get("total_slots")
                        if isinstance(total_slots, int):
                            info["total_slots"] = total_slots
                        model_path = data.get("model_path")
                        if isinstance(model_path, str) and model_path:
                            info["model_path"] = model_path
            except (httpx.HTTPError, ValueError):
                pass
            try:
                models = client.get(base_url + "/v1/models")
                if models.status_code == 200:
                    data = models.json()
                    items = data.get("data") if isinstance(data, dict) else None
                    if isinstance(items, list) and items and isinstance(items[0], dict):
                        model_id = items[0].get("id")
                        if isinstance(model_id, str):
                            info["model_id"] = model_id
            except (httpx.HTTPError, ValueError):
                pass
    except Exception:  # pragma: no cover - defensive
        return info
    return info


def _looks_like_loading_detail(detail: str) -> bool:
    """True when a failed startup health probe came from a real HTTP response
    indicating the model is still loading (not an unreachable/refused socket)."""
    text = str(detail or "").strip().lower()
    if not text:
        return False
    unreachable = (
        "cannot reach",
        "timed out",
        "connection",
        "refused",
        "no process",
        "not listening",
        "network",
    )
    if any(marker in text for marker in unreachable):
        return False
    loading_markers = ("load", "starting", "503", "not ready", "initializ", "warm")
    return any(marker in text for marker in loading_markers)


def _extract_error_text(payload: Any) -> str:
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            if isinstance(msg, str):
                return msg
        elif isinstance(err, str):
            return err
        msg = payload.get("message")
        if isinstance(msg, str):
            return msg
        status = payload.get("status")
        if isinstance(status, str) and status != "ok":
            return status
    return ""


def check_port_available(host: str, port: int) -> tuple[bool, str]:
    """Try binding the configured host/port the way llama-server would."""
    bind_host = host
    if host in ("localhost",):
        bind_host = "127.0.0.1"
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.bind((bind_host, int(port)))
        return True, ""
    except OSError as exc:
        return False, str(exc)
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _pid_using_port(host: str, port: int) -> int | None:
    """Return the PID of the process listening on ``host``:``port``, or None.

    Works on Windows (netstat/taskkill) and Unix (lsof/ss + os.kill). Never
    raises: any failure to discover the PID returns None.
    """
    bind_host = host
    if host in ("localhost",):
        bind_host = "127.0.0.1"

    # ---- Windows -----------------------------------------------------------
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["netstat", "-ano"], text=True, stderr=subprocess.DEVNULL, timeout=6.0
            )
            token = f":{port}"
            for line in out.splitlines():
                if token not in line or "LISTENING" not in line:
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        return int(parts[-1])
                    except ValueError:
                        continue
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        return None

    # ---- Unix --------------------------------------------------------------
    # Try lsof first, then ss.
    for cmd in (
        ["lsof", "-t", f"-i@{bind_host}:{port}"],
        ["ss", "-ltnp", f"sport = :{port}"],
    ):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=6.0)
        except (OSError, subprocess.SubprocessError):
            continue
        if cmd[0] == "lsof":
            for token in out.split():
                try:
                    return int(token)
                except ValueError:
                    continue
        else:  # ss output: users:(("pid=1234",...)
            for chunk in out.split():
                if chunk.startswith("pid="):
                    try:
                        return int(chunk.split("=", 1)[1].strip('"'))
                    except ValueError:
                        continue
    return None


def kill_port_process(host: str, port: int) -> tuple[bool, str, int | None]:
    """Find and terminate the process listening on ``host``:``port``.

    Returns ``(ok, message, pid)``. ``pid`` is None when no listener was found.
    The process is terminated gracefully first, then forcibly killed on Windows.
    """
    pid = _pid_using_port(host, port)
    if pid is None:
        return True, f"No process found listening on port {port}.", None

    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                check=False,
                capture_output=True,
                text=True,
                timeout=8.0,
            )
        else:
            os.kill(pid, 15)  # SIGTERM
            try:
                os.kill(pid, 0)  # still alive?
            except OSError:
                return True, f"Terminated process {pid} on port {port}.", pid
            time.sleep(0.5)
            try:
                os.kill(pid, 9)  # SIGKILL
            except OSError:
                pass
        # Re-check: port should be free now.
        ok, _ = check_port_available(host, port)
        if ok:
            return True, f"Killed process {pid} on port {port}.", pid
        return False, f"Process {pid} on port {port} could not be terminated.", pid
    except (OSError, PermissionError, subprocess.SubprocessError) as exc:
        return False, f"Could not kill process {pid}: {exc}", pid



class ServerManager(QObject):
    state_changed = Signal(str)
    facts_changed = Signal(object)
    log_added = Signal(object)
    logs_cleared = Signal()
    started = Signal(object)
    stopped = Signal()
    failed = Signal(str, str)
    health_changed = Signal(bool, float, str)

    def __init__(
        self,
        backend: BackendAdapter,
        probe_health: Callable[[str, float], HealthResult] | None = None,
        probe_info: Callable[[str, float], dict[str, Any]] | None = None,
        popen_factory: Callable[..., subprocess.Popen] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.backend = backend
        self._probe_health = probe_health or _default_probe_health
        self._probe_info = probe_info or _default_probe_info
        self._popen = popen_factory or subprocess.Popen

        self._lock = threading.RLock()
        self._facts = ServerFacts(backend_id=backend.id)
        self._logs: deque[dict[str, Any]] = deque(maxlen=MAX_LOGS)
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._reader: threading.Thread | None = None
        self._stop_requested = threading.Event()
        self._restart_target: tuple[RuntimeConfig, BackendCapabilities] | None = None
        self._last_error_lines: deque[str] = deque(maxlen=12)
        self._caps: BackendCapabilities | None = None
        self.health_interval_s = 5.0
        self._shutting_down = False

    # ---- read-only accessors -------------------------------------------------------

    @property
    def state(self) -> str:
        with self._lock:
            return self._facts.state

    @property
    def facts(self) -> ServerFacts:
        with self._lock:
            return dataclasses.replace(self._facts)

    @property
    def logs(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._logs)

    @property
    def runtime(self) -> RuntimeConfig | None:
        with self._lock:
            return self._facts.runtime

    @property
    def capabilities(self) -> BackendCapabilities | None:
        return self._caps

    def is_active(self) -> bool:
        return self.state in (STATE_STARTING, STATE_RUNNING, STATE_STOPPING)

    def log_counts(self) -> tuple[int, int]:
        with self._lock:
            warnings = sum(1 for item in self._logs if item["level"] == "warning")
            errors = sum(1 for item in self._logs if item["level"] == "error")
            return warnings, errors

    def kill_port_process(
        self, host: str | None = None, port: int | None = None
    ) -> tuple[bool, str, int | None]:
        """Terminate whatever process is listening on ``host``:``port``.

        Defaults to the configured runtime host/port. Returns ``(ok, message, pid)``.
        """
        if host is None or port is None:
            runtime = self._facts.runtime
            if runtime is not None:
                host = host or runtime.host
                port = port or runtime.port
        if host is None or port is None:
            return False, "No port configured to kill.", None
        return kill_port_process(host, int(port))


    def build_command(
        self, runtime: RuntimeConfig, caps: BackendCapabilities
    ) -> tuple[list[str], BuildResult]:
        caps = self._require_caps(caps, runtime)
        result = self.backend.build_server_args(runtime, caps)
        cmd = [caps.executable] + result.args
        return cmd, result

    def _require_caps(self, caps: BackendCapabilities | None, runtime: RuntimeConfig) -> BackendCapabilities:
        if caps is None or not caps.ok:
            raise BackendError("The inference backend has not been validated. Configure it in Settings → Inference.")
        if not Path_exists(caps.executable):
            raise BackendError(f"llama-server executable not found: {caps.executable}")
        return caps

    # ---- start ---------------------------------------------------------------------

    def start(
        self,
        runtime: RuntimeConfig,
        caps: BackendCapabilities,
        restart_of: tuple[RuntimeConfig, BackendCapabilities] | None = None,
    ) -> None:
        """Validate synchronously, then start on a worker thread.

        Raises ``BackendError`` (including ``PortInUseError``) when validation
        fails so the caller can display the problem immediately.
        """
        with self._lock:
            if self._shutting_down:
                raise ServerStartError("The application is shutting down.")
            if self._facts.state in (STATE_STARTING, STATE_RUNNING, STATE_STOPPING):
                raise ServerStartError(
                    "The inference server is already running. Stop it before starting another model."
                )
        caps = self._require_caps(caps, runtime)
        cmd, build = self.build_command(runtime, caps)
        if runtime.startup_timeout_s < 5:
            raise BackendError("Startup timeout must be at least 5 seconds.")
        ok, reason = check_port_available(runtime.host, runtime.port)
        if not ok:
            raise PortInUseError(
                f"Port {runtime.port} on {runtime.host} is already in use. "
                f"Stop the process using it or choose another port in Settings → Inference. ({reason})"
            )
        with self._lock:
            self._stop_requested.clear()
            self._restart_target = None
            self._last_error_lines.clear()
            self._caps = caps
            self._logs.clear()
            self._facts = ServerFacts(
                state=STATE_STARTING,
                backend_id=self.backend.id,
                backend_version=caps.version,
                executable=caps.executable,
                runtime=runtime,
                model_name=runtime.model_name,
                model_path=runtime.model_path,
                alias=runtime.model_name,
                context_size=runtime.context_size,
                start_warnings=tuple(build.warnings),
                expose_warning=runtime.binds_beyond_loopback,
            )
            self.logs_cleared.emit()
            facts_snapshot = dataclasses.replace(self._facts)
        self.state_changed.emit(STATE_STARTING)
        self.facts_changed.emit(facts_snapshot)
        log.info("Starting %s with model %s on %s:%s", caps.executable, runtime.model_path, runtime.host, runtime.port)
        for warning in build.warnings:
            self._append_log("warning", "warning", f"Configuration warning: {warning}")
        if runtime.binds_beyond_loopback:
            self._append_log(
                "warning",
                "warning",
                f"Binding to {runtime.host} exposes the API beyond this computer. Anyone who can reach this "
                "address can use the loaded model and read its responses.",
            )
        self._append_log("info", "command", "$ " + subprocess.list2cmdline(cmd))

        self._thread = threading.Thread(
            target=self._lifecycle,
            args=(cmd, runtime, caps),
            name="llama-server-lifecycle",
            daemon=True,
        )
        self._thread.start()

    def _popen_process(self, cmd: list[str], cwd: str, env: dict[str, str]) -> subprocess.Popen:
        kwargs: dict[str, Any] = dict(
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=cwd,
            env=env,
        )
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        return self._popen(cmd, **kwargs)

    def _lifecycle(self, cmd: list[str], runtime: RuntimeConfig, caps: BackendCapabilities) -> None:
        proc: subprocess.Popen | None = None
        try:
            env = os.environ.copy()
            exe_dir = str(os.path.dirname(caps.executable))
            env["PATH"] = exe_dir + os.pathsep + env.get("PATH", "")
            proc = self._popen_process(cmd, exe_dir, env)
            with self._lock:
                self._proc = proc
                self._facts.pid = proc.pid
                self._facts.started_at = time.time()
                snapshot = dataclasses.replace(self._facts)
            self.facts_changed.emit(snapshot)

            self._reader = threading.Thread(
                target=self._read_output, args=(proc,), name="llama-server-log-reader", daemon=True
            )
            self._reader.start()

            health_url = runtime.base_url + self.backend.health_path
            deadline = time.monotonic() + runtime.startup_timeout_s
            healthy = False
            last_detail = "Waiting for the server to start…"
            last_loading_detail = ""
            while time.monotonic() < deadline:
                if self._stop_requested.is_set():
                    self._terminate_process(proc)
                    self._finish_stopped(requested=True)
                    return
                rc = proc.poll()
                if rc is not None:
                    self._finish_startup_failure(
                        f"llama-server exited during startup (exit code {rc}).", proc
                    )
                    return
                result = self._probe_health(health_url, 1.0)
                if result.ok:
                    healthy = True
                    break
                last_detail = result.detail or last_detail
                if (
                    _looks_like_loading_detail(result.detail)
                    and result.detail != last_loading_detail
                ):
                    # Real HTTP response (e.g. 503 "Loading model"): surface it so
                    # the runtime layer can show LOADING without fake timers.
                    last_loading_detail = result.detail
                    self.health_changed.emit(False, result.latency_ms, result.detail)
                self._stop_requested.wait(0.3)

            if not healthy:
                self._terminate_process(proc)
                self._finish_startup_failure(
                    f"The server did not become healthy within {runtime.startup_timeout_s} seconds. "
                    f"Last status: {last_detail}",
                    proc,
                )
                return

            info = self._probe_info(runtime.base_url, 3.0)
            elapsed = 0.0
            with self._lock:
                self._facts.health_ok = True
                self._facts.health_detail = "ok"
                self._facts.health_checked_at = time.time()
                self._facts.server_model_id = str(info.get("model_id", "") or "")
                if isinstance(info.get("n_ctx"), int):
                    self._facts.server_n_ctx = int(info["n_ctx"])
                if isinstance(info.get("total_slots"), int):
                    self._facts.server_slots = int(info["total_slots"])
                self._facts.state = STATE_RUNNING
                snapshot = dataclasses.replace(self._facts)
            # If the user asked to stop while probing info, honor it.
            if self._stop_requested.is_set():
                self._terminate_process(proc)
                self._finish_stopped(requested=True)
                return
            log.info("llama-server is healthy (pid=%s)", proc.pid)
            self.state_changed.emit(STATE_RUNNING)
            self.facts_changed.emit(snapshot)
            self.started.emit(snapshot)
            self.health_changed.emit(True, snapshot.health_latency_ms or 0.0, "ok")

            # ---- running monitor loop ------------------------------------------------
            next_health = time.monotonic() + self.health_interval_s
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if self._stop_requested.is_set():
                    self._terminate_process(proc)
                    self._finish_stopped(requested=True)
                    return
                now = time.monotonic()
                if now >= next_health:
                    next_health = now + self.health_interval_s
                    result = self._probe_health(health_url, 2.0)
                    with self._lock:
                        self._facts.health_ok = result.ok
                        self._facts.health_detail = result.detail
                        self._facts.health_checked_at = time.time()
                        self._facts.health_latency_ms = result.latency_ms
                        snap = dataclasses.replace(self._facts)
                    self.health_changed.emit(result.ok, result.latency_ms, result.detail)
                    self.facts_changed.emit(snap)
                self._stop_requested.wait(0.2)

            rc = proc.wait()
            with self._lock:
                requested = self._stop_requested.is_set()
                if not requested:
                    self._facts.state = STATE_ERROR
                    self._facts.exit_code = rc
                    self._facts.health_ok = False
                    self._facts.health_detail = "Process exited"
                    self._facts.pid = None
                    detail = self._crash_detail(rc)
                    self._facts.last_error = detail
                    snapshot = dataclasses.replace(self._facts)
            if requested:
                self._finish_stopped(requested=True)
            else:
                log.error("llama-server exited unexpectedly (code %s)", rc)
                self._append_log("error", "error", f"llama-server exited unexpectedly with exit code {rc}.")
                self.state_changed.emit(STATE_ERROR)
                self.facts_changed.emit(snapshot)
                self.failed.emit(
                    f"llama-server stopped unexpectedly (exit code {rc}).", detail
                )
        except FileNotFoundError as exc:
            self._finish_startup_failure(f"Could not start llama-server: {exc}", proc)
        except PermissionError as exc:
            self._finish_startup_failure(f"Permission denied starting llama-server: {exc}", proc)
        except OSError as exc:
            self._finish_startup_failure(f"Could not start llama-server: {exc}", proc)
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("Unexpected lifecycle error")
            self._finish_startup_failure(f"Unexpected server error: {exc}", proc)

    def _crash_detail(self, rc: int | None) -> str:
        lines = list(self._last_error_lines)[-4:]
        base = f"Exit code {rc}." if rc is not None else "Process exited."
        if lines:
            return base + " Last messages from llama-server:\n" + "\n".join(lines)
        return base + " No error output was captured; see the server log for details."

    def _finish_startup_failure(self, message: str, proc: subprocess.Popen | None) -> None:
        if proc is not None and proc.poll() is None:
            self._terminate_process(proc)
        with self._lock:
            if self._stop_requested.is_set():
                requested_stop = True
            else:
                requested_stop = False
                self._facts.state = STATE_ERROR
                self._facts.pid = None
                self._facts.health_ok = False
                self._facts.last_error = message
                self._facts.exit_code = proc.poll() if proc is not None else None
                snapshot = dataclasses.replace(self._facts)
        if requested_stop:
            self._finish_stopped(requested=True)
            return
        detail = self._crash_detail(self._facts.exit_code)
        self._append_log("error", "error", message)
        if detail:
            for line in detail.splitlines()[1:]:
                if line.strip():
                    self._append_log("error", "error", line)
        log.error("Server startup failed: %s | %s", message, detail)
        self.state_changed.emit(STATE_ERROR)
        self.facts_changed.emit(snapshot)
        self.failed.emit(message, detail)

    def _finish_stopped(self, requested: bool) -> None:
        restart_target: tuple[RuntimeConfig, BackendCapabilities] | None = None
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                self._terminate_process(proc)
            self._proc = None
            self._facts.state = STATE_STOPPED
            self._facts.pid = None
            self._facts.started_at = None
            self._facts.health_ok = None
            self._facts.health_detail = ""
            self._facts.gpu_confirmed = False
            self._facts.gpu_layers = None
            self._facts.gpu_total_layers = None
            self._facts.listening_url = ""
            self._facts.server_model_id = ""
            self._facts.server_slots = None
            self._last_error_lines.clear()
            snapshot = dataclasses.replace(self._facts)
            if requested and self._restart_target is not None:
                restart_target = self._restart_target
                self._restart_target = None
        self._append_log("info", "info", "llama-server stopped.")
        self.state_changed.emit(STATE_STOPPED)
        self.facts_changed.emit(snapshot)
        self.stopped.emit()
        if restart_target is not None:
            runtime, caps = restart_target
            try:
                self.start(runtime, caps)
            except BackendError as exc:
                self._set_error_state(str(exc))

    def _set_error_state(self, message: str) -> None:
        with self._lock:
            self._facts.state = STATE_ERROR
            self._facts.last_error = message
            snapshot = dataclasses.replace(self._facts)
        self._append_log("error", "error", message)
        self.state_changed.emit(STATE_ERROR)
        self.facts_changed.emit(snapshot)
        self.failed.emit(message, "")

    # ---- output handling -------------------------------------------------------------

    def _read_output(self, proc: subprocess.Popen) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for raw_line in stream:
                line = raw_line.rstrip("\r\n")
                if line:
                    self._handle_line(line)
        except (OSError, ValueError) as exc:
            log.debug("Log reader ended: %s", exc)
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _handle_line(self, line: str) -> None:
        event = self.backend.parse_log_line(line) or LogEvent("info", line)
        facts_update: dict[str, Any] | None = None
        level = "info"
        if event.kind == "error":
            level = "error"
            self._last_error_lines.append(event.message[:400])
        elif event.kind == "warning":
            level = "warning"
        elif event.kind == "gpu":
            with self._lock:
                if event.data.get("backend"):
                    self._facts.gpu_backend = str(event.data["backend"])
                if event.data.get("device"):
                    self._facts.gpu_device = str(event.data["device"])[:120]
                facts_update = dataclasses.replace(self._facts)
        elif event.kind == "gpu_offload":
            with self._lock:
                self._facts.gpu_layers = int(event.data.get("layers", 0))
                self._facts.gpu_total_layers = int(event.data.get("total", 0))
                self._facts.gpu_confirmed = bool(event.data.get("gpu")) and int(event.data.get("layers", 0)) > 0
                facts_update = dataclasses.replace(self._facts)
        elif event.kind == "listening":
            with self._lock:
                self._facts.listening_url = str(event.data.get("url", ""))
                facts_update = dataclasses.replace(self._facts)
        self._append_log(level, event.kind, line)
        if facts_update is not None:
            self.facts_changed.emit(facts_update)

    def _append_log(self, level: str, kind: str, text: str) -> None:
        entry = {"ts": time.time(), "level": level, "kind": kind, "text": text}
        with self._lock:
            self._logs.append(entry)
        self.log_added.emit(entry)

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()
        self.logs_cleared.emit()

    # ---- stop / restart / shutdown -----------------------------------------------------

    def _terminate_process(self, proc: subprocess.Popen, grace_s: float = 4.0) -> None:
        """Terminate then kill a process and its descendants. Safe to call repeatedly."""
        if proc.poll() is not None:
            return
        pid = int(getattr(proc, "pid", 0) or 0)
        children: list[Any] = []
        parent_proc: Any | None = None
        if pid > 1:
            try:
                import psutil  # type: ignore

                parent_proc = psutil.Process(pid)
                children = list(parent_proc.children(recursive=True))
            except Exception:
                parent_proc = None
                children = []
        # Ask children to exit first so graceful shutdown also cleans up wrappers.
        for child in children:
            try:
                child.terminate()
            except Exception:
                pass
        try:
            if os.name == "nt":
                proc.terminate()
            else:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass
        if proc.poll() is not None:
            survivors = []
            for child in children:
                try:
                    if child.is_running():
                        survivors.append(child)
                except Exception:
                    pass
            for child in survivors:
                try:
                    child.kill()
                except Exception:
                    pass
            return
        self._append_log("warning", "warning", "llama-server did not exit in time; forcing shutdown.")
        for child in children:
            try:
                child.kill()
            except Exception:
                pass
        try:
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
            else:
                if parent_proc is not None and pid > 1:
                    try:
                        subprocess.run(
                            ["taskkill", "/PID", str(pid), "/T", "/F"],
                            check=False,
                            capture_output=True,
                            text=True,
                            timeout=8.0,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                    except (OSError, subprocess.SubprocessError):
                        pass
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass

    def stop(self) -> None:
        """Request a graceful stop. Completion arrives via ``stopped``/state signals."""
        with self._lock:
            if self._facts.state in (STATE_STOPPED, STATE_ERROR) and self._proc is None:
                if self._facts.state == STATE_ERROR:
                    self._facts.state = STATE_STOPPED
                    snapshot = dataclasses.replace(self._facts)
                    self.state_changed.emit(STATE_STOPPED)
                    self.facts_changed.emit(snapshot)
                    self.stopped.emit()
                return
            if self._facts.state == STATE_STOPPING:
                return
            self._facts.state = STATE_STOPPING
            snapshot = dataclasses.replace(self._facts)
            thread = self._thread
        self.state_changed.emit(STATE_STOPPING)
        self.facts_changed.emit(snapshot)
        self._stop_requested.set()
        # If the lifecycle thread died unexpectedly, make sure the process is still reaped.
        if thread is not None and not thread.is_alive():
            proc = self._proc
            if proc is not None:
                threading.Thread(target=self._reap_orphan, args=(proc,), daemon=True).start()
            else:
                self._finish_stopped(requested=True)

    def _reap_orphan(self, proc: subprocess.Popen) -> None:
        self._terminate_process(proc)
        self._finish_stopped(requested=True)

    def force_stop(self) -> None:
        """Force-stop the managed process tree immediately (non-blocking).

        Completion still arrives through ``state_changed(STOPPED)`` so the
        orchestrator and UI follow the normal stop path.
        """
        with self._lock:
            if self._facts.state == STATE_STOPPED and self._proc is None:
                return
            if self._facts.state == STATE_ERROR and self._proc is None:
                self._facts.state = STATE_STOPPED
                snapshot = dataclasses.replace(self._facts)
                thread = None
                proc = None
            else:
                self._facts.state = STATE_STOPPING
                snapshot = dataclasses.replace(self._facts)
                thread = self._thread
                proc = self._proc
        self._stop_requested.set()
        if proc is not None and proc.poll() is not None:
            # Process handle already finished; let the lifecycle thread (or the
            # fallback below) finalize cleaning up facts and signals.
            pass
        if snapshot is not None:
            self.state_changed.emit(STATE_STOPPING)
            self.facts_changed.emit(snapshot)
        elif thread is None and proc is None:
            self._finish_stopped(requested=True)
            return
        if thread is not None and thread.is_alive():
            def worker() -> None:
                if proc is not None:
                    try:
                        self._terminate_process(proc, grace_s=0.15)
                    except Exception:  # pragma: no cover - defensive
                        pass
            threading.Thread(target=worker, name="llama-server-force-stop", daemon=True).start()
            return
        if proc is not None:
            try:
                self._terminate_process(proc, grace_s=0.15)
            except Exception:  # pragma: no cover - defensive
                pass
        self._finish_stopped(requested=True)

    def stop_sync(self, timeout: float = 8.0) -> None:
        """Blocking stop used during application shutdown."""
        self.stop()
        deadline = time.monotonic() + timeout
        thread = self._thread
        if thread is not None:
            thread.join(max(0.1, deadline - time.monotonic()))
        proc = self._proc
        if proc is not None and proc.poll() is None:
            self._terminate_process(proc, grace_s=2.0)
        with self._lock:
            self._proc = None
            if self._facts.state != STATE_STOPPED:
                self._facts.state = STATE_STOPPED
                self._facts.pid = None
                self._facts.started_at = None
                snapshot = dataclasses.replace(self._facts)
            else:
                snapshot = None
        if snapshot is not None:
            self.state_changed.emit(STATE_STOPPED)
            self.facts_changed.emit(snapshot)
            self.stopped.emit()

    def restart(self, runtime: RuntimeConfig | None = None, caps: BackendCapabilities | None = None) -> None:
        runtime = runtime or self.runtime
        caps = caps or self._caps
        if runtime is None or caps is None:
            raise BackendError("There is no model loaded to restart. Load a model first.")
        with self._lock:
            if self._facts.state in (STATE_STARTING, STATE_RUNNING):
                self._restart_target = (runtime, caps)
                self._stop_requested.set()
                if self._facts.state == STATE_RUNNING:
                    self._facts.state = STATE_STOPPING
                    self.state_changed.emit(STATE_STOPPING)
                    self.facts_changed.emit(dataclasses.replace(self._facts))
                return
            if self._facts.state == STATE_STOPPING:
                self._restart_target = (runtime, caps)
                return
        self.start(runtime, caps)

    def check_health(self, callback: Callable[[HealthResult], None] | None = None) -> None:
        """Run an immediate health check on a helper thread."""
        with self._lock:
            runtime = self._facts.runtime
            active = self._facts.state == STATE_RUNNING
        if runtime is None or not active:
            result = HealthResult(False, "Server is not running")
            if callback:
                callback(result)
            return

        def worker() -> None:
            result = self._probe_health(runtime.base_url + self.backend.health_path, 2.5)
            with self._lock:
                self._facts.health_ok = result.ok
                self._facts.health_detail = result.detail
                self._facts.health_checked_at = time.time()
                self._facts.health_latency_ms = result.latency_ms
                snap = dataclasses.replace(self._facts)
            self.health_changed.emit(result.ok, result.latency_ms, result.detail)
            self.facts_changed.emit(snap)
            if callback:
                callback(result)

        threading.Thread(target=worker, name="health-check", daemon=True).start()

    def shutdown(self, timeout: float = 8.0) -> None:
        with self._lock:
            self._shutting_down = True
            self._restart_target = None
        self.stop_sync(timeout=timeout)


def Path_exists(path: str) -> bool:
    return bool(path) and os.path.isfile(path)
