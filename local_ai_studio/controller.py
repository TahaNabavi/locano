"""Application context: owns services, persisted state and cross-page signals.

Every page receives this single object. Services run blocking work on helper
threads; results come back through Qt signals so the UI thread never waits on
disk scans, process startup, network calls or downloads.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Signal

from .backends.base import BackendCapabilities, RuntimeConfig
from .backends.llama_cpp import (
    LlamaCppBackend,
    load_cached_capabilities,
    save_cached_capabilities,
)
from .config.models import AppSettings
from .config.store import SettingsStore
from .core.errors import BackendError, BackendNotConfiguredError
from .core.logging_setup import set_log_level
from .data.database import Database
from .data.repositories import (
    ConversationRepo,
    DownloadRepo,
    MetricsRepo,
    ModelFileRepo,
    PresetRepo,
    UsageRepo,
)
from .data.secrets import SecretStore
from .inference.client import InferenceClient
from .neural.architecture_service import ArchitectureService
from .neural.events import InferenceEventHub
from .probe.manager import (
    CAPTURE_DISABLED,
    CAPTURING_TENSORS,
    CAPTURE_ENABLED,
    CONNECTING,
    DISCONNECTED,
    HANDSHAKE_COMPLETED,
    HANDSHAKE_WAITING,
    PIPE_CONNECTED,
    PROBE_READY,
    ProbeIntegrationManager,
)
from .services.downloads import DownloadManager
from .services.huggingface import HuggingFaceClient
from .services.models import LibrarySnapshot, ModelEntry, ModelLibraryService
from .services.server import (
    STATE_ERROR,
    STATE_RUNNING,
    STATE_STOPPED,
    ServerFacts,
    ServerManager,
)
from .services.system import SystemMonitor
from .services.gpu_providers import NvidiaGpuProvider
from .services.resource_monitor import ResourceMonitorService
from .runtime import PRIMARY_INSTANCE_ID, InstanceSpec, InstanceStatus, RuntimeOrchestrator
from .runtime.budgets import MonitoringSettings
from .runtime.persistence import ResourceRepository
from .workers import TaskRunner

log = logging.getLogger(__name__)

HF_TOKEN_KEY = "hf_token"


def _friendly_validation_error(exc: Exception) -> str:
    """Turn a Pydantic ValidationError into a short sentence for the UI."""
    errors = getattr(exc, "errors", None)
    if callable(errors):
        try:
            items = errors()
            if items:
                first = items[0]
                loc = ".".join(str(part) for part in first.get("loc", []) if part not in ("inference",))
                msg = str(first.get("msg", "Invalid value"))
                return f"{loc.replace('_', ' ').capitalize()}: {msg}" if loc else msg
        except Exception:
            pass
    return str(exc) or "The value is not valid."


class AppContext(QObject):
    settings_changed = Signal(object)
    theme_changed = Signal()
    backend_checking_changed = Signal(bool)
    backend_status_changed = Signal(object)  # BackendCapabilities

    library_scan_started = Signal()
    library_scan_progress = Signal(str)
    library_scan_finished = Signal()
    library_scan_failed = Signal(str)
    library_changed = Signal(object)  # LibrarySnapshot

    server_state_changed = Signal(str)
    model_loaded = Signal(object)  # ModelEntry
    model_unloaded = Signal()
    toast_requested = Signal(str, str)
    navigate_requested = Signal(str, object)
    new_chat_requested = Signal()
    open_conversation_requested = Signal(str)

    conversations_changed = Signal()
    presets_changed = Signal()
    downloads_changed = Signal()
    metrics_changed = Signal()

    # ---- Locano Probe signals ------------------------------------------------
    probe_state_changed = Signal(str)        # new probe state string
    probe_log_message = Signal(object)       # structured log dict
    probe_diagnostics_received = Signal(object)
    probe_capture_status_received = Signal(object)
    probe_counters_updated = Signal(object)
    # (requested_enabled, ok, message) after an async capture toggle completes.
    probe_capture_finished = Signal(bool, bool, str)
    probe_tensor_event_received = Signal(object)
    probe_error = Signal(str, str)           # (component, message)
    probe_disconnected = Signal(str)         # reason

    def __init__(self, store: SettingsStore, db: Database, secrets: SecretStore, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.store = store
        self.settings: AppSettings = store.settings
        self.db = db
        self.secrets = secrets

        # repositories
        self.conversations = ConversationRepo(db)
        self.presets_repo = PresetRepo(db)
        self.usage = UsageRepo(db)
        self.model_files = ModelFileRepo(db)
        self.download_repo = DownloadRepo(db)
        self.metrics = MetricsRepo(db)

        # services
        self.backend = LlamaCppBackend()
        self.capabilities: BackendCapabilities | None = None
        self.backend_path: str = ""
        self.backend_checking = False
        self.library = ModelLibraryService(self.model_files, self.usage)
        self.snapshot = LibrarySnapshot()
        self._scanning = False
        self._scan_again = False
        self._probe_seq = 0
        self._probe_capture_lock = threading.Lock()
        self._probe_capture_busy = False

        self.server = ServerManager(self.backend, parent=self)
        # Central multi-model orchestrator; the legacy single-server manager is
        # bound as the stable "primary" instance so existing pages keep working.
        self.runtime = RuntimeOrchestrator(
            db,
            self.backend,
            primary_server=self.server,
            caps_provider=self._runtime_caps,
            parent=self,
        )
        self.downloads = DownloadManager(
            self.download_repo, token_provider=self._hf_token, parent=self
        )
        self.hf = HuggingFaceClient(token_provider=self._hf_token)

        self.loaded_entry: ModelEntry | None = None
        self.last_loaded_entry: ModelEntry | None = None
        self.pending_load: ModelEntry | None = None
        self._pending_switch: ModelEntry | None = None

        perf = self.settings.performance
        self.monitor = SystemMonitor(
            interval_s=perf.refresh_interval_s,
            retention_s=float(perf.retention_minutes) * 60.0,
            monitor_gpu=perf.monitor_gpu,
            parent=self,
        )
        self.monitor.set_pid_provider(self._server_pid)
        # Category 02: per-instance resource attribution, budgets, alerts and
        # bounded history attach to the existing SystemMonitor sampling loop.
        self.resource_repo = ResourceRepository(db)
        self.resource_monitor = ResourceMonitorService(
            db,
            self.monitor,
            instance_provider=self._runtime_instances_for_monitor,
            budgets_provider=self._runtime_budgets_for_monitor,
            activity_provider=self._tracker_activity,
            parent=self,
        )
        try:
            if not self.resource_repo.has_setting(ResourceRepository.KEY_MONITORING):
                seeded = MonitoringSettings(
                    interval_s=float(perf.refresh_interval_s),
                    history_retention_s=float(perf.retention_minutes) * 60.0,
                    sample_gpu=bool(perf.monitor_gpu),
                )
                self.resource_monitor.update_settings(monitoring=seeded, persist=False)
            else:
                stored = self.resource_monitor.settings
                self.monitor.set_interval(stored.interval_s)
                self.monitor.set_retention(stored.history_retention_s)
        except Exception as exc:
            log.debug("Could not initialise resource monitoring settings: %s", exc)
        self.runtime.attach_resource_monitor(self.resource_monitor)
        self.runtime.set_activity_provider(self._tracker_activity)
        self.monitor.tracker.set_instance_resolver(self._resolve_tracker_instance)
        self.monitor.tracker.set_activity_handler(self._on_inference_activity)
        self.tasks = TaskRunner(self)

        # Neural Studio event hub: central bus for inference lifecycle events.
        # Pages subscribe here; runners feed it via their observer hook.
        self.neural_hub = InferenceEventHub(parent=self)
        # Cached GGUF architecture loader (independent of llama-server state).
        self.architecture_service = ArchitectureService()

        # ---- Locano Probe integration ---------------------------------------
        self.probe = ProbeIntegrationManager(parent=self)
        # Forward probe signals to the app context so pages can subscribe.
        self.probe.state_changed.connect(self.probe_state_changed.emit)
        self.probe.log_message.connect(self.probe_log_message.emit)
        self.probe.diagnostics_received.connect(self.probe_diagnostics_received.emit)
        self.probe.capture_status_received.connect(self.probe_capture_status_received.emit)
        self.probe.counters_updated.connect(self.probe_counters_updated.emit)
        self.probe.tensor_event_received.connect(self.probe_tensor_event_received.emit)
        self.probe.error.connect(self.probe_error.emit)
        self.probe.disconnected.connect(self.probe_disconnected.emit)

        # Track the llama-server process so the probe can connect/disconnect.
        self.probe.set_server_lifecycle(
            get_pid=self._server_pid,
        )

        # Wire server lifecycle to probe connection management.
        self.server.state_changed.connect(self._on_probe_server_state_changed)

        # current metrics session (persisted to SQLite as it runs)
        self.metric_session_id = "ms_" + time.strftime("%Y%m%d-%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self._session_started_at = time.time()
        self._sample_buffer: list[dict[str, Any]] = []
        self._metrics_lock = __import__("threading").RLock()
        try:
            self.metrics.start_session(self.metric_session_id, self._session_started_at)
            self.metrics.prune(keep=10)
        except Exception as exc:
            log.warning("Could not start metrics session: %s", exc)

        self._shutting_down = False
        self._shutdown_done = False

        # signal wiring
        self.server.state_changed.connect(self.server_state_changed.emit)
        self.server.started.connect(self._on_server_started)
        self.server.failed.connect(self._on_server_failed)
        self.server.stopped.connect(self._on_server_stopped)
        self.downloads.completed.connect(self._on_download_completed)
        self.monitor.sample_ready.connect(self._on_sample)
        self.monitor.gpu_info_ready.connect(self._on_gpu_info)

    def _runtime_caps(self, executable: str = "") -> BackendCapabilities | None:
        """Capability provider for the runtime orchestrator."""
        caps = self.capabilities
        if caps is None or not caps.ok:
            return caps
        target = str(executable or "").strip().strip('"')
        if target and os.path.normcase(os.path.abspath(target)) != os.path.normcase(
            os.path.abspath(caps.executable)
        ):
            return None
        return caps

    # ------------------------------------------------------------------ tokens / helpers

    def _hf_token(self) -> str | None:
        try:
            return self.secrets.get_secret(HF_TOKEN_KEY)
        except Exception:
            return None

    def has_hf_token(self) -> bool:
        return bool(self._hf_token())

    def set_hf_token(self, token: str) -> None:
        clean = token.strip()
        if not clean:
            raise ValueError("Token cannot be empty.")
        if len(clean) > 512 or any(ch.isspace() for ch in clean):
            raise ValueError("That does not look like a Hugging Face access token.")
        self.secrets.set_secret(HF_TOKEN_KEY, clean)

    def clear_hf_token(self) -> None:
        self.secrets.delete_secret(HF_TOKEN_KEY)

    def _server_pid(self) -> int | None:
        facts = self.server.facts
        if facts.state in ("starting", "running") and facts.pid:
            return int(facts.pid)
        return None

    # ------------------------------------------------------------------ resource monitoring hooks

    def _runtime_instances_for_monitor(self) -> list[Any]:
        try:
            return self.runtime.instances()
        except Exception:
            return []

    def _runtime_budgets_for_monitor(self) -> list[Any]:
        try:
            return self.runtime.budgets()
        except Exception:
            return []

    def _tracker_activity(self) -> dict[str, Any]:
        try:
            snapshot = self.monitor.tracker.snapshot()
        except Exception:
            return {"active": 0, "by_instance": {}, "unattributed": 0}
        return {
            "active": int(snapshot.get("active", 0) or 0),
            "by_instance": dict(snapshot.get("by_instance") or {}),
            "unattributed": int(snapshot.get("unattributed", 0) or 0),
        }

    def _resolve_tracker_instance(self, kind: str, model: str) -> str:
        """Best-effort mapping from an inference request to a live instance."""
        try:
            records = self.runtime.instances()
        except Exception:
            records = []
        live = [
            r
            for r in records
            if r.status_enum
            in (
                InstanceStatus.STARTING,
                InstanceStatus.LOADING,
                InstanceStatus.READY,
                InstanceStatus.RUNNING,
                InstanceStatus.IDLE,
            )
        ]
        needle = str(model or "").strip()
        if needle:
            for record in live:
                candidates = {
                    record.spec.model_name,
                    record.spec.model_id,
                    record.spec.model_path,
                    Path(record.spec.model_path).stem if record.spec.model_path else "",
                    record.server_model_id,
                }
                if needle in {str(c) for c in candidates if c}:
                    return record.instance_id
            lowered = needle.lower()
            for record in live:
                names = {
                    str(record.spec.model_name or "").lower(),
                    str(record.spec.model_id or "").lower(),
                    Path(record.spec.model_path).stem.lower() if record.spec.model_path else "",
                }
                if lowered in names:
                    return record.instance_id
        primary = self.runtime.primary_instance()
        if primary is not None and primary.status_enum in (
            InstanceStatus.STARTING,
            InstanceStatus.LOADING,
            InstanceStatus.READY,
            InstanceStatus.RUNNING,
            InstanceStatus.IDLE,
        ):
            return PRIMARY_INSTANCE_ID
        if len(live) == 1:
            return live[0].instance_id
        return ""

    def _on_inference_activity(self, event: str, instance_id: str, model: str) -> None:
        iid = str(instance_id or "")
        if not iid and model:
            try:
                iid = self._resolve_tracker_instance("", model)
            except Exception:
                iid = ""
        if not iid:
            return
        try:
            self.runtime.note_activity(iid)
        except Exception:
            pass

    def palette(self):
        from .ui.theme import get_palette

        appearance = self.settings.general.appearance
        return get_palette(appearance.theme, appearance.accent)

    # ------------------------------------------------------------------ backend

    def resolve_backend_path(self) -> str:
        configured = (self.settings.inference.server_executable or "").strip()
        if configured:
            return configured
        try:
            return self.backend.discover_executable() or ""
        except Exception:
            return ""

    def describe_backend(self) -> str:
        caps = self.capabilities
        if caps is None:
            return "llama.cpp · not validated"
        if not caps.ok:
            return "llama.cpp · backend unavailable"
        return f"llama.cpp · {caps.version or 'version unknown'}"

    def _set_caps(self, caps: BackendCapabilities) -> None:
        self.backend_checking = False
        self.capabilities = caps
        self.backend_path = caps.executable
        self.backend_checking_changed.emit(False)
        self.backend_status_changed.emit(caps)

    def probe_backend(
        self,
        path: str | None = None,
        *,
        force: bool = False,
        on_done: Callable[[BackendCapabilities], None] | None = None,
    ) -> None:
        target = (path if path is not None else self.resolve_backend_path()).strip().strip('"')
        self._probe_seq += 1
        seq = self._probe_seq
        if not target:
            caps = BackendCapabilities(
                backend_id=self.backend.id,
                executable="",
                ok=False,
                error="No llama-server executable found. Open Settings → Inference to locate llama-server.exe "
                "(installed with llama.cpp).",
            )
            self._set_caps(caps)
            if on_done:
                on_done(caps)
            return
        if not force:
            cached = load_cached_capabilities(target)
            if cached is not None and cached.ok:
                self._set_caps(cached)
                if on_done:
                    on_done(cached)
                return
        ok, message = self.backend.validate_executable(target)
        if not ok:
            caps = BackendCapabilities(
                backend_id=self.backend.id, executable=target, ok=False, error=message
            )
            self._set_caps(caps)
            if on_done:
                on_done(caps)
            return

        self.backend_checking = True
        self.backend_checking_changed.emit(True)

        def work() -> BackendCapabilities:
            return self.backend.probe(target)

        def success(caps: BackendCapabilities) -> None:
            if seq != self._probe_seq:
                return
            if caps.ok:
                save_cached_capabilities(caps)
            self._set_caps(caps)
            if on_done:
                on_done(caps)

        def failure(message: str, detail: str) -> None:
            if seq != self._probe_seq:
                return
            caps = BackendCapabilities(
                backend_id=self.backend.id, executable=target, ok=False,
                error=f"Could not validate llama-server: {message}",
            )
            self._set_caps(caps)
            if on_done:
                on_done(caps)

        self.tasks.run(work, on_success=success, on_error=failure)

    def backend_ready(self) -> bool:
        return bool(self.capabilities and self.capabilities.ok)

    # ------------------------------------------------------------------ library

    def scan_library(self) -> None:
        if self._shutting_down:
            return
        if self._scanning:
            self._scan_again = True
            return
        directories = list(self.settings.models.directories)
        self._scanning = True
        self.library_scan_started.emit()

        def progress(message: str) -> None:
            self.library_scan_progress.emit(message)

        def work() -> LibrarySnapshot:
            return self.library.scan(directories, progress)

        def success(snapshot: LibrarySnapshot) -> None:
            self._scanning = False
            self.snapshot = snapshot
            self.library_changed.emit(snapshot)
            self.library_scan_finished.emit()
            if self._scan_again and not self._shutting_down:
                self._scan_again = False
                self.scan_library()

        def failure(message: str, detail: str) -> None:
            self._scanning = False
            log.error("Library scan failed: %s | %s", message, detail)
            self.library_scan_failed.emit(message)
            self.library_scan_finished.emit()
            self.toast_requested.emit(f"Model scan failed: {message}", "error")
            if self._scan_again and not self._shutting_down:
                self._scan_again = False
                self.scan_library()

        self.tasks.run(work, on_success=success, on_error=failure)

    def add_model_directory(self, directory: str) -> tuple[bool, str]:
        path = Path(directory).expanduser()
        if not directory.strip():
            return False, "Choose a folder first."
        if not path.exists():
            return False, f"That folder does not exist: {path}"
        if not path.is_dir():
            return False, "The selected path is not a folder."
        cleaned = str(path)
        existing = {_norm_dir(d) for d in self.settings.models.directories}
        if _norm_dir(cleaned) in existing:
            return False, "That folder is already in the model library."
        self.update_settings(lambda s: s.models.directories.append(cleaned))
        return True, f"Added {cleaned}"

    def remove_model_directory(self, directory: str) -> None:
        key = _norm_dir(directory)
        self.update_settings(
            lambda s: setattr(
                s.models, "directories", [d for d in s.models.directories if _norm_dir(d) != key]
            )
        )

    def find_entry(self, path_key: str) -> ModelEntry | None:
        return self.snapshot.find(path_key)

    # ------------------------------------------------------------------ model lifecycle

    def runtime_for(self, entry: ModelEntry) -> RuntimeConfig:
        inf = self.settings.inference
        ctx_size = max(512, int(inf.context_size))
        if entry.context_length and entry.context_length > 0:
            ctx_size = min(ctx_size, int(entry.context_length))
            ctx_size = max(512, ctx_size)
        return RuntimeConfig(
            model_path=entry.path,
            model_name=entry.display_name,
            host=inf.host,
            port=inf.port,
            context_size=ctx_size,
            gpu_layers=inf.gpu_layers,
            threads=inf.cpu_threads,
            parallel=inf.parallel_slots,
            batch_size=inf.batch_size,
            ubatch_size=inf.ubatch_size,
            flash_attn=inf.flash_attn,
            extra_args=inf.extra_args,
            startup_timeout_s=inf.startup_timeout_s,
        )

    def preview_runtime(self) -> RuntimeConfig:
        runtime = self.server.runtime
        if runtime is not None:
            return runtime
        entry = self.loaded_entry or self.last_loaded_entry
        if entry is not None and Path(entry.path).is_file():
            return self.runtime_for(entry)
        inf = self.settings.inference
        return RuntimeConfig(
            model_path="", model_name="local-model", host=inf.host, port=inf.port,
            context_size=inf.context_size, gpu_layers=inf.gpu_layers, threads=inf.cpu_threads,
            parallel=inf.parallel_slots, batch_size=inf.batch_size, ubatch_size=inf.ubatch_size,
            flash_attn=inf.flash_attn, extra_args=inf.extra_args, startup_timeout_s=inf.startup_timeout_s,
        )

    def api_base(self) -> str:
        facts = self.server.facts
        if facts.state in ("running", "starting") and facts.runtime is not None:
            return facts.runtime.base_url
        return self.preview_runtime().base_url

    def active_model_id(self) -> str:
        facts = self.server.facts
        if facts.state != "running":
            return ""
        return facts.server_model_id or (self.loaded_entry.display_name if self.loaded_entry else "") or "local-model"

    def load_model(self, entry: ModelEntry) -> None:
        if self.server.is_active():
            raise BackendError("A model is already loading or running. Stop it before loading another.")
        if not entry.is_loadable:
            reason = entry.parse_error or (
                "This file is a later shard of a split model. Load the first shard instead."
                if entry.is_split_continuation else "This file cannot be loaded."
            )
            raise BackendError(reason)
        if not Path(entry.path).is_file():
            raise BackendError(f"Model file no longer exists: {entry.path}")
        caps = self.capabilities
        if caps is None or not caps.ok:
            raise BackendNotConfiguredError(
                "llama-server has not been validated yet. Open Settings → Inference and validate the backend."
            )
        runtime = self.runtime_for(entry)
        self.pending_load = entry
        try:
            self.runtime.start_primary(entry, runtime, caps)
        except Exception:
            self.pending_load = None
            raise

    def _stop_primary(self) -> None:
        record = self.runtime.primary_instance()
        if record is not None and record.status_enum.value in (
            "starting", "loading", "ready", "running", "idle", "stopping", "unknown"
        ):
            self.runtime.stop_instance(PRIMARY_INSTANCE_ID)
        else:
            self.server.stop()

    def switch_model(self, entry: ModelEntry) -> None:
        if self.server.is_active():
            if self.loaded_entry is not None and self.loaded_entry.path_key == entry.path_key:
                return
            self._pending_switch = entry
            self.pending_load = None
            self._stop_primary()
            return
        self.load_model(entry)

    def unload_model(self) -> None:
        self._pending_switch = None
        self.pending_load = None
        self._stop_primary()

    def kill_port(self) -> tuple[bool, str]:
        """Kill whatever process is occupying the configured inference port.

        Returns ``(ok, message)`` for display in the UI.
        """
        runtime = self.preview_runtime()
        ok, message, pid = self.server.kill_port_process(runtime.host, runtime.port)
        return ok, message

    def restart_server(self) -> None:
        if self.server.state not in ("running",):
            raise BackendError("The server is not running.")
        entry = self.loaded_entry or self.last_loaded_entry
        if entry is None or not Path(entry.path).is_file():
            raise BackendError("There is no model loaded to restart. Load a model first.")
        caps = self.capabilities
        if caps is None or not caps.ok:
            raise BackendNotConfiguredError(
                "llama-server has not been validated yet. Open Settings \u2192 Inference and validate the backend."
            )
        # Restart with the current settings (the tooltip promises "current
        # model and settings"); restarting through the orchestrator keeps the
        # primary instance record and health monitoring in sync.
        self.runtime.restart_instance(
            PRIMARY_INSTANCE_ID,
            runtime_override=self.runtime_for(entry),
            caps=caps,
        )

    def start_last_model(self) -> None:
        entry = self.last_loaded_entry
        if entry is None or not Path(entry.path).is_file():
            raise BackendError("Choose a model in the library to start the server.")
        self.load_model(entry)

    def _on_server_started(self, snapshot: ServerFacts) -> None:
        entry = self.pending_load
        self.pending_load = None
        if entry is None:
            # e.g. a restart issued by ServerManager directly; try to resolve the model path.
            for candidate in self.snapshot.models:
                if os.path.normcase(os.path.abspath(candidate.path)) == os.path.normcase(os.path.abspath(snapshot.model_path or "")):
                    entry = candidate
                    break
        if entry is not None:
            self.loaded_entry = entry
            self.last_loaded_entry = entry
            try:
                self.usage.touch(entry.path_key, entry.path, entry.display_name)
            except Exception as exc:
                log.warning("Could not record model usage: %s", exc)
            self.model_loaded.emit(entry)
            self.toast_requested.emit(f"Loaded {entry.display_name}", "success")

    def _on_server_failed(self, message: str, detail: str) -> None:
        self.pending_load = None
        self._pending_switch = None
        if self.loaded_entry is not None:
            self.loaded_entry = None
            self.model_unloaded.emit()
        self.toast_requested.emit(message, "error")
        log.error("Server failure: %s%s", message, f" | {detail}" if detail else "")

    def _on_server_stopped(self) -> None:
        self.pending_load = None
        had_loaded = self.loaded_entry is not None
        self.loaded_entry = None
        if had_loaded:
            self.model_unloaded.emit()
        # Clean up Neural Studio subscriptions on model unload so no observers
        # outlive the loaded model / runner.
        try:
            self.neural_hub.unsubscribe_all()
        except Exception:  # noqa: BLE001
            pass
        nxt = self._pending_switch
        self._pending_switch = None
        if nxt is not None and not self._shutting_down:
            def start_next() -> None:
                try:
                    self.load_model(nxt)
                except Exception as exc:
                    self.toast_requested.emit(str(exc), "error")
                    self.server_state_changed.emit(self.server.state)
            QTimer.singleShot(0, start_next)

    # ------------------------------------------------------------------ probe lifecycle

    def _on_probe_server_state_changed(self, state: str) -> None:
        """React to llama-server state changes: connect probe on start, disconnect on stop."""
        if self._shutting_down:
            return
        if state in (STATE_RUNNING,):
            # Give the proxy DLL a moment to initialise its named pipe server.
            self.probe.start()
        elif state in (STATE_STOPPED, STATE_ERROR):
            self.probe.stop()

    def _on_probe_server_started(self, snapshot: ServerFacts) -> None:
        """Kept for compatibility: probe connection is driven by state changes."""
        # The actual probe connect happens in _on_probe_server_state_changed
        # once the server reaches STATE_RUNNING.
        pass

    def _on_probe_server_stopped(self) -> None:
        """Probe disconnection is handled by _on_probe_server_state_changed."""
        pass

    # ------------------------------------------------------------------ probe control

    def probe_status(self) -> dict:
        """Return a serialisable snapshot of probe/runtime state for the UI."""
        return self.probe.get_status()

    def probe_enable_capture(self) -> tuple[bool, str]:
        """Opt-in: enable tensor capture via the native probe."""
        if not self.server.is_active():
            return False, "llama-server is not running."
        result = self.probe.enable_capture(
            capture_cpu=self.settings.probe.capture_cpu,
            capture_cuda=self.settings.probe.capture_cuda,
            max_tensor_bytes=self.settings.probe.max_tensor_bytes,
            max_pending_events=self.settings.probe.max_pending_events,
            max_tensors_per_second=self.settings.probe.max_tensors_per_second,
        )
        if result.success:
            return True, "Tensor capture enabled."
        return False, result.error_message or result.message or "Capture could not be enabled."

    def probe_disable_capture(self) -> tuple[bool, str]:
        """Disable tensor capture."""
        result = self.probe.disable_capture()
        if result.success:
            return True, "Tensor capture disabled."
        return False, result.error_message or result.message or "Capture could not be disabled."

    def probe_request_capture(self, enabled: bool) -> tuple[bool, str]:
        """Non-blocking capture opt-in/opt-out (pipe I/O on a worker thread).

        Returns ``(accepted, error_message)``. Completion is reported via
        :attr:`probe_capture_finished` once the native probe acknowledges.
        """
        with self._probe_capture_lock:
            if self._probe_capture_busy:
                return False, "A capture change is already in progress."
            if enabled and not self.server.is_active():
                return False, "llama-server is not running."
            self._probe_capture_busy = True

        if enabled:
            ps = self.settings.probe
            cfg = dict(
                capture_cpu=ps.capture_cpu,
                capture_cuda=ps.capture_cuda,
                max_tensor_bytes=ps.max_tensor_bytes,
                max_pending_events=ps.max_pending_events,
                max_tensors_per_second=ps.max_tensors_per_second,
            )
        else:
            cfg = {}

        def work() -> None:
            ok = False
            message = ""
            try:
                if enabled:
                    result = self.probe.enable_capture(**cfg)
                    if result.success:
                        ok, message = True, "Tensor capture enabled."
                    else:
                        message = (result.error_message or result.message
                                   or "Capture could not be enabled.")
                else:
                    result = self.probe.disable_capture()
                    if result.success:
                        ok, message = True, "Tensor capture disabled."
                    else:
                        message = (result.error_message or result.message
                                   or "Capture could not be disabled.")
            except Exception as exc:  # pragma: no cover - defensive worker
                log.warning("Capture toggle failed: %s", exc)
                message = str(exc) or "Capture toggle failed."
            finally:
                with self._probe_capture_lock:
                    self._probe_capture_busy = False
            self.probe_capture_finished.emit(bool(enabled), bool(ok), message)

        threading.Thread(
            target=work, name="locano-probe-capture-toggle", daemon=True,
        ).start()
        return True, ""

    def probe_request_diagnostics(self) -> None:
        """Manually request probe diagnostics (best-effort)."""
        try:
            self.probe.request_diagnostics(timeout_ms=5000)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("Probe diagnostics request failed: %s", exc)


    # ------------------------------------------------------------------ settings

    def update_settings(self, mutate: Callable[[AppSettings], None]) -> tuple[bool, str]:
        old = self.settings
        try:
            new = self.store.update(mutate)
        except Exception as exc:
            return False, _friendly_validation_error(exc)
        self.settings = new
        self._apply_settings_change(old, new)
        self.settings_changed.emit(new)
        return True, ""

    def reset_settings(self) -> None:
        old = self.settings
        self.settings = self.store.reset()
        self.settings.general.first_run_complete = True
        self.store.save(self.settings)
        self._apply_settings_change(old, self.settings)
        self.settings_changed.emit(self.settings)
        self.theme_changed.emit()

    def _apply_settings_change(self, old: AppSettings, new: AppSettings) -> None:
        if old.advanced.log_level != new.advanced.log_level:
            try:
                set_log_level(new.advanced.log_level)
            except Exception:
                pass
        po, pn = old.performance, new.performance
        if po.refresh_interval_s != pn.refresh_interval_s:
            self.monitor.set_interval(pn.refresh_interval_s)
        if po.retention_minutes != pn.retention_minutes:
            self.monitor.set_retention(float(pn.retention_minutes) * 60.0)
        if po.monitor_gpu != pn.monitor_gpu:
            gpu = self.monitor.sampler.gpu
            gpu.enabled = bool(pn.monitor_gpu)
            gpu._initialized = False
            gpu._mode = "none"
            gpu._handles = []
            gpu.info = type(gpu.info)(available=False, reason="GPU monitoring initialising…")
            try:
                self.resource_monitor.set_gpu_provider(
                    NvidiaGpuProvider(reader=gpu, enabled=bool(pn.monitor_gpu))
                )
            except Exception as exc:
                log.debug("Could not reset resource monitor GPU provider: %s", exc)
        if (
            po.refresh_interval_s != pn.refresh_interval_s
            or po.retention_minutes != pn.retention_minutes
            or po.monitor_gpu != pn.monitor_gpu
        ):
            try:
                current = self.resource_monitor.settings.to_dict()
                current.update(
                    {
                        "interval_s": float(pn.refresh_interval_s),
                        "history_retention_s": float(pn.retention_minutes) * 60.0,
                        "sample_gpu": bool(pn.monitor_gpu),
                    }
                )
                self.resource_monitor.update_settings(
                    monitoring=MonitoringSettings.from_dict(current), persist=True
                )
            except Exception as exc:
                log.debug("Could not persist monitoring settings: %s", exc)
        ao, an = old.general.appearance, new.general.appearance
        if (ao.theme, ao.accent, ao.ui_scale) != (an.theme, an.accent, an.ui_scale):
            self.theme_changed.emit()
        mo, mn = old.models, new.models
        if [d.lower() for d in mo.directories] != [d.lower() for d in mn.directories] and not self._shutting_down:
            self.scan_library()
        # Inference or chat changes are picked up by pages through settings_changed.

    # ------------------------------------------------------------------ metrics persistence

    def _on_sample(self, sample: Any) -> None:
        if self._shutting_down:
            return
        try:
            with self._metrics_lock:
                self._sample_buffer.append(sample.to_dict())
            interval = max(0.5, float(self.settings.performance.refresh_interval_s))
            flush_every = max(2, int(round(4.0 / interval)))
            if len(self._sample_buffer) >= flush_every:
                self.flush_metrics()
        except Exception as exc:
            log.debug("Metrics buffering failed: %s", exc)

    def flush_metrics(self) -> None:
        with self._metrics_lock:
            if not self._sample_buffer:
                return
            batch = self._sample_buffer
            self._sample_buffer = []
        try:
            self.metrics.add_samples(self.metric_session_id, batch)
        except Exception as exc:
            log.warning("Could not persist metrics samples: %s", exc)

    def _on_gpu_info(self, info: Any) -> None:
        log.info("GPU monitoring: available=%s name=%s reason=%s", info.available, info.name, info.reason)

    # ------------------------------------------------------------------ downloads completion

    def _on_download_completed(self, download_id: str, dest_path: str) -> None:
        if self._shutting_down:
            return
        self.downloads_changed.emit()
        download_dir = self.settings.models.download_directory
        target_dir = download_dir if _is_within(dest_path, download_dir) else str(Path(dest_path).parent)
        existing = {_norm_dir(d) for d in self.settings.models.directories}
        if _norm_dir(target_dir) not in existing:
            def mutate(s: AppSettings) -> None:
                s.models.directories.append(target_dir)
            self.update_settings(mutate)
        else:
            self.scan_library()

    # ------------------------------------------------------------------ navigation helpers

    def navigate(self, page_id: str, payload: Any = None) -> None:
        self.navigate_requested.emit(page_id, payload)

    def request_new_chat(self) -> None:
        self.new_chat_requested.emit()

    def open_conversation(self, conv_id: str) -> None:
        self.open_conversation_requested.emit(conv_id)

    def notify(self, message: str, tone: str = "info") -> None:
        self.toast_requested.emit(message, tone)

    def client(self) -> InferenceClient:
        return InferenceClient(self.api_base(), api_key=None)

    # ------------------------------------------------------------------ shutdown

    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._shutting_down = True
        keep_server = bool(self.settings.general.startup.keep_server_on_exit)
        try:
            if keep_server:
                log.info("Leaving managed runtime processes running on exit (keep_server_on_exit is enabled)")
                self.runtime.prepare_exit(stop=False)
            else:
                self.runtime.shutdown(timeout=6.0)
        except Exception as exc:
            log.warning("Error stopping runtime instances during shutdown: %s", exc)
        try:
            self.downloads.shutdown(timeout=2.5)
        except Exception as exc:
            log.warning("Error stopping downloads during shutdown: %s", exc)
        try:
            self.flush_metrics()
            self.metrics.end_session(self.metric_session_id)
            self.metrics.prune(keep=10)
        except Exception as exc:
            log.warning("Error finalising metrics session: %s", exc)
        try:
            self.monitor.stop()
        except Exception as exc:
            log.warning("Error stopping system monitor: %s", exc)
        try:
            self.resource_monitor.close()
        except Exception as exc:
            log.warning("Error closing resource monitor persistence: %s", exc)
        try:
            self.tasks.shutdown(1200)
        except Exception:
            pass
        try:
            self.probe.stop()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            pass


def _norm_dir(path: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(path.strip())))


def _is_within(child: str, parent: str) -> bool:
    try:
        Path(os.path.abspath(child)).relative_to(Path(os.path.abspath(parent)))
        return True
    except ValueError:
        return False
