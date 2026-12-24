"""Process identity validation and process-tree termination helpers.

These helpers are deliberately conservative: before terminating a PID that was
persisted by a previous session (or supplied by an external source), the caller
must prove that the PID still belongs to the expected executable/model. A stale
PID that now belongs to an unrelated process is never signalled.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


def _norm_path(path: str) -> str:
    text = str(path or "").strip().strip('"')
    if not text:
        return ""
    try:
        return os.path.normcase(os.path.normpath(os.path.abspath(os.path.expanduser(text))))
    except (OSError, ValueError):
        return os.path.normcase(text)


def _loose_path(path: str) -> str:
    return str(path or "").strip().strip('"').replace("\\", "/").lower()


def _basename(path: str) -> str:
    return os.path.basename(str(path or "").strip().strip('"')).lower()


@dataclass
class ProcessIdentity:
    pid: int
    alive: bool
    name: str = ""
    executable: str = ""
    cmdline: list[str] | None = None
    create_time: float | None = None
    reason: str = ""


def _psutil_process(pid: int) -> Any | None:
    try:
        import psutil  # type: ignore

        return psutil.Process(int(pid))
    except Exception:
        return None


def is_pid_alive(pid: int | None) -> bool:
    if not pid or int(pid) <= 0:
        return False
    try:
        import psutil  # type: ignore

        return bool(psutil.pid_exists(int(pid)))
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
            )
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
            return False
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def inspect_process(pid: int | None) -> ProcessIdentity:
    if not pid or int(pid) <= 0:
        return ProcessIdentity(0, False, reason="No PID supplied.")
    pid = int(pid)
    try:
        import psutil  # type: ignore

        proc = psutil.Process(pid)
        if proc.status() == getattr(psutil, "STATUS_ZOMBIE", "zombie"):
            return ProcessIdentity(pid, False, reason="Process is a zombie.")
        try:
            name = proc.name()
        except Exception:
            name = ""
        try:
            executable = proc.exe()
        except Exception:
            executable = ""
        try:
            cmdline = list(proc.cmdline())
        except Exception:
            cmdline = []
        try:
            create_time = float(proc.create_time())
        except Exception:
            create_time = None
        return ProcessIdentity(
            pid=pid,
            alive=True,
            name=name,
            executable=executable,
            cmdline=cmdline,
            create_time=create_time,
        )
    except Exception:
        return ProcessIdentity(pid, False, reason="Process is not running.")


def verify_process_ownership(
    pid: int | None,
    expected_executable: str = "",
    model_path: str = "",
    started_at: float | None = None,
) -> tuple[bool, str]:
    """Check that ``pid`` is alive and still matches the expected runtime process."""
    if not pid or int(pid) <= 0:
        return False, "No stored process ID."
    pid = int(pid)
    if pid == os.getpid():
        return False, "Refusing to treat this application's own process as a server."
    info = inspect_process(pid)
    if not info.alive:
        return False, info.reason or f"PID {pid} is no longer running."

    # Without psutil-level inspection we cannot safely prove identity.
    if not info.name and not info.executable and info.cmdline is None:
        return False, f"Could not inspect PID {pid} to verify process ownership."

    if started_at and info.create_time is not None:
        # The process must have been created around the recorded start time, not
        # days earlier/later under a reused PID.
        if abs(float(info.create_time) - float(started_at)) > 300.0:
            return (
                False,
                f"PID {pid} creation time does not match the stored start time "
                "(the PID was likely reused).",
            )

    if expected_executable:
        expected_base = _basename(expected_executable)
        candidates: list[str] = []
        if info.executable:
            candidates.append(info.executable)
        if info.name:
            candidates.append(info.name)
        if info.cmdline:
            candidates.extend(info.cmdline[:1])
        norm_expected = _norm_path(expected_executable)
        matched = False
        for candidate in candidates:
            if not candidate:
                continue
            if _norm_path(candidate) == norm_expected:
                matched = True
                break
            if expected_base and _basename(candidate) == expected_base:
                matched = True
                break
        if not matched:
            return (
                False,
                f"PID {pid} is not {os.path.basename(expected_executable)} "
                f"(found {info.name or info.executable or 'another process'}).",
            )

    if model_path:
        joined = " ".join(info.cmdline or []).replace("\\", "/").lower()
        model_loose = _loose_path(model_path)
        model_base = _basename(model_path)
        if model_loose and model_loose not in joined:
            if not (model_base and model_base in joined):
                return (
                    False,
                    f"PID {pid} command line does not reference the expected model file.",
                )
    return True, f"PID {pid} matches the expected {info.name or 'server'} process."


def _child_processes(proc: Any) -> list[Any]:
    try:
        return list(proc.children(recursive=True))
    except Exception:
        return []


def _wait_dead(procs: list[Any], timeout: float) -> list[Any]:
    deadline = time.monotonic() + max(0.0, timeout)
    alive = list(procs)
    while alive and time.monotonic() < deadline:
        remaining: list[Any] = []
        for proc in alive:
            try:
                if proc.is_running():
                    remaining.append(proc)
            except Exception:
                pass
        alive = remaining
        if alive:
            time.sleep(0.05)
    return alive


def _kill_psutil_tree(pid: int) -> tuple[bool, str]:
    proc = _psutil_process(pid)
    if proc is None:
        return False, f"PID {pid} is not running or cannot be inspected."
    try:
        children = proc.children(recursive=True)
    except Exception:
        children = []
    for child in children:
        try:
            child.terminate()
        except Exception:
            try:
                child.kill()
            except Exception:
                pass
    try:
        proc.terminate()
    except Exception:
        pass
    if os.name == "nt":
        # taskkill /T is the reliable way to catch descendants that detached
        # from the parent between enumeration and termination.
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                check=False,
                capture_output=True,
                text=True,
                timeout=8.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log.debug("taskkill /T failed for pid %s: %s", pid, exc)
    for item in children:
        try:
            item.kill()
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
    return (not is_pid_alive(pid)), (f"Terminated process tree {pid}." if not is_pid_alive(pid) else f"PID {pid} is still running.")


def terminate_process_tree(
    pid: int,
    *,
    grace_s: float = 3.0,
    force: bool = False,
    expected_executable: str = "",
    model_path: str = "",
    started_at: float | None = None,
    require_ownership: bool = True,
) -> tuple[bool, str]:
    """Terminate an owned process and all of its children.

    When ``require_ownership`` is true, identity is re-verified immediately
    before any signal is sent. Returns ``(ok, message)``.
    """
    pid = int(pid)
    if pid <= 0 or pid == os.getpid():
        return False, "Refusing to terminate an invalid or internal process ID."
    if require_ownership:
        ok, reason = verify_process_ownership(
            pid, expected_executable, model_path, started_at=started_at
        )
        if not ok:
            return False, f"Refusing to terminate PID {pid}: {reason}"
    else:
        if not is_pid_alive(pid):
            return True, f"PID {pid} is already stopped."

    if force:
        return _kill_psutil_tree(pid)

    proc = _psutil_process(pid)
    if proc is None:
        return True, f"PID {pid} is already stopped."
    children = _child_processes(proc)
    if os.name != "nt":
        # Try the process group first, then individual handles as a fallback.
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            for target in [*children, proc]:
                try:
                    target.terminate()
                except Exception:
                    pass
    else:
        for target in [*children, proc]:
            try:
                target.terminate()
            except Exception:
                pass

    survivors = _wait_dead([*children, proc], grace_s)
    if survivors:
        if os.name == "nt":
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
        for target in survivors:
            try:
                target.kill()
            except Exception:
                pass
        survivors = _wait_dead(survivors, 2.0)
    alive = is_pid_alive(pid)
    if alive:
        return False, f"PID {pid} could not be terminated."
    return True, f"Terminated process tree {pid}."


def terminate_pid_tree(pid: int, *, grace_s: float = 3.0, force: bool = False) -> tuple[bool, str]:
    """Terminate a PID tree without ownership verification (for live handles only)."""
    return terminate_process_tree(pid, grace_s=grace_s, force=force, require_ownership=False)


class ProcessManager:
    """Ownership-aware process operations used by the runtime orchestrator."""

    def verify_ownership(
        self,
        pid: int | None,
        executable: str = "",
        model_path: str = "",
        started_at: float | None = None,
    ) -> tuple[bool, str]:
        return verify_process_ownership(
            pid, executable, model_path, started_at=started_at
        )

    def stop_owned_pid(
        self,
        pid: int,
        *,
        executable: str = "",
        model_path: str = "",
        started_at: float | None = None,
        grace_s: float = 3.0,
        force: bool = False,
    ) -> tuple[bool, str]:
        """Verify identity, then terminate the process tree. Never kills unrelated PIDs."""
        if int(pid) == os.getpid():
            return False, "Refusing to terminate this application's own process."
        verified, reason = self.verify_ownership(
            pid, executable, model_path, started_at=started_at
        )
        if not verified:
            return False, f"Refusing to terminate PID {pid}: {reason}"
        return terminate_process_tree(
            pid,
            grace_s=grace_s,
            force=force,
            expected_executable=executable,
            model_path=model_path,
            started_at=started_at,
            require_ownership=True,
        )

    def is_alive(self, pid: int | None) -> bool:
        return is_pid_alive(pid)


__all__ = [
    "ProcessIdentity",
    "ProcessManager",
    "inspect_process",
    "is_pid_alive",
    "terminate_pid_tree",
    "terminate_process_tree",
    "verify_process_ownership",
]
