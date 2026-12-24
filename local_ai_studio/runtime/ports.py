"""Port reservation, free-port allocation and listener ownership checks.

Reservations are kept for the lifetime of a running launch (from the pre-flight
claim until the process has stopped). Only one managed instance may reserve a
given port at a time, and the operating system is checked as well so an
unmanaged program occupying the port is detected before launch.
"""

from __future__ import annotations

import socket
import threading
from typing import Callable

from ..core.errors import PortInUseError
from ..services.server import _pid_using_port, check_port_available

OwnershipVerifier = Callable[[int, str, str], tuple[bool, str]]


def normalize_host(host: str) -> str:
    text = str(host or "127.0.0.1").strip()
    if text.lower() == "localhost":
        return "127.0.0.1"
    return text


class PortManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        #: port -> (instance_id, host)
        self._reservations: dict[int, tuple[str, str]] = {}

    # ---- reservations -------------------------------------------------------------

    def reserved_by(self, port: int) -> str | None:
        with self._lock:
            owner = self._reservations.get(int(port))
            return owner[0] if owner else None

    def is_reserved(self, port: int, *, instance_id: str | None = None) -> bool:
        with self._lock:
            owner = self._reservations.get(int(port))
            if owner is None:
                return False
            return instance_id is None or owner[0] != instance_id

    def reservations(self) -> dict[int, tuple[str, str]]:
        with self._lock:
            return dict(self._reservations)

    def claim(
        self,
        host: str,
        port: int,
        instance_id: str,
        *,
        verify_socket: bool = True,
    ) -> int:
        """Reserve ``port`` for ``instance_id`` or raise :class:`PortInUseError`."""
        port = int(port)
        if not (1 <= port <= 65535):
            raise PortInUseError("Port must be between 1 and 65535.")
        bind_host = normalize_host(host)
        with self._lock:
            existing = self._reservations.get(port)
            if existing is not None and existing[0] != instance_id:
                raise PortInUseError(
                    f"Port {port} is already reserved by runtime instance {existing[0]}."
                )
            if verify_socket:
                ok, reason = check_port_available(bind_host, port)
                if not ok:
                    raise PortInUseError(
                        f"Port {port} on {bind_host} is already in use. "
                        f"Stop the process using it or choose another port. ({reason})"
                    )
            self._reservations[port] = (instance_id, host)
            return port

    def release(self, port: int, instance_id: str | None = None) -> None:
        port = int(port)
        with self._lock:
            owner = self._reservations.get(port)
            if owner is None:
                return
            if instance_id is None or owner[0] == instance_id:
                self._reservations.pop(port, None)

    def release_instance(self, instance_id: str) -> None:
        with self._lock:
            for port, (owner, _host) in list(self._reservations.items()):
                if owner == instance_id:
                    self._reservations.pop(port, None)

    # ---- allocation ---------------------------------------------------------------

    def allocate(
        self,
        host: str,
        instance_id: str,
        *,
        preferred: int | None = None,
        exclude: set[int] | None = None,
    ) -> int:
        """Find a free port, reserve it for ``instance_id`` and return it."""
        bind_host = normalize_host(host)
        excluded = {int(p) for p in (exclude or set()) if p}
        with self._lock:
            if preferred and 1 <= int(preferred) <= 65535:
                candidate = int(preferred)
                if candidate not in excluded and self._can_claim(bind_host, candidate, instance_id):
                    self._reservations[candidate] = (instance_id, host)
                    return candidate
            family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
            for _attempt in range(80):
                sock = socket.socket(family, socket.SOCK_STREAM)
                try:
                    sock.bind((bind_host, 0))
                    candidate = int(sock.getsockname()[1])
                except OSError:
                    continue
                finally:
                    try:
                        sock.close()
                    except OSError:
                        pass
                if candidate in excluded or candidate <= 0:
                    continue
                if self._can_claim(bind_host, candidate, instance_id):
                    self._reservations[candidate] = (instance_id, host)
                    return candidate
        raise PortInUseError("Could not find a free local port for the runtime instance.")

    def _can_claim(self, bind_host: str, port: int, instance_id: str) -> bool:
        owner = self._reservations.get(port)
        if owner is not None and owner[0] != instance_id:
            return False
        ok, _reason = check_port_available(bind_host, port)
        return ok

    # ---- ownership ----------------------------------------------------------------

    def verify_port_owner(
        self,
        host: str,
        port: int,
        expected_pid: int | None,
        *,
        expected_executable: str = "",
        model_path: str = "",
        verifier: OwnershipVerifier | None = None,
    ) -> tuple[bool, str]:
        """Verify the listener on ``host:port`` is the expected owned process."""
        if not expected_pid:
            return False, "No expected process ID to verify."
        bind_host = normalize_host(host)
        listener = _pid_using_port(bind_host, int(port))
        if listener is None:
            return False, f"No process is listening on {bind_host}:{port}."
        if int(listener) != int(expected_pid):
            return (
                False,
                f"Port {port} is owned by PID {listener}, not the expected PID {expected_pid}.",
            )
        verify = verifier
        if verify is None and (expected_executable or model_path):
            from .process import verify_process_ownership

            verify = verify_process_ownership
        if verify is not None:
            return verify(int(listener), expected_executable, model_path)
        return True, f"PID {listener} owns port {port}."

    def check_available(self, host: str, port: int) -> tuple[bool, str]:
        return check_port_available(normalize_host(host), int(port))


__all__ = ["PortManager", "normalize_host"]
