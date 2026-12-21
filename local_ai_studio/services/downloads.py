"""Resumable model download manager (Hugging Face).

Each download runs on its own daemon thread with:
* HTTP Range resume (including across app restarts when ``<file>.part`` exists)
* pause/resume (holds the stream; reconnects with Range if the connection drops)
* cancel (deletes partial data) and retry
* size + optional SHA-256 verification against Hugging Face LFS metadata
* disk-space, path-traversal and token-scope checks
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
from PySide6.QtCore import QObject, Signal

from .. import __version__
from ..core.errors import DownloadError
from ..data.repositories import DownloadRepo
from ..data.types import DownloadRecord
from ..paths import is_subpath
from ..gguf.reader import human_bytes
from .huggingface import HF_BASE, _HF_HOSTS

log = logging.getLogger(__name__)

_SHA_HOSTS = _HF_HOSTS | {"cdn-lfs.huggingface.co", "cdn-lfs-us-1.hf.co", "cas-bridge.xethub.hf.co"}


@dataclass
class DownloadProgress:
    id: str
    status: str
    downloaded: int = 0
    size: int = 0
    speed_bps: float = 0.0
    eta_s: float | None = None
    error: str = ""
    verify_fraction: float | None = None

    @property
    def fraction(self) -> float:
        if self.status == "verifying" and self.verify_fraction is not None:
            return max(0.0, min(1.0, self.verify_fraction))
        if self.size > 0:
            return max(0.0, min(1.0, self.downloaded / self.size))
        if self.status == "completed":
            return 1.0
        return 0.0


class DownloadCancelled(Exception):
    pass


class DownloadInterrupted(Exception):
    pass


class DownloadTask:
    def __init__(self, manager: "DownloadManager", record: DownloadRecord) -> None:
        self.manager = manager
        self.record = record
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._interrupted = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self._thread: threading.Thread | None = None
        self._window: deque[tuple[float, int]] = deque()
        self._last_emit = 0.0
        self._last_persist = 0.0
        self.state = record.status
        self.verify_fraction: float | None = None
        self.speed_bps = 0.0
        self.restarted_from_zero = False

    # ---- progress snapshot ---------------------------------------------------------

    def progress(self) -> DownloadProgress:
        return DownloadProgress(
            id=self.record.id,
            status=self.state,
            downloaded=self.record.downloaded,
            size=self.record.size,
            speed_bps=self.speed_bps,
            eta_s=self._eta(self.record.downloaded, self.record.size),
            error=self.record.error,
            verify_fraction=self.verify_fraction if self.state == "verifying" else None,
        )

    def _eta(self, downloaded: int, total: int) -> float | None:
        if not total or total <= 0 or self.speed_bps <= 0:
            return None
        remaining = total - downloaded
        if remaining <= 0:
            return 0.0
        return remaining / self.speed_bps

    # ---- control -------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run, name=f"download-{self.record.id}", daemon=True
        )
        self._thread.start()

    def pause(self) -> None:
        with self._lock:
            if self.state not in ("queued", "downloading"):
                return
            self._resume.clear()
            self._set_state("paused")
            self.speed_bps = 0.0
        self.manager._persist(self.record)
        self.manager._emit_status(self.record)

    def resume(self) -> None:
        with self._lock:
            if self.state != "paused":
                return
            self.record.error = ""
            if self._thread is not None and self._thread.is_alive():
                self.state = "downloading"
                self.record.status = "downloading"
                self._resume.set()
                self.manager._emit_status(self.record)
            else:
                self.state = "queued"
                self.record.status = "queued"
                self.manager._emit_status(self.record)
                self.manager._pump()

    def cancel(self) -> None:
        self._cancel.set()
        self._resume.set()
        thread = self._thread
        if thread is None or not thread.is_alive():
            self.state = "cancelled"
            self.record.status = "cancelled"
            self.record.error = ""
            self.speed_bps = 0.0
            _safe_unlink(Path(self.record.part_path))
            self.manager._persist(self.record)
            self.manager._emit_status(self.record)
            self.manager._task_done(self)

    def retry(self) -> None:
        with self._lock:
            if self.state not in ("failed", "cancelled"):
                return
            if self._thread is not None and self._thread.is_alive():
                return
            self._cancel.clear()
            self._interrupted.clear()
            self._resume.set()
            self.record.error = ""
            part = Path(self.record.part_path)
            self.record.downloaded = part.stat().st_size if part.exists() else 0
            self._window.clear()
            self.verify_fraction = None
            self.speed_bps = 0.0
            self._set_state("queued")
        self.manager._persist(self.record)
        self.manager._emit_status(self.record)
        self.manager._pump()

    def interrupt_for_shutdown(self) -> None:
        with self._lock:
            if self.state in ("queued", "downloading", "verifying"):
                self._interrupted.set()
                self._resume.set()
            if self.state == "queued":
                self.state = "paused"
                self.record.status = "paused"
                self.manager._persist(self.record)

    def join(self, timeout: float) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _set_state(self, state: str) -> None:
        self.state = state
        self.record.status = state

    # ---- worker --------------------------------------------------------------------

    def _run(self) -> None:
        rec = self.record
        self._set_state("downloading")
        rec.error = ""
        rec.status = "downloading"
        self.manager._persist(rec)
        self.manager._emit_status(rec)
        try:
            self._download_loop()
            self._verify()
            dest = Path(rec.dest_path)
            part = Path(rec.part_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part, dest)
            rec.downloaded = rec.size or rec.downloaded
            if not rec.size:
                rec.size = dest.stat().st_size
            rec.status = "completed"
            rec.error = ""
            self._set_state("completed")
            self.speed_bps = 0.0
            self.manager._persist(rec)
            self.manager._emit(rec)
            self.manager._emit_status(rec)
            log.info("Download completed: %s (%s)", rec.dest_path, human_bytes(rec.size))
            self.manager.completed.emit(rec.id, str(dest))
        except DownloadInterrupted:
            self._set_state("paused")
            rec.status = "paused"
            self.manager._persist(rec)
            self.manager._emit_status(rec)
        except DownloadCancelled:
            _safe_unlink(Path(rec.part_path))
            self._set_state("cancelled")
            rec.status = "cancelled"
            rec.error = ""
            rec.downloaded = 0
            self.speed_bps = 0.0
            self.manager._persist(rec)
            self.manager._emit(rec)
            self.manager._emit_status(rec)
        except Exception as exc:
            if self._cancel.is_set():
                _safe_unlink(Path(rec.part_path))
                self._set_state("cancelled")
                rec.status = "cancelled"
                rec.downloaded = 0
                rec.error = ""
            else:
                self._set_state("failed")
                rec.status = "failed"
                rec.error = str(exc) or "Download failed"
            self.speed_bps = 0.0
            self.manager._persist(rec)
            self.manager._emit(rec)
            self.manager._emit_status(rec)
            if rec.status == "failed":
                log.warning("Download failed: %s — %s", rec.id, rec.error)
                self.manager.failed.emit(rec.id, rec.error)
        finally:
            self.manager._task_done(self)

    def _wait_if_paused(self) -> None:
        while not self._resume.is_set():
            if self._interrupted.is_set():
                raise DownloadInterrupted()
            if self._cancel.is_set():
                raise DownloadCancelled()
            time.sleep(0.08)
        if self._interrupted.is_set():
            raise DownloadInterrupted()
        if self._cancel.is_set():
            raise DownloadCancelled()

    def _sleep_cancelable(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._interrupted.is_set():
                raise DownloadInterrupted()
            if self._cancel.is_set():
                raise DownloadCancelled()
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    def _download_loop(self) -> None:
        rec = self.record
        dest = Path(rec.dest_path)
        part = Path(rec.part_path)
        part.parent.mkdir(parents=True, exist_ok=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        expected = int(rec.size or 0)

        if expected > 0 and dest.exists() and dest.stat().st_size == expected and not part.exists():
            rec.downloaded = expected
            return

        existing = part.stat().st_size if part.exists() else 0
        if expected and existing > expected:
            _safe_unlink(part)
            existing = 0
        rec.downloaded = existing
        try:
            free = shutil.disk_usage(part.parent).free
        except OSError:
            free = None
        if free is not None and expected:
            needed = max(0, expected - existing)
            if free < needed + 64 * 1024 * 1024:
                raise DownloadError(
                    f"Not enough disk space in {part.parent}: "
                    f"{human_bytes(needed)} more is needed, {human_bytes(free)} is free."
                )

        failures = 0
        while True:
            self._wait_if_paused()
            existing = part.stat().st_size if part.exists() else 0
            if expected > 0 and existing >= expected:
                rec.downloaded = existing
                return
            headers = {
                "User-Agent": f"LocanoAIStudio/{__version__}",
                "Accept-Encoding": "identity",
            }
            token = self.manager._token_for(rec.url)
            if token:
                headers["Authorization"] = f"Bearer {token}"
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            try:
                transport = self.manager._transport
                with httpx.Client(
                    transport=transport,
                    follow_redirects=True,
                    timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0),
                    headers=headers,
                ) as client:
                    with client.stream("GET", rec.url) as response:
                        status = response.status_code
                        if status == 416 and expected and existing >= expected:
                            rec.downloaded = existing
                            return
                        if status == 206:
                            mode = "ab"
                            self._reset_window(existing)
                        elif status == 200:
                            mode = "wb"
                            if existing > 0:
                                existing = 0
                                self.restarted_from_zero = True
                                log.info("Server ignored Range for %s; restarting from zero", rec.filename)
                            self._reset_window(0)
                        else:
                            message = _http_status_message(status)
                            raise DownloadError(message)

                        total = expected
                        if not total:
                            content_range = response.headers.get("content-range")
                            if content_range and "/" in content_range:
                                try:
                                    total = int(content_range.rsplit("/", 1)[1])
                                    rec.size = total
                                except ValueError:
                                    total = 0
                            elif response.headers.get("content-length"):
                                try:
                                    total = int(response.headers["content-length"]) + (existing if mode == "ab" else 0)
                                    rec.size = total
                                except ValueError:
                                    total = 0

                        with open(part, mode) as handle:
                            for chunk in response.iter_bytes(chunk_size=262144):
                                self._wait_if_paused()
                                if not chunk:
                                    continue
                                handle.write(chunk)
                                existing += len(chunk)
                                rec.downloaded = existing
                                self._on_bytes(len(chunk))
                        rec.downloaded = existing
                        if total and existing < total:
                            raise DownloadError(
                                f"The connection closed early ({existing:,} of {total:,} bytes)."
                            )
                        return
            except (DownloadCancelled, DownloadInterrupted, DownloadError):
                raise
            except (httpx.HTTPError, OSError) as exc:
                if self._cancel.is_set():
                    raise DownloadCancelled() from exc
                if self._interrupted.is_set():
                    raise DownloadInterrupted() from exc
                if not self._resume.is_set():
                    # Paused when the connection dropped. Wait, then reconnect with Range.
                    self._wait_if_paused()
                    continue
                failures += 1
                if failures >= 4:
                    raise DownloadError(
                        f"Network error after {failures} attempts: {type(exc).__name__}: {exc}"
                    ) from exc
                self.manager._persist(rec)
                self._sleep_cancelable(min(1.0 * failures, 4.0))

    def _reset_window(self, downloaded: int) -> None:
        self._window.clear()
        self._window.append((time.monotonic(), downloaded))
        self.speed_bps = 0.0

    def _on_bytes(self, added: int) -> None:
        now = time.monotonic()
        self._window.append((now, added))
        cutoff = now - 3.0
        while len(self._window) > 2 and self._window[0][0] < cutoff:
            self._window.popleft()
        if len(self._window) >= 2:
            span = max(0.2, self._window[-1][0] - self._window[0][0])
            total = sum(self._window[index][1] for index in range(1, len(self._window)))
            self.speed_bps = total / span
        now_wall = time.time()
        if now_wall - self._last_emit >= 0.2:
            self._last_emit = now_wall
            self.manager._emit(self.record, self.progress())
        if now_wall - self._last_persist >= 1.5:
            self._last_persist = now_wall
            self.manager._persist(self.record)

    def _verify(self) -> None:
        rec = self.record
        part = Path(rec.part_path)
        if not part.exists():
            raise DownloadError("Downloaded file is missing before verification.")
        actual = part.stat().st_size
        if rec.size and actual != rec.size:
            _safe_unlink(part)
            rec.downloaded = 0
            raise DownloadError(
                f"Size mismatch: expected {rec.size:,} bytes but received {actual:,}. Partial data was discarded."
            )
        if rec.sha256 and self.manager.verify_hashes:
            with self._lock:
                self.verify_fraction = 0.0
                self._set_state("verifying")
                rec.status = "verifying"
            self.speed_bps = 0.0
            self.manager._persist(rec)
            self.manager._emit_status(rec)
            digest = hashlib.sha256()
            read = 0
            last_emit = 0.0
            try:
                with open(part, "rb") as handle:
                    while True:
                        if self._cancel.is_set():
                            raise DownloadCancelled()
                        chunk = handle.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        digest.update(chunk)
                        read += len(chunk)
                        now = time.monotonic()
                        if now - last_emit >= 0.15:
                            last_emit = now
                            self.verify_fraction = min(1.0, read / max(1, actual))
                            self.manager._emit(rec, self.progress())
            except DownloadCancelled:
                raise
            except OSError as exc:
                raise DownloadError(f"Could not verify the downloaded file: {exc}") from exc
            self.verify_fraction = 1.0
            if digest.hexdigest().lower() != rec.sha256.lower():
                _safe_unlink(part)
                rec.downloaded = 0
                raise DownloadError(
                    "Checksum mismatch: the file does not match the SHA-256 published by Hugging Face. "
                    "The corrupt data was removed — use Retry to download it again."
                )
        rec.downloaded = rec.size or actual


def _http_status_message(status: int) -> str:
    if status in (401, 403):
        return (
            "Hugging Face refused the download (HTTP %d). The repository may be gated or private — "
            "accept its license on the website and add a read token in Settings → General." % status
        )
    if status == 404:
        return "File not found on Hugging Face (HTTP 404)."
    if status == 429:
        return "Hugging Face is rate limiting downloads (HTTP 429). Try again later."
    if status >= 500:
        return f"Hugging Face reported a server error (HTTP {status}). Try again shortly."
    return f"Download failed with HTTP {status}."


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


class DownloadManager(QObject):
    progress = Signal(str, object)
    status_changed = Signal(str, str)
    completed = Signal(str, str)
    failed = Signal(str, str)
    verified = Signal(str, bool, str)

    def __init__(
        self,
        repo: DownloadRepo,
        token_provider: Callable[[], str | None] | None = None,
        transport: httpx.BaseTransport | None = None,
        verify_hashes: bool = True,
        max_concurrent: int = 2,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._token_provider = token_provider
        self._transport = transport
        self.verify_hashes = verify_hashes
        self._max_concurrent = max(1, int(max_concurrent))
        self._lock = threading.RLock()
        self._records: dict[str, DownloadRecord] = {}
        self._tasks: dict[str, DownloadTask] = {}
        self._active: set[str] = set()
        self._progress: dict[str, DownloadProgress] = {}
        self._shutting_down = False

        self.repo.mark_interrupted()
        for record in self.repo.list():
            self._records[record.id] = record
            if record.status == "paused":
                part = Path(record.part_path)
                if part.exists():
                    record.downloaded = part.stat().st_size
                elif not Path(record.dest_path).exists():
                    record.downloaded = 0

    # ---- queries --------------------------------------------------------------------

    def list(self) -> list[DownloadRecord]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: r.created_at, reverse=True)

    def get(self, download_id: str) -> DownloadRecord | None:
        with self._lock:
            return self._records.get(download_id)

    def progress_for(self, download_id: str) -> DownloadProgress | None:
        with self._lock:
            task = self._tasks.get(download_id)
            if task is not None and task.state in ("downloading", "verifying", "paused", "queued"):
                return task.progress()
            cached = self._progress.get(download_id)
            if cached is not None:
                return cached
            record = self._records.get(download_id)
            if record is None:
                return None
            return DownloadProgress(
                id=record.id, status=record.status, downloaded=record.downloaded,
                size=record.size, error=record.error,
            )

    def active_count(self) -> int:
        with self._lock:
            return sum(
                1 for r in self._records.values()
                if r.status in ("queued", "downloading", "verifying")
            )

    # ---- mutations ------------------------------------------------------------------

    def enqueue(
        self,
        *,
        repo_id: str,
        filename: str,
        url: str,
        size: int,
        sha256: str,
        dest_dir: str,
        display_url: str | None = None,
    ) -> DownloadRecord:
        if not filename or "\x00" in filename:
            raise DownloadError("Invalid file name.")
        rel = PurePosixPath(filename)
        if rel.is_absolute() or "\\" in filename or ":" in filename:
            raise DownloadError("Invalid file path from repository.")
        if any(part in ("", ".", "..") for part in rel.parts):
            raise DownloadError("Invalid file path from repository.")
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise DownloadError("Invalid download URL.")
        dest_root = Path(dest_dir).expanduser().resolve()
        dest = dest_root / repo_id / Path(*rel.parts)
        if not is_subpath(dest, dest_root):
            raise DownloadError("Refusing to download outside the selected folder.")
        dest_str = str(dest)
        part = Path(dest_str + ".part")

        with self._lock:
            for existing in self._records.values():
                if Path(existing.dest_path) == dest:
                    if existing.status in ("queued", "downloading", "paused", "verifying"):
                        raise DownloadError(f"'{existing.display_name}' is already in the download list.")
                    if existing.status == "completed" and dest.exists():
                        if not size or dest.stat().st_size == size:
                            return existing
                    if existing.status in ("failed", "cancelled"):
                        task = self._tasks.get(existing.id)
                        if task is None:
                            self._tasks.pop(existing.id, None)
                        # Reuse the previous row: reset it and queue a fresh attempt.
                        existing.status = "queued"
                        existing.error = ""
                        existing.size = int(size or existing.size or 0)
                        existing.sha256 = sha256 or ""
                        existing.url = url
                        existing.downloaded = part.stat().st_size if part.exists() else 0
                        self.repo.save(existing)
                        task = DownloadTask(self, existing)
                        self._tasks[existing.id] = task
                        self._progress[existing.id] = task.progress()
                        self._emit_status(existing)
                        self._pump()
                        return existing

            if dest.exists():
                actual = dest.stat().st_size
                if size and actual == size:
                    now = time.time()
                    rec = DownloadRecord(
                        id="d_" + uuid.uuid4().hex[:12], repo_id=repo_id, filename=filename, url=url,
                        dest_path=dest_str, size=size, downloaded=size, sha256=sha256,
                        status="completed", created_at=now, updated_at=now,
                    )
                    self._records[rec.id] = rec
                    self.repo.save(rec)
                    self._progress[rec.id] = DownloadProgress(
                        id=rec.id, status="completed", downloaded=size, size=size
                    )
                    self._emit_status(rec)
                    return rec
                raise DownloadError(
                    f"A different file already exists at {dest}. Remove or rename it before downloading."
                )

            now = time.time()
            rec = DownloadRecord(
                id="d_" + uuid.uuid4().hex[:12], repo_id=repo_id, filename=filename, url=url,
                dest_path=dest_str, size=int(size or 0), sha256=sha256 or "",
                downloaded=part.stat().st_size if part.exists() else 0,
                status="queued", created_at=now, updated_at=now,
            )
            self._records[rec.id] = rec
            task = DownloadTask(self, rec)
            self._tasks[rec.id] = task
            self._progress[rec.id] = DownloadProgress(
                id=rec.id, status="queued", downloaded=rec.downloaded, size=rec.size
            )
            self.repo.save(rec)
        self._emit_status(rec)
        self._pump()
        return rec

    def pause(self, download_id: str) -> None:
        task = self._tasks.get(download_id)
        if task is not None:
            task.pause()
            self._progress[download_id] = task.progress()
            self.progress.emit(download_id, task.progress())

    def resume(self, download_id: str) -> None:
        with self._lock:
            record = self._records.get(download_id)
            if record is None or record.status != "paused":
                return
            task = self._tasks.get(download_id)
            if task is None:
                task = DownloadTask(self, record)
                task.state = "queued"
                self._tasks[download_id] = task
        task.resume()

    def cancel(self, download_id: str) -> None:
        task = self._tasks.get(download_id)
        if task is not None:
            task.cancel()
            return
        record = self._records.get(download_id)
        if record is None:
            return
        record.status = "cancelled"
        record.downloaded = 0
        record.error = ""
        _safe_unlink(Path(record.part_path))
        self.repo.save(record)
        self._progress[download_id] = DownloadProgress(id=download_id, status="cancelled")
        self._emit_status(record)

    def retry(self, download_id: str) -> None:
        with self._lock:
            record = self._records.get(download_id)
            if record is None or record.status not in ("failed", "cancelled", "paused"):
                return
            task = self._tasks.get(download_id)
            if task is None:
                task = DownloadTask(self, record)
                task.state = "queued"
                record.status = "queued"
                record.error = ""
                part = Path(record.part_path)
                record.downloaded = part.stat().st_size if part.exists() else 0
                self._tasks[download_id] = task
                self.repo.save(record)
                self._emit_status(record)
        if task.state == "paused" and record.status == "paused":
            task.resume()
        else:
            task.retry()

    def remove(self, download_id: str) -> None:
        with self._lock:
            record = self._records.get(download_id)
            if record is None:
                return
            if download_id in self._active or record.status in ("queued", "downloading", "verifying"):
                raise DownloadError("Cancel the active download before removing it.")
            self._records.pop(download_id, None)
            self._tasks.pop(download_id, None)
            self._progress.pop(download_id, None)
        self.repo.delete(download_id)
        self.status_changed.emit(download_id, "removed")

    def verify(self, download_id: str) -> None:
        """Re-verify a completed download on a helper thread."""
        record = self.get(download_id)
        if record is None:
            return

        def worker() -> None:
            dest = Path(record.dest_path)
            if not dest.exists():
                self.verified.emit(record.id, False, "The downloaded file is no longer at its destination.")
                return
            if self.repo_expected_size_mismatch(record, dest):
                self.verified.emit(record.id, False, "The file on disk does not match the expected size.")
                return
            if not record.sha256:
                self.verified.emit(
                    record.id, True,
                    "Size matches. Hugging Face did not publish a checksum for this file, so no hash check was possible.",
                )
                return
            digest = hashlib.sha256()
            try:
                with open(dest, "rb") as handle:
                    while True:
                        chunk = handle.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        digest.update(chunk)
            except OSError as exc:
                self.verified.emit(record.id, False, f"Could not read the file: {exc}")
                return
            if digest.hexdigest().lower() == record.sha256.lower():
                self.verified.emit(record.id, True, "SHA-256 checksum matches Hugging Face.")
            else:
                self.verified.emit(record.id, False, "SHA-256 checksum does NOT match Hugging Face. The file is corrupted.")

        threading.Thread(target=worker, name="verify-download", daemon=True).start()

    @staticmethod
    def repo_expected_size_mismatch(record: DownloadRecord, dest: Path) -> bool:
        try:
            return bool(record.size) and dest.stat().st_size != record.size
        except OSError:
            return True

    # ---- internals ------------------------------------------------------------------

    def _token_for(self, url: str) -> str | None:
        if self._token_provider is None:
            return None
        host = (urlparse(url).hostname or "").lower()
        if host not in _SHA_HOSTS:
            return None
        try:
            token = (self._token_provider() or "").strip()
        except Exception:
            return None
        return token or None

    def _persist(self, record: DownloadRecord) -> None:
        try:
            self.repo.save(record)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("Could not persist download state: %s", exc)

    def _emit(self, record: DownloadRecord, progress_obj: DownloadProgress | None = None) -> None:
        if progress_obj is None:
            task = self._tasks.get(record.id)
            progress_obj = task.progress() if task is not None else DownloadProgress(
                id=record.id, status=record.status, downloaded=record.downloaded,
                size=record.size, error=record.error,
            )
        self._progress[record.id] = progress_obj
        self.progress.emit(record.id, progress_obj)

    def _emit_status(self, record: DownloadRecord) -> None:
        task = self._tasks.get(record.id)
        prog = task.progress() if task is not None else DownloadProgress(
            id=record.id, status=record.status, downloaded=record.downloaded,
            size=record.size, error=record.error,
        )
        self._progress[record.id] = prog
        self.status_changed.emit(record.id, record.status)
        self.progress.emit(record.id, prog)

    def _pump(self) -> None:
        to_start: list[DownloadTask] = []
        with self._lock:
            if self._shutting_down:
                return
            queued = sorted(
                (t for t in self._tasks.values() if t.state == "queued" and t.record.id not in self._active),
                key=lambda t: t.record.created_at,
            )
            for task in queued:
                if len(self._active) >= self._max_concurrent:
                    break
                self._active.add(task.record.id)
                to_start.append(task)
        for task in to_start:
            task.start()

    def _task_done(self, task: DownloadTask) -> None:
        with self._lock:
            self._active.discard(task.record.id)
            self._progress[task.record.id] = task.progress()
        self._pump()

    def shutdown(self, timeout: float = 2.5) -> None:
        with self._lock:
            self._shutting_down = True
            tasks = list(self._tasks.values())
        for task in tasks:
            task.interrupt_for_shutdown()
        deadline = time.monotonic() + timeout
        for task in tasks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            task.join(remaining)
