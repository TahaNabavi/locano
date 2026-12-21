"""Download manager tests against a real local HTTP server with Range support."""

from __future__ import annotations

import hashlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from local_ai_studio.core.errors import DownloadError
from local_ai_studio.data.repositories import DownloadRepo
from local_ai_studio.data.types import DownloadRecord
from local_ai_studio.services.downloads import DownloadManager, DownloadProgress
from tests.helpers import direct, wait_until


class RangeServer:
    def __init__(
        self,
        payload: bytes,
        *,
        delay: float = 0.0,
        chunk: int = 32768,
        ignore_range: bool = False,
        status: int | None = None,
    ) -> None:
        self.payload = payload
        self.delay = delay
        self.chunk = chunk
        self.ignore_range = ignore_range
        self.status = status
        self.requests: list[tuple[str, str | None, str | None]] = []
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:  # silence test output
                pass

            def do_GET(self) -> None:  # noqa: N802
                with owner._lock:
                    owner.requests.append(
                        (self.path, self.headers.get("Range"), self.headers.get("Authorization"))
                    )
                if owner.status is not None:
                    self.send_response(owner.status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start = 0
                range_header = self.headers.get("Range")
                if range_header and not owner.ignore_range and range_header.startswith("bytes="):
                    try:
                        start = int(range_header.split("=", 1)[1].split("-", 1)[0])
                    except ValueError:
                        start = 0
                if start >= len(owner.payload):
                    self.send_response(416)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = owner.payload[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                if start:
                    self.send_header(
                        "Content-Range", f"bytes {start}-{len(owner.payload) - 1}/{len(owner.payload)}"
                    )
                self.end_headers()
                try:
                    for index in range(0, len(body), owner.chunk):
                        self.wfile.write(body[index : index + owner.chunk])
                        self.wfile.flush()
                        if owner.delay:
                            time.sleep(owner.delay)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        last_error: OSError | None = None
        for _attempt in range(30):
            try:
                self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                break
            except OSError as exc:  # Windows occasionally hands out a blocked ephemeral port
                last_error = exc
                time.sleep(0.05)
        else:
            raise AssertionError(f"Could not bind test HTTP server: {last_error}")
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def url(self, path: str = "/model.gguf") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(2.0)


@pytest.fixture()
def servers():
    created: list[RangeServer] = []

    def make(payload: bytes, **kwargs) -> RangeServer:
        server = RangeServer(payload, **kwargs)
        created.append(server)
        return server

    yield make
    for server in created:
        server.close()


class ManagerHarness:
    def __init__(self, db, tmp_path: Path) -> None:
        self.repo = DownloadRepo(db)
        self.tmp_path = tmp_path
        self.manager = DownloadManager(self.repo)
        self.completed: list[tuple[str, str]] = []
        self.failed: list[tuple[str, str]] = []
        self.statuses: list[tuple[str, str]] = []
        self.progress: list[tuple[str, DownloadProgress]] = []
        direct(self.manager.completed, lambda i, p: self.completed.append((i, p)))
        direct(self.manager.failed, lambda i, e: self.failed.append((i, e)))
        direct(self.manager.status_changed, lambda i, s: self.statuses.append((i, s)))
        direct(self.manager.progress, lambda i, p: self.progress.append((i, p)))

    def enqueue(self, server: RangeServer, payload: bytes, *, sha: str = "", size: int | None = None, filename: str = "model.gguf"):
        return self.manager.enqueue(
            repo_id="owner/model",
            filename=filename,
            url=server.url(),
            size=len(payload) if size is None else size,
            sha256=sha,
            dest_dir=str(self.tmp_path / "downloads"),
        )

    def close(self) -> None:
        self.manager.shutdown(3.0)


@pytest.fixture()
def harness(db, tmp_path):
    created: list[ManagerHarness] = []

    def make() -> ManagerHarness:
        item = ManagerHarness(db, tmp_path)
        created.append(item)
        return item

    yield make
    for item in created:
        item.close()


def _payload(size: int = 256 * 1024) -> bytes:
    pattern = bytes(range(256))
    return (pattern * (size // len(pattern) + 1))[:size]


def test_download_completes_and_verifies_sha(harness, servers, tmp_path):
    payload = _payload()
    sha = hashlib.sha256(payload).hexdigest()
    server = servers(payload)
    h = harness()

    record = h.enqueue(server, payload, sha=sha)
    wait_until(lambda: record.status == "completed", 20.0, message="download completion")

    dest = Path(record.dest_path)
    assert dest.read_bytes() == payload
    assert not Path(record.part_path).exists()
    assert record.downloaded == len(payload)
    assert record.size == len(payload)
    assert h.completed and h.completed[0][0] == record.id
    assert h.failed == []
    assert any(status == "verifying" for _id, status in h.statuses)
    assert h.manager.progress_for(record.id).status == "completed"
    assert h.repo.get(record.id).status == "completed"

    # Re-verifying a completed file reports a checksum match.
    verified: list[tuple[str, bool, str]] = []
    done = threading.Event()
    direct(h.manager.verified, lambda i, ok, message: (verified.append((i, ok, message)), done.set()))
    h.manager.verify(record.id)
    assert done.wait(10.0)
    assert verified[0][1] is True
    assert "matches" in verified[0][2]


def test_download_resumes_from_partial_file(harness, servers):
    payload = _payload(200_000)
    server = servers(payload)
    h = harness()

    # Simulate a partial download left by a previous session.
    dest_root = h.tmp_path / "downloads" / "owner" / "model"
    dest_root.mkdir(parents=True)
    part = dest_root / "model.gguf.part"
    part.write_bytes(payload[:50_000])

    record = h.enqueue(server, payload)
    wait_until(lambda: record.status == "completed", 20.0, message="resumed download")
    assert Path(record.dest_path).read_bytes() == payload
    ranges = [entry[1] for entry in server.requests]
    assert any(value and value.startswith("bytes=50000-") for value in ranges)


def test_download_pause_and_resume(harness, servers):
    payload = _payload(4 * 1024 * 1024)
    server = servers(payload, delay=0.01, chunk=32768)
    h = harness()
    record = h.enqueue(server, payload)

    wait_until(lambda: record.downloaded > 0, 10.0, message="first bytes")
    h.manager.pause(record.id)
    wait_until(lambda: record.status == "paused", 5.0, message="paused state")

    part = Path(record.part_path)
    size_at_pause = part.stat().st_size if part.exists() else 0
    time.sleep(0.2)
    size_later = part.stat().st_size if part.exists() else 0
    assert size_later <= size_at_pause + 32768
    assert record.status == "paused"

    h.manager.resume(record.id)
    wait_until(lambda: record.status == "completed", 30.0, message="resumed completion")
    assert Path(record.dest_path).read_bytes() == payload


def test_download_cancel_removes_partial_data(harness, servers):
    payload = _payload(4 * 1024 * 1024)
    server = servers(payload, delay=0.01, chunk=32768)
    h = harness()
    record = h.enqueue(server, payload)

    wait_until(lambda: record.downloaded > 0, 10.0, message="first bytes")
    h.manager.cancel(record.id)
    wait_until(lambda: record.status == "cancelled", 10.0, message="cancelled state")
    assert not Path(record.part_path).exists()
    assert not Path(record.dest_path).exists()
    assert record.downloaded == 0


def test_checksum_mismatch_fails_and_discards_file(harness, servers):
    payload = _payload(32_768)
    server = servers(payload)
    h = harness()
    record = h.enqueue(server, payload, sha=hashlib.sha256(b"different").hexdigest())

    wait_until(lambda: record.status == "failed", 20.0, message="checksum failure")
    assert "Checksum mismatch" in record.error
    assert not Path(record.part_path).exists()
    assert not Path(record.dest_path).exists()
    assert h.failed and h.failed[0][0] == record.id


def test_size_mismatch_fails(harness, servers):
    payload = _payload(32_768)
    server = servers(payload)
    h = harness()
    record = h.enqueue(server, payload, size=len(payload) + 100)

    wait_until(lambda: record.status == "failed", 20.0, message="size failure")
    assert "closed early" in record.error


def test_http_error_is_reported(harness, servers):
    payload = b"data"
    server = servers(payload, status=404)
    h = harness()
    record = h.enqueue(server, payload)
    wait_until(lambda: record.status == "failed", 20.0, message="http failure")
    assert "404" in record.error


def test_enqueue_rejects_unsafe_paths_and_urls(harness, servers, tmp_path):
    server = servers(b"x")
    h = harness()
    base = dict(repo_id="owner/model", url=server.url(), size=1, sha256="", dest_dir=str(tmp_path / "d"))
    for filename in ("../evil.gguf", "sub/../evil.gguf", "C:\\evil.gguf", ""):
        with pytest.raises(DownloadError):
            h.manager.enqueue(filename=filename, **base)
    with pytest.raises(DownloadError):
        h.manager.enqueue(filename="model.gguf", repo_id="owner/model", url="ftp://x/y", size=1, sha256="", dest_dir=str(tmp_path / "d"))


def test_duplicate_enqueue_is_rejected(harness, servers):
    payload = _payload(2 * 1024 * 1024)
    server = servers(payload, delay=0.01)
    h = harness()
    first = h.enqueue(server, payload)
    with pytest.raises(DownloadError, match="already in the download list"):
        h.enqueue(server, payload)
    h.manager.cancel(first.id)


def test_existing_complete_file_is_reused(harness, servers, tmp_path):
    payload = _payload(4096)
    server = servers(payload)
    h = harness()
    dest = tmp_path / "downloads" / "owner" / "model" / "model.gguf"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(payload)

    record = h.enqueue(server, payload)
    assert record.status == "completed"
    assert record.downloaded == len(payload)
    assert server.requests == []


def test_remove_completed_download(harness, servers):
    payload = _payload(4096)
    server = servers(payload)
    h = harness()
    record = h.enqueue(server, payload)
    wait_until(lambda: record.status == "completed", 20.0)
    h.manager.remove(record.id)
    assert h.manager.get(record.id) is None
    assert h.repo.get(record.id) is None


def test_active_download_cannot_be_removed(harness, servers):
    payload = _payload(2 * 1024 * 1024)
    server = servers(payload, delay=0.01)
    h = harness()
    record = h.enqueue(server, payload)
    with pytest.raises(DownloadError, match="Cancel"):
        h.manager.remove(record.id)
    h.manager.cancel(record.id)


def test_manager_restores_paused_downloads_from_database(db, tmp_path, servers):
    repo = DownloadRepo(db)
    payload = _payload(10_000)
    server = servers(payload)
    dest = tmp_path / "downloads" / "owner" / "model" / "model.gguf"
    dest.parent.mkdir(parents=True)
    part = Path(str(dest) + ".part")
    part.write_bytes(payload[:1000])
    now = time.time()
    repo.save(
        DownloadRecord(
            id="d_restored",
            repo_id="owner/model",
            filename="model.gguf",
            url=server.url(),
            dest_path=str(dest),
            size=len(payload),
            downloaded=0,
            status="downloading",
            created_at=now,
            updated_at=now,
        )
    )

    manager = DownloadManager(repo)
    try:
        restored = manager.get("d_restored")
        assert restored.status == "paused"
        assert restored.downloaded == 1000
        assert repo.get("d_restored").status == "paused"
    finally:
        manager.shutdown(2.0)


def test_download_progress_fraction():
    assert DownloadProgress(id="d", status="downloading", downloaded=50, size=100).fraction == 0.5
    assert DownloadProgress(id="d", status="downloading", downloaded=0, size=0).fraction == 0.0
    assert DownloadProgress(id="d", status="completed", downloaded=0, size=0).fraction == 1.0
    assert DownloadProgress(id="d", status="verifying", verify_fraction=0.25).fraction == 0.25
    assert DownloadProgress(id="d", status="downloading", downloaded=200, size=100).fraction == 1.0
