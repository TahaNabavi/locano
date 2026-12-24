"""SQLite connection management and schema migrations.

One connection is shared between threads (guarded by a re-entrant lock), which
is plenty for this app's write volume and avoids ``database is locked`` churn.
WAL mode keeps readers non-blocking.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..paths import database_file

log = logging.getLogger(__name__)

SCHEMA_VERSION = 3

_MIGRATION_1 = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    system_prompt TEXT NOT NULL DEFAULT '',
    preset_id TEXT NOT NULL DEFAULT '',
    settings_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    preset_id TEXT NOT NULL DEFAULT '',
    stats_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    seq INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, seq);
CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at DESC);
CREATE TABLE IF NOT EXISTS presets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    is_builtin INTEGER NOT NULL DEFAULT 0,
    sort_order INTEGER NOT NULL DEFAULT 100,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS model_usage (
    path_key TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    last_loaded_at REAL NOT NULL,
    load_count INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS model_files (
    path_key TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    dir TEXT NOT NULL DEFAULT '',
    name TEXT NOT NULL DEFAULT '',
    size INTEGER NOT NULL DEFAULT 0,
    mtime REAL NOT NULL DEFAULT 0,
    fingerprint TEXT NOT NULL DEFAULT '',
    dup_count INTEGER NOT NULL DEFAULT 1,
    arch TEXT NOT NULL DEFAULT '',
    arch_label TEXT NOT NULL DEFAULT '',
    params_label TEXT NOT NULL DEFAULT '',
    quant TEXT NOT NULL DEFAULT '',
    quant_source TEXT NOT NULL DEFAULT '',
    context_length INTEGER,
    embedding_length INTEGER,
    block_count INTEGER,
    head_count INTEGER,
    head_count_kv TEXT NOT NULL DEFAULT '[]',
    key_length INTEGER,
    value_length INTEGER,
    split_no INTEGER,
    split_count INTEGER,
    tensor_params INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    parse_error TEXT NOT NULL DEFAULT '',
    first_seen REAL NOT NULL DEFAULT 0,
    last_seen REAL NOT NULL DEFAULT 0,
    missing INTEGER NOT NULL DEFAULT 0,
    ignored INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS downloads (
    id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    url TEXT NOT NULL,
    dest_path TEXT NOT NULL,
    size INTEGER NOT NULL DEFAULT 0,
    downloaded INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS metric_sessions (
    session_id TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    ended_at REAL
);
CREATE TABLE IF NOT EXISTS metric_samples (
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    cpu REAL,
    ram_used INTEGER,
    ram_total INTEGER,
    gpu_util REAL,
    gpu_temp REAL,
    vram_used INTEGER,
    vram_total INTEGER,
    server_rss INTEGER,
    gen_tps REAL,
    active_requests INTEGER,
    PRIMARY KEY (session_id, ts)
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_MIGRATION_2 = """
CREATE TABLE IF NOT EXISTS runtime_instances (
    instance_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL DEFAULT '',
    model_name TEXT NOT NULL DEFAULT '',
    model_path TEXT NOT NULL,
    backend_id TEXT NOT NULL DEFAULT 'llama_cpp',
    executable TEXT NOT NULL DEFAULT '',
    host TEXT NOT NULL DEFAULT '127.0.0.1',
    port INTEGER NOT NULL DEFAULT 8080,
    port_auto INTEGER NOT NULL DEFAULT 0,
    args_json TEXT NOT NULL DEFAULT '[]',
    generation_config_json TEXT NOT NULL DEFAULT '{}',
    pid INTEGER,
    started_at REAL,
    last_activity_at REAL,
    status TEXT NOT NULL DEFAULT 'stopped',
    health_status TEXT NOT NULL DEFAULT 'unknown',
    health_detail TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    status_detail TEXT NOT NULL DEFAULT '',
    exit_code INTEGER,
    is_primary INTEGER NOT NULL DEFAULT 0,
    owned_process INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);
"""


_MIGRATION_3 = """
CREATE TABLE IF NOT EXISTS runtime_budgets (
    instance_id TEXT PRIMARY KEY,
    max_ram_bytes INTEGER NOT NULL DEFAULT 0,
    soft_vram_bytes INTEGER NOT NULL DEFAULT 0,
    max_context_length INTEGER NOT NULL DEFAULT 0,
    cpu_threads INTEGER NOT NULL DEFAULT 0,
    gpu_offload INTEGER NOT NULL DEFAULT -1,
    min_free_ram_bytes INTEGER NOT NULL DEFAULT 0,
    priority TEXT NOT NULL DEFAULT 'normal',
    protected INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS resource_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS resource_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    severity TEXT NOT NULL,
    kind TEXT NOT NULL,
    resource TEXT NOT NULL,
    instance_id TEXT NOT NULL DEFAULT '',
    message TEXT NOT NULL DEFAULT '',
    actual REAL,
    threshold REAL,
    unit TEXT NOT NULL DEFAULT '',
    suggestion TEXT NOT NULL DEFAULT '',
    dedupe_key TEXT NOT NULL DEFAULT '',
    acknowledged INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_resource_alerts_ts ON resource_alerts(ts DESC);
CREATE TABLE IF NOT EXISTS resource_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL DEFAULT 'global',
    instance_id TEXT NOT NULL DEFAULT '',
    json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_resource_history_ts ON resource_history(ts DESC);
CREATE INDEX IF NOT EXISTS idx_resource_history_instance ON resource_history(instance_id, ts DESC);
"""


class Database:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or database_file()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None, timeout=10.0
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._migrate()

    def _migrate(self) -> None:
        with self._lock:
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version < 1:
                self._conn.executescript(_MIGRATION_1)
                self._conn.execute("PRAGMA user_version = 1")
                version = 1
                log.info("Database schema migrated to version 1 at %s", self.path)
            if version < 2:
                self._conn.executescript(_MIGRATION_2)
                self._conn.execute("PRAGMA user_version = 2")
                log.info("Database schema migrated to version 2 at %s", self.path)
                version = 2
            if version < 3:
                self._conn.executescript(_MIGRATION_3)
                self._conn.execute("PRAGMA user_version = 3")
                log.info("Database schema migrated to version 3 at %s", self.path)
                version = 3

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, tuple(params))

    def executemany(self, sql: str, seq: Iterable[Iterable[Any]]) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.executemany(sql, [tuple(p) for p in seq])

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)).fetchall())

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchone()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.query_one("SELECT value FROM meta WHERE key = ?", (key,))
        return str(row["value"]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            self._conn.close()
