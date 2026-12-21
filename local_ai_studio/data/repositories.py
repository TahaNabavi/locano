"""Repository layer: typed access to conversations, presets, model cache, downloads, metrics."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from typing import Any

from .database import Database
from .types import BUILTIN_PRESETS, Conversation, DownloadRecord, GenerationParams, Message, Preset

log = logging.getLogger(__name__)

DEFAULT_TITLE = "New chat"


def _norm_title(text: str, limit: int = 48) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return "New chat"
    if len(clean) > limit:
        clean = clean[: limit - 1].rstrip() + "…"
    return clean


class ConversationRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def _to_conv(self, row: sqlite3.Row, stats: tuple[int, str] | None = None) -> Conversation:
        try:
            raw_settings = json.loads(row["settings_json"] or "{}")
        except ValueError:
            raw_settings = {}
        params_raw = raw_settings.get("params") if isinstance(raw_settings, dict) else None
        try:
            params = GenerationParams.model_validate(params_raw or {})
        except Exception:
            params = GenerationParams()
        return Conversation(
            id=row["id"],
            title=row["title"] or DEFAULT_TITLE,
            model=row["model"] or "",
            system_prompt=row["system_prompt"] or "",
            preset_id=row["preset_id"] or "",
            params=params,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=stats[0] if stats else 0,
            preview=stats[1] if stats else "",
        )

    def list(self, search: str = "") -> list[Conversation]:
        stats: dict[str, tuple[int, str]] = {}
        for row in self.db.query(
            "SELECT conversation_id, COUNT(*) AS n, "
            "COALESCE((SELECT content FROM messages m2 WHERE m2.conversation_id = m.conversation_id "
            "ORDER BY seq DESC LIMIT 1), '') AS last_content "
            "FROM messages m GROUP BY conversation_id"
        ):
            stats[row["conversation_id"]] = (row["n"], " ".join((row["last_content"] or "").split())[:120])
        term = search.strip()
        if term:
            like = f"%{term}%"
            rows = self.db.query(
                "SELECT * FROM conversations c WHERE c.title LIKE ? OR EXISTS ("
                "SELECT 1 FROM messages m WHERE m.conversation_id = c.id AND m.content LIKE ?) "
                "ORDER BY c.updated_at DESC",
                (like, like),
            )
        else:
            rows = self.db.query("SELECT * FROM conversations ORDER BY updated_at DESC")
        return [self._to_conv(r, stats.get(r["id"])) for r in rows]

    def get(self, conv_id: str) -> Conversation | None:
        row = self.db.query_one("SELECT * FROM conversations WHERE id = ?", (conv_id,))
        if not row:
            return None
        count_row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?", (conv_id,)
        )
        return self._to_conv(row, (count_row["n"] if count_row else 0, ""))

    def create(
        self,
        model: str = "",
        system_prompt: str = "",
        preset_id: str = "",
        params: GenerationParams | None = None,
        title: str = DEFAULT_TITLE,
    ) -> Conversation:
        now = time.time()
        conv = Conversation(
            id="c_" + uuid.uuid4().hex[:16],
            title=title or DEFAULT_TITLE,
            model=model,
            system_prompt=system_prompt,
            preset_id=preset_id,
            params=params or GenerationParams(),
            created_at=now,
            updated_at=now,
        )
        self.db.execute(
            "INSERT INTO conversations(id, title, model, system_prompt, preset_id, settings_json, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (
                conv.id,
                conv.title,
                conv.model,
                conv.system_prompt,
                conv.preset_id,
                json.dumps({"params": conv.params.model_dump()}),
                conv.created_at,
                conv.updated_at,
            ),
        )
        return conv

    def update(self, conv: Conversation, touch: bool = True) -> None:
        if touch:
            conv.updated_at = time.time()
        self.db.execute(
            "UPDATE conversations SET title = ?, model = ?, system_prompt = ?, preset_id = ?, "
            "settings_json = ?, updated_at = ? WHERE id = ?",
            (
                conv.title or DEFAULT_TITLE,
                conv.model,
                conv.system_prompt,
                conv.preset_id,
                json.dumps({"params": conv.params.model_dump()}),
                conv.updated_at,
                conv.id,
            ),
        )

    def rename(self, conv_id: str, title: str) -> None:
        self.db.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (_norm_title(title) if title.strip() else DEFAULT_TITLE, time.time(), conv_id),
        )

    def set_params(self, conv_id: str, params: GenerationParams, preset_id: str | None = None) -> None:
        row = self.db.query_one("SELECT settings_json FROM conversations WHERE id = ?", (conv_id,))
        if not row:
            return
        try:
            settings = json.loads(row["settings_json"] or "{}")
        except ValueError:
            settings = {}
        settings["params"] = params.model_dump()
        if preset_id is not None:
            self.db.execute(
                "UPDATE conversations SET settings_json = ?, preset_id = ? WHERE id = ?",
                (json.dumps(settings), preset_id, conv_id),
            )
        else:
            self.db.execute(
                "UPDATE conversations SET settings_json = ? WHERE id = ?",
                (json.dumps(settings), conv_id),
            )

    def delete(self, conv_id: str) -> None:
        self.db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))

    def messages(self, conv_id: str) -> list[Message]:
        rows = self.db.query(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY seq ASC, created_at ASC",
            (conv_id,),
        )
        out: list[Message] = []
        for row in rows:
            try:
                stats = json.loads(row["stats_json"] or "{}")
            except ValueError:
                stats = {}
            out.append(
                Message(
                    id=row["id"],
                    conversation_id=row["conversation_id"],
                    role=row["role"],
                    content=row["content"],
                    model=row["model"] or "",
                    preset_id=row["preset_id"] or "",
                    stats=stats if isinstance(stats, dict) else {},
                    created_at=row["created_at"],
                    seq=row["seq"],
                )
            )
        return out

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        model: str = "",
        preset_id: str = "",
        stats: dict[str, Any] | None = None,
    ) -> Message:
        now = time.time()
        next_seq_row = self.db.query_one(
            "SELECT COALESCE(MAX(seq), -1) + 1 AS next FROM messages WHERE conversation_id = ?",
            (conv_id,),
        )
        seq = int(next_seq_row["next"]) if next_seq_row else 0
        msg = Message(
            id="m_" + uuid.uuid4().hex[:16],
            conversation_id=conv_id,
            role=role,  # type: ignore[arg-type]
            content=content,
            model=model,
            preset_id=preset_id,
            stats=stats or {},
            created_at=now,
            seq=seq,
        )
        self.db.execute(
            "INSERT INTO messages(id, conversation_id, role, content, model, preset_id, stats_json, created_at, seq) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (
                msg.id,
                conv_id,
                role,
                content,
                model,
                preset_id,
                json.dumps(stats or {}),
                now,
                seq,
            ),
        )
        conv_row = self.db.query_one("SELECT title FROM conversations WHERE id = ?", (conv_id,))
        if conv_row is not None:
            title = conv_row["title"] or DEFAULT_TITLE
            if role == "user" and title == DEFAULT_TITLE:
                title = _norm_title(content)
            self.db.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, now, conv_id),
            )
        return msg

    def update_message(
        self, message_id: str, content: str, stats: dict[str, Any] | None = None
    ) -> None:
        if stats is None:
            self.db.execute("UPDATE messages SET content = ? WHERE id = ?", (content, message_id))
        else:
            self.db.execute(
                "UPDATE messages SET content = ?, stats_json = ? WHERE id = ?",
                (content, json.dumps(stats), message_id),
            )

    def delete_message(self, message_id: str) -> None:
        self.db.execute("DELETE FROM messages WHERE id = ?", (message_id,))

    def delete_messages_from_seq(self, conv_id: str, seq: int) -> None:
        self.db.execute(
            "DELETE FROM messages WHERE conversation_id = ? AND seq >= ?", (conv_id, seq)
        )

    def delete_messages_after(self, conv_id: str, seq: int) -> None:
        self.db.execute(
            "DELETE FROM messages WHERE conversation_id = ? AND seq > ?", (conv_id, seq)
        )

    def clear_messages(self, conv_id: str) -> None:
        self.db.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
        self.db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (time.time(), conv_id))


class PresetRepo:
    def __init__(self, db: Database) -> None:
        self.db = db
        self.ensure_builtins()

    def ensure_builtins(self) -> None:
        now = time.time()
        for item in BUILTIN_PRESETS:
            self.db.execute(
                "INSERT OR IGNORE INTO presets(id, name, description, params_json, is_builtin, sort_order, created_at, updated_at) "
                "VALUES(?,?,?,?,1,?,?,?)",
                (
                    item["id"],
                    item["name"],
                    item["description"],
                    json.dumps(item["params"].model_dump()),
                    item["sort_order"],
                    now,
                    now,
                ),
            )

    def _to_preset(self, row: sqlite3.Row) -> Preset:
        try:
            params = GenerationParams.model_validate(json.loads(row["params_json"] or "{}"))
        except Exception:
            params = GenerationParams()
        return Preset(
            id=row["id"],
            name=row["name"],
            description=row["description"] or "",
            params=params,
            is_builtin=bool(row["is_builtin"]),
            sort_order=row["sort_order"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list(self) -> list[Preset]:
        rows = self.db.query("SELECT * FROM presets ORDER BY sort_order ASC, created_at ASC")
        return [self._to_preset(r) for r in rows]

    def get(self, preset_id: str) -> Preset | None:
        row = self.db.query_one("SELECT * FROM presets WHERE id = ?", (preset_id,))
        return self._to_preset(row) if row else None

    def create(self, name: str, description: str, params: GenerationParams) -> Preset:
        clean_name = " ".join(name.strip().split())[:60] or "Untitled preset"
        now = time.time()
        preset = Preset(
            id="p_" + uuid.uuid4().hex[:12],
            name=clean_name,
            description=description.strip()[:240],
            params=params,
            is_builtin=False,
            sort_order=100,
            created_at=now,
            updated_at=now,
        )
        self.db.execute(
            "INSERT INTO presets(id, name, description, params_json, is_builtin, sort_order, created_at, updated_at) "
            "VALUES(?,?,?,?,0,100,?,?)",
            (preset.id, preset.name, preset.description, json.dumps(params.model_dump()), now, now),
        )
        return preset

    def update(self, preset: Preset) -> Preset:
        clean_name = " ".join(preset.name.strip().split())[:60] or "Untitled preset"
        preset.name = clean_name
        preset.description = preset.description.strip()[:240]
        preset.updated_at = time.time()
        self.db.execute(
            "UPDATE presets SET name = ?, description = ?, params_json = ?, updated_at = ? WHERE id = ?",
            (
                preset.name,
                preset.description,
                json.dumps(preset.params.model_dump()),
                preset.updated_at,
                preset.id,
            ),
        )
        return preset

    def duplicate(self, preset_id: str) -> Preset | None:
        source = self.get(preset_id)
        if not source:
            return None
        base_name = f"{source.name} (copy)"
        existing = {p.name for p in self.list()}
        name = base_name
        counter = 2
        while name in existing:
            name = f"{base_name} {counter}"
            counter += 1
        return self.create(name, source.description, source.params.model_copy(deep=True))

    def delete(self, preset_id: str) -> bool:
        preset = self.get(preset_id)
        if not preset or preset.is_builtin:
            return False
        self.db.execute("DELETE FROM presets WHERE id = ?", (preset_id,))
        return True

    def next_fallback(self, exclude_id: str = "") -> Preset | None:
        for candidate in self.list():
            if candidate.id != exclude_id:
                return candidate
        return None


class UsageRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def touch(self, path_key: str, path: str, display_name: str) -> None:
        now = time.time()
        self.db.execute(
            "INSERT INTO model_usage(path_key, path, display_name, last_loaded_at, load_count) "
            "VALUES(?,?,?,?,1) ON CONFLICT(path_key) DO UPDATE SET path = excluded.path, "
            "display_name = excluded.display_name, last_loaded_at = excluded.last_loaded_at, "
            "load_count = model_usage.load_count + 1",
            (path_key, path, display_name, now),
        )

    def recent(self, limit: int = 8) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT * FROM model_usage ORDER BY last_loaded_at DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]

    def all(self) -> dict[str, dict[str, Any]]:
        return {r["path_key"]: dict(r) for r in self.db.query("SELECT * FROM model_usage")}


class ModelFileRepo:
    FIELDS = (
        "path_key", "path", "dir", "name", "size", "mtime", "fingerprint", "dup_count",
        "arch", "arch_label", "params_label", "quant", "quant_source", "context_length",
        "embedding_length", "block_count", "head_count", "head_count_kv", "key_length",
        "value_length", "split_no", "split_count", "tensor_params", "metadata_json",
        "parse_error", "first_seen", "last_seen", "missing", "ignored",
    )

    def __init__(self, db: Database) -> None:
        self.db = db

    def all_rows(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.query("SELECT * FROM model_files")]

    def upsert(self, entry: dict[str, Any]) -> None:
        data = {k: entry.get(k) for k in self.FIELDS}
        data["head_count_kv"] = entry.get("head_count_kv", "[]")
        data["metadata_json"] = entry.get("metadata_json", "{}")
        data["dup_count"] = entry.get("dup_count", 1)
        data["missing"] = entry.get("missing", 0)
        data["ignored"] = entry.get("ignored", 0)
        placeholders = ",".join("?" for _ in self.FIELDS)
        updates = ",".join(f"{f}=excluded.{f}" for f in self.FIELDS if f not in ("path_key", "first_seen"))
        self.db.execute(
            f"INSERT INTO model_files({','.join(self.FIELDS)}) VALUES({placeholders}) "
            f"ON CONFLICT(path_key) DO UPDATE SET {updates}",
            [data[f] for f in self.FIELDS],
        )

    def upsert_many(self, entries: list[dict[str, Any]]) -> None:
        for entry in entries:
            self.upsert(entry)

    def set_missing(self, seen_keys: set[str]) -> None:
        if not seen_keys:
            self.db.execute("UPDATE model_files SET missing = 1 WHERE ignored = 0")
            return
        rows = self.db.query("SELECT path_key FROM model_files WHERE ignored = 0")
        stale = [(r["path_key"],) for r in rows if r["path_key"] not in seen_keys]
        if stale:
            self.db.executemany("UPDATE model_files SET missing = 1 WHERE path_key = ?", stale)

    def delete(self, path_key: str) -> None:
        self.db.execute("DELETE FROM model_files WHERE path_key = ?", (path_key,))

    def set_ignored(self, path_key: str, ignored: bool = True) -> None:
        self.db.execute("UPDATE model_files SET ignored = ?, missing = ? WHERE path_key = ?", (1 if ignored else 0, 1 if ignored else 0, path_key))


class DownloadRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, rec: DownloadRecord) -> None:
        rec.updated_at = time.time()
        self.db.execute(
            "INSERT INTO downloads(id, repo_id, filename, url, dest_path, size, downloaded, sha256, status, error, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET downloaded=excluded.downloaded, "
            "size=excluded.size, status=excluded.status, error=excluded.error, updated_at=excluded.updated_at, "
            "dest_path=excluded.dest_path, url=excluded.url, sha256=excluded.sha256",
            (
                rec.id, rec.repo_id, rec.filename, rec.url, rec.dest_path, rec.size,
                rec.downloaded, rec.sha256, rec.status, rec.error, rec.created_at, rec.updated_at,
            ),
        )

    def get(self, download_id: str) -> DownloadRecord | None:
        row = self.db.query_one("SELECT * FROM downloads WHERE id = ?", (download_id,))
        return self._to_record(row) if row else None

    def list(self) -> list[DownloadRecord]:
        return [self._to_record(r) for r in self.db.query("SELECT * FROM downloads ORDER BY created_at DESC")]

    def delete(self, download_id: str) -> None:
        self.db.execute("DELETE FROM downloads WHERE id = ?", (download_id,))

    def mark_interrupted(self) -> None:
        self.db.execute(
            "UPDATE downloads SET status = 'paused', error = '' WHERE status IN ('queued','downloading','verifying')"
        )

    @staticmethod
    def _to_record(row: sqlite3.Row) -> DownloadRecord:
        return DownloadRecord(
            id=row["id"],
            repo_id=row["repo_id"],
            filename=row["filename"],
            url=row["url"],
            dest_path=row["dest_path"],
            size=row["size"] or 0,
            downloaded=row["downloaded"] or 0,
            sha256=row["sha256"] or "",
            status=row["status"] or "queued",
            error=row["error"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class MetricsRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def start_session(self, session_id: str, started_at: float) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO metric_sessions(session_id, started_at, ended_at) VALUES(?,?,NULL)",
            (session_id, started_at),
        )

    def end_session(self, session_id: str, ended_at: float | None = None) -> None:
        self.db.execute(
            "UPDATE metric_sessions SET ended_at = ? WHERE session_id = ?",
            (ended_at or time.time(), session_id),
        )

    def add_samples(self, session_id: str, samples: list[dict[str, Any]]) -> None:
        if not samples:
            return
        self.db.executemany(
            "INSERT OR REPLACE INTO metric_samples(session_id, ts, cpu, ram_used, ram_total, gpu_util, "
            "gpu_temp, vram_used, vram_total, server_rss, gen_tps, active_requests) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    session_id, s["ts"], s.get("cpu"), s.get("ram_used"), s.get("ram_total"),
                    s.get("gpu_util"), s.get("gpu_temp"), s.get("vram_used"), s.get("vram_total"),
                    s.get("server_rss"), s.get("gen_tps"), s.get("active_requests"),
                )
                for s in samples
            ],
        )

    def list_sessions(self, limit: int = 12) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT s.session_id, s.started_at, s.ended_at, COUNT(m.ts) AS samples, "
            "MIN(m.ts) AS first_ts, MAX(m.ts) AS last_ts FROM metric_sessions s "
            "LEFT JOIN metric_samples m ON m.session_id = s.session_id "
            "GROUP BY s.session_id ORDER BY s.started_at DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in rows]

    def fetch_session(self, session_id: str) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT * FROM metric_samples WHERE session_id = ? ORDER BY ts ASC", (session_id,)
        )
        return [dict(r) for r in rows]

    def prune(self, keep: int = 10) -> None:
        sessions = self.list_sessions(limit=200)
        for stale in sessions[keep:]:
            self.db.execute("DELETE FROM metric_samples WHERE session_id = ?", (stale["session_id"],))
            self.db.execute("DELETE FROM metric_sessions WHERE session_id = ?", (stale["session_id"],))
