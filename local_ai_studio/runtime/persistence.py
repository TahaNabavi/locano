"""SQLite persistence for runtime instance configuration and status.

Uses the application's existing SQLite database (schema migration 2 in
``data/database.py``); no separate store or database is introduced.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from ..data.database import Database
from .budgets import (
    AlertThresholds,
    GlobalResourcePolicy,
    IdleUnloadPolicy,
    InstanceBudget,
    MonitoringSettings,
    SchedulerPolicy,
)
from .models import InstanceRecord, InstanceSpec
from .state import coerce_status

log = logging.getLogger(__name__)


class RuntimeInstanceRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    # ---- conversion ---------------------------------------------------------------

    def _to_record(self, row: Any) -> InstanceRecord:
        try:
            config = json.loads(row["generation_config_json"] or "{}")
        except (TypeError, ValueError):
            config = {}
        if not isinstance(config, dict):
            config = {}
        try:
            args = json.loads(row["args_json"] or "[]")
        except (TypeError, ValueError):
            args = []
        if not isinstance(args, list):
            args = []
        spec = InstanceSpec(
            instance_id=str(row["instance_id"]),
            model_id=str(row["model_id"] or ""),
            model_name=str(row["model_name"] or ""),
            model_path=str(row["model_path"] or ""),
            backend_id=str(row["backend_id"] or "llama_cpp"),
            executable=str(row["executable"] or ""),
            host=str(row["host"] or "127.0.0.1"),
            port=int(row["port"] or 0),
            port_auto=bool(row["port_auto"]),
            **InstanceSpec.from_generation_config(config),
        )
        health_status = str(row["health_status"] or "unknown")
        health_ok: bool | None = None
        if health_status == "healthy":
            health_ok = True
        elif health_status == "unhealthy":
            health_ok = False
        record = InstanceRecord(
            instance_id=spec.instance_id,
            spec=spec,
            status=coerce_status(row["status"]),
            pid=int(row["pid"]) if row["pid"] is not None else None,
            started_at=float(row["started_at"]) if row["started_at"] is not None else None,
            last_activity_at=(
                float(row["last_activity_at"]) if row["last_activity_at"] is not None else None
            ),
            health_ok=health_ok,
            health_detail=str(row["health_detail"] or ""),
            last_error=str(row["last_error"] or ""),
            status_detail=str(row["status_detail"] or ""),
            exit_code=int(row["exit_code"]) if row["exit_code"] is not None else None,
            launch_args=[str(item) for item in args],
            is_primary=bool(row["is_primary"]),
            owned_process=bool(row["owned_process"]),
            created_at=float(row["created_at"] or 0.0),
            updated_at=float(row["updated_at"] or 0.0),
        )
        try:
            record.runtime = spec.runtime_config() if spec.port else None
        except Exception:
            record.runtime = None
        return record

    # ---- queries ------------------------------------------------------------------

    def list_all(self) -> list[InstanceRecord]:
        rows = self.db.query(
            "SELECT * FROM runtime_instances ORDER BY is_primary DESC, created_at ASC, instance_id ASC"
        )
        return [self._to_record(row) for row in rows]

    def get(self, instance_id: str) -> InstanceRecord | None:
        row = self.db.query_one(
            "SELECT * FROM runtime_instances WHERE instance_id = ?", (instance_id,)
        )
        return self._to_record(row) if row is not None else None

    # ---- writes -------------------------------------------------------------------

    def save(self, record: InstanceRecord) -> None:
        spec = record.spec
        now = time.time()
        record.updated_at = now
        self.db.execute(
            """
            INSERT INTO runtime_instances (
                instance_id, model_id, model_name, model_path, backend_id, executable,
                host, port, port_auto, args_json, generation_config_json, pid, started_at,
                last_activity_at, status, health_status, health_detail, last_error,
                status_detail, exit_code, is_primary, owned_process, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(instance_id) DO UPDATE SET
                model_id = excluded.model_id,
                model_name = excluded.model_name,
                model_path = excluded.model_path,
                backend_id = excluded.backend_id,
                executable = excluded.executable,
                host = excluded.host,
                port = excluded.port,
                port_auto = excluded.port_auto,
                args_json = excluded.args_json,
                generation_config_json = excluded.generation_config_json,
                pid = excluded.pid,
                started_at = excluded.started_at,
                last_activity_at = excluded.last_activity_at,
                status = excluded.status,
                health_status = excluded.health_status,
                health_detail = excluded.health_detail,
                last_error = excluded.last_error,
                status_detail = excluded.status_detail,
                exit_code = excluded.exit_code,
                is_primary = excluded.is_primary,
                owned_process = excluded.owned_process,
                updated_at = excluded.updated_at
            """,
            (
                record.instance_id,
                spec.model_id,
                spec.model_name,
                spec.model_path,
                spec.backend_id,
                spec.executable,
                spec.host,
                int(spec.port or 0),
                1 if spec.port_auto else 0,
                json.dumps(list(record.launch_args), ensure_ascii=False),
                json.dumps(spec.generation_config, ensure_ascii=False),
                record.pid,
                record.started_at,
                record.last_activity_at,
                record.status_enum.value,
                record.health_status,
                record.health_detail,
                record.last_error,
                record.status_detail,
                record.exit_code,
                1 if record.is_primary else 0,
                1 if record.owned_process else 0,
                record.created_at,
                now,
            ),
        )

    def delete(self, instance_id: str) -> None:
        self.db.execute(
            "DELETE FROM runtime_instances WHERE instance_id = ?", (instance_id,)
        )


class ResourceRepository:
    """Persistent resource policies, budgets, alerts and bounded history.

    All policies have safe defaults and are only written when explicitly saved;
    reading a missing row never overwrites user data.
    """

    KEY_GLOBAL = "global_policy"
    KEY_ALERTS = "alert_thresholds"
    KEY_SCHEDULER = "scheduler_policy"
    KEY_IDLE = "idle_unload_policy"
    KEY_MONITORING = "monitoring_settings"

    def __init__(self, db: Database) -> None:
        self.db = db

    # ---- generic JSON settings ------------------------------------------------

    def _get_json(self, key: str) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT value_json FROM resource_settings WHERE key = ?", (key,)
        )
        if row is None:
            return None
        try:
            value = json.loads(row["value_json"] or "{}")
        except (TypeError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def _set_json(self, key: str, value: dict[str, Any]) -> None:
        self.db.execute(
            """
            INSERT INTO resource_settings (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
            """,
            (key, json.dumps(value, ensure_ascii=False), time.time()),
        )

    def has_setting(self, key: str) -> bool:
        return self._get_json(key) is not None

    # ---- policies -------------------------------------------------------------

    def load_global_policy(self) -> GlobalResourcePolicy:
        return GlobalResourcePolicy.from_dict(self._get_json(self.KEY_GLOBAL))

    def save_global_policy(self, policy: GlobalResourcePolicy) -> None:
        self._set_json(self.KEY_GLOBAL, policy.to_dict())

    def load_alert_thresholds(self) -> AlertThresholds:
        return AlertThresholds.from_dict(self._get_json(self.KEY_ALERTS))

    def save_alert_thresholds(self, thresholds: AlertThresholds) -> None:
        self._set_json(self.KEY_ALERTS, thresholds.to_dict())

    def load_scheduler_policy(self) -> SchedulerPolicy:
        return SchedulerPolicy.from_dict(self._get_json(self.KEY_SCHEDULER))

    def save_scheduler_policy(self, policy: SchedulerPolicy) -> None:
        self._set_json(self.KEY_SCHEDULER, policy.to_dict())

    def load_idle_policy(self) -> IdleUnloadPolicy:
        return IdleUnloadPolicy.from_dict(self._get_json(self.KEY_IDLE))

    def save_idle_policy(self, policy: IdleUnloadPolicy) -> None:
        self._set_json(self.KEY_IDLE, policy.to_dict())

    def load_monitoring_settings(self) -> MonitoringSettings:
        return MonitoringSettings.from_dict(self._get_json(self.KEY_MONITORING))

    def save_monitoring_settings(self, settings: MonitoringSettings) -> None:
        self._set_json(self.KEY_MONITORING, settings.to_dict())

    # ---- per-instance budgets -------------------------------------------------

    def _row_to_budget(self, row: Any) -> InstanceBudget:
        return InstanceBudget(
            instance_id=str(row["instance_id"]),
            max_ram_bytes=row["max_ram_bytes"] or None,
            soft_vram_bytes=row["soft_vram_bytes"] or None,
            max_context_length=row["max_context_length"] or None,
            cpu_threads=row["cpu_threads"] or None,
            gpu_offload=row["gpu_offload"] if row["gpu_offload"] is not None and row["gpu_offload"] >= 0 else None,
            min_free_system_memory_bytes=row["min_free_ram_bytes"] or None,
            priority=str(row["priority"] or "normal"),
            protected=bool(row["protected"]),
            updated_at=float(row["updated_at"] or 0.0),
        )

    def list_budgets(self) -> list[InstanceBudget]:
        rows = self.db.query("SELECT * FROM runtime_budgets ORDER BY instance_id ASC")
        return [self._row_to_budget(row) for row in rows]

    def get_budget(self, instance_id: str) -> InstanceBudget | None:
        row = self.db.query_one(
            "SELECT * FROM runtime_budgets WHERE instance_id = ?", (instance_id,)
        )
        return self._row_to_budget(row) if row is not None else None

    def save_budget(self, budget: InstanceBudget) -> None:
        budget.updated_at = time.time()
        self.db.execute(
            """
            INSERT INTO runtime_budgets (
                instance_id, max_ram_bytes, soft_vram_bytes, max_context_length,
                cpu_threads, gpu_offload, min_free_ram_bytes, priority, protected, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(instance_id) DO UPDATE SET
                max_ram_bytes = excluded.max_ram_bytes,
                soft_vram_bytes = excluded.soft_vram_bytes,
                max_context_length = excluded.max_context_length,
                cpu_threads = excluded.cpu_threads,
                gpu_offload = excluded.gpu_offload,
                min_free_ram_bytes = excluded.min_free_ram_bytes,
                priority = excluded.priority,
                protected = excluded.protected,
                updated_at = excluded.updated_at
            """,
            (
                budget.instance_id,
                int(budget.max_ram_bytes or 0),
                int(budget.soft_vram_bytes or 0),
                int(budget.max_context_length or 0),
                int(budget.cpu_threads or 0),
                -1 if budget.gpu_offload is None else int(budget.gpu_offload),
                int(budget.min_free_system_memory_bytes or 0),
                budget.priority,
                1 if budget.protected else 0,
                budget.updated_at,
            ),
        )

    def delete_budget(self, instance_id: str) -> None:
        self.db.execute(
            "DELETE FROM runtime_budgets WHERE instance_id = ?", (instance_id,)
        )

    # ---- alerts ---------------------------------------------------------------

    def add_alert(self, alert: dict[str, Any]) -> int:
        cursor = self.db.execute(
            """
            INSERT INTO resource_alerts (
                ts, severity, kind, resource, instance_id, message, actual, threshold,
                unit, suggestion, dedupe_key, acknowledged
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                float(alert.get("ts") or time.time()),
                str(alert.get("severity") or "warning"),
                str(alert.get("kind") or "threshold"),
                str(alert.get("resource") or ""),
                str(alert.get("instance_id") or ""),
                str(alert.get("message") or ""),
                alert.get("actual"),
                alert.get("threshold"),
                str(alert.get("unit") or ""),
                str(alert.get("suggestion") or ""),
                str(alert.get("dedupe_key") or ""),
                1 if alert.get("acknowledged") else 0,
            ),
        )
        return int(cursor.lastrowid or 0)

    def list_alerts(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT * FROM resource_alerts ORDER BY ts DESC, id DESC LIMIT ?",
            (max(1, int(limit)),),
        )
        return [
            {
                "id": int(row["id"]),
                "ts": float(row["ts"]),
                "severity": str(row["severity"]),
                "kind": str(row["kind"]),
                "resource": str(row["resource"]),
                "instance_id": str(row["instance_id"]),
                "message": str(row["message"]),
                "actual": row["actual"],
                "threshold": row["threshold"],
                "unit": str(row["unit"]),
                "suggestion": str(row["suggestion"]),
                "dedupe_key": str(row["dedupe_key"]),
                "acknowledged": bool(row["acknowledged"]),
            }
            for row in rows
        ]

    def acknowledge_alert(self, alert_id: int) -> None:
        self.db.execute(
            "UPDATE resource_alerts SET acknowledged = 1 WHERE id = ?", (int(alert_id),)
        )

    def clear_alerts(self) -> None:
        self.db.execute("DELETE FROM resource_alerts")

    def prune_alerts(self, keep: int = 200) -> None:
        keep = max(1, int(keep))
        self.db.execute(
            "DELETE FROM resource_alerts WHERE id NOT IN "
            "(SELECT id FROM resource_alerts ORDER BY ts DESC, id DESC LIMIT ?)",
            (keep,),
        )

    # ---- bounded history ------------------------------------------------------

    def append_history(self, rows: list[tuple[float, str, str, dict[str, Any]]]) -> None:
        if not rows:
            return
        self.db.executemany(
            "INSERT INTO resource_history (ts, kind, instance_id, json) VALUES (?, ?, ?, ?)",
            [
                (
                    float(ts),
                    str(kind),
                    str(instance_id or ""),
                    json.dumps(data, ensure_ascii=False, default=str),
                )
                for ts, kind, instance_id, data in rows
            ],
        )

    def load_history(
        self,
        *,
        kind: str | None = None,
        instance_id: str | None = None,
        since: float | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if instance_id is not None:
            clauses.append("instance_id = ?")
            params.append(instance_id)
        if since is not None:
            clauses.append("ts >= ?")
            params.append(float(since))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        rows = self.db.query(
            f"SELECT * FROM resource_history {where} ORDER BY ts DESC, id DESC LIMIT ?",
            params,
        )
        result: list[dict[str, Any]] = []
        for row in reversed(rows):
            try:
                data = json.loads(row["json"] or "{}")
            except (TypeError, ValueError):
                data = {}
            result.append(
                {
                    "id": int(row["id"]),
                    "ts": float(row["ts"]),
                    "kind": str(row["kind"]),
                    "instance_id": str(row["instance_id"] or ""),
                    "data": data if isinstance(data, dict) else {},
                }
            )
        return result

    def prune_history(self, retention_s: float, *, max_rows: int | None = None) -> None:
        cutoff = time.time() - max(1.0, float(retention_s))
        self.db.execute("DELETE FROM resource_history WHERE ts < ?", (cutoff,))
        if max_rows and int(max_rows) > 0:
            self.db.execute(
                "DELETE FROM resource_history WHERE id NOT IN "
                "(SELECT id FROM resource_history ORDER BY ts DESC, id DESC LIMIT ?)",
                (int(max_rows),),
            )


__all__ = ["ResourceRepository", "RuntimeInstanceRepository"]
