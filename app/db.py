"""SQLite persistence layer for two-stage feedback curation and LoRA adapter registry."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class NotFoundError(LookupError):
    """Raised when a requested DB entity does not exist."""


class ConflictError(ValueError):
    """Raised when an action violates state preconditions."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thread-safe SQLite CRUD wrapper replacing Redpanda two-topic moderation."""

    def __init__(self, db_path: Path, registry_path: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.registry_path = Path(registry_path) if registry_path is not None else None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create schema tables, seed v0_base if needed, and sync registry.json."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS pending_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    adapter_version TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    model_response TEXT NOT NULL,
                    thumbs_up INTEGER NOT NULL,
                    suggested_correction TEXT,
                    failure_tag TEXT,
                    review_status TEXT DEFAULT 'PENDING'
                );

                CREATE TABLE IF NOT EXISTS curated_dpo_pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_feedback_id INTEGER,
                    created_at TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    chosen TEXT NOT NULL,
                    rejected TEXT NOT NULL,
                    failure_tag TEXT,
                    used_in_version TEXT,
                    FOREIGN KEY(source_feedback_id) REFERENCES pending_feedback(id)
                );

                CREATE TABLE IF NOT EXISTS adapter_versions (
                    version TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    adapter_path TEXT,
                    num_train_pairs INTEGER DEFAULT 0,
                    eval_win_rate REAL,
                    eval_json_valid_rate REAL,
                    eval_gl_accuracy REAL,
                    eval_policy_f1 REAL,
                    eval_regression_pass_rate REAL,
                    promoted INTEGER DEFAULT 0,
                    is_active INTEGER DEFAULT 0
                );
                """
            )

            existing_base = conn.execute(
                "SELECT version FROM adapter_versions WHERE version = 'v0_base'"
            ).fetchone()
            if existing_base is None:
                conn.execute(
                    """
                    INSERT INTO adapter_versions (
                        version, created_at, adapter_path, num_train_pairs,
                        promoted, is_active
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    ("v0_base", _utc_now_iso(), None, 0, 1, 0),
                )

            active_row = conn.execute(
                "SELECT version FROM adapter_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if active_row is None:
                conn.execute("UPDATE adapter_versions SET is_active = 0")
                conn.execute(
                    "UPDATE adapter_versions SET is_active = 1 WHERE version = 'v0_base'"
                )

        self._sync_registry_json()

    def _sync_registry_json(self) -> None:
        if self.registry_path is None:
            return
        adapters = self.list_adapters()
        active_version = "v0_base"
        versions_map: dict[str, dict[str, Any]] = {}
        for row in adapters:
            is_active = bool(row["is_active"])
            if is_active:
                active_version = row["version"]
            versions_map[row["version"]] = {
                "adapter_path": row["adapter_path"],
                "num_train_pairs": row["num_train_pairs"],
                "eval_win_rate": row["eval_win_rate"],
                "eval_json_valid_rate": row["eval_json_valid_rate"],
                "eval_gl_accuracy": row["eval_gl_accuracy"],
                "eval_policy_f1": row["eval_policy_f1"],
                "eval_regression_pass_rate": row["eval_regression_pass_rate"],
                "promoted": bool(row["promoted"]),
                "is_active": is_active,
                "created_at": row["created_at"],
            }
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"active": active_version, "versions": versions_map}
        self.registry_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def insert_feedback(
        self,
        *,
        adapter_version: str,
        prompt: str,
        model_response: str,
        thumbs_up: bool,
        suggested_correction: str | None = None,
        failure_tag: str | None = None,
    ) -> dict[str, Any]:
        """Insert a raw feedback event into the Stage-1 quarantine queue."""
        created_at = _utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO pending_feedback (
                    created_at, adapter_version, prompt, model_response,
                    thumbs_up, suggested_correction, failure_tag, review_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    created_at,
                    adapter_version,
                    prompt,
                    model_response,
                    1 if thumbs_up else 0,
                    suggested_correction,
                    failure_tag,
                ),
            )
            row_id = cursor.lastrowid
            row = conn.execute(
                "SELECT * FROM pending_feedback WHERE id = ?", (row_id,)
            ).fetchone()
        return dict(row)

    def get_feedback_by_id(self, feedback_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_feedback WHERE id = ?", (feedback_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_pending_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM pending_feedback
                WHERE review_status = 'PENDING'
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def promote_feedback(self, feedback_id: int, chosen_response: str) -> dict[str, Any]:
        """Promote a PENDING feedback row into Stage-2 curated_dpo_pairs."""
        created_at = _utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_feedback WHERE id = ?", (feedback_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Feedback id {feedback_id} not found.")
            if row["review_status"] != "PENDING":
                raise ConflictError(
                    f"Feedback id {feedback_id} already has status {row['review_status']}."
                )

            cursor = conn.execute(
                """
                INSERT INTO curated_dpo_pairs (
                    source_feedback_id, created_at, prompt, chosen, rejected, failure_tag, used_in_version
                ) VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    feedback_id,
                    created_at,
                    row["prompt"],
                    chosen_response,
                    row["model_response"],
                    row["failure_tag"],
                ),
            )
            curated_id = cursor.lastrowid
            conn.execute(
                "UPDATE pending_feedback SET review_status = 'PROMOTED' WHERE id = ?",
                (feedback_id,),
            )
            curated_row = conn.execute(
                "SELECT * FROM curated_dpo_pairs WHERE id = ?", (curated_id,)
            ).fetchone()
        return dict(curated_row)

    def dismiss_feedback(self, feedback_id: int) -> dict[str, Any]:
        """Mark a PENDING feedback row as DISMISSED."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_feedback WHERE id = ?", (feedback_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Feedback id {feedback_id} not found.")
            if row["review_status"] != "PENDING":
                raise ConflictError(
                    f"Feedback id {feedback_id} already has status {row['review_status']}."
                )
            conn.execute(
                "UPDATE pending_feedback SET review_status = 'DISMISSED' WHERE id = ?",
                (feedback_id,),
            )
            updated = conn.execute(
                "SELECT * FROM pending_feedback WHERE id = ?", (feedback_id,)
            ).fetchone()
        return dict(updated)

    def list_curated_pairs(self, only_unused: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM curated_dpo_pairs"
        if only_unused:
            query += " WHERE used_in_version IS NULL"
        query += " ORDER BY id ASC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [dict(r) for r in rows]

    def export_curated_dpo_jsonl(self, output_path: Path) -> tuple[int, Path]:
        """Export all curated DPO pairs in TRL JSONL format."""
        pairs = self.list_curated_pairs(only_unused=False)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as f:
            for item in pairs:
                record = {
                    "prompt": item["prompt"],
                    "chosen": item["chosen"],
                    "rejected": item["rejected"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(pairs), out

    def get_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            pending_count = conn.execute(
                "SELECT COUNT(*) FROM pending_feedback WHERE review_status = 'PENDING'"
            ).fetchone()[0]
            curated_count = conn.execute(
                "SELECT COUNT(*) FROM curated_dpo_pairs"
            ).fetchone()[0]
            total_feedback_count = conn.execute(
                "SELECT COUNT(*) FROM pending_feedback"
            ).fetchone()[0]
        return {
            "pending_count": int(pending_count),
            "curated_count": int(curated_count),
            "total_feedback_count": int(total_feedback_count),
        }

    def register_adapter_version(
        self,
        *,
        version: str,
        adapter_path: str | None = None,
        num_train_pairs: int = 0,
        eval_win_rate: float | None = None,
        eval_json_valid_rate: float | None = None,
        eval_gl_accuracy: float | None = None,
        eval_policy_f1: float | None = None,
        eval_regression_pass_rate: float | None = None,
        promoted: bool = False,
        is_active: bool = False,
    ) -> dict[str, Any]:
        """Insert or update an adapter version record."""
        created_at = _utc_now_iso()
        with self._connect() as conn:
            if is_active:
                conn.execute("UPDATE adapter_versions SET is_active = 0")
            conn.execute(
                """
                INSERT INTO adapter_versions (
                    version, created_at, adapter_path, num_train_pairs,
                    eval_win_rate, eval_json_valid_rate, eval_gl_accuracy,
                    eval_policy_f1, eval_regression_pass_rate, promoted, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    adapter_path = COALESCE(excluded.adapter_path, adapter_versions.adapter_path),
                    num_train_pairs = excluded.num_train_pairs,
                    eval_win_rate = COALESCE(excluded.eval_win_rate, adapter_versions.eval_win_rate),
                    eval_json_valid_rate = COALESCE(excluded.eval_json_valid_rate, adapter_versions.eval_json_valid_rate),
                    eval_gl_accuracy = COALESCE(excluded.eval_gl_accuracy, adapter_versions.eval_gl_accuracy),
                    eval_policy_f1 = COALESCE(excluded.eval_policy_f1, adapter_versions.eval_policy_f1),
                    eval_regression_pass_rate = COALESCE(excluded.eval_regression_pass_rate, adapter_versions.eval_regression_pass_rate),
                    promoted = excluded.promoted,
                    is_active = CASE WHEN excluded.is_active = 1 THEN 1 ELSE adapter_versions.is_active END
                """,
                (
                    version,
                    created_at,
                    adapter_path,
                    num_train_pairs,
                    eval_win_rate,
                    eval_json_valid_rate,
                    eval_gl_accuracy,
                    eval_policy_f1,
                    eval_regression_pass_rate,
                    1 if promoted else 0,
                    1 if is_active else 0,
                ),
            )
            row = conn.execute(
                "SELECT * FROM adapter_versions WHERE version = ?", (version,)
            ).fetchone()
        self._sync_registry_json()
        return dict(row)

    def list_adapters(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM adapter_versions ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_adapter(self, version: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM adapter_versions WHERE version = ?", (version,)
            ).fetchone()
        return dict(row) if row is not None else None

    def get_active_adapter(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM adapter_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM adapter_versions WHERE version = 'v0_base'"
                ).fetchone()
        if row is None:
            raise NotFoundError("No active adapter or v0_base found in database.")
        return dict(row)

    def set_active_adapter(self, version: str) -> dict[str, Any]:
        """Set exactly one adapter version as active and sync registry.json."""
        with self._connect() as conn:
            target = conn.execute(
                "SELECT * FROM adapter_versions WHERE version = ?", (version,)
            ).fetchone()
            if target is None:
                raise NotFoundError(f"Adapter version {version!r} not found.")
            conn.execute("UPDATE adapter_versions SET is_active = 0")
            conn.execute(
                "UPDATE adapter_versions SET is_active = 1 WHERE version = ?",
                (version,),
            )
            updated = conn.execute(
                "SELECT * FROM adapter_versions WHERE version = ?", (version,)
            ).fetchone()
        self._sync_registry_json()
        return dict(updated)

    def get_rollback_target(self, current_version: str) -> dict[str, Any]:
        """Return the most recent promoted adapter other than current_version, or v0_base."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM adapter_versions
                WHERE promoted = 1 AND version != ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (current_version,),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM adapter_versions WHERE version = 'v0_base'"
                ).fetchone()
        if row is None:
            raise NotFoundError("Fallback adapter v0_base not found.")
        return dict(row)

