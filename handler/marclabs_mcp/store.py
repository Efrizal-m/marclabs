"""Penyimpanan status job di SQLite (bertahan saat service di-restart)."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT", "EXPIRED"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    output_name     TEXT NOT NULL,
    status          TEXT NOT NULL,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    finished_at     REAL,
    script_chars    INTEGER,
    estimated_sec   REAL,
    file_token      TEXT UNIQUE,
    file_name       TEXT,
    size_bytes      INTEGER,
    duration_sec    REAL,
    bitrate         TEXT,
    delay_ms        INTEGER,
    execution_ms    INTEGER,
    error           TEXT,
    result_json     TEXT,
    source          TEXT,
    file_deleted_at REAL,
    voice_id        TEXT,
    voice_name      TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);
"""

_UPDATABLE = {
    "status", "finished_at", "file_token", "file_name", "size_bytes", "duration_sec", "bitrate", "delay_ms",
    "execution_ms", "error", "result_json", "source", "file_deleted_at", "output_name", "voice_id", "voice_name",
}
# Kolom yang ditambahkan setelah versi 1.0.0: dibuat lewat ALTER TABLE pada database lama.
_ADDED_COLUMNS = (("voice_id", "TEXT"), ("voice_name", "TEXT"))


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA busy_timeout=5000")
            self._db.executescript(_SCHEMA)
            existing = {row["name"] for row in self._db.execute("PRAGMA table_info(jobs)").fetchall()}
            for column, kind in _ADDED_COLUMNS:
                if column not in existing:
                    self._db.execute(f"ALTER TABLE jobs ADD COLUMN {column} {kind}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _one(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(sql, args).fetchone()
        return dict(row) if row else None

    def _all(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def insert(
        self,
        job_id: str,
        output_name: str,
        status: str,
        script_chars: int,
        estimated_sec: float,
        voice_id: str | None = None,
        voice_name: str | None = None,
    ) -> None:
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO jobs (job_id, output_name, status, created_at, updated_at, script_chars,"
                " estimated_sec, voice_id, voice_name) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, output_name, status, now, now, script_chars, estimated_sec, voice_id, voice_name),
            )

    def get(self, job_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM jobs WHERE job_id = ?", (job_id,))

    def by_token(self, token: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM jobs WHERE file_token = ?", (token,))

    def update(self, job_id: str, **fields: Any) -> None:
        unknown = set(fields) - _UPDATABLE
        if unknown:
            raise ValueError(f"Kolom tidak dikenal: {sorted(unknown)}")
        if not fields:
            return
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE jobs SET {cols} WHERE job_id = ?", (*fields.values(), job_id))

    def recent(self, limit: int) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))

    def pending(self) -> list[dict[str, Any]]:
        marks = ",".join("?" for _ in TERMINAL_STATUSES)
        return self._all(
            f"SELECT * FROM jobs WHERE status NOT IN ({marks}) ORDER BY created_at",
            tuple(TERMINAL_STATUSES),
        )

    def count_pending(self) -> int:
        return len(self.pending())

    def files_finished_before(self, before_ts: float) -> list[dict[str, Any]]:
        return self._all(
            "SELECT * FROM jobs WHERE file_token IS NOT NULL AND file_deleted_at IS NULL AND finished_at < ?",
            (before_ts,),
        )
