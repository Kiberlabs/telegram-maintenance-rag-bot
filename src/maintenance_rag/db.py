"""Hardened SQLite WAL + FTS5 persistence for industrial maintenance logs and manuals."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import random
import sqlite3
import threading
import time
from typing import Any, Iterator
import weakref

_SQLITE_IN_BATCH_SIZE = 500
_INIT_MAX_ATTEMPTS = 20
_TX_MAX_ATTEMPTS = 20
_MIN_SQLITE_INT = -(1 << 63)
_MAX_SQLITE_INT = (1 << 63) - 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS maintenance_logs (
    update_id INTEGER PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    username TEXT NOT NULL DEFAULT '',
    equipment_id TEXT NOT NULL,
    fault_code TEXT NOT NULL,
    symptom TEXT NOT NULL,
    severity TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS manual_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    manual_id TEXT NOT NULL,
    section TEXT NOT NULL,
    equipment_model TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    UNIQUE(manual_id, section)
);

CREATE VIRTUAL TABLE IF NOT EXISTS manual_chunks_fts USING fts5(
    manual_id,
    section,
    equipment_model,
    content,
    content='manual_chunks',
    content_rowid='chunk_id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS manual_chunks_ai AFTER INSERT ON manual_chunks BEGIN
    INSERT INTO manual_chunks_fts(rowid, manual_id, section, equipment_model, content)
    VALUES (new.chunk_id, new.manual_id, new.section, new.equipment_model, new.content);
END;

CREATE TRIGGER IF NOT EXISTS manual_chunks_ad AFTER DELETE ON manual_chunks BEGIN
    INSERT INTO manual_chunks_fts(manual_chunks_fts, rowid, manual_id, section, equipment_model, content)
    VALUES ('delete', old.chunk_id, old.manual_id, old.section, old.equipment_model, old.content);
END;

CREATE TRIGGER IF NOT EXISTS manual_chunks_au AFTER UPDATE ON manual_chunks BEGIN
    INSERT INTO manual_chunks_fts(manual_chunks_fts, rowid, manual_id, section, equipment_model, content)
    VALUES ('delete', old.chunk_id, old.manual_id, old.section, old.equipment_model, old.content);
    INSERT INTO manual_chunks_fts(rowid, manual_id, section, equipment_model, content)
    VALUES (new.chunk_id, new.manual_id, new.section, new.equipment_model, new.content);
END;
"""


def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _safe_close(conn: sqlite3.Connection | None) -> None:
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


class MaintenanceStore:
    """Thread-safe SQLite WAL + FTS5 store with one persistent connection per instance."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        raw_path = str(db_path)
        self._is_memory = raw_path == ":memory:"
        self.db_path: str | Path = ":memory:" if self._is_memory else Path(db_path)
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._closed = False
        self._tx_depth = 0
        self._conn: sqlite3.Connection | None = self._open_with_retry()
        self._finalizer = weakref.finalize(self, _safe_close, self._conn)

    def _open_with_retry(self) -> sqlite3.Connection:
        target = ":memory:" if self._is_memory else str(self.db_path)
        for attempt in range(_INIT_MAX_ATTEMPTS):
            conn: sqlite3.Connection | None = None
            try:
                conn = sqlite3.connect(
                    target,
                    timeout=5.0,
                    isolation_level=None,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                # Must configure busy_timeout BEFORE checking/switching journal_mode=WAL.
                conn.execute("PRAGMA busy_timeout=5000;")
                if not self._is_memory:
                    mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
                    current_mode = str(mode_row[0]).lower() if mode_row else ""
                    if current_mode != "wal":
                        conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                conn.executescript(SCHEMA_SQL)
                return conn
            except sqlite3.OperationalError as exc:
                _safe_close(conn)
                if not _is_lock_error(exc) or attempt == _INIT_MAX_ATTEMPTS - 1:
                    raise
                time.sleep(0.02 + random.uniform(0.0, 0.03))
            except BaseException:
                _safe_close(conn)
                raise
        raise sqlite3.OperationalError("Failed to initialize SQLite connection")

    def _require_conn(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise sqlite3.ProgrammingError("MaintenanceStore is closed")
        return self._conn

    def journal_mode(self) -> str:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def busy_timeout(self) -> int:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("PRAGMA busy_timeout;").fetchone()
            return int(row[0]) if row else 0

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._require_conn()
            is_outer = self._tx_depth == 0
            if is_outer:
                for attempt in range(_TX_MAX_ATTEMPTS):
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        break
                    except sqlite3.OperationalError as exc:
                        if not _is_lock_error(exc) or attempt == _TX_MAX_ATTEMPTS - 1:
                            raise
                        time.sleep(0.02 + random.uniform(0.0, 0.03))
            self._tx_depth += 1
            try:
                yield conn
            except BaseException:
                self._tx_depth -= 1
                if is_outer:
                    try:
                        conn.execute("ROLLBACK;")
                    except Exception:
                        pass
                raise
            else:
                self._tx_depth -= 1
                if is_outer:
                    conn.execute("COMMIT;")

    def ingest_log(
        self,
        update_id: int,
        chat_id: int,
        username: str,
        equipment_id: str,
        fault_code: str,
        symptom: str,
        severity: str,
        raw_text: str,
        created_at: str | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        if (
            isinstance(update_id, bool)
            or not isinstance(update_id, int)
            or update_id < 0
            or update_id > _MAX_SQLITE_INT
        ):
            raise ValueError("update_id must be a non-negative 64-bit signed integer")
        if (
            isinstance(chat_id, bool)
            or not isinstance(chat_id, int)
            or chat_id < _MIN_SQLITE_INT
            or chat_id > _MAX_SQLITE_INT
        ):
            raise ValueError("chat_id must be a 64-bit signed integer")

        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO maintenance_logs (
                    update_id,
                    chat_id,
                    username,
                    equipment_id,
                    fault_code,
                    symptom,
                    severity,
                    raw_text,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(update_id) DO NOTHING;
                """,
                (
                    update_id,
                    chat_id,
                    username,
                    equipment_id,
                    fault_code,
                    symptom,
                    severity,
                    raw_text,
                    ts,
                ),
            )
            inserted = cur.rowcount > 0
            row = conn.execute(
                """
                SELECT
                    update_id,
                    chat_id,
                    username,
                    equipment_id,
                    fault_code,
                    symptom,
                    severity,
                    raw_text,
                    created_at
                FROM maintenance_logs
                WHERE update_id = ?;
                """,
                (update_id,),
            ).fetchone()
            if row is None:
                raise RuntimeError(f"Failed to read maintenance_log for update_id={update_id}")
            return inserted, dict(row)

    def index_manual_chunk(
        self,
        manual_id: str,
        section: str,
        content: str,
        equipment_model: str = "",
    ) -> int:
        clean_manual = manual_id.replace("\x00", "").strip()
        clean_section = section.replace("\x00", "").strip()
        clean_content = content.replace("\x00", "").strip()
        clean_model = equipment_model.replace("\x00", "").strip()
        if not clean_manual or not clean_section or not clean_content:
            raise ValueError("manual_id, section, and content must be non-empty strings")

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO manual_chunks (manual_id, section, equipment_model, content)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(manual_id, section) DO UPDATE SET
                    equipment_model = excluded.equipment_model,
                    content = excluded.content;
                """,
                (clean_manual, clean_section, clean_model, clean_content),
            )
            row = conn.execute(
                """
                SELECT chunk_id
                FROM manual_chunks
                WHERE manual_id = ? AND section = ?;
                """,
                (clean_manual, clean_section),
            ).fetchone()
            if row is None:
                raise RuntimeError("Failed to retrieve chunk_id after indexing")
            return int(row["chunk_id"])

    def search_manual_chunks(self, fts_expr: str, limit: int = 15) -> list[dict[str, Any]]:
        if not fts_expr.strip():
            return []
        safe_limit = max(1, min(int(limit), 100))
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT
                    c.chunk_id,
                    c.manual_id,
                    c.section,
                    c.equipment_model,
                    c.content,
                    bm25(manual_chunks_fts, 1.0, 1.5, 2.0, 1.0) AS score
                FROM manual_chunks_fts
                JOIN manual_chunks AS c
                    ON c.chunk_id = manual_chunks_fts.rowid
                WHERE manual_chunks_fts MATCH ?
                ORDER BY score ASC, c.chunk_id ASC
                LIMIT ?;
                """,
                (fts_expr, safe_limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def verify_chunk_ids(self, chunk_ids: list[int]) -> bool:
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return False
        with self._lock:
            conn = self._require_conn()
            for start in range(0, len(unique_ids), _SQLITE_IN_BATCH_SIZE):
                batch = unique_ids[start : start + _SQLITE_IN_BATCH_SIZE]
                placeholders = ", ".join("?" for _ in batch)
                sql = f"SELECT COUNT(*) FROM manual_chunks WHERE chunk_id IN ({placeholders});"
                row = conn.execute(sql, tuple(batch)).fetchone()
                if row is None or int(row[0]) != len(batch):
                    return False
            return True

    def get_log(self, update_id: int) -> dict[str, Any] | None:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                """
                SELECT
                    update_id,
                    chat_id,
                    username,
                    equipment_id,
                    fault_code,
                    symptom,
                    severity,
                    raw_text,
                    created_at
                FROM maintenance_logs
                WHERE update_id = ?;
                """,
                (update_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            conn = self._conn
            self._conn = None
            finalizer = getattr(self, "_finalizer", None)
            if finalizer is not None:
                finalizer.detach()
            _safe_close(conn)

    def __enter__(self) -> MaintenanceStore:
        with self._lock:
            self._require_conn()
            return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
