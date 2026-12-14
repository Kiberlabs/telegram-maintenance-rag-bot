"""Hardened SQLite WAL + FTS5 persistence for industrial maintenance logs and manuals."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import random
import sqlite3
import threading
import time
from typing import Any, Iterable, Sequence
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

_SCHEMA_OBJECT_COUNT = 6
_SCHEMA_CHECK_SQL = (
    "SELECT COUNT(*) FROM sqlite_master WHERE name IN ("
    "'maintenance_logs','manual_chunks','manual_chunks_fts',"
    "'manual_chunks_ai','manual_chunks_ad','manual_chunks_au');"
)
_SCHEMA_TX_SQL = f"BEGIN IMMEDIATE;\n{SCHEMA_SQL}\nCOMMIT;\n"

_INSERT_LOG_SQL = (
    "INSERT INTO maintenance_logs ("
    "update_id, chat_id, username, equipment_id, fault_code, symptom, severity, raw_text, created_at"
    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(update_id) DO NOTHING;"
)

_SELECT_LOG_SQL = (
    "SELECT update_id, chat_id, username, equipment_id, fault_code, symptom, severity, raw_text, created_at "
    "FROM maintenance_logs WHERE update_id = ?;"
)

_UPSERT_CHUNK_SQL = (
    "INSERT INTO manual_chunks (manual_id, section, equipment_model, content) "
    "VALUES (?, ?, ?, ?) "
    "ON CONFLICT(manual_id, section) DO UPDATE SET "
    "equipment_model = excluded.equipment_model, content = excluded.content;"
)

_UPSERT_CHUNK_RETURNING_SQL = (
    "INSERT INTO manual_chunks (manual_id, section, equipment_model, content) "
    "VALUES (?, ?, ?, ?) "
    "ON CONFLICT(manual_id, section) DO UPDATE SET "
    "equipment_model = excluded.equipment_model, content = excluded.content "
    "RETURNING chunk_id;"
)

_SEARCH_CHUNKS_SQL = (
    "SELECT c.chunk_id, c.manual_id, c.section, c.equipment_model, c.content, "
    "bm25(manual_chunks_fts, 1.0, 1.5, 2.0, 1.0) AS score "
    "FROM manual_chunks_fts "
    "JOIN manual_chunks AS c ON c.chunk_id = manual_chunks_fts.rowid "
    "WHERE manual_chunks_fts MATCH ? "
    "ORDER BY score ASC, c.chunk_id ASC "
    "LIMIT ?;"
)

_VERIFY_ONE_CHUNK_SQL = "SELECT 1 FROM manual_chunks WHERE chunk_id = ? LIMIT 1;"


@lru_cache(maxsize=64)
def _verify_chunk_ids_sql(count: int) -> str:
    placeholders = ",".join("?" * count)
    return f"SELECT COUNT(*) FROM manual_chunks WHERE chunk_id IN ({placeholders});"


def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _safe_close(conn: sqlite3.Connection | None) -> None:
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


class _TransactionContext:
    """Lightweight slots-based reentrant transaction context manager."""

    __slots__ = ("_store", "_is_outer")

    def __init__(self, store: MaintenanceStore) -> None:
        self._store = store
        self._is_outer = False

    def __enter__(self) -> sqlite3.Connection:
        store = self._store
        store._lock.acquire()
        try:
            conn = store._require_conn()
            is_outer = store._tx_depth == 0
            if is_outer:
                for attempt in range(_TX_MAX_ATTEMPTS):
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        break
                    except sqlite3.OperationalError as exc:
                        if not _is_lock_error(exc) or attempt == _TX_MAX_ATTEMPTS - 1:
                            raise
                        time.sleep(0.02 + random.uniform(0.0, 0.03))
            self._is_outer = is_outer
            store._tx_depth += 1
            return conn
        except BaseException:
            store._lock.release()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        store = self._store
        try:
            store._tx_depth -= 1
            if self._is_outer:
                conn = store._conn
                if conn is not None:
                    if exc_type is not None:
                        try:
                            conn.execute("ROLLBACK;")
                        except Exception:
                            pass
                    else:
                        conn.execute("COMMIT;")
        finally:
            store._lock.release()


class MaintenanceStore:
    """Thread-safe SQLite WAL + FTS5 store with one persistent connection per instance."""

    __slots__ = (
        "_is_memory",
        "db_path",
        "_lock",
        "_closed",
        "_tx_depth",
        "_conn",
        "_finalizer",
        "__weakref__",
    )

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
                # Must configure busy_timeout BEFORE checking/switching journal_mode=WAL.
                conn.execute("PRAGMA busy_timeout=5000;")
                if not self._is_memory:
                    mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
                    current_mode = str(mode_row[0]).lower() if mode_row else ""
                    if current_mode != "wal":
                        conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                conn.execute("PRAGMA temp_store=MEMORY;")
                if self._is_memory:
                    conn.executescript(_SCHEMA_TX_SQL)
                else:
                    schema_row = conn.execute(_SCHEMA_CHECK_SQL).fetchone()
                    if schema_row is None or int(schema_row[0]) < _SCHEMA_OBJECT_COUNT:
                        conn.executescript(_SCHEMA_TX_SQL)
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

    def transaction(self) -> _TransactionContext:
        return _TransactionContext(self)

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
        params = (
            update_id,
            chat_id,
            username,
            equipment_id,
            fault_code,
            symptom,
            severity,
            raw_text,
            ts,
        )
        with self._lock:
            conn = self._require_conn()
            if self._tx_depth == 0:
                cur: sqlite3.Cursor | None = None
                for attempt in range(_TX_MAX_ATTEMPTS):
                    try:
                        cur = conn.execute(_INSERT_LOG_SQL, params)
                        break
                    except sqlite3.OperationalError as exc:
                        if not _is_lock_error(exc) or attempt == _TX_MAX_ATTEMPTS - 1:
                            raise
                        time.sleep(0.02 + random.uniform(0.0, 0.03))
                assert cur is not None
            else:
                cur = conn.execute(_INSERT_LOG_SQL, params)

            if cur.rowcount > 0:
                return True, {
                    "update_id": update_id,
                    "chat_id": chat_id,
                    "username": username,
                    "equipment_id": equipment_id,
                    "fault_code": fault_code,
                    "symptom": symptom,
                    "severity": severity,
                    "raw_text": raw_text,
                    "created_at": ts,
                }
            row = conn.execute(_SELECT_LOG_SQL, (update_id,)).fetchone()
            if row is None:
                raise RuntimeError(f"Failed to read maintenance_log for update_id={update_id}")
            return False, {
                "update_id": row[0],
                "chat_id": row[1],
                "username": row[2],
                "equipment_id": row[3],
                "fault_code": row[4],
                "symptom": row[5],
                "severity": row[6],
                "raw_text": row[7],
                "created_at": row[8],
            }

    def ingest_logs(self, rows: Sequence[tuple[Any, ...]]) -> int:
        """Batch-insert maintenance logs inside a single WAL transaction via executemany."""
        if not rows:
            return 0
        default_ts = datetime.now(timezone.utc).isoformat()
        params: list[tuple[Any, ...]] = []
        for item in rows:
            if len(item) == 8:
                uid, cid, user, eq_id, fcode, symp, sev, raw = item
                ts = default_ts
            elif len(item) == 9:
                uid, cid, user, eq_id, fcode, symp, sev, raw, ts = item
                if not ts:
                    ts = default_ts
            else:
                raise ValueError("Each log row must have 8 or 9 fields")
            if isinstance(uid, bool) or not isinstance(uid, int) or uid < 0 or uid > _MAX_SQLITE_INT:
                raise ValueError("update_id must be a non-negative 64-bit signed integer")
            if isinstance(cid, bool) or not isinstance(cid, int) or cid < _MIN_SQLITE_INT or cid > _MAX_SQLITE_INT:
                raise ValueError("chat_id must be a 64-bit signed integer")
            params.append((uid, cid, user, eq_id, fcode, symp, sev, raw, ts))
        with self.transaction() as conn:
            cur = conn.executemany(_INSERT_LOG_SQL, params)
            return int(cur.rowcount)

    def index_manual_chunk(
        self,
        manual_id: str,
        section: str,
        content: str,
        equipment_model: str = "",
    ) -> int:
        clean_manual = (manual_id if "\x00" not in manual_id else manual_id.replace("\x00", "")).strip()
        clean_section = (section if "\x00" not in section else section.replace("\x00", "")).strip()
        clean_content = (content if "\x00" not in content else content.replace("\x00", "")).strip()
        clean_model = (equipment_model if "\x00" not in equipment_model else equipment_model.replace("\x00", "")).strip()
        if not clean_manual or not clean_section or not clean_content:
            raise ValueError("manual_id, section, and content must be non-empty strings")

        params = (clean_manual, clean_section, clean_model, clean_content)
        with self._lock:
            conn = self._require_conn()
            if self._tx_depth == 0:
                row = None
                for attempt in range(_TX_MAX_ATTEMPTS):
                    try:
                        row = conn.execute(_UPSERT_CHUNK_RETURNING_SQL, params).fetchone()
                        break
                    except sqlite3.OperationalError as exc:
                        if not _is_lock_error(exc) or attempt == _TX_MAX_ATTEMPTS - 1:
                            raise
                        time.sleep(0.02 + random.uniform(0.0, 0.03))
            else:
                row = conn.execute(_UPSERT_CHUNK_RETURNING_SQL, params).fetchone()
            if row is None:
                raise RuntimeError("Failed to retrieve chunk_id after indexing")
            return int(row[0])

    def index_manual_chunks(self, chunks: Iterable[tuple[str, str, str] | tuple[str, str, str, str]]) -> int:
        """Batch-upsert manual chunks inside one WAL + FTS5 transaction via executemany."""
        params: list[tuple[str, str, str, str]] = []
        for chunk in chunks:
            if len(chunk) == 3:
                manual_id, section, content = chunk
                equipment_model = ""
            elif len(chunk) == 4:
                manual_id, section, content, equipment_model = chunk
            else:
                raise ValueError("Each chunk must be (manual_id, section, content[, equipment_model])")
            clean_manual = (manual_id if "\x00" not in manual_id else manual_id.replace("\x00", "")).strip()
            clean_section = (section if "\x00" not in section else section.replace("\x00", "")).strip()
            clean_content = (content if "\x00" not in content else content.replace("\x00", "")).strip()
            clean_model = (
                equipment_model if "\x00" not in equipment_model else equipment_model.replace("\x00", "")
            ).strip()
            if not clean_manual or not clean_section or not clean_content:
                raise ValueError("manual_id, section, and content must be non-empty strings")
            params.append((clean_manual, clean_section, clean_model, clean_content))

        if not params:
            return 0
        with self.transaction() as conn:
            conn.executemany(_UPSERT_CHUNK_SQL, params)
            return len(params)

    def _search_manual_chunks_tuples(self, fts_expr: str, limit: int = 15) -> list[tuple[Any, ...]]:
        if not fts_expr or fts_expr.isspace():
            return []
        safe_limit = max(1, min(int(limit), 100))
        with self._lock:
            conn = self._require_conn()
            return conn.execute(_SEARCH_CHUNKS_SQL, (fts_expr, safe_limit)).fetchall()

    def search_manual_chunks(self, fts_expr: str, limit: int = 15) -> list[dict[str, Any]]:
        rows = self._search_manual_chunks_tuples(fts_expr, limit=limit)
        return [
            {
                "chunk_id": r[0],
                "manual_id": r[1],
                "section": r[2],
                "equipment_model": r[3],
                "content": r[4],
                "score": r[5],
            }
            for r in rows
        ]

    def verify_chunk_ids(self, chunk_ids: list[int]) -> bool:
        n = len(chunk_ids)
        if n == 0:
            return False
        if n == 1:
            with self._lock:
                row = self._require_conn().execute(_VERIFY_ONE_CHUNK_SQL, (chunk_ids[0],)).fetchone()
                return row is not None
        unique_ids = list(dict.fromkeys(chunk_ids))
        with self._lock:
            conn = self._require_conn()
            for start in range(0, len(unique_ids), _SQLITE_IN_BATCH_SIZE):
                batch = unique_ids[start : start + _SQLITE_IN_BATCH_SIZE]
                sql = _verify_chunk_ids_sql(len(batch))
                row = conn.execute(sql, batch).fetchone()
                if row is None or int(row[0]) != len(batch):
                    return False
            return True

    def get_log(self, update_id: int) -> dict[str, Any] | None:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(_SELECT_LOG_SQL, (update_id,)).fetchone()
            if row is None:
                return None
            return {
                "update_id": row[0],
                "chat_id": row[1],
                "username": row[2],
                "equipment_id": row[3],
                "fault_code": row[4],
                "symptom": row[5],
                "severity": row[6],
                "raw_text": row[7],
                "created_at": row[8],
            }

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
