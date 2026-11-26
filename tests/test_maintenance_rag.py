"""Focused unit, concurrency, FTS5 safety, and CLI tests for maintenance_rag."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Any

import pytest

from maintenance_rag import (
    MaintenanceStore,
    answer_query,
    extract_maintenance_fields,
    handle_telegram_update,
)
from maintenance_rag import bot


def _unlink_sqlite_files(db_file: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_file}{suffix}")
        if candidate.exists():
            candidate.unlink()


def test_wal_mode_and_busy_timeout_ordering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "wal_order.db"
    recorded_pragmas: list[str] = []
    real_connect = sqlite3.connect

    class RecordingConnection:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
            normalized = " ".join(sql.strip().split())
            if normalized.upper().startswith("PRAGMA"):
                recorded_pragmas.append(normalized)
            return self._inner.execute(sql, *args, **kwargs)

        def executescript(self, sql_script: str) -> sqlite3.Cursor:
            return self._inner.executescript(sql_script)

        def close(self) -> None:
            self._inner.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "_inner":
                super().__setattr__(name, value)
            else:
                setattr(self._inner, name, value)

    def fake_connect(*args: Any, **kwargs: Any) -> Any:
        return RecordingConnection(real_connect(*args, **kwargs))

    monkeypatch.setattr(sqlite3, "connect", fake_connect)

    with MaintenanceStore(db_file) as store:
        assert store.busy_timeout() == 5000
        assert store.journal_mode() == "wal"

    busy_idx = next(i for i, p in enumerate(recorded_pragmas) if "busy_timeout=5000" in p.lower())
    wal_idx = next(i for i, p in enumerate(recorded_pragmas) if "journal_mode=wal" in p.lower())
    assert busy_idx < wal_idx

    recorded_pragmas.clear()
    with MaintenanceStore(db_file) as store_reopen:
        assert store_reopen.journal_mode() == "wal"
        assert store_reopen.busy_timeout() == 5000

    assert not any("journal_mode=wal" in p.lower() for p in recorded_pragmas)
    _unlink_sqlite_files(db_file)


def test_cold_start_operational_error_retry_and_handle_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "cold_retry.db"
    real_connect = sqlite3.connect
    monkeypatch.setattr("maintenance_rag.db.time.sleep", lambda _s: None)

    attempts = 0
    closed_flags: list[bool] = []

    class FlakyInitConn:
        def __init__(self, inner: sqlite3.Connection, fail_wal: bool) -> None:
            self._inner = inner
            self._fail_wal = fail_wal
            self._idx = len(closed_flags)
            closed_flags.append(False)

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
            if self._fail_wal and "journal_mode=wal" in sql.lower():
                raise sqlite3.OperationalError("database is locked")
            return self._inner.execute(sql, *args, **kwargs)

        def executescript(self, sql_script: str) -> sqlite3.Cursor:
            return self._inner.executescript(sql_script)

        def close(self) -> None:
            closed_flags[self._idx] = True
            self._inner.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __setattr__(self, name: str, value: Any) -> None:
            if name in {"_inner", "_fail_wal", "_idx"}:
                super().__setattr__(name, value)
            else:
                setattr(self._inner, name, value)

    def flaky_connect(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        return FlakyInitConn(real_connect(*args, **kwargs), fail_wal=(attempts <= 2))

    monkeypatch.setattr(sqlite3, "connect", flaky_connect)
    with MaintenanceStore(db_file) as store:
        assert store.journal_mode() == "wal"

    assert attempts == 3
    assert closed_flags == [True, True, True]
    _unlink_sqlite_files(db_file)

    # Exhausted retry must close every failed handle and allow immediate unlink on Windows.
    closed_exhausted: list[bool] = []

    class AlwaysBusyConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner
            self._idx = len(closed_exhausted)
            closed_exhausted.append(False)

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
            if "journal_mode" in sql.lower():
                raise sqlite3.OperationalError("database is busy")
            return self._inner.execute(sql, *args, **kwargs)

        def close(self) -> None:
            closed_exhausted[self._idx] = True
            self._inner.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __setattr__(self, name: str, value: Any) -> None:
            if name in {"_inner", "_idx"}:
                super().__setattr__(name, value)
            else:
                setattr(self._inner, name, value)

    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *args, **kwargs: AlwaysBusyConn(real_connect(*args, **kwargs)),
    )
    with pytest.raises(sqlite3.OperationalError, match="busy"):
        MaintenanceStore(db_file)

    assert len(closed_exhausted) == 20
    assert all(closed_exhausted)
    _unlink_sqlite_files(db_file)


@pytest.mark.parametrize(
    ("text", "expected_eq", "expected_fault", "expected_sev"),
    [
        (
            "[LINE-2] CNC-402 fault E-404 spindle overheating urgent",
            "CNC-402",
            "E-404",
            "HIGH",
        ),
        (
            "Alarma CNC-402 código de error ERR-209 parada de emergencia",
            "CNC-402",
            "ERR-209",
            "CRITICAL",
        ),
        (
            "Fallo F-7 en máquina PUMP-104 fuga de presión grave",
            "PUMP-104",
            "F-7",
            "HIGH",
        ),
        (
            "Inspección preventiva programada en HVAC-12",
            "HVAC-12",
            "NONE",
            "LOW",
        ),
        (
            "Conveyor belt squeaking slightly during shift change",
            "UNKNOWN",
            "NONE",
            "MEDIUM",
        ),
        (
            "Fault code E-404 without asset tag",
            "UNKNOWN",
            "E-404",
            "MEDIUM",
        ),
    ],
)
def test_extractor_industrial_logs_and_defaults(
    text: str,
    expected_eq: str,
    expected_fault: str,
    expected_sev: str,
) -> None:
    fields = extract_maintenance_fields(text)
    assert fields["equipment_id"] == expected_eq
    assert fields["fault_code"] == expected_fault
    assert fields["severity"] == expected_sev
    assert fields["symptom"] != ""
    assert not fields["symptom"].startswith("[")

    blank = extract_maintenance_fields("   ")
    assert blank == {
        "equipment_id": "UNKNOWN",
        "fault_code": "NONE",
        "symptom": "unspecified",
        "severity": "MEDIUM",
    }


def test_happy_path_webhook_and_strict_inline_citations(tmp_path: Path) -> None:
    db_file = tmp_path / "happy.db"
    with MaintenanceStore(db_file) as store:
        chunk_id = store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content=(
                "Fault E-404 (Spindle Overheat): Stop spindle feed, check coolant flow >= 12 L/min, "
                "and inspect relay K4 before reset."
            ),
        )
        assert store.verify_chunk_ids([chunk_id]) is True
        assert store.verify_chunk_ids([chunk_id, 999999]) is False
        assert store.verify_chunk_ids([]) is False

        payload = {
            "update_id": 5001,
            "message": {
                "chat": {"id": 900},
                "from": {"username": "marta_tech"},
                "text": "CNC-402 fault E-404 spindle overheat urgent",
            },
        }
        result = handle_telegram_update(payload, store)

        assert result["status"] == "processed"
        assert result["update_id"] == 5001
        assert result["deduplicated"] is False
        assert result["refused"] is False
        assert result["extraction"]["equipment_id"] == "CNC-402"
        assert result["extraction"]["fault_code"] == "E-404"
        assert result["extraction"]["severity"] == "HIGH"
        assert result["citations"] == ["[MAN-CNC402#sec-4.2]"]
        lines = [line for line in result["answer"].splitlines() if line.strip()]
        assert len(lines) >= 1
        assert all("[MAN-CNC402#sec-4.2]" in line for line in lines)

        # Updating chunk triggers FTS5 synchronization without duplicating rows.
        updated_id = store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404 (Spindle Overheat): Verify coolant flow >= 15 L/min and reset K4.",
        )
        assert updated_id == chunk_id
        refreshed = answer_query(store, "CNC-402 E-404 coolant 15 L/min")
        assert refreshed["refused"] is False
        assert "15 L/min" in refreshed["answer"]

    _unlink_sqlite_files(db_file)


def test_atomic_update_id_dedup_and_payload_validation() -> None:
    with MaintenanceStore(":memory:") as store:
        store.index_manual_chunk(
            manual_id="MAN-PUMP104",
            section="sec-2.3",
            equipment_model="PUMP-104",
            content="Fault ERR-209: Bleed air from suction valve and verify 1.4 bar inlet.",
        )
        payload = {
            "update_id": 77,
            "message": {
                "chat": {"id": 42},
                "from": {"id": 12345},
                "text": "PUMP-104 fault ERR-209 pressure drop",
            },
        }
        first = handle_telegram_update(payload, store)
        second = handle_telegram_update(payload, store)

        assert first["status"] == "processed"
        assert first["deduplicated"] is False
        assert second["status"] == "duplicate"
        assert second["deduplicated"] is True
        assert second["refused"] is False
        assert second["citations"] == []
        assert second["extraction"] == first["extraction"]

        saved = store.get_log(77)
        assert saved is not None
        assert saved["username"] == "12345"

        # Unrelated NOT NULL IntegrityError must still propagate.
        with pytest.raises(sqlite3.IntegrityError):
            store.ingest_log(
                update_id=78,
                chat_id=42,
                username="u",
                equipment_id="PUMP-104",
                fault_code="NONE",
                symptom=None,  # type: ignore[arg-type]
                severity="MEDIUM",
                raw_text="raw",
            )

        bad_payloads: list[Any] = [
            "not-a-dict",
            {"update_id": True, "message": {"chat": {"id": 1}, "text": "ok"}},
            {"update_id": -1, "message": {"chat": {"id": 1}, "text": "ok"}},
            {"update_id": 1, "message": {"chat": {"id": 1}, "text": "   "}},
            {"update_id": 1, "message": {"chat": {}, "text": "ok"}},
            {"update_id": 1, "message": {"chat": {"id": False}, "text": "ok"}},
        ]
        for bad in bad_payloads:
            with pytest.raises(ValueError):
                handle_telegram_update(bad, store)


def test_multithread_wal_concurrency_and_memory_safety(tmp_path: Path) -> None:
    db_file = tmp_path / "wal_storm.db"
    # Pre-create schema so 12 independent MaintenanceStore connections hit WAL concurrently.
    with MaintenanceStore(db_file) as seed_store:
        seed_store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404: Spindle overheat coolant check.",
        )

    workers = 12
    barrier = threading.Barrier(workers)

    def run_file_worker(worker_idx: int) -> tuple[bool, bool]:
        with MaintenanceStore(db_file) as worker_store:
            barrier.wait(timeout=10)
            unique_payload = {
                "update_id": 2000 + worker_idx,
                "message": {
                    "chat": {"id": 100 + worker_idx},
                    "from": {"username": f"worker_{worker_idx}"},
                    "text": "CNC-402 fault E-404 spindle overheat",
                },
            }
            shared_payload = {
                "update_id": 9999,
                "message": {
                    "chat": {"id": 999},
                    "from": {"username": f"worker_{worker_idx}"},
                    "text": "CNC-402 fault E-404 spindle overheat",
                },
            }
            u_res = handle_telegram_update(unique_payload, worker_store)
            s_res = handle_telegram_update(shared_payload, worker_store)
            return (not u_res["deduplicated"], not s_res["deduplicated"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(run_file_worker, range(workers)))

    assert sum(1 for unique_ins, _ in outcomes if unique_ins) == workers
    assert sum(1 for _, shared_ins in outcomes if shared_ins) == 1
    _unlink_sqlite_files(db_file)

    # Shared :memory: store across 4 threads must also work cleanly.
    mem_workers = 4
    mem_barrier = threading.Barrier(mem_workers)
    with MaintenanceStore(":memory:") as mem_store:
        def run_mem_worker(idx: int) -> bool:
            mem_barrier.wait(timeout=10)
            res = handle_telegram_update(
                {
                    "update_id": 500,
                    "message": {
                        "chat": {"id": 1},
                        "from": {"username": f"t{idx}"},
                        "text": "CNC-402 fault E-404",
                    },
                },
                mem_store,
            )
            return not res["deduplicated"]

        with ThreadPoolExecutor(max_workers=mem_workers) as pool:
            mem_outcomes = list(pool.map(run_mem_worker, range(mem_workers)))

        assert sum(1 for won in mem_outcomes if won) == 1


def test_missing_manual_refusal_and_adversarial_fts5_queries() -> None:
    with MaintenanceStore(":memory:") as store:
        store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404: Spindle overheating check coolant flow and fan relay K4.",
        )

        # Equipment scope guard: CNC-999 must NEVER cite CNC-402.
        wrong_machine = answer_query(store, "CNC-999 spindle overheat")
        assert wrong_machine["refused"] is True
        assert wrong_machine["citations"] == []
        assert wrong_machine["answer"].startswith("INSUFFICIENT_EVIDENCE")

        # Fault scope guard: unknown fault E-999 on known machine CNC-402 must refuse.
        wrong_fault = answer_query(store, "CNC-402 fault E-999")
        assert wrong_fault["refused"] is True
        assert wrong_fault["citations"] == []
        assert wrong_fault["answer"].startswith("INSUFFICIENT_EVIDENCE")

        # Off-topic query refuses.
        off_topic = answer_query(store, "weather forecast in Madrid tomorrow")
        assert off_topic["refused"] is True
        assert off_topic["citations"] == []

        # Bilingual accent-folded match succeeds.
        spanish_query = answer_query(store, "CNC-402 código E-404 coolant")
        assert spanish_query["refused"] is False
        assert spanish_query["citations"] == ["[MAN-CNC402#sec-4.2]"]

        # Adversarial FTS5 / SQL injection strings must not raise OperationalError.
        adversarial = [
            '"spindle" OR NOT NEAR(a,b) * ^ (())',
            "'; DROP TABLE manual_chunks; --",
            "AND OR NOT NEAR",
            "*** ??? !!! ::: ---",
            "\x00\x00   ",
        ]
        for query in adversarial:
            res = answer_query(store, query)
            assert isinstance(res["refused"], bool)
            assert isinstance(res["citations"], list)

        assert answer_query(store, "AND OR NOT NEAR")["refused"] is True
        assert answer_query(store, "'; DROP TABLE manual_chunks; --")["refused"] is True

        for bad_overlap in (float("nan"), float("inf"), -0.1, 1.1, True):
            with pytest.raises(ValueError):
                answer_query(store, "CNC-402", min_token_overlap=bad_overlap)


def test_cli_demo_webhook_json_and_query(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_demo = bot.main(["--demo"])
    assert rc_demo == 0
    demo_out = json.loads(capsys.readouterr().out)
    items = demo_out["demo"]
    assert len(items) == 3
    assert items[0]["status"] == "processed"
    assert items[0]["refused"] is False
    assert items[0]["citations"] == ["[MAN-CNC402#sec-4.2]"]
    assert items[1]["status"] == "duplicate"
    assert items[1]["deduplicated"] is True
    assert items[2]["status"] == "processed"
    assert items[2]["refused"] is True
    assert items[2]["answer"].startswith("INSUFFICIENT_EVIDENCE")

    db_file = tmp_path / "cli.db"
    with MaintenanceStore(db_file) as seed_store:
        seed_store.index_manual_chunk(
            manual_id="MAN-PUMP104",
            section="sec-2.3",
            equipment_model="PUMP-104",
            content="Fault ERR-209: Bleed air from suction vent valve.",
        )

    webhook_file = tmp_path / "update.json"
    webhook_file.write_text(
        json.dumps(
            {
                "update_id": 88,
                "message": {
                    "chat": {"id": 10},
                    "from": {"username": "ana"},
                    "text": "PUMP-104 fault ERR-209 suction air",
                },
            }
        ),
        encoding="utf-8",
    )

    rc_hook = bot.main(["--db", str(db_file), "--webhook-json", f"@{webhook_file}"])
    assert rc_hook == 0
    hook_out = json.loads(capsys.readouterr().out)
    assert hook_out["status"] == "processed"
    assert hook_out["citations"] == ["[MAN-PUMP104#sec-2.3]"]

    rc_query = bot.main(["--db", str(db_file), "--query", "PUMP-104 ERR-209 suction"])
    assert rc_query == 0
    query_out = json.loads(capsys.readouterr().out)
    assert query_out["refused"] is False
    assert "[MAN-PUMP104#sec-2.3]" in query_out["answer"]

    rc_bad = bot.main(["--db", str(db_file), "--webhook-json", "{invalid-json"])
    assert rc_bad == 2
    err_out = json.loads(capsys.readouterr().err)
    assert "error" in err_out

    _unlink_sqlite_files(db_file)


@pytest.mark.parametrize(
    ("text", "expected_eq", "expected_fault"),
    [
        ("PUMP-104 ERR_12 fuga de presion grave", "PUMP-104", "ERR-12"),
        ("PUMP-104 ERR-12", "PUMP-104", "ERR-12"),
        ("PUMP-104 ERR12", "PUMP-104", "ERR12"),
        ("CNC-402 CODE_12", "CNC-402", "CODE-12"),
        ("CNC-402 ALM-12", "CNC-402", "ALM-12"),
        ("CNC-402 FLT_34", "CNC-402", "FLT-34"),
        ("CNC-402 error: E-404", "CNC-402", "E-404"),
        ("CNC-402 fault code E-404", "CNC-402", "E-404"),
        ("CNC-402 code = 123", "CNC-402", "123"),
        ("PUMP-104 P-12 seal leak", "PUMP-104", "P-12"),
        ("equipment P-12 seal leak", "P-12", "NONE"),
        ("P-12 seal leak", "UNKNOWN", "NONE"),
    ],
)
def test_extractor_code_prefix_and_separator_boundaries(
    text: str,
    expected_eq: str,
    expected_fault: str,
) -> None:
    fields = extract_maintenance_fields(text)
    assert fields["equipment_id"] == expected_eq
    assert fields["fault_code"] == expected_fault


def test_rag_boundary_scope_guard_prose_and_unknown_fault_refusal() -> None:
    with MaintenanceStore(":memory:") as store:
        store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404 (Spindle Overheat): Check coolant flow of 7 L/min and fan relay K4.",
        )
        store.index_manual_chunk(
            manual_id="MAN-PUMP104",
            section="sec-2.1",
            equipment_model="PUMP-104",
            content="Fault P-12 (Seal Leak): Isolate pump and replace mechanical seal.",
        )
        store.index_manual_chunk(
            manual_id="MAN-PUMP104",
            section="sec-2.2",
            equipment_model="PUMP-104",
            content="Fault ERR-12 (Low Oil): Top up ISO VG 46 oil reservoir.",
        )

        # Prefix isolation: partial machine or fault IDs must never cross-match.
        for bad_query in (
            "CNC-40 fault E-404",
            "CNC-4 spindle overheat",
            "PUMP-10 P-12",
            "CNC-402 E-40",
        ):
            res = answer_query(store, bad_query)
            assert res["refused"] is True
            assert res["citations"] == []
            assert res["answer"].startswith("INSUFFICIENT_EVIDENCE")

        # Prose isolation: "F-7" must NOT match "coolant flow of 7 L/min".
        prose_res = answer_query(store, "CNC-402 fault F-7")
        assert prose_res["refused"] is True
        assert prose_res["citations"] == []
        assert prose_res["answer"].startswith("INSUFFICIENT_EVIDENCE")

        # Explicit unknown fault code + matching symptom must refuse rather than citing a different fault.
        for unknown_fault_query in (
            "CNC-402 fault E-999 spindle overheat",
            "PUMP-104 P-999 seal leak",
        ):
            res = answer_query(store, unknown_fault_query)
            assert res["refused"] is True
            assert res["citations"] == []
            assert res["answer"].startswith("INSUFFICIENT_EVIDENCE")

        # Boundary-aware compact forms (MAN-CNC402 / E404) must resolve cleanly.
        compact_res = answer_query(store, "CNC-402 E404")
        assert compact_res["refused"] is False
        assert compact_res["citations"] == ["[MAN-CNC402#sec-4.2]"]

        # ERR_12 must match ERR-12 only, not P-12.
        err12_res = handle_telegram_update(
            {
                "update_id": 801,
                "message": {"chat": {"id": 1}, "text": "PUMP-104 ERR_12"},
            },
            store,
        )
        assert err12_res["extraction"]["fault_code"] == "ERR-12"
        assert err12_res["refused"] is False
        assert err12_res["citations"] == ["[MAN-PUMP104#sec-2.2]"]

    # Manual ID MAN-CNC402 with empty equipment_model still matches CNC-402 + E404.
    with MaintenanceStore(":memory:") as bare_store:
        bare_store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-1.0",
            equipment_model="",
            content="Fault E404: Inspect spindle coolant loop.",
        )
        res = answer_query(bare_store, "CNC-402 E-404")
        assert res["refused"] is False
        assert res["citations"] == ["[MAN-CNC402#sec-1.0]"]


def test_cli_utf8_bom_webhook_and_sqlite_error_exit_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_file = tmp_path / "bom.db"
    with MaintenanceStore(db_file) as seed_store:
        seed_store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404: Check coolant flow.",
        )

    bom_file = tmp_path / "bom_payload.json"
    bom_payload = {
        "update_id": 901,
        "message": {
            "chat": {"id": 22},
            "from": {"username": "bom_user"},
            "text": "CNC-402 fault E-404",
        },
    }
    bom_file.write_bytes(b"\xef\xbb\xbf" + json.dumps(bom_payload).encode("utf-8"))

    rc_bom = bot.main(["--db", str(db_file), "--webhook-json", f"@{bom_file}"])
    assert rc_bom == 0
    bom_out = json.loads(capsys.readouterr().out)
    assert bom_out["status"] == "processed"
    assert bom_out["citations"] == ["[MAN-CNC402#sec-4.2]"]

    # Corrupt SQLite DB file must return exit code 2 with JSON error on stderr (no traceback).
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database file")
    rc_err = bot.main(["--db", str(corrupt_db), "--query", "CNC-402 E-404"])
    assert rc_err == 2
    err_json = json.loads(capsys.readouterr().err)
    assert "error" in err_json

    _unlink_sqlite_files(db_file)


@pytest.mark.parametrize(
    ("text", "expected_eq", "expected_fault"),
    [
        ("CNC402 E-404", "CNC-402", "E-404"),
        ("CNC402 E404", "CNC-402", "E404"),
        ("CNC 402 E-404", "CNC-402", "E-404"),
        ("MAN-CNC402 E404", "CNC-402", "E404"),
        ("PUMP104 ERR 12", "PUMP-104", "ERR-12"),
        ("PUMP 104 fault ALM 9", "PUMP-104", "ALM-9"),
        ("CNC-402 E 404", "CNC-402", "E-404"),
        ("CNC-402 F 7", "CNC-402", "F-7"),
        ("CNC-402 FLT 3", "CNC-402", "FLT-3"),
        ("CNC-402 CODE 12", "CNC-402", "CODE-12"),
        ("CNC-402 EC 10", "CNC-402", "EC-10"),
        ("CNC-402 FC 5", "CNC-402", "FC-5"),
        ("CHIL 04 fault E 404", "CHIL-04", "E-404"),
        ("VALV09 fault E-404", "VALV-09", "E-404"),
        ("MILL-01 fault MILL-01", "MILL-01", "NONE"),
        ("[TICKET-99] PRESS-104 fault", "PRESS-104", "NONE"),
        ("CNC-402 fault in 5 minutes", "CNC-402", "NONE"),
    ],
)
def test_extractor_compact_space_separated_and_leading_tag(
    text: str,
    expected_eq: str,
    expected_fault: str,
) -> None:
    fields = extract_maintenance_fields(text)
    assert fields["equipment_id"] == expected_eq
    assert fields["fault_code"] == expected_fault


def test_rag_manual_id_scope_compact_equipment_and_space_fault_isolation() -> None:
    # 1. Manual-ID isolation and boundary-safe refusal.
    with MaintenanceStore(":memory:") as store:
        store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404 (Spindle Overheat): Verify coolant flow and fan relay K4.",
        )
        store.index_manual_chunk(
            manual_id="MAN-PUMP104",
            section="sec-2.1",
            equipment_model="PUMP-104",
            content="Fault P-12 (Seal Leak): Isolate pump and replace mechanical seal.",
        )

        man_hit = answer_query(store, "MAN-CNC402")
        assert man_hit["refused"] is False
        assert man_hit["citations"] == ["[MAN-CNC402#sec-4.2]"]

        for missing_manual in ("MAN-TURB999", "MAN-CNC40"):
            res = answer_query(store, missing_manual)
            assert res["refused"] is True
            assert res["citations"] == []
            assert res["answer"].startswith("INSUFFICIENT_EVIDENCE")

    # 2. Compact & space-separated equipment IDs must never leak PUMP-104 when CNC-402 is absent.
    with MaintenanceStore(":memory:") as pump_only:
        pump_only.index_manual_chunk(
            manual_id="MAN-PUMP104",
            section="sec-9.9",
            equipment_model="PUMP-104",
            content="Fault E-404 (Cavitation): Check suction line on PUMP-104.",
        )
        for query in ("CNC402 E-404", "CNC402 E404", "CNC 402 E-404", "MAN-CNC402 E404"):
            res = answer_query(pump_only, query)
            assert res["refused"] is True
            assert res["citations"] == []
            assert res["answer"].startswith("INSUFFICIENT_EVIDENCE")

    # 3. When both MAN-CNC402 and MAN-PUMP104 have E-404, only MAN-CNC402 is cited.
    with MaintenanceStore(":memory:") as both_store:
        both_store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404 (Spindle Overheat): Check spindle coolant flow.",
        )
        both_store.index_manual_chunk(
            manual_id="MAN-PUMP104",
            section="sec-9.9",
            equipment_model="PUMP-104",
            content="Fault E-404 (Cavitation): Check suction line on PUMP-104.",
        )
        for query in ("CNC402 E-404", "CNC402 E404", "CNC 402 E-404", "MAN-CNC402 E404"):
            res = answer_query(both_store, query)
            assert res["refused"] is False
            assert res["citations"] == ["[MAN-CNC402#sec-4.2]"]

    # 4. Space-separated fault code E 404 refuses when CNC-402 only has E-501; leading [TAG] is ignored.
    with MaintenanceStore(":memory:") as cnc_501:
        cnc_501.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-5.1",
            equipment_model="CNC-402",
            content="Fault E-501 (Axis Servo Overload): Check Line-2 ballscrew lubrication.",
        )
        space_fault_res = answer_query(cnc_501, "CNC-402 E 404")
        assert space_fault_res["refused"] is True
        assert space_fault_res["citations"] == []
        assert space_fault_res["answer"].startswith("INSUFFICIENT_EVIDENCE")

        tagged_missing = answer_query(cnc_501, "[LINE-2] CNC-999 fault E-501")
        assert tagged_missing["refused"] is True
        assert tagged_missing["citations"] == []
        assert tagged_missing["answer"].startswith("INSUFFICIENT_EVIDENCE")


def test_update_id_and_chat_id_64bit_bounds_and_cli_overflow_rejection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    max_sqlite_int = (1 << 63) - 1
    min_sqlite_int = -(1 << 63)
    db_file = tmp_path / "bounds.db"

    with MaintenanceStore(db_file) as store:
        store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404: Check spindle coolant flow.",
        )

        # Boundary max 2**63 - 1 and 0 are valid; negative chat_id down to -2**63 is valid.
        zero_res = handle_telegram_update(
            {
                "update_id": 0,
                "message": {"chat": {"id": 0}, "text": "CNC-402 fault E-404"},
            },
            store,
        )
        assert zero_res["status"] == "processed"
        assert zero_res["update_id"] == 0

        valid_res = handle_telegram_update(
            {
                "update_id": max_sqlite_int,
                "message": {
                    "chat": {"id": min_sqlite_int},
                    "text": "CNC-402 fault E-404",
                },
            },
            store,
        )
        assert valid_res["status"] == "processed"
        assert valid_res["update_id"] == max_sqlite_int

        max_chat_res = handle_telegram_update(
            {
                "update_id": max_sqlite_int - 1,
                "message": {"chat": {"id": max_sqlite_int}, "text": "CNC-402 fault E-404"},
            },
            store,
        )
        assert max_chat_res["status"] == "processed"

        # Out-of-range update_id and chat_id raise ValueError in handler and store.ingest_log.
        for bad_uid in (-1, max_sqlite_int + 1):
            with pytest.raises(ValueError):
                handle_telegram_update(
                    {
                        "update_id": bad_uid,
                        "message": {"chat": {"id": 1}, "text": "CNC-402 E-404"},
                    },
                    store,
                )
            with pytest.raises(ValueError):
                store.ingest_log(
                    update_id=bad_uid,
                    chat_id=1,
                    username="u",
                    equipment_id="CNC-402",
                    fault_code="E-404",
                    symptom="overheat",
                    severity="HIGH",
                    raw_text="CNC-402 E-404",
                )

        for bad_chat_id in (min_sqlite_int - 1, max_sqlite_int + 1):
            with pytest.raises(ValueError):
                handle_telegram_update(
                    {
                        "update_id": 10,
                        "message": {"chat": {"id": bad_chat_id}, "text": "CNC-402 E-404"},
                    },
                    store,
                )
            with pytest.raises(ValueError):
                store.ingest_log(
                    update_id=11,
                    chat_id=bad_chat_id,
                    username="u",
                    equipment_id="CNC-402",
                    fault_code="E-404",
                    symptom="overheat",
                    severity="HIGH",
                    raw_text="CNC-402 E-404",
                )

    # CLI --webhook-json must exit 2 with JSON error on stderr (never OverflowError rc=1).
    rc_overflow = bot.main(
        [
            "--db",
            str(db_file),
            "--webhook-json",
            json.dumps(
                {
                    "update_id": 1 << 63,
                    "message": {"chat": {"id": 1}, "text": "CNC-402 E-404"},
                }
            ),
        ]
    )
    captured = capsys.readouterr()
    assert rc_overflow == 2
    assert captured.out == ""
    err_json = json.loads(captured.err)
    assert isinstance(err_json["error"], str) and err_json["error"]

    _unlink_sqlite_files(db_file)


@pytest.mark.parametrize(
    ("text", "expected_eq", "expected_fault"),
    [
        ("ISO-9001 check on AGV-12 fault E-404", "AGV-12", "E-404"),
        ("SEC-2 inspection on AGV-12", "AGV-12", "NONE"),
        (
            "IEC-61508 DIN-4102 ANSI-12 OSHA-1910 NFPA-70 ASTM-123 AGV-12 fault E-404",
            "AGV-12",
            "E-404",
        ),
        ("Compliance check per ISO-9001 only", "UNKNOWN", "NONE"),
        ("equipment SEC-2 on AGV-12 fault E-404", "AGV-12", "E-404"),
    ],
)
def test_extractor_ignores_standard_and_section_prefixes(
    text: str,
    expected_eq: str,
    expected_fault: str,
) -> None:
    fields = extract_maintenance_fields(text)
    assert fields["equipment_id"] == expected_eq
    assert fields["fault_code"] == expected_fault


def test_rag_standard_tag_isolation_with_unlisted_equipment() -> None:
    with MaintenanceStore(":memory:") as store:
        store.index_manual_chunk(
            manual_id="MAN-PLC01",
            section="sec-1.1",
            equipment_model="PLC-01",
            content="Safety relay test per IEC-61508 check completed.",
        )

        # PLC-01 mentions IEC-61508, NOT AGV-12 -> must refuse.
        isolated = answer_query(store, "IEC-61508 check on AGV-12")
        assert isolated["refused"] is True
        assert isolated["citations"] == []
        assert isolated["answer"].startswith("INSUFFICIENT_EVIDENCE")

        store.index_manual_chunk(
            manual_id="MAN-AGV12",
            section="sec-3.0",
            equipment_model="AGV-12",
            content="AGV-12 safety check per IEC-61508: verify LiDAR interlock.",
        )
        matched = answer_query(store, "IEC-61508 check on AGV-12")
        assert matched["refused"] is False
        assert matched["citations"] == ["[MAN-AGV12#sec-3.0]"]


def test_unicode_homoglyph_zero_width_nfd_nfkc_boundaries() -> None:
    with MaintenanceStore(":memory:") as store:
        store.index_manual_chunk(
            manual_id="MAN-CNC402",
            section="sec-4.2",
            equipment_model="CNC-402",
            content="Fault E-404 (Spindle Overheat): Check coolant flow and fan relay K4.",
        )

        # Zero-width, NFD decomposed accent, and NFKC fullwidth characters normalize cleanly.
        for text in (
            "CNC\u200b-402 fault E\u200b-404",
            "Alarma CNC-402 co\u0301digo E-404",
            "\uff23\uff2e\uff23\uff0d\uff14\uff10\uff12 fault \uff25\uff0d\uff14\uff10\uff14",
        ):
            fields = extract_maintenance_fields(text)
            assert fields["equipment_id"] == "CNC-402"
            assert fields["fault_code"] == "E-404"
            res = answer_query(store, text)
            assert res["refused"] is False
            assert res["citations"] == ["[MAN-CNC402#sec-4.2]"]

        # Cyrillic homoglyph and Unicode Cf bypasses must NOT cross-match ASCII CNC-402.
        for bad_query in (
            "\u0421N\u0421-402 fault E-404",
            "\u0421N\u0421\u200e-402 spindle overheat",
            "TURB\u00ad-402 spindle overheat",
        ):
            homoglyph_res = answer_query(store, bad_query)
            assert homoglyph_res["refused"] is True
            assert homoglyph_res["citations"] == []
            assert homoglyph_res["answer"].startswith("INSUFFICIENT_EVIDENCE")


def test_16_thread_wal_stress_and_win_tempdir_cleanup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        db_file = tmp_dir / "wal_16t.db"
        with MaintenanceStore(db_file) as seed:
            seed.index_manual_chunk(
                manual_id="MAN-CNC402",
                section="sec-4.2",
                equipment_model="CNC-402",
                content="Fault E-404: Spindle overheat coolant check.",
            )

        barrier = threading.Barrier(16)

        def worker(tid: int) -> tuple[bool, bool]:
            with MaintenanceStore(db_file) as w_store:
                barrier.wait(timeout=10.0)
                u_res = handle_telegram_update(
                    {
                        "update_id": 10_000 + tid,
                        "message": {"chat": {"id": tid}, "text": "CNC-402 fault E-404"},
                    },
                    w_store,
                )
                s_res = handle_telegram_update(
                    {
                        "update_id": 99_999,
                        "message": {"chat": {"id": tid}, "text": "CNC-402 fault E-404"},
                    },
                    w_store,
                )
                return (not u_res["deduplicated"], not s_res["deduplicated"])

        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(pool.map(worker, range(16)))

        assert sum(1 for u, _ in outcomes if u) == 16
        assert sum(1 for _, s in outcomes if s) == 1

    assert not tmp_dir.exists()
