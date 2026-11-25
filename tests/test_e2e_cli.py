from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from maintenance_rag import MaintenanceStore, answer_query, handle_telegram_update

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "maintenance_rag.bot", *args],
        cwd=str(cwd),
        env=_cli_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        shell=False,
        check=False,
    )


def _tg_payload(
    update_id: int,
    text: str,
    *,
    chat_id: int = 100,
    username: str = "tech_ops",
) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "chat": {"id": chat_id},
            "from": {"id": chat_id, "username": username},
            "text": text,
        },
    }


def _unlink_db_artifacts(db_path: Path) -> None:
    db_path.unlink()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()


def test_t1_cli_demo_deterministic_json(tmp_path: Path) -> None:
    first = _run_cli(["--demo"], cwd=tmp_path)
    second = _run_cli(["--demo"], cwd=tmp_path)

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert not (tmp_path / "maintenance_rag.db").exists()

    payload_1 = json.loads(first.stdout)
    payload_2 = json.loads(second.stdout)
    assert payload_1 == payload_2

    demo = payload_1["demo"]
    assert len(demo) == 3

    assert demo[0]["status"] == "processed"
    assert demo[0]["deduplicated"] is False
    assert demo[0]["refused"] is False
    assert demo[0]["citations"] == ["[MAN-CNC402#sec-4.2]"]
    assert "[MAN-CNC402#sec-4.2]" in demo[0]["answer"]

    assert demo[1]["status"] == "duplicate"
    assert demo[1]["deduplicated"] is True
    assert demo[1]["refused"] is False
    assert demo[1]["citations"] == []

    assert demo[2]["status"] == "processed"
    assert demo[2]["deduplicated"] is False
    assert demo[2]["refused"] is True
    assert demo[2]["citations"] == []
    assert "INSUFFICIENT_EVIDENCE" in demo[2]["answer"]


def test_t1_webhook_json_ingestion_and_extraction(tmp_path: Path) -> None:
    db_path = tmp_path / "t1_ingest.db"
    payload = _tg_payload(2001, "CNC-402 fault E-404 spindle overheat urgent", chat_id=501)

    proc = _run_cli(["--db", str(db_path), "--webhook-json", json.dumps(payload)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr

    data = json.loads(proc.stdout)
    assert data["status"] == "processed"
    assert data["update_id"] == 2001
    assert data["deduplicated"] is False
    assert set(data["extraction"]) == {"equipment_id", "fault_code", "symptom", "severity"}
    assert data["extraction"]["equipment_id"] == "CNC-402"
    assert data["extraction"]["fault_code"] == "E-404"
    assert data["extraction"]["severity"] == "HIGH"
    assert "overheat" in data["extraction"]["symptom"].lower()


def test_t1_manual_indexing_and_strict_citations(tmp_path: Path) -> None:
    db_path = tmp_path / "t1_cite.db"
    with MaintenanceStore(db_path) as store:
        chunk_id = store.index_manual_chunk(
            "MAN-PUMP07",
            "sec-2.1",
            "Pump PUMP-07 cavitation fault F-210: inspect suction strainer and bleed air valve before restart.",
            equipment_model="PUMP-07",
        )
        assert chunk_id > 0

    proc = _run_cli(
        ["--db", str(db_path), "--query", "PUMP-07 cavitation fault F-210 suction strainer"],
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr

    data = json.loads(proc.stdout)
    assert data["refused"] is False
    assert data["citations"] == ["[MAN-PUMP07#sec-2.1]"]
    assert "[MAN-PUMP07#sec-2.1]" in data["answer"]
    assert "strainer" in data["answer"].lower()


def test_t1_atomic_update_id_dedup_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "t1_dedup.db"
    raw_json = json.dumps(_tg_payload(3001, "COMP-10 fault E-112 pressure drop high", chat_id=77))

    first_proc = _run_cli(["--db", str(db_path), "--webhook-json", raw_json], cwd=tmp_path)
    second_proc = _run_cli(["--db", str(db_path), "--webhook-json", raw_json], cwd=tmp_path)

    assert first_proc.returncode == 0, first_proc.stderr
    assert second_proc.returncode == 0, second_proc.stderr

    first = json.loads(first_proc.stdout)
    second = json.loads(second_proc.stdout)

    assert first["status"] == "processed"
    assert first["deduplicated"] is False
    assert second["status"] == "duplicate"
    assert second["deduplicated"] is True
    assert second["refused"] is False
    assert second["citations"] == []
    assert second["extraction"] == first["extraction"]

    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        row_count = conn.execute(
            "SELECT COUNT(*) FROM maintenance_logs WHERE update_id = ?",
            (3001,),
        ).fetchone()[0]
    assert row_count == 1

    with MaintenanceStore(db_path) as store:
        saved = store.get_log(3001)
    assert saved is not None
    assert saved["equipment_id"] == "COMP-10"
    assert saved["fault_code"] == "E-112"


def test_t2_zero_hallucination_refusal_missing_manual(tmp_path: Path) -> None:
    empty_db = tmp_path / "t2_empty.db"
    empty_proc = _run_cli(
        ["--db", str(empty_db), "--query", "TURB-999 fault ERR-901 bearing vibration"],
        cwd=tmp_path,
    )
    assert empty_proc.returncode == 0, empty_proc.stderr
    empty_data = json.loads(empty_proc.stdout)
    assert empty_data["refused"] is True
    assert empty_data["citations"] == []
    assert "INSUFFICIENT_EVIDENCE" in empty_data["answer"]

    seeded_db = tmp_path / "t2_seeded.db"
    with MaintenanceStore(seeded_db) as store:
        store.index_manual_chunk(
            "MAN-CNC402",
            "sec-4.2",
            "CNC-402 fault E-404 spindle overheat: verify coolant flow and fan relay K4.",
            equipment_model="CNC-402",
        )

    for query_text in ("CNC-999 fault E-404 spindle overheat", "CNC-402 fault E-999 unknown alarm"):
        proc = _run_cli(["--db", str(seeded_db), "--query", query_text], cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert data["refused"] is True
        assert data["citations"] == []
        assert "INSUFFICIENT_EVIDENCE" in data["answer"]


def test_t2_invalid_webhook_payload_graceful_rejection(tmp_path: Path) -> None:
    db_path = tmp_path / "t2_invalid.db"
    invalid_cli_inputs = [
        "{bad json",
        "[]",
        json.dumps({"message": {"chat": {"id": 1}, "text": "CNC-402 fault E-404"}}),
        json.dumps({"update_id": 1, "message": {"chat": {"id": 1}, "text": "   "}}),
        json.dumps({"update_id": 1, "message": {"chat": {}, "text": "CNC-402 ok"}}),
    ]

    for raw in invalid_cli_inputs:
        proc = _run_cli(["--db", str(db_path), "--webhook-json", raw], cwd=tmp_path)
        assert proc.returncode == 2
        assert proc.stdout == ""
        err = json.loads(proc.stderr)
        assert isinstance(err["error"], str) and err["error"]

    invalid_dicts: list[dict[str, Any]] = [
        {},
        {"update_id": True, "message": {"chat": {"id": 1}, "text": "ok"}},
        {"update_id": 2, "message": {"chat": {"id": 1}, "text": ""}},
        {"update_id": 3, "message": {"chat": {}, "text": "CNC-402 ok"}},
    ]
    with MaintenanceStore(db_path) as store:
        for bad in invalid_dicts:
            with pytest.raises(ValueError):
                handle_telegram_update(bad, store)

        valid = handle_telegram_update(_tg_payload(4001, "CNC-402 routine inspection"), store)
        assert valid["status"] == "processed"

    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM maintenance_logs").fetchone()[0]
    assert count == 1


def test_t2_adversarial_fts5_punctuation_and_operators(tmp_path: Path) -> None:
    db_path = tmp_path / "t2_fts5.db"
    with MaintenanceStore(db_path) as store:
        store.index_manual_chunk(
            "MAN-CNC402",
            "sec-4.2",
            "CNC-402 fault E-404 spindle overheat: inspect coolant flow and fan relay K4.",
            equipment_model="CNC-402",
        )
        seed_res = handle_telegram_update(
            _tg_payload(4501, "CNC-402 fault E-404 spindle overheat"),
            store,
        )
        assert seed_res["status"] == "processed"

    adversarial_queries = [
        'CNC-402 NEAR/2 E-404 OR "spindle" NOT * () : ^ ; DROP TABLE manual_chunks; --',
        '*** () : ^ "" -- OR AND NOT NEAR',
        '"unterminated quote AND (broken:expr) ; DELETE FROM maintenance_logs; --',
    ]
    for idx, query_text in enumerate(adversarial_queries):
        proc = _run_cli(["--db", str(db_path), "--query", query_text], cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        cli_data = json.loads(proc.stdout)
        assert "answer" in cli_data and isinstance(cli_data["citations"], list)
        if idx >= 1:
            assert cli_data["refused"] is True
            assert cli_data["citations"] == []
            assert "INSUFFICIENT_EVIDENCE" in cli_data["answer"]

    with MaintenanceStore(db_path) as store:
        for idx, query_text in enumerate(adversarial_queries):
            res = answer_query(store, query=query_text)
            assert isinstance(res["refused"], bool)
            if idx >= 1:
                assert res["refused"] is True
                assert res["citations"] == []
                assert "INSUFFICIENT_EVIDENCE" in res["answer"]

    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        log_count = conn.execute("SELECT COUNT(*) FROM maintenance_logs").fetchone()[0]
    assert log_count == 1

    clean_proc = _run_cli(
        ["--db", str(db_path), "--query", "CNC-402 fault E-404 spindle overheat"],
        cwd=tmp_path,
    )
    assert clean_proc.returncode == 0, clean_proc.stderr
    clean_data = json.loads(clean_proc.stdout)
    assert clean_data["refused"] is False
    assert clean_data["citations"] == ["[MAN-CNC402#sec-4.2]"]


def test_t2_cli_webhook_json_file_path_and_empty_query(tmp_path: Path) -> None:
    db_path = tmp_path / "t2_file.db"
    plain_file = tmp_path / "update.json"
    plain_file.write_text(
        json.dumps(_tg_payload(5001, "HVAC-03 alarm ALM-12 high discharge temp")),
        encoding="utf-8",
    )
    at_file = tmp_path / "update_at.json"
    at_file.write_text(
        json.dumps(_tg_payload(5002, "HVAC-03 filter pressure minor")),
        encoding="utf-8",
    )

    plain_proc = _run_cli(["--db", str(db_path), "--webhook-json", str(plain_file)], cwd=tmp_path)
    assert plain_proc.returncode == 0, plain_proc.stderr
    plain_data = json.loads(plain_proc.stdout)
    assert plain_data["status"] == "processed"
    assert plain_data["update_id"] == 5001

    at_proc = _run_cli(["--db", str(db_path), "--webhook-json", f"@{at_file}"], cwd=tmp_path)
    assert at_proc.returncode == 0, at_proc.stderr
    at_data = json.loads(at_proc.stdout)
    assert at_data["status"] == "processed"
    assert at_data["update_id"] == 5002

    for empty_q in ("", "   "):
        q_proc = _run_cli(["--db", str(db_path), "--query", empty_q], cwd=tmp_path)
        assert q_proc.returncode == 0, q_proc.stderr
        q_data = json.loads(q_proc.stdout)
        assert q_data["refused"] is True
        assert q_data["citations"] == []
        assert "INSUFFICIENT_EVIDENCE" in q_data["answer"]


def test_t3_webhook_extraction_triggers_manual_citation_e2e(tmp_path: Path) -> None:
    db_path = tmp_path / "t3_extract_rag.db"
    with MaintenanceStore(db_path) as store:
        store.index_manual_chunk(
            "MAN-VFD09",
            "sec-3.4",
            "VFD-09 fault ERR-209 DC bus overvoltage: check braking resistor R2 and deceleration ramp >= 8s.",
            equipment_model="VFD-09",
        )

    payload = _tg_payload(6001, "VFD-09 alarm ERR-209 DC bus overvoltage emergency shutdown")
    proc = _run_cli(["--db", str(db_path), "--webhook-json", json.dumps(payload)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr

    data = json.loads(proc.stdout)
    assert data["status"] == "processed"
    assert data["deduplicated"] is False
    assert data["extraction"]["equipment_id"] == "VFD-09"
    assert data["extraction"]["fault_code"] == "ERR-209"
    assert data["extraction"]["severity"] == "CRITICAL"
    assert data["refused"] is False
    assert data["citations"] == ["[MAN-VFD09#sec-3.4]"]
    assert "[MAN-VFD09#sec-3.4]" in data["answer"]


def test_t3_duplicate_webhook_after_manual_update_preserves_idempotency(tmp_path: Path) -> None:
    db_path = tmp_path / "t3_idemp.db"
    payload_json = json.dumps(_tg_payload(101, "BLR-05 fault F-77 low water cutoff critical"))

    initial_proc = _run_cli(["--db", str(db_path), "--webhook-json", payload_json], cwd=tmp_path)
    assert initial_proc.returncode == 0, initial_proc.stderr
    initial = json.loads(initial_proc.stdout)
    assert initial["status"] == "processed"
    assert initial["refused"] is True
    assert initial["citations"] == []

    with MaintenanceStore(db_path) as store:
        store.index_manual_chunk(
            "MAN-BLR05",
            "sec-1.8",
            "BLR-05 fault F-77 low water cutoff: blow down float chamber and verify probe continuity.",
            equipment_model="BLR-05",
        )

    replay_proc = _run_cli(["--db", str(db_path), "--webhook-json", payload_json], cwd=tmp_path)
    assert replay_proc.returncode == 0, replay_proc.stderr
    replay = json.loads(replay_proc.stdout)
    assert replay["status"] == "duplicate"
    assert replay["deduplicated"] is True
    assert replay["refused"] is False
    assert replay["citations"] == []
    assert replay["answer"] == "Duplicate update_id=101 ignored."

    query_proc = _run_cli(
        ["--db", str(db_path), "--query", "BLR-05 fault F-77 low water cutoff"],
        cwd=tmp_path,
    )
    assert query_proc.returncode == 0, query_proc.stderr
    query_data = json.loads(query_proc.stdout)
    assert query_data["refused"] is False
    assert query_data["citations"] == ["[MAN-BLR05#sec-1.8]"]


def test_t3_concurrent_wal_webhook_and_query_stress(tmp_path: Path) -> None:
    db_path = tmp_path / "t3_wal_stress.db"
    with MaintenanceStore(db_path) as store:
        store.index_manual_chunk(
            "MAN-ROB04",
            "sec-5.1",
            "ROB-04 fault E-510 servo overload: inspect axis 3 gearbox temperature and encoder cable.",
            equipment_model="ROB-04",
        )

    def send_update(uid: int) -> dict[str, Any]:
        with MaintenanceStore(db_path) as thread_store:
            return handle_telegram_update(
                _tg_payload(uid, "ROB-04 fault E-510 servo overload urgent"),
                thread_store,
            )

    def run_query() -> dict[str, Any]:
        with MaintenanceStore(db_path) as thread_store:
            return answer_query(thread_store, query="ROB-04 fault E-510 servo overload")

    update_ids = list(range(7001, 7013)) * 2
    with ThreadPoolExecutor(max_workers=8) as pool:
        webhook_futures = [pool.submit(send_update, uid) for uid in update_ids]
        query_futures = [pool.submit(run_query) for _ in range(12)]

        webhook_results = [fut.result() for fut in webhook_futures]
        query_results = [fut.result() for fut in query_futures]

    processed = [r for r in webhook_results if r["status"] == "processed"]
    duplicates = [r for r in webhook_results if r["status"] == "duplicate"]
    assert len(processed) == 12
    assert len(duplicates) == 12
    assert all(
        res["refused"] is False and "[MAN-ROB04#sec-5.1]" in res["citations"]
        for res in query_results
    )

    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        row_count = conn.execute("SELECT COUNT(*) FROM maintenance_logs").fetchone()[0]
    assert row_count == 12

    _unlink_db_artifacts(db_path)
    assert not db_path.exists()


def test_t4_plant_shift_triage_multi_equipment_workflow(tmp_path: Path) -> None:
    db_path = tmp_path / "t4_shift.db"
    with MaintenanceStore(db_path) as store:
        store.index_manual_chunk(
            "MAN-CNC402",
            "sec-4.2",
            "CNC-402 fault E-404 spindle overheat: stop feed, verify coolant >= 12 L/min, inspect relay K4.",
            equipment_model="CNC-402",
        )
        store.index_manual_chunk(
            "MAN-PRESS12",
            "sec-6.0",
            "PRESS-12 fault E-305 hydraulic pressure leak: isolate manifold valve MV2 and bleed circuit to 180 bar.",
            equipment_model="PRESS-12",
        )

    events = [
        _tg_payload(8001, "CNC-402 fault E-404 spindle overheat urgent"),
        _tg_payload(8002, "PRESS-12 fault E-305 hydraulic pressure leak"),
        _tg_payload(8002, "PRESS-12 fault E-305 hydraulic pressure leak"),
        _tg_payload(8003, "TURB-888 fault ERR-888 rotor vibration critical"),
    ]
    results = []
    for ev in events:
        proc = _run_cli(["--db", str(db_path), "--webhook-json", json.dumps(ev)], cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        results.append(json.loads(proc.stdout))

    assert results[0]["status"] == "processed"
    assert results[0]["citations"] == ["[MAN-CNC402#sec-4.2]"]
    assert results[0]["extraction"]["severity"] == "HIGH"

    assert results[1]["status"] == "processed"
    assert results[1]["citations"] == ["[MAN-PRESS12#sec-6.0]"]
    assert results[1]["extraction"]["severity"] == "HIGH"

    assert results[2]["status"] == "duplicate"
    assert results[2]["deduplicated"] is True
    assert results[2]["citations"] == []

    assert results[3]["status"] == "processed"
    assert results[3]["extraction"]["severity"] == "CRITICAL"
    assert results[3]["refused"] is True
    assert results[3]["citations"] == []
    assert "INSUFFICIENT_EVIDENCE" in results[3]["answer"]

    with MaintenanceStore(db_path) as store:
        assert store.get_log(8001)["equipment_id"] == "CNC-402"
        assert store.get_log(8002)["equipment_id"] == "PRESS-12"
        assert store.get_log(8003)["equipment_id"] == "TURB-888"


def test_t4_spanish_english_bilingual_maintenance_log(tmp_path: Path) -> None:
    db_path = tmp_path / "t4_bilingual.db"
    with MaintenanceStore(db_path) as store:
        store.index_manual_chunk(
            "MAN-PRESS12",
            "sec-6.0",
            "PRESS-12 fault E-305 hydraulic pressure leak: isolate manifold valve MV2 and inspect high-pressure seal.",
            equipment_model="PRESS-12",
        )

    bilingual_text = (
        "PRESS-12 fallo E-305: fuga hidráulica / hydraulic pressure leak "
        "urgente, revisión rápida en línea española"
    )
    payload = _tg_payload(9001, bilingual_text, username="tecnico_es")
    proc = _run_cli(["--db", str(db_path), "--webhook-json", json.dumps(payload)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr

    data = json.loads(proc.stdout)
    assert data["status"] == "processed"
    assert data["extraction"]["equipment_id"] == "PRESS-12"
    assert data["extraction"]["fault_code"] == "E-305"
    assert data["extraction"]["severity"] == "HIGH"
    assert "hidráulica" in data["extraction"]["symptom"]
    assert "española" in data["extraction"]["symptom"]
    assert data["refused"] is False
    assert data["citations"] == ["[MAN-PRESS12#sec-6.0]"]
    assert "[MAN-PRESS12#sec-6.0]" in data["answer"]

    with MaintenanceStore(db_path) as store:
        saved = store.get_log(9001)
    assert saved is not None
    assert saved["raw_text"] == bilingual_text


def test_t4_cold_start_wal_persistence_across_subprocesses(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "cold_start.db"
    assert not db_path.exists()

    payload = json.dumps(_tg_payload(9501, "CNC-402 fault E-404 spindle overheat urgent"))
    first_proc = _run_cli(["--db", str(db_path), "--webhook-json", payload], cwd=tmp_path)
    second_proc = _run_cli(["--db", str(db_path), "--webhook-json", payload], cwd=tmp_path)

    assert first_proc.returncode == 0, first_proc.stderr
    assert second_proc.returncode == 0, second_proc.stderr
    assert json.loads(first_proc.stdout)["status"] == "processed"
    assert json.loads(second_proc.stdout)["status"] == "duplicate"

    with MaintenanceStore(db_path) as store:
        assert store.journal_mode() == "wal"
        assert store.busy_timeout() >= 5000
        persisted = store.get_log(9501)
        assert persisted is not None
        assert persisted["equipment_id"] == "CNC-402"
        assert persisted["fault_code"] == "E-404"

    _unlink_db_artifacts(db_path)
    assert not db_path.exists()
