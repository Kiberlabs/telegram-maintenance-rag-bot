"""Telegram maintenance webhook handler and deterministic CLI runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Sequence

from maintenance_rag.db import MaintenanceStore, _MAX_SQLITE_INT, _MIN_SQLITE_INT
from maintenance_rag.extractor import extract_maintenance_fields
from maintenance_rag.rag import answer_query


def _validate_telegram_payload(payload: Any) -> tuple[int, int, str, str]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    update_id = payload.get("update_id")
    if (
        isinstance(update_id, bool)
        or not isinstance(update_id, int)
        or update_id < 0
        or update_id > _MAX_SQLITE_INT
    ):
        raise ValueError("update_id must be a non-negative 64-bit signed integer")

    message = payload.get("message")
    if not isinstance(message, dict):
        raise ValueError("message must be a dict")

    text = message.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("message.text must be a non-empty string")

    chat = message.get("chat")
    if not isinstance(chat, dict):
        raise ValueError("message.chat must be a dict")

    chat_id = chat.get("id")
    if (
        isinstance(chat_id, bool)
        or not isinstance(chat_id, int)
        or chat_id < _MIN_SQLITE_INT
        or chat_id > _MAX_SQLITE_INT
    ):
        raise ValueError("message.chat.id must be a 64-bit signed integer")

    sender = message.get("from")
    username = "unknown"
    if isinstance(sender, dict):
        raw_user = sender.get("username")
        if isinstance(raw_user, str) and raw_user.strip():
            username = raw_user.strip()
        elif sender.get("id") is not None and not isinstance(sender.get("id"), bool):
            username = str(sender["id"])

    return update_id, chat_id, username, text


def handle_telegram_update(payload: dict[str, Any], store: MaintenanceStore) -> dict[str, Any]:
    """Validate, atomically deduplicate, extract, and ground a Telegram maintenance update."""
    update_id, chat_id, username, text = _validate_telegram_payload(payload)
    extraction = extract_maintenance_fields(text)

    inserted, record = store.ingest_log(
        update_id=update_id,
        chat_id=chat_id,
        username=username,
        equipment_id=extraction["equipment_id"],
        fault_code=extraction["fault_code"],
        symptom=extraction["symptom"],
        severity=extraction["severity"],
        raw_text=text,
    )

    if not inserted:
        stored_extraction = {
            "equipment_id": str(record["equipment_id"]),
            "fault_code": str(record["fault_code"]),
            "symptom": str(record["symptom"]),
            "severity": str(record["severity"]),
        }
        return {
            "status": "duplicate",
            "update_id": update_id,
            "deduplicated": True,
            "extraction": stored_extraction,
            "answer": f"Duplicate update_id={update_id} ignored.",
            "citations": [],
            "refused": False,
        }

    rag_result = answer_query(
        store,
        query=text,
        equipment_id=extraction["equipment_id"],
        fault_code=extraction["fault_code"],
        symptom=extraction["symptom"],
    )

    return {
        "status": "processed",
        "update_id": update_id,
        "deduplicated": False,
        "extraction": extraction,
        "answer": rag_result["answer"],
        "citations": rag_result["citations"],
        "refused": rag_result["refused"],
    }


def seed_demo_manuals(store: MaintenanceStore) -> None:
    """Seed deterministic sample industrial manual sections for --demo execution."""
    store.index_manual_chunk(
        manual_id="MAN-CNC402",
        section="sec-4.2",
        equipment_model="CNC-402",
        content=(
            "Fault E-404 (Spindle Overheat): Stop spindle feed immediately, verify coolant "
            "flow >= 12 L/min, inspect spindle fan relay K4, and allow motor housing to cool "
            "below 45 C before resetting alarm E-404."
        ),
    )
    store.index_manual_chunk(
        manual_id="MAN-CNC402",
        section="sec-5.1",
        equipment_model="CNC-402",
        content=(
            "Fault E-501 (Axis Servo Overload): Check X/Y ballscrew lubrication pressure "
            "and clear chip accumulation around linear encoder strips."
        ),
    )
    store.index_manual_chunk(
        manual_id="MAN-PUMP104",
        section="sec-2.3",
        equipment_model="PUMP-104",
        content=(
            "Fault ERR-209 (Cavitation & Pressure Drop): Inspect suction strainer for debris, "
            "bleed air from housing vent valve, and confirm inlet pressure exceeds 1.4 bar."
        ),
    )


def _run_demo(store: MaintenanceStore) -> dict[str, Any]:
    seed_demo_manuals(store)

    happy_payload = {
        "update_id": 1001,
        "message": {
            "chat": {"id": 5001},
            "from": {"username": "tech_carlos"},
            "text": "CNC-402 fault E-404 spindle overheat urgent",
        },
    }
    duplicate_payload = dict(happy_payload)
    missing_payload = {
        "update_id": 1002,
        "message": {
            "chat": {"id": 5001},
            "from": {"username": "tech_carlos"},
            "text": "TURB-999 fault ERR-901 bearing vibration critical",
        },
    }

    return {
        "demo": [
            handle_telegram_update(happy_payload, store),
            handle_telegram_update(duplicate_payload, store),
            handle_telegram_update(missing_payload, store),
        ]
    }


def _load_webhook_json(raw_arg: str) -> dict[str, Any]:
    stripped = raw_arg.strip()
    if stripped.startswith("@"):
        file_path = Path(stripped[1:])
        raw_json = file_path.read_text(encoding="utf-8-sig")
    elif not stripped.startswith("{") and Path(stripped).is_file():
        raw_json = Path(stripped).read_text(encoding="utf-8-sig")
    else:
        raw_json = stripped

    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("Webhook JSON root must be an object")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="maintenance-rag",
        description="Deterministic Telegram maintenance log intake and FTS5 manual RAG CLI.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="SQLite database path (defaults to ':memory:' for --demo, 'maintenance_rag.db' otherwise).",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--demo",
        action="store_true",
        help="Seed sample manuals and run happy-path, duplicate replay, and refusal demo.",
    )
    group.add_argument(
        "--webhook-json",
        metavar="JSON_OR_PATH",
        help="Process a Telegram update JSON string, file path, or @path.",
    )
    group.add_argument(
        "--query",
        metavar="TEXT",
        help="Query the manual finder against the SQLite database.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    db_path = args.db
    if db_path is None:
        db_path = ":memory:" if args.demo else "maintenance_rag.db"

    try:
        with MaintenanceStore(db_path) as store:
            if args.demo:
                output = _run_demo(store)
            elif args.webhook_json is not None:
                payload = _load_webhook_json(args.webhook_json)
                output = handle_telegram_update(payload, store)
            else:
                rag_res = answer_query(store, query=args.query)
                output = {
                    "query": args.query,
                    "answer": rag_res["answer"],
                    "citations": rag_res["citations"],
                    "refused": rag_res["refused"],
                }
    except (OSError, sqlite3.Error, json.JSONDecodeError, ValueError, TypeError) as exc:
        err_payload = {"error": str(exc)}
        print(json.dumps(err_payload, ensure_ascii=False), file=sys.stderr)
        return 2

    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
