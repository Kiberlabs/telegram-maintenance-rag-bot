"""Deterministic Telegram industrial maintenance RAG package."""

from __future__ import annotations

from typing import Any

from maintenance_rag.db import MaintenanceStore
from maintenance_rag.extractor import extract_maintenance_fields
from maintenance_rag.rag import answer_query

__version__ = "0.1.0"

__all__ = [
    "MaintenanceStore",
    "__version__",
    "answer_query",
    "extract_maintenance_fields",
    "handle_telegram_update",
]


def __getattr__(name: str) -> Any:
    if name == "handle_telegram_update":
        from maintenance_rag.bot import handle_telegram_update

        return handle_telegram_update
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
