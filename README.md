# KiberLabs — Telegram Maintenance Log & Equipment Manual RAG Bot

[![CI](https://github.com/Kiberlabs/telegram-maintenance-rag-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiberlabs/telegram-maintenance-rag-bot/actions/workflows/ci.yml)

A deterministic **Python 3.11+ industrial maintenance intake, SQLite (`WAL` + `FTS5`) manual finder, and zero-hallucination citation bot** built with zero external runtime dependencies.

Incoming Telegram maintenance reports are atomically deduplicated by `update_id` (`BEGIN IMMEDIATE` + `ON CONFLICT DO NOTHING`), parsed into structured fields (`equipment_id`, `fault_code`, `symptom`, `severity`) across English and Spanish shop-floor logs, and grounded against indexed equipment manuals with strict `[manual_id#section]` inline citations—or deterministic `INSUFFICIENT_EVIDENCE` abstention whenever no verified manual section supports the fault or asset.

> **Public Evaluation Sandbox & Scope Note:** This repository contains the open Python standard-library core, deterministic CLI/webhook demo, and `pytest` verification suite operating on synthetic industrial fixtures under the [MIT License](LICENSE). Production Telegram polling/webhook gateways, ERP/CMMS connectors, and multi-tenant deployment manifests are maintained in **KiberLabs Private Enterprise Repositories** under client SOW.

---

## Architecture

```mermaid
flowchart LR
    TG["Telegram Update JSON\n(EN / ES Field Report)"] --> Guard["Payload Validator &\nAtomic update_id Dedup"]
    Guard <--> DB[("SQLite WAL + FTS5\nMaintenance Logs & Manual Chunks")]
    Guard --> Ext["Deterministic Extractor\n(Equipment · Fault · Symptom · Severity)"]
    Ext --> RAG["Sanitized FTS5 BM25 Retriever\n& Equipment/Fault Scope Guard"]
    DB --> RAG
    RAG --> Out["Inline [manual_id#section] Citations\nor INSUFFICIENT_EVIDENCE"]
```

## Key Engineering Highlights

- **Hardened SQLite WAL & Cold-Start Resilience:** Sets `PRAGMA busy_timeout=5000` before checking and enabling `PRAGMA journal_mode=WAL`, retries transient `OperationalError` lock contention with jitter, closes failed connection handles on every error path (preventing Windows `WinError 32`), and uses external-content `FTS5` triggers so manual chunks and search indexes never drift.
- **Atomic `update_id` Idempotency:** Serializes Telegram webhook replays using `BEGIN IMMEDIATE` + `INSERT ... ON CONFLICT(update_id) DO NOTHING`, ensuring duplicate deliveries are safely flagged under multi-thread concurrency.
- **Bilingual Industrial Extraction (`EN`/`ES`):** Extracts `fault_code` before `equipment_id` to avoid misclassifying codes like `E-404` or `ERR-209` as asset tags, normalizes severity (`CRITICAL`/`HIGH`/`MEDIUM`/`LOW`), and handles accent-folded Spanish terminology.
- **Zero-Hallucination Manual RAG:** Sanitizes FTS5 boolean operators (`AND`/`OR`/`NOT`/`NEAR`) and punctuation, enforces explicit equipment and fault scope guards (`CNC-999` never cites `CNC-402`), verifies `chunk_id` integrity, and attaches `[manual_id#section]` inline to every factual claim.

---

## Quickstart

```bash
# 1. Run the automated pytest suite
python -m pytest tests/test_maintenance_rag.py -v

# 2. Run the deterministic end-to-end demo (happy path + dedup + missing-manual refusal)
PYTHONPATH=src python -m maintenance_rag.bot --demo

# 3. Process a webhook payload or query an existing SQLite DB
PYTHONPATH=src python -m maintenance_rag.bot --db maintenance.db --webhook-json '{"update_id": 101, "message": {"chat": {"id": 55}, "from": {"username": "tech_ana"}, "text": "CNC-402 fault E-404 spindle overheat"}}'
PYTHONPATH=src python -m maintenance_rag.bot --db maintenance.db --query "CNC-402 E-404 spindle overheat"
```

### Sample Output (`--demo`)

```json
{
  "demo": [
    {
      "status": "processed",
      "update_id": 1001,
      "deduplicated": false,
      "refused": false,
      "citations": ["[MAN-CNC402#sec-4.2]"]
    },
    {
      "status": "duplicate",
      "update_id": 1001,
      "deduplicated": true,
      "refused": false,
      "citations": []
    },
    {
      "status": "processed",
      "update_id": 1002,
      "deduplicated": false,
      "refused": true,
      "citations": []
    }
  ]
}
```

---

## Project Layout

```text
telegram-maintenance-rag-bot/
├── .github/workflows/ci.yml        # Python 3.11 / 3.12 GitHub Actions CI matrix
├── LICENSE                         # MIT License
├── pyproject.toml                  # Zero-dependency Python 3.11+ package & pytest config
├── README.md                       # Architecture overview, quickstart & sample output
├── src/maintenance_rag/
│   ├── __init__.py                 # Package exports & version metadata
│   ├── db.py                       # Hardened SQLite WAL + FTS5 store & atomic dedup
│   ├── extractor.py                # Deterministic EN/ES equipment, fault & severity parser
│   ├── rag.py                      # Sanitized FTS5 BM25 retriever & citation verifier
│   └── bot.py                      # Telegram update handler & deterministic CLI
└── tests/
    ├── test_maintenance_rag.py     # Unit, concurrency, FTS5 injection & regression tests
    └── test_e2e_cli.py             # End-to-end CLI, persistence & contract tests
```

---

## License

MIT — Built by **KiberLabs Engineering** (*AI & Python Automation Studio*).
