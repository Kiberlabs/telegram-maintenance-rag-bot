"""Sanitized SQLite FTS5 BM25 manual finder with strict inline citations and refusal."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence
import unicodedata

from maintenance_rag.db import MaintenanceStore
from maintenance_rag.extractor import (
    _KNOWN_EQUIPMENT_RE,
    _LEADING_TAG_RE,
    _NON_EQUIPMENT_PREFIXES,
    _normalize_code,
    _normalize_equipment_id,
    _strip_format_chars,
    extract_maintenance_fields,
)

_STOPWORDS = frozenset({
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "de",
    "del",
    "el",
    "en",
    "es",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "la",
    "las",
    "lo",
    "los",
    "near",
    "not",
    "of",
    "on",
    "or",
    "para",
    "por",
    "que",
    "se",
    "the",
    "this",
    "to",
    "un",
    "una",
    "what",
    "when",
    "where",
    "with",
})

_NON_EQUIPMENT_TAGS = _NON_EQUIPMENT_PREFIXES
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
_FREE_TEXT_EQUIPMENT_RE = re.compile(r"\b([^\W\d_]{2,10}[-_]\d{1,5}[A-Za-z0-9]*)\b")
_MANUAL_ID_RE = re.compile(r"(?i)\b(MAN[-_][A-Za-z0-9]{2,20}(?:[-_][A-Za-z0-9]{1,10})?)\b")
_MAX_QUERY_TOKENS = 32
_MAX_SNIPPET_CHARS = 220

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "INSUFFICIENT_EVIDENCE: No verified manual section matches the requested equipment or fault."
)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", _strip_format_chars(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _contains_identifier(folded_text: str, identifier: str) -> bool:
    """Match an equipment or fault identifier on alphanumeric token boundaries."""
    folded_id = _strip_accents(identifier).lower()
    segments = re.findall(r"[^\W\d_]+|[0-9]+", folded_id)
    if not segments:
        return False
    pattern = r"(?<![a-z0-9])" + r"[-_\s]*".join(re.escape(seg) for seg in segments) + r"(?![a-z0-9])"
    return re.search(pattern, folded_text) is not None


def _build_fts_lookup_tokens(
    effective_query: str,
    tokens: Sequence[str],
    target_equipment_ids: Sequence[str],
    target_fault_code: str,
    target_manual_ids: Sequence[str] = (),
) -> list[str]:
    """Expand FTS5 lookup tokens with compact/split forms for Stage 1 recall only."""
    lookup: list[str] = list(tokens)
    for ident in [*target_equipment_ids, *target_manual_ids, target_fault_code]:
        if not ident:
            continue
        folded_id = _strip_accents(ident).lower()
        compact_id = re.sub(r"[^a-z0-9]", "", folded_id)
        if compact_id:
            lookup.append(compact_id)
        for seg in re.findall(r"[a-z]+|[0-9]+", folded_id):
            if len(seg) >= 2 or seg.isdigit():
                lookup.append(seg)
    for tok in tokens:
        split_match = re.fullmatch(r"([a-z]+)(\d+[a-z]*)", tok)
        if split_match:
            alpha_part, num_part = split_match.groups()
            if len(alpha_part) >= 2:
                lookup.append(alpha_part)
            num_digits = re.match(r"\d+", num_part)
            if num_digits:
                lookup.append(num_digits.group(0))
    for match in re.finditer(r"([a-z]{1,10})[-_](\d{1,5}[a-z0-9]*)", _strip_accents(effective_query).lower()):
        lookup.append(f"{match.group(1)}{match.group(2)}")
    return list(dict.fromkeys(lookup))[: _MAX_QUERY_TOKENS * 2]


def extract_query_tokens(query: str) -> list[str]:
    """Normalize text and extract safe alphanumeric tokens (preserving numeric codes)."""
    if not query:
        return []
    folded = _strip_accents(query.replace("\x00", "")).lower()
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    filtered = [
        tok
        for tok in raw_tokens
        if (len(tok) >= 2 or tok.isdigit()) and tok not in _STOPWORDS
    ]
    return list(dict.fromkeys(filtered))[:_MAX_QUERY_TOKENS]


def build_safe_fts_query(tokens: Sequence[str]) -> str:
    """Build an injection-proof FTS5 OR expression from alphanumeric tokens."""
    safe_tokens = [tok for tok in tokens if re.fullmatch(r"[a-z0-9]+", tok)]
    if not safe_tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in safe_tokens)


def compute_token_overlap(
    query_tokens: Sequence[str],
    candidate_text: str,
    verified_tokens: Sequence[str] = (),
) -> float:
    """Compute fraction of query_tokens present in candidate_text (with boundary-aware code support)."""
    if not query_tokens:
        return 0.0
    folded = _strip_accents(candidate_text).lower()
    cand_tokens = set(re.findall(r"[a-z0-9]+", folded))
    verified_set = set(verified_tokens)
    matched = 0
    for tok in query_tokens:
        if tok in cand_tokens or tok in verified_set or (len(tok) >= 3 and _contains_identifier(folded, tok)):
            matched += 1
    return matched / len(query_tokens)


def _detect_manual_ids(raw_query: str) -> list[str]:
    found: list[str] = []
    for match in _MANUAL_ID_RE.finditer(raw_query):
        norm = _normalize_code(match.group(1))
        if norm not in found:
            found.append(norm)
    return found


def _detect_equipment_ids(raw_query: str, explicit_equipment_id: str | None) -> list[str]:
    found: list[str] = []
    if explicit_equipment_id:
        norm = _normalize_equipment_id(explicit_equipment_id)
        if norm and norm != "UNKNOWN":
            found.append(norm)

    cleaned_query = _LEADING_TAG_RE.sub("", raw_query)
    if cleaned_query.strip():
        extracted = extract_maintenance_fields(cleaned_query)["equipment_id"]
        if extracted != "UNKNOWN" and extracted not in found:
            found.append(extracted)
        for match in _KNOWN_EQUIPMENT_RE.finditer(cleaned_query):
            cand = f"{match.group(2).upper()}-{match.group(3).upper()}"
            if cand not in found:
                found.append(cand)
        for match in _FREE_TEXT_EQUIPMENT_RE.finditer(cleaned_query):
            cand = _normalize_code(match.group(1))
            prefix = re.match(r"^([A-Z]+)", cand)
            if prefix and prefix.group(1) in _NON_EQUIPMENT_TAGS:
                continue
            if cand not in found:
                found.append(cand)
    return found


def _detect_fault_code(raw_query: str, explicit_fault_code: str | None) -> str:
    if explicit_fault_code:
        norm = _normalize_code(explicit_fault_code)
        if norm and norm != "NONE":
            return norm
    if raw_query.strip():
        extracted = extract_maintenance_fields(raw_query)["fault_code"]
        if extracted != "NONE":
            return extracted
    return ""


def _trim_snippet(content: str) -> str:
    collapsed = " ".join(content.split())
    if len(collapsed) <= _MAX_SNIPPET_CHARS:
        return collapsed
    cutoff = collapsed[: _MAX_SNIPPET_CHARS - 3].rsplit(" ", 1)[0].strip()
    if not cutoff:
        cutoff = collapsed[: _MAX_SNIPPET_CHARS - 3].strip()
    return f"{cutoff}..."


def _refusal_response() -> dict[str, Any]:
    return {
        "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
        "citations": [],
        "refused": True,
        "hits": [],
    }


def answer_query(
    store: MaintenanceStore,
    query: str | None = None,
    *,
    query_text: str | None = None,
    equipment_id: str | None = None,
    fault_code: str | None = None,
    symptom: str | None = None,
    top_k: int = 3,
    min_token_overlap: float = 0.30,
) -> dict[str, Any]:
    """Retrieve grounded manual sections via FTS5 BM25 or refuse with INSUFFICIENT_EVIDENCE."""
    if isinstance(min_token_overlap, bool) or not isinstance(min_token_overlap, (int, float)):
        raise ValueError("min_token_overlap must be a finite float in [0.0, 1.0]")
    overlap_threshold = float(min_token_overlap)
    if not math.isfinite(overlap_threshold) or overlap_threshold < 0.0 or overlap_threshold > 1.0:
        raise ValueError("min_token_overlap must be in [0.0, 1.0]")

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be an integer")
    safe_top_k = max(1, min(top_k, 50))

    raw_query = unicodedata.normalize("NFKC", _strip_format_chars(query if query is not None else (query_text or "")))
    if equipment_id is not None:
        equipment_id = unicodedata.normalize("NFKC", _strip_format_chars(equipment_id))
    if fault_code is not None:
        fault_code = unicodedata.normalize("NFKC", _strip_format_chars(fault_code))
    if symptom is not None:
        symptom = unicodedata.normalize("NFKC", _strip_format_chars(symptom))
    parts = [
        part.strip()
        for part in (equipment_id, fault_code, symptom, raw_query)
        if part and part.strip() and part.strip().upper() not in {"UNKNOWN", "NONE"}
    ]
    effective_query = " ".join(parts)
    tokens = extract_query_tokens(effective_query)
    if not tokens:
        return _refusal_response()

    target_equipment_ids = _detect_equipment_ids(raw_query, equipment_id)
    target_manual_ids = _detect_manual_ids(raw_query)
    target_fault_code = _detect_fault_code(raw_query, fault_code)

    fts_tokens = _build_fts_lookup_tokens(
        effective_query,
        tokens,
        target_equipment_ids,
        target_fault_code,
        target_manual_ids,
    )
    fts_expr = build_safe_fts_query(fts_tokens)
    if not fts_expr:
        return _refusal_response()

    candidate_limit = max(safe_top_k * 5, 25)
    raw_candidates = store.search_manual_chunks(fts_expr, limit=candidate_limit)
    if not raw_candidates:
        return _refusal_response()

    scored_hits: list[dict[str, Any]] = []

    for row in raw_candidates:
        searchable = f"{row['equipment_model']} {row['manual_id']} {row['section']} {row['content']}"
        folded_searchable = _strip_accents(searchable).lower()

        matched_eq_ids = [
            eq_id for eq_id in target_equipment_ids if _contains_identifier(folded_searchable, eq_id)
        ]
        if target_equipment_ids:
            eq_matched = bool(matched_eq_ids)
            if not eq_matched:
                continue
        else:
            eq_matched = False

        matched_manual_ids = [
            m_id for m_id in target_manual_ids if _contains_identifier(folded_searchable, m_id)
        ]
        if target_manual_ids:
            manual_matched = bool(matched_manual_ids)
            if not manual_matched:
                continue
        else:
            manual_matched = False

        fault_matched = bool(target_fault_code and _contains_identifier(folded_searchable, target_fault_code))
        if target_fault_code and not fault_matched:
            continue

        verified_tokens: list[str] = []
        for ident in [*matched_eq_ids, *matched_manual_ids]:
            verified_tokens.extend(extract_query_tokens(ident))
            compact_ident = re.sub(r"[^a-z0-9]", "", _strip_accents(ident).lower())
            if compact_ident:
                verified_tokens.append(compact_ident)
        if fault_matched and target_fault_code:
            verified_tokens.extend(extract_query_tokens(target_fault_code))
            compact_fault = re.sub(r"[^a-z0-9]", "", _strip_accents(target_fault_code).lower())
            if compact_fault:
                verified_tokens.append(compact_fault)

        overlap = compute_token_overlap(tokens, searchable, verified_tokens=verified_tokens)
        if overlap < overlap_threshold:
            continue

        scored_hits.append(
            {
                **row,
                "equipment_match": 1 if eq_matched else 0,
                "manual_match": 1 if manual_matched else 0,
                "fault_match": 1 if fault_matched else 0,
                "overlap": overlap,
            }
        )

    if not scored_hits:
        return _refusal_response()

    scored_hits.sort(
        key=lambda item: (
            item["fault_match"],
            item["equipment_match"],
            item["manual_match"],
            item["overlap"],
            -float(item["score"]),
        ),
        reverse=True,
    )
    top_hits = scored_hits[:safe_top_k]

    chunk_ids = [int(hit["chunk_id"]) for hit in top_hits]
    if not store.verify_chunk_ids(chunk_ids):
        return _refusal_response()

    answer_lines: list[str] = []
    citations: list[str] = []
    for hit in top_hits:
        tag = f"[{hit['manual_id']}#{hit['section']}]"
        snippet = _trim_snippet(str(hit["content"]))
        answer_lines.append(f"{snippet} {tag}")
        citations.append(tag)

    formatted_answer = "\n".join(answer_lines)
    unique_citations = list(dict.fromkeys(citations))

    return {
        "answer": formatted_answer,
        "citations": unique_citations,
        "refused": False,
        "hits": [
            {
                "chunk_id": int(hit["chunk_id"]),
                "manual_id": str(hit["manual_id"]),
                "section": str(hit["section"]),
                "equipment_model": str(hit["equipment_model"]),
                "overlap": round(float(hit["overlap"]), 4),
                "bm25": round(float(hit["score"]), 6),
            }
            for hit in top_hits
        ],
    }
