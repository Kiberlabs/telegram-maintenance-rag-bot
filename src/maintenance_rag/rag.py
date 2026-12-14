"""Sanitized SQLite FTS5 BM25 manual finder with strict inline citations and refusal."""

from __future__ import annotations

from functools import lru_cache
import heapq
import math
import re
from typing import Any, Sequence
import unicodedata

from maintenance_rag.db import MaintenanceStore
from maintenance_rag.extractor import (
    _KNOWN_EQUIPMENT_RE,
    _LEADING_TAG_RE,
    _NON_EQUIPMENT_PREFIXES,
    _extract_fault_and_equipment,
    _normalize_code,
    _normalize_equipment_id,
    _prefix_alpha,
    _strip_accents,
    _strip_format_chars,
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
_ID_SEGMENT_RE = re.compile(r"[^\W\d_]+|[0-9]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ALNUM_SPLIT_RE = re.compile(r"[a-z]+|[0-9]+")
_TOK_SPLIT_RE = re.compile(r"([a-z]+)(\d+)([a-z]*)")
_HYPHEN_ID_RE = re.compile(r"([a-z]{1,10})[-_](\d{1,5}[a-z0-9]*)")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MAX_QUERY_TOKENS = 32
_MAX_SNIPPET_CHARS = 220

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "INSUFFICIENT_EVIDENCE: No verified manual section matches the requested equipment or fault."
)


def _clean_nfkc(text: str) -> str:
    if text.isascii():
        return text
    return unicodedata.normalize("NFKC", _strip_format_chars(text))


@lru_cache(maxsize=256)
def _compile_identifier_pattern(identifier: str) -> re.Pattern[str] | None:
    folded_id = identifier.lower() if identifier.isascii() else _strip_accents(identifier).lower()
    segments = _ID_SEGMENT_RE.findall(folded_id)
    if not segments:
        return None
    pattern = r"(?<![a-z0-9])" + r"[-_\s]*".join(re.escape(seg) for seg in segments) + r"(?![a-z0-9])"
    return re.compile(pattern)


def _contains_identifier(folded_text: str, identifier: str) -> bool:
    """Match an equipment or fault identifier on alphanumeric token boundaries."""
    pat = _compile_identifier_pattern(identifier)
    return pat is not None and pat.search(folded_text) is not None


@lru_cache(maxsize=256)
def _compact_alnum(ident: str) -> str:
    folded = ident.lower() if ident.isascii() else _strip_accents(ident).lower()
    return _NON_ALNUM_RE.sub("", folded)


@lru_cache(maxsize=256)
def _identifier_lookup_parts(ident: str) -> tuple[str, ...]:
    folded_id = ident.lower() if ident.isascii() else _strip_accents(ident).lower()
    parts: list[str] = []
    compact_id = _NON_ALNUM_RE.sub("", folded_id)
    if compact_id:
        parts.append(compact_id)
    for seg in _ALNUM_SPLIT_RE.findall(folded_id):
        if len(seg) >= 2 or seg.isdigit():
            parts.append(seg)
    return tuple(parts)


@lru_cache(maxsize=256)
def _verified_ident_tokens(ident: str) -> tuple[str, ...]:
    parts = list(_extract_query_tokens_cached(ident))
    compact_ident = _compact_alnum(ident)
    if compact_ident:
        parts.append(compact_ident)
    return tuple(parts)


def _build_fts_lookup_tokens(
    effective_query: str,
    tokens: Sequence[str],
    target_equipment_ids: Sequence[str],
    target_fault_code: str,
    target_manual_ids: Sequence[str] = (),
    *,
    folded_effective_query: str | None = None,
) -> list[str]:
    """Expand FTS5 lookup tokens with compact/split forms for Stage 1 recall only."""
    max_fts = _MAX_QUERY_TOKENS * 2
    seen: set[str] = set()
    lookup: list[str] = []

    def _add(tok: str) -> bool:
        if tok not in seen:
            seen.add(tok)
            lookup.append(tok)
            return len(lookup) >= max_fts
        return False

    for tok in tokens:
        if _add(tok):
            return lookup
    for ident in (*target_equipment_ids, *target_manual_ids, target_fault_code):
        if ident:
            for part in _identifier_lookup_parts(ident):
                if _add(part):
                    return lookup
    for tok in tokens:
        split_match = _TOK_SPLIT_RE.fullmatch(tok)
        if split_match:
            alpha_part, digits_part, _ = split_match.groups()
            if len(alpha_part) >= 2 and _add(alpha_part):
                return lookup
            if _add(digits_part):
                return lookup
    if "-" in effective_query or "_" in effective_query:
        folded_eq = (
            folded_effective_query
            if folded_effective_query is not None
            else (effective_query.lower() if effective_query.isascii() else _strip_accents(effective_query).lower())
        )
        for match in _HYPHEN_ID_RE.finditer(folded_eq):
            if _add(f"{match.group(1)}{match.group(2)}"):
                return lookup
    return lookup


@lru_cache(maxsize=256)
def _extract_query_tokens_cached(query: str) -> tuple[str, ...]:
    if not query:
        return ()
    no_nul = query.replace("\x00", "") if "\x00" in query else query
    folded = no_nul.lower() if no_nul.isascii() else _strip_accents(no_nul).lower()
    raw_tokens = _TOKEN_RE.findall(folded)
    seen: set[str] = set()
    filtered: list[str] = []
    for tok in raw_tokens:
        if (len(tok) >= 2 or tok.isdigit()) and tok not in _STOPWORDS and tok not in seen:
            seen.add(tok)
            filtered.append(tok)
            if len(filtered) == _MAX_QUERY_TOKENS:
                break
    return tuple(filtered)


def extract_query_tokens(query: str) -> list[str]:
    """Normalize text and extract safe alphanumeric tokens (preserving numeric codes)."""
    if not query:
        return []
    if len(query) <= 512:
        return list(_extract_query_tokens_cached(query))
    no_nul = query.replace("\x00", "") if "\x00" in query else query
    folded = no_nul.lower() if no_nul.isascii() else _strip_accents(no_nul).lower()
    raw_tokens = _TOKEN_RE.findall(folded)
    seen: set[str] = set()
    filtered: list[str] = []
    for tok in raw_tokens:
        if (len(tok) >= 2 or tok.isdigit()) and tok not in _STOPWORDS and tok not in seen:
            seen.add(tok)
            filtered.append(tok)
            if len(filtered) == _MAX_QUERY_TOKENS:
                break
    return filtered


@lru_cache(maxsize=256)
def _build_safe_fts_query_cached(tokens: tuple[str, ...]) -> str:
    safe_tokens = [tok for tok in tokens if _TOKEN_RE.fullmatch(tok)]
    if not safe_tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in safe_tokens)


def build_safe_fts_query(tokens: Sequence[str]) -> str:
    """Build an injection-proof FTS5 OR expression from alphanumeric tokens."""
    if not tokens:
        return ""
    return _build_safe_fts_query_cached(tuple(tokens))


def _compute_token_overlap_folded(
    query_tokens: Sequence[str],
    folded: str,
    verified_tokens: Sequence[str] | set[str] = (),
) -> float:
    if not query_tokens:
        return 0.0
    cand_tokens = set(_TOKEN_RE.findall(folded))
    verified_set = verified_tokens if isinstance(verified_tokens, set) else (set(verified_tokens) if verified_tokens else None)
    matched = 0
    for tok in query_tokens:
        if tok in cand_tokens or (verified_set is not None and tok in verified_set):
            matched += 1
        elif (
            len(tok) >= 3
            and not (tok.isascii() and (tok.isalpha() or tok.isdigit()))
            and _contains_identifier(folded, tok)
        ):
            matched += 1
    return matched / len(query_tokens)


def compute_token_overlap(
    query_tokens: Sequence[str],
    candidate_text: str,
    verified_tokens: Sequence[str] = (),
) -> float:
    """Compute fraction of query_tokens present in candidate_text (with boundary-aware code support)."""
    if not query_tokens:
        return 0.0
    folded = candidate_text.lower() if candidate_text.isascii() else _strip_accents(candidate_text).lower()
    return _compute_token_overlap_folded(query_tokens, folded, verified_tokens)


def _compute_overlap_precompiled(
    token_specs: Sequence[tuple[str, re.Pattern[str] | None]],
    folded_candidate: str,
    verified_set: set[str] | frozenset[str],
) -> float:
    if not token_specs:
        return 0.0
    cand_tokens = set(_TOKEN_RE.findall(folded_candidate))
    matched = 0
    for tok, boundary_pat in token_specs:
        if tok in cand_tokens or tok in verified_set:
            matched += 1
        elif boundary_pat is not None and boundary_pat.search(folded_candidate) is not None:
            matched += 1
    return matched / len(token_specs)


def _detect_manual_ids(raw_query: str) -> list[str]:
    if "man" not in raw_query.lower():
        return []
    found: list[str] = []
    for match in _MANUAL_ID_RE.finditer(raw_query):
        norm = _normalize_code(match.group(1))
        if norm not in found:
            found.append(norm)
    return found


def _detect_equipment_ids(
    raw_query: str,
    explicit_equipment_id: str | None,
    *,
    precomputed_eq: str | None = None,
) -> list[str]:
    found: list[str] = []
    if explicit_equipment_id:
        norm = _normalize_equipment_id(explicit_equipment_id)
        if norm and norm != "UNKNOWN":
            found.append(norm)

    cleaned_query = _LEADING_TAG_RE.sub("", raw_query) if raw_query.startswith("[") else raw_query
    if cleaned_query.strip():
        if precomputed_eq is not None:
            extracted = precomputed_eq
        else:
            extracted, _ = _extract_fault_and_equipment(cleaned_query)
        if extracted != "UNKNOWN" and extracted not in found:
            found.append(extracted)
        for match in _KNOWN_EQUIPMENT_RE.finditer(cleaned_query):
            cand = f"{match.group(2).upper()}-{match.group(3).upper()}"
            if cand not in found:
                found.append(cand)
        for match in _FREE_TEXT_EQUIPMENT_RE.finditer(cleaned_query):
            cand = _normalize_code(match.group(1))
            if _prefix_alpha(cand) in _NON_EQUIPMENT_TAGS:
                continue
            if cand not in found:
                found.append(cand)
    return found


def _detect_fault_code(
    raw_query: str,
    explicit_fault_code: str | None,
    *,
    precomputed_fault: str | None = None,
) -> str:
    if explicit_fault_code:
        norm = _normalize_code(explicit_fault_code)
        if norm and norm != "NONE":
            return norm
    if raw_query.strip():
        if precomputed_fault is not None:
            extracted = precomputed_fault
        else:
            _, extracted = _extract_fault_and_equipment(raw_query)
        if extracted != "NONE":
            return extracted
    return ""


def _trim_snippet_impl(content: str) -> str:
    stripped = content.strip()
    if "  " not in stripped and "\t" not in stripped and "\n" not in stripped and "\r" not in stripped:
        collapsed = stripped
    else:
        collapsed = " ".join(stripped.split())
    if len(collapsed) <= _MAX_SNIPPET_CHARS:
        return collapsed
    cutoff = collapsed[: _MAX_SNIPPET_CHARS - 3].rsplit(" ", 1)[0].strip()
    if not cutoff:
        cutoff = collapsed[: _MAX_SNIPPET_CHARS - 3].strip()
    return f"{cutoff}..."


@lru_cache(maxsize=256)
def _trim_snippet_cached(content: str) -> str:
    return _trim_snippet_impl(content)


def _trim_snippet(content: str) -> str:
    if len(content) <= 2048:
        return _trim_snippet_cached(content)
    return _trim_snippet_impl(content)


def _refusal_response() -> dict[str, Any]:
    return {
        "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
        "citations": [],
        "refused": True,
        "hits": [],
    }


@lru_cache(maxsize=256)
def _precompile_token_specs(tokens: tuple[str, ...]) -> tuple[tuple[str, re.Pattern[str] | None], ...]:
    return tuple(
        (
            tok,
            _compile_identifier_pattern(tok)
            if len(tok) >= 3 and not (tok.isascii() and (tok.isalpha() or tok.isdigit()))
            else None,
        )
        for tok in tokens
    )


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

    raw_query = _clean_nfkc(query if query is not None else (query_text or ""))
    if equipment_id is not None:
        equipment_id = _clean_nfkc(equipment_id)
    if fault_code is not None:
        fault_code = _clean_nfkc(fault_code)
    if symptom is not None:
        symptom = _clean_nfkc(symptom)

    parts = [
        s
        for part in (equipment_id, fault_code, symptom, raw_query)
        if part and (s := part.strip()) and s.upper() not in {"UNKNOWN", "NONE"}
    ]
    effective_query = " ".join(parts)
    tokens = (
        _extract_query_tokens_cached(effective_query)
        if len(effective_query) <= 512
        else tuple(extract_query_tokens(effective_query))
    )
    if not tokens:
        return _refusal_response()

    cleaned_query = _LEADING_TAG_RE.sub("", raw_query) if raw_query.startswith("[") else raw_query
    if cleaned_query.strip():
        pre_eq, pre_fault = _extract_fault_and_equipment(cleaned_query)
    else:
        pre_eq, pre_fault = "UNKNOWN", "NONE"

    if fault_code is None and raw_query.startswith("[") and raw_query.strip():
        _, raw_fault = _extract_fault_and_equipment(raw_query)
    else:
        raw_fault = pre_fault if fault_code is None else ""

    target_equipment_ids = _detect_equipment_ids(raw_query, equipment_id, precomputed_eq=pre_eq)
    target_manual_ids = _detect_manual_ids(raw_query)
    target_fault_code = _detect_fault_code(raw_query, fault_code, precomputed_fault=raw_fault)

    fts_tokens = _build_fts_lookup_tokens(
        effective_query,
        tokens,
        target_equipment_ids,
        target_fault_code,
        target_manual_ids,
    )
    fts_expr = _build_safe_fts_query_cached(tuple(fts_tokens))
    if not fts_expr:
        return _refusal_response()

    candidate_limit = max(safe_top_k * 5, 25)
    use_tuple_rows = type(store).search_manual_chunks is MaintenanceStore.search_manual_chunks
    if use_tuple_rows:
        raw_tuples = store._search_manual_chunks_tuples(fts_expr, limit=candidate_limit)
        if not raw_tuples:
            return _refusal_response()
    else:
        raw_dicts = store.search_manual_chunks(fts_expr, limit=candidate_limit)
        if not raw_dicts:
            return _refusal_response()
        raw_tuples = [
            (
                int(d["chunk_id"]),
                str(d["manual_id"]),
                str(d["section"]),
                str(d["equipment_model"]),
                str(d["content"]),
                float(d["score"]),
            )
            for d in raw_dicts
        ]

    eq_specs = [
        (_compile_identifier_pattern(eq_id), _verified_ident_tokens(eq_id))
        for eq_id in target_equipment_ids
    ]
    manual_specs = [
        (_compile_identifier_pattern(m_id), _verified_ident_tokens(m_id))
        for m_id in target_manual_ids
    ]
    if target_fault_code:
        fault_pattern = _compile_identifier_pattern(target_fault_code)
        fault_verified_tokens = _verified_ident_tokens(target_fault_code)
    else:
        fault_pattern = None
        fault_verified_tokens = ()

    token_specs = _precompile_token_specs(tokens)
    has_eq_targets = bool(eq_specs)
    has_manual_targets = bool(manual_specs)
    has_any_guard = has_eq_targets or has_manual_targets or bool(target_fault_code)

    ranked_hits: list[tuple[int, int, int, float, float, int, tuple[Any, ...]]] = []

    for idx, row in enumerate(raw_tuples):
        # Tuple layout: (chunk_id, manual_id, section, equipment_model, content, score)
        searchable = f"{row[3]} {row[1]} {row[2]} {row[4]}"
        folded_searchable = (
            searchable.lower() if searchable.isascii() else _strip_accents(searchable).lower()
        )

        if has_any_guard:
            vset: set[str] = set()
            if has_eq_targets:
                eq_matched = False
                for pat, vtoks in eq_specs:
                    if pat is not None and pat.search(folded_searchable) is not None:
                        eq_matched = True
                        vset.update(vtoks)
                if not eq_matched:
                    continue
                eq_flag = 1
            else:
                eq_flag = 0

            if has_manual_targets:
                manual_matched = False
                for pat, vtoks in manual_specs:
                    if pat is not None and pat.search(folded_searchable) is not None:
                        manual_matched = True
                        vset.update(vtoks)
                if not manual_matched:
                    continue
                manual_flag = 1
            else:
                manual_flag = 0

            if target_fault_code:
                if fault_pattern is None or fault_pattern.search(folded_searchable) is None:
                    continue
                fault_flag = 1
                vset.update(fault_verified_tokens)
            else:
                fault_flag = 0

            verified_set: set[str] | frozenset[str] = vset
        else:
            eq_flag = 0
            manual_flag = 0
            fault_flag = 0
            verified_set = frozenset()

        overlap = _compute_overlap_precompiled(token_specs, folded_searchable, verified_set)
        if overlap < overlap_threshold:
            continue

        ranked_hits.append(
            (fault_flag, eq_flag, manual_flag, overlap, -float(row[5]), -idx, row)
        )

    if not ranked_hits:
        return _refusal_response()

    if len(ranked_hits) > safe_top_k:
        top_ranked = heapq.nlargest(safe_top_k, ranked_hits)
    elif len(ranked_hits) > 1:
        ranked_hits.sort(reverse=True)
        top_ranked = ranked_hits
    else:
        top_ranked = ranked_hits

    chunk_ids = [int(item[6][0]) for item in top_ranked]
    if not store.verify_chunk_ids(chunk_ids):
        return _refusal_response()

    answer_lines: list[str] = []
    citations: list[str] = []
    hits_out: list[dict[str, Any]] = []
    for item in top_ranked:
        overlap_val = item[3]
        hit = item[6]
        manual_id = str(hit[1])
        section = str(hit[2])
        tag = f"[{manual_id}#{section}]"
        snippet = _trim_snippet(str(hit[4]))
        answer_lines.append(f"{snippet} {tag}")
        if tag not in citations:
            citations.append(tag)
        hits_out.append(
            {
                "chunk_id": int(hit[0]),
                "manual_id": manual_id,
                "section": section,
                "equipment_model": str(hit[3]),
                "overlap": round(float(overlap_val), 4),
                "bm25": round(float(hit[5]), 6),
            }
        )

    return {
        "answer": "\n".join(answer_lines),
        "citations": citations,
        "refused": False,
        "hits": hits_out,
    }
