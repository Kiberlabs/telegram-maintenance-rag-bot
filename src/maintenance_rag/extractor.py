"""Deterministic bilingual (EN/ES) industrial maintenance log field extraction."""

from __future__ import annotations

import re
import unicodedata

_EQUIPMENT_PREFIXES = frozenset({
    "CNC",
    "PUMP",
    "COMP",
    "HVAC",
    "PLC",
    "VFD",
    "MTR",
    "GEN",
    "BLR",
    "CONV",
    "ROB",
    "CHIL",
    "CHILLER",
    "TURB",
    "VALV",
    "VALVE",
    "HX",
    "PRESS",
    "MILL",
    "LATHE",
})

_FAULT_PREFIXES = frozenset({"ERR", "ALM", "FLT", "EC", "FC", "CODE"})
_NON_EQUIPMENT_PREFIXES = _FAULT_PREFIXES | frozenset({
    "ISO",
    "SEC",
    "IEC",
    "DIN",
    "ANSI",
    "OSHA",
    "NFPA",
    "ASTM",
    "MAN",
    "UTF",
})

_LABELED_FAULT_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:fault(?:\s+code)?|error(?:\s+code)?|alarm(?:\s+code)?|"
    r"c[oó]digo(?:\s+de\s+(?:error|fallo|alarma))?|fallo|alarma)"
    r"(?:\s*[:=#]\s*|\s+)"
    r"((?:(?:ERR|ALM|FLT|EC|FC|CODE|[EF])(?:[-_]|[ \t]+)|[A-Z]{1,4}[-_]?)?\d{1,5}[A-Z]?)"
    r"|"
    r"(?:err|code|alm|flt)"
    r"(?:\s*[:=#]\s*((?:(?:ERR|ALM|FLT|EC|FC|CODE|[EF])(?:[-_]|[ \t]+)|[A-Z]{1,4}[-_]?)?\d{1,5}[A-Z]?)"
    r"|\s+((?:(?:ERR|ALM|FLT|EC|FC|CODE|[EF])(?:[-_]|[ \t]+)|[A-Z]{1,4}[-_]?)\d{1,5}[A-Z]?))"
    r")\b"
)

_STANDALONE_FAULT_RE = re.compile(
    r"(?i)\b((?:ERR|ALM|FLT|EC|FC|CODE)(?:[-_]|[ \t]+)?\d{1,5}[A-Z]?|[EF](?:[-_]|[ \t]+)\d{1,5}[A-Z]?|[EF]\d{2,4})\b"
)

_SECONDARY_SINGLE_FAULT_RE = re.compile(r"(?i)\b([A-Z][-_]\d{1,5}[A-Z]?)\b")
_NON_FAULT_LOCATION_RE = re.compile(
    r"(?i)\b(?:line|l[ií]nea|bay|zone|zona|area|[aá]rea|sector|nave|station|estaci[oó]n|floor|planta)\s*$"
)

_LABELED_EQUIPMENT_RE = re.compile(
    r"(?i)\b(?:equip(?:ment)?|machine|unit|asset|equipo|m[aá]quina|unidad|activo)"
    r"\s*[:=#-]?\s*([A-Z]{1,10}[-_]\d{1,5}[A-Z0-9]*)\b"
)

_KNOWN_EQUIPMENT_ALTERNATION = "|".join(sorted(_EQUIPMENT_PREFIXES, key=len, reverse=True))
_KNOWN_EQUIPMENT_RE = re.compile(
    rf"(?i)\b(({_KNOWN_EQUIPMENT_ALTERNATION})(?:[-_]|[ \t]+)?(\d{{1,5}}[A-Z0-9]*))\b"
)

_FALLBACK_EQUIPMENT_RE = re.compile(r"\b([A-Z]{2,8}[-_]\d{1,5}[A-Z0-9]*)\b")

_LEADING_TAG_RE = re.compile(r"^(?:\[[^\]]+\]\s*)+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")

_CRITICAL_RE = re.compile(
    r"\b(critical|emergency|shutdown|stopped|trip(?:ped)?|fire|smoke|hazard|"
    r"critico|critica|emergencia|parada|incendio|humo)\b"
)
_HIGH_RE = re.compile(
    r"\b(urgent|overheating|overheat|leak(?:ing)?|pressure\s+drop|high|severe|"
    r"failed|failure|breakdown|urgente|sobrecalentamiento|fuga|grave|averia|alta)\b"
)
_LOW_RE = re.compile(
    r"\b(minor|low|routine|cosmetic|scheduled|inspection|preventive|"
    r"menor|rutina|preventivo|preventiva|inspeccion|baja)\b"
)


def _strip_format_chars(text: str) -> str:
    return "".join(ch for ch in _ZERO_WIDTH_RE.sub("", text) if unicodedata.category(ch) != "Cf")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", _strip_format_chars(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_code(raw: str) -> str:
    return re.sub(r"[\s_]+", "-", raw.strip().upper())


def _normalize_equipment_id(raw: str) -> str:
    cleaned = _normalize_code(raw)
    match = _KNOWN_EQUIPMENT_RE.fullmatch(cleaned)
    if match:
        return f"{match.group(2).upper()}-{match.group(3).upper()}"
    return cleaned


def _prefix_alpha(code: str) -> str:
    match = re.match(r"^([A-Z]+)", code)
    return match.group(1) if match else ""


def _extract_fault_code(text: str) -> str:
    for match in _LABELED_FAULT_RE.finditer(text):
        raw_code = match.group(1) or match.group(2) or match.group(3)
        if not raw_code:
            continue
        candidate = _normalize_code(raw_code)
        if _prefix_alpha(candidate) in _EQUIPMENT_PREFIXES:
            continue
        return candidate

    standalone = _STANDALONE_FAULT_RE.search(text)
    if standalone:
        return _normalize_code(standalone.group(1))

    return "NONE"


def _extract_equipment_id(text: str, fault_code: str) -> str:
    cleaned = _LEADING_TAG_RE.sub("", text)
    for pattern in (_LABELED_EQUIPMENT_RE, _KNOWN_EQUIPMENT_RE, _FALLBACK_EQUIPMENT_RE):
        for match in pattern.finditer(cleaned):
            if pattern is _KNOWN_EQUIPMENT_RE:
                candidate = f"{match.group(2).upper()}-{match.group(3).upper()}"
            else:
                candidate = _normalize_code(match.group(1))
            if candidate == fault_code:
                continue
            if _prefix_alpha(candidate) in _NON_EQUIPMENT_PREFIXES:
                continue
            return candidate
    return "UNKNOWN"


def _extract_secondary_fault_code(text: str, equipment_id: str) -> str:
    cleaned = _LEADING_TAG_RE.sub("", text)
    for match in _SECONDARY_SINGLE_FAULT_RE.finditer(cleaned):
        candidate = _normalize_code(match.group(1))
        if candidate == equipment_id:
            continue
        prefix_text = cleaned[: match.start()]
        if _NON_FAULT_LOCATION_RE.search(prefix_text):
            continue
        return candidate
    return "NONE"


def _extract_severity(text: str) -> str:
    folded = _strip_accents(text).lower()
    if _CRITICAL_RE.search(folded):
        return "CRITICAL"
    if _HIGH_RE.search(folded):
        return "HIGH"
    if _LOW_RE.search(folded):
        return "LOW"
    return "MEDIUM"


def _extract_symptom(text: str) -> str:
    cleaned = _LEADING_TAG_RE.sub("", text.replace("\x00", "").strip())
    collapsed = " ".join(cleaned.split())
    if not collapsed:
        return "unspecified"
    return collapsed[:240]


def extract_maintenance_fields(text: str) -> dict[str, str]:
    """Extract deterministic equipment_id, fault_code, symptom, and severity from text."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    clean_text = unicodedata.normalize("NFKC", _strip_format_chars(text.replace("\x00", "")))
    if not clean_text.strip():
        return {
            "equipment_id": "UNKNOWN",
            "fault_code": "NONE",
            "symptom": "unspecified",
            "severity": "MEDIUM",
        }

    # Extract fault_code BEFORE equipment_id so E-404 / ERR-209 are not misclassified.
    fault_code = _extract_fault_code(clean_text)
    equipment_id = _extract_equipment_id(clean_text, fault_code)
    if fault_code == "NONE" and equipment_id != "UNKNOWN":
        fault_code = _extract_secondary_fault_code(clean_text, equipment_id)
    severity = _extract_severity(clean_text)
    symptom = _extract_symptom(clean_text)

    return {
        "equipment_id": equipment_id,
        "fault_code": fault_code,
        "symptom": symptom,
        "severity": severity,
    }
