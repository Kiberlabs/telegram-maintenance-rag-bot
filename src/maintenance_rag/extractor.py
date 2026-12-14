"""Deterministic bilingual (EN/ES) industrial maintenance log field extraction."""

from __future__ import annotations

from functools import lru_cache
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
_CODE_SEP_RE = re.compile(r"[\s_]+")
_DIGIT_RE = re.compile(r"\d")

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


@lru_cache(maxsize=256)
def _strip_format_chars_nonascii(text: str) -> str:
    return "".join(ch for ch in _ZERO_WIDTH_RE.sub("", text) if ch < "\x80" or unicodedata.category(ch) != "Cf")


def _strip_format_chars(text: str) -> str:
    if text.isascii():
        return text
    if len(text) <= 512:
        return _strip_format_chars_nonascii(text)
    return "".join(ch for ch in _ZERO_WIDTH_RE.sub("", text) if ch < "\x80" or unicodedata.category(ch) != "Cf")


@lru_cache(maxsize=256)
def _strip_accents_nonascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", _strip_format_chars(text))
    return "".join(ch for ch in decomposed if ch < "\x80" or not unicodedata.combining(ch))


def _strip_accents(text: str) -> str:
    if text.isascii():
        return text
    if len(text) <= 512:
        return _strip_accents_nonascii(text)
    decomposed = unicodedata.normalize("NFKD", _strip_format_chars(text))
    return "".join(ch for ch in decomposed if ch < "\x80" or not unicodedata.combining(ch))


@lru_cache(maxsize=256)
def _normalize_code(raw: str) -> str:
    s = raw.strip().upper()
    if "_" not in s and " " not in s and "\t" not in s and "\n" not in s and "\r" not in s and s.isascii():
        return s
    return _CODE_SEP_RE.sub("-", s)


@lru_cache(maxsize=256)
def _normalize_equipment_id(raw: str) -> str:
    cleaned = _normalize_code(raw)
    match = _KNOWN_EQUIPMENT_RE.fullmatch(cleaned)
    if match:
        return f"{match.group(2).upper()}-{match.group(3).upper()}"
    return cleaned


def _prefix_alpha(code: str) -> str:
    i = 0
    n = len(code)
    while i < n and "A" <= code[i] <= "Z":
        i += 1
    return code[:i]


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


def _extract_equipment_id_from_cleaned(cleaned: str, fault_code: str) -> str:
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


def _extract_equipment_id(text: str, fault_code: str) -> str:
    cleaned = _LEADING_TAG_RE.sub("", text) if text.startswith("[") else text
    return _extract_equipment_id_from_cleaned(cleaned, fault_code)


def _extract_secondary_fault_code_from_cleaned(cleaned: str, equipment_id: str) -> str:
    for match in _SECONDARY_SINGLE_FAULT_RE.finditer(cleaned):
        candidate = _normalize_code(match.group(1))
        if candidate == equipment_id:
            continue
        prefix_text = cleaned[: match.start()]
        if _NON_FAULT_LOCATION_RE.search(prefix_text):
            continue
        return candidate
    return "NONE"


def _extract_secondary_fault_code(text: str, equipment_id: str) -> str:
    cleaned = _LEADING_TAG_RE.sub("", text) if text.startswith("[") else text
    return _extract_secondary_fault_code_from_cleaned(cleaned, equipment_id)


def _extract_fault_and_equipment(clean_text: str) -> tuple[str, str]:
    """Fast path returning (equipment_id, fault_code) on already-NFKC/Cf-cleaned text."""
    if _DIGIT_RE.search(clean_text) is None:
        return "UNKNOWN", "NONE"
    fault_code = _extract_fault_code(clean_text)
    cleaned = _LEADING_TAG_RE.sub("", clean_text) if clean_text.startswith("[") else clean_text
    equipment_id = _extract_equipment_id_from_cleaned(cleaned, fault_code)
    if fault_code == "NONE" and equipment_id != "UNKNOWN":
        fault_code = _extract_secondary_fault_code_from_cleaned(cleaned, equipment_id)
    return equipment_id, fault_code


def _extract_severity(text: str) -> str:
    folded = text.lower() if text.isascii() else _strip_accents(text).lower()
    if _CRITICAL_RE.search(folded):
        return "CRITICAL"
    if _HIGH_RE.search(folded):
        return "HIGH"
    if _LOW_RE.search(folded):
        return "LOW"
    return "MEDIUM"


def _extract_symptom_from_cleaned(cleaned: str) -> str:
    if "  " not in cleaned and "\t" not in cleaned and "\n" not in cleaned and "\r" not in cleaned:
        stripped = cleaned.strip()
        return stripped[:240] if stripped else "unspecified"
    collapsed = " ".join(cleaned.split())
    if not collapsed:
        return "unspecified"
    return collapsed[:240]


def _extract_symptom(text: str) -> str:
    stripped = (text.replace("\x00", "") if "\x00" in text else text).strip()
    cleaned = _LEADING_TAG_RE.sub("", stripped) if stripped.startswith("[") else stripped
    return _extract_symptom_from_cleaned(cleaned)


def _extract_maintenance_fields_tuple(text: str) -> tuple[str, str, str, str]:
    no_nul = text.replace("\x00", "") if "\x00" in text else text
    clean_text = no_nul if no_nul.isascii() else unicodedata.normalize("NFKC", _strip_format_chars(no_nul))
    stripped = clean_text.strip()
    if not stripped:
        return ("UNKNOWN", "NONE", "unspecified", "MEDIUM")

    # Extract fault_code BEFORE equipment_id so E-404 / ERR-209 are not misclassified.
    if _DIGIT_RE.search(clean_text) is None:
        fault_code = "NONE"
        equipment_id = "UNKNOWN"
        tag_cleaned = _LEADING_TAG_RE.sub("", clean_text) if clean_text.startswith("[") else clean_text
    else:
        fault_code = _extract_fault_code(clean_text)
        tag_cleaned = _LEADING_TAG_RE.sub("", clean_text) if clean_text.startswith("[") else clean_text
        equipment_id = _extract_equipment_id_from_cleaned(tag_cleaned, fault_code)
        if fault_code == "NONE" and equipment_id != "UNKNOWN":
            fault_code = _extract_secondary_fault_code_from_cleaned(tag_cleaned, equipment_id)

    severity = _extract_severity(clean_text)
    if clean_text is stripped or not stripped.startswith("["):
        symptom_src = tag_cleaned.strip()
    else:
        symptom_src = _LEADING_TAG_RE.sub("", stripped)
    symptom = _extract_symptom_from_cleaned(symptom_src)
    return (equipment_id, fault_code, symptom, severity)


@lru_cache(maxsize=256)
def _extract_maintenance_fields_cached(text: str) -> tuple[str, str, str, str]:
    return _extract_maintenance_fields_tuple(text)


def extract_maintenance_fields(text: str) -> dict[str, str]:
    """Extract deterministic equipment_id, fault_code, symptom, and severity from text."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    eq, fc, sym, sev = (
        _extract_maintenance_fields_cached(text)
        if len(text) <= 512
        else _extract_maintenance_fields_tuple(text)
    )
    return {
        "equipment_id": eq,
        "fault_code": fc,
        "symptom": sym,
        "severity": sev,
    }
