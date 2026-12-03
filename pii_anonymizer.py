"""RA 10173 intake scrubbing for resident complaint text.

Uses Microsoft Presidio when installed. Falls back to a local recognizer for
Philippine phone numbers, emails, and street-style addresses so the prototype
never stores raw PII even if Presidio is unavailable.
"""

from __future__ import annotations

import re
from functools import lru_cache

PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"\+63[\s.\-]*9\d{2}[\s.\-]*\d{3}[\s.\-]*\d{4}"
    r"|09\d{2}[\s.\-]*\d{3}[\s.\-]*\d{4}"
    r"|\(\s*0\d{1,2}\s*\)[\s.\-]*\d{3,4}[\s.\-]*\d{4}"
    r"|0\d{1,2}[\s.\-]+\d{3,4}[\s.\-]*\d{4}"
    r")(?!\d)"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
# Keep this tight. A greedy "zone/street + 40 mixed chars" pattern previously
# swallowed the rest of a complaint ("Zone 5 dahil naputol ang poste kan
# streetlight...") and left sector tracing with no infrastructure tokens.
ADDRESS_RE = re.compile(
    r"\b(?:(?:purok|sitio|zone)\s+\d{1,3}"
    r"|(?:brgy\.?|barangay)\s+(?!(?:patrol|tanod|bpat|police|pulis|desk|kapitan|captain|kagawad|official|councilor|hall)\b)[A-Za-z0-9\-]{2,30}"
    r"|(?:\d{1,5}\s+)?(?:st\.|ave\.|rd\.)\s+[A-Za-z0-9\-]{2,30})\b",
    re.IGNORECASE,
)
FULL_NAME_RE = re.compile(
    r"\b(?:ako si|ko si|si|ni|kay)\s+[A-Za-zÁÉÍÓÚÑáéíóúñ]+(?:\s+[A-Za-zÁÉÍÓÚÑáéíóúñ]+){0,2}\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _presidio_engines():
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        return AnalyzerEngine(), AnonymizerEngine()
    except Exception:
        return None, None


def _regex_scrub(text: str) -> tuple[str, list[str]]:
    entities: list[str] = []
    scrubbed = PHONE_RE.sub(lambda m: entities.append("PHONE_NUMBER") or "<PHONE>", text)
    scrubbed = EMAIL_RE.sub(lambda m: entities.append("EMAIL") or "<EMAIL>", scrubbed)
    scrubbed = ADDRESS_RE.sub(lambda m: entities.append("LOCATION") or "<ADDRESS>", scrubbed)

    def _name(match: re.Match) -> str:
        entities.append("PERSON")
        words = match.group(0).split()
        marker = f"{words[0]} si" if len(words) > 1 and words[1].lower() == "si" else words[0]
        return f"{marker} <PERSON>"

    scrubbed = FULL_NAME_RE.sub(_name, scrubbed)
    return scrubbed, entities


def anonymize_text(text: str) -> dict:
    """Return scrubbed text plus the engine used and entity types found."""
    original = text or ""
    analyzer, anonymizer = _presidio_engines()
    presidio_available = analyzer is not None and anonymizer is not None
    entities: list[str] = []
    presidio_hit = False
    presidio_error = False

    if presidio_available:
        try:
            results = analyzer.analyze(
                text=original,
                language="en",
                entities=["PHONE_NUMBER", "EMAIL_ADDRESS"],
            )
            if results:
                anonymized = anonymizer.anonymize(text=original, analyzer_results=results)
                original = anonymized.text
                entities = sorted({item.entity_type for item in results})
                presidio_hit = True
        except Exception:
            presidio_error = True

    scrubbed, regex_entities = _regex_scrub(original)
    regex_hit = bool(regex_entities)
    if regex_hit:
        entities = sorted(set(entities + regex_entities))

    # regex_fallback means Presidio is missing or it threw. "regex" means
    # Presidio ran, found nothing it covers, and the local patterns did.
    if presidio_error or not presidio_available:
        engine = "regex_fallback"
    elif presidio_hit and regex_hit:
        engine = "presidio+regex"
    elif presidio_hit:
        engine = "presidio"
    elif regex_hit:
        engine = "regex"
    else:
        engine = "presidio"

    return {
        "text": scrubbed,
        "original_length": len(text or ""),
        "engine": engine,
        "presidio_available": presidio_available and not presidio_error,
        "entities": entities,
        "pii_found": bool(entities),
    }


def engine_status() -> dict:
    analyzer, anonymizer = _presidio_engines()
    presidio = analyzer is not None and anonymizer is not None
    return {
        "presidio_available": presidio,
        "engine": "presidio" if presidio else "regex_fallback",
        "label": (
            "Microsoft Presidio is installed for phone and email. "
            "PH addresses and si/ni/kay names still use the local regex."
            if presidio
            else "Local regex masks only. Presidio is not installed."
        ),
    }
