"""RA 10173 intake scrubbing for resident complaint text.

Uses Microsoft Presidio when installed. Falls back to a local recognizer for
Philippine phone numbers, emails, and street-style addresses so the prototype
never stores raw PII even if Presidio is unavailable.
"""

from __future__ import annotations

import re
from functools import lru_cache

PHONE_RE = re.compile(
    r"(?<!\d)(?:\+63|0)[\s\-.]?(?:9\d{2}|2\d{2}|\d{2})[\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
# Keep this tight. A greedy "zone/street + 40 mixed chars" pattern previously
# swallowed the rest of a complaint ("Zone 5 dahil naputol ang poste kan
# streetlight...") and left sector tracing with no infrastructure tokens.
ADDRESS_RE = re.compile(
    r"\b(?:(?:purok|sitio|zone)\s+\d{1,3}"
    r"|(?:brgy\.?|barangay)\s+(?!(?:patrol|tanod|bpat|police|pulis|desk|kapitan|captain|kagawad|official|councilor|hall)\b)[A-Za-z0-9.\-]{2,30}"
    r"|(?:\d{1,5}\s+)?(?:st\.|ave\.|rd\.)\s+[A-Za-z0-9.\-]{2,30})\b",
    re.IGNORECASE,
)
FULL_NAME_RE = re.compile(
    r"\b(?:si|ni|kay|ko si|ako si)\s+([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){0,2})\b"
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
        return f"{match.group(0).split()[0]} <PERSON>"

    scrubbed = FULL_NAME_RE.sub(_name, scrubbed)
    return scrubbed, entities


def anonymize_text(text: str) -> dict:
    """Return scrubbed text plus the engine used and entity types found."""
    original = text or ""
    analyzer, anonymizer = _presidio_engines()
    entities: list[str] = []
    engine = "regex_fallback"

    if analyzer is not None and anonymizer is not None:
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
                engine = "presidio"
        except Exception:
            engine = "regex_fallback"

    scrubbed, regex_entities = _regex_scrub(original)
    if regex_entities:
        entities = sorted(set(entities + regex_entities))
        if engine != "presidio":
            engine = "regex_fallback"

    return {
        "text": scrubbed,
        "original_length": len(text or ""),
        "engine": engine,
        "entities": entities,
        "pii_found": bool(entities),
    }


def engine_status() -> dict:
    analyzer, anonymizer = _presidio_engines()
    presidio = analyzer is not None and anonymizer is not None
    return {
        "presidio_available": presidio,
        "engine": "presidio" if presidio else "regex_fallback",
        "label": "Microsoft Presidio" if presidio else "Local regex masks (Presidio not installed)",
    }
