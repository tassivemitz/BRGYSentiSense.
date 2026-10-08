"""
================================================================================
BRGYSentiSense - Bikol-Naga Domain Lexicon & Triage Guardrails
================================================================================
Deterministic, dependency-free post-model calibration layer for the three
triage tasks (sector, sentiment, priority).

Why this layer exists
---------------------
The shipped TF-IDF/LogisticRegression classifiers were trained on a summons
corpus that contains almost no Bikol-Naga sanitation vocabulary. Everyday
grievances such as "Mabataon na po si udo kang orig kaining kataid mi po,
baka po pwede na po ining palinigan." (the neighbour's pig excrement has
piled up, please have it cleaned) are therefore pushed to whatever class the
weak lexical overlap happens to favour - wrongly landing on
Public Safety / Positive / Low.

This module supplies the missing domain terms (an excrement/sewage/odor/
vector lexicon harvested from the Bicol-English reference glossary bundled in
naga_knowledge_base/) and applies them as explicit guardrails, mirroring the
keyword-guardrail pattern already used by the Flet prototype.

Vocabulary sources
------------------
  * naga_knowledge_base/Bicol-Words-with-English-Trans - Sheet1.pdf
      - "excrement" = udu / "defecate" = umudo
      - "pig"       = orig
      - "dirty"     = maati / "mud" = laboy / "dust" = al'pog
  * Naga City Health Ordinance No. 2019-011 (Sanitation & Vector Control)

All functions are pure and side-effect free so they can be unit-tested in
isolation and reused by every front-end (prototype_main.py, web_dashboard.py
and the training notebook).
================================================================================
"""

from __future__ import annotations

import re

SECTOR_HEALTH = "Health & Sanitation"
SECTOR_SAFETY = "Public Safety"
SECTOR_INFRA = "Public Infrastructure"
SECTOR_PEACE = "Peace & Order"
SECTOR_GENERAL = "Others / General"

# ------------------------------------------------------------------------------
# 1. DOMAIN VOCABULARY (Bikol-Naga + Tagalog/Filipino + English)
# ------------------------------------------------------------------------------

# Human / animal excrement, sewage and bio-hazard waste.
EXCREMENT_TERMS = (
    "udo", "udu", "umudo", "nagudo", "nag-udo", "dumi", "ati", "tai", "tae",
    "ipot", "rugit", "rumi", "excrement", "excreta", "feces", "faeces", "dung",
    "manure", "poop", "sewage", "sewerage", "biohazard", "bio-hazard",
)

# Septic systems, stagnant filth and standing waste water.
SEWAGE_SEPTIC_TERMS = (
    "septic", "septage", "poso negro", "poso", "imburnal", "imbornal",
    "wastewater", "waste water", "sludge", "muck", "laboy", "putik",
    "standing water", "stagnant", "nakati", "nalaboy",
)

# Foul odour.
ODOR_TERMS = (
    "baho", "mabaho", "bantot", "mabantot", "parong", "mabataon", "mabata",
    "amoy", "nangangamoy", "malangsi", "langsi", "smell", "smelly", "stench",
    "stink", "foul", "odor", "odour",
)

# Disease vectors and public-health hazards.
VECTOR_TERMS = (
    "dengue", "lamok", "langaw", "ipis", "kino", "alulunte", "ulod",
    "worm", "parasite", "mosquito", "fly", "flies", "cockroach", "rat", "rats",
    "germ", "germs", "bacteria", "cholera", "typhoid", "leptospirosis",
    "pagtatae", "diarrhea", "diarrhoea", "outbreak",
)

# Explicit resident request for Lupon / KP — outranks sanitation false friends
# (e.g. Bikol "daga" = land, not rat).
EXPLICIT_LUPON_TERMS = (
    "lupon", "patawag", "magpatawag", "magpa patawag", "kp form", "kp form 7",
    "katarungang pambarangay", "tagapamayapa",
)

EXPLICIT_HEALTH_DESK_TERMS = (
    "health committee", "sanitation committee", "city health", "barangay health",
    "bhw", "bhert", "health center", "health station",
)

# Accumulated solid waste / litter.
WASTE_ACCUMULATION_TERMS = (
    "basura", "kalat", "litter", "garbage", "trash", "refuse", "rubbish",
    "dumpsite", "landfill", "silt",
)

# Explicit cleaning / sanitation requests.
CLEANING_REQUEST_TERMS = (
    "palinigan", "palimigan", "palinis", "palinig", "linigan", "linisan",
    "linison", "linison", "maglinis", "paglinis", "linis", "pahid", "hugas",
    "clean", "cleanup", "clean-up", "cleaning", "declog", "declogging",
    "disinfect", "disinfection", "sanitize", "sanitise", "sanitation",
    "sanitasyon", "desinfect",
)

# Animal-context markers (a neighbour's livestock is a common nuisance source).
ANIMAL_CONTEXT_TERMS = (
    "orig", "baboy", "pig", "pigs", "ayam", "ido", "idu", "manok", "hayop",
    "animal", "livestock", "kulungan", "pigpen", "pigsty", "kanding",
    "dog", "dogs", "aso", "cat", "cats",
)

CARCASS_TERMS = (
    "carcass", "carcasses", "bangkay", "gadan", "patay", "dead", "dead dog",
    "dead cat", "dead animal", "patay na aso", "patay na ido",
)

NEIGHBOR_DISPUTE_TERMS = (
    "kapitbahay", "kataid", "bakod", "boundary", "lote", "hangganan",
    "encroachment", "usurpation", "border",
)
DISPUTE_CONFLICT_TERMS = (
    "away", "alitan", "irereklamo", "ireklamo", "sumbong", "patawag", "lupon",
    "dispute", "neighbor", "neighbour",
)

# Hard public-safety hazards - these always outrank a sanitation nuisance.
WEAPON_HAZARD_TERMS = (
    "patalim", "baril", "kutsilyo", "saksak", "sasaksakin", "armas", "rambulan",
    "suntukan", "naghahamon", "sunog", "apoy", "live wire", "emergency",
    "inatake", "gumuho", "nahulog", "disaster", "rescue",
)

# Infrastructure signals - if any of these are present the complaint is a
# built-environment problem, so the sanitation guardrail must stand down.
STRONG_INFRA_TERMS = (
    "street light", "streetlight", "streetlights", "ilaw", "poste", "bumbilya",
    "pundido", "kuryente", "casureco", "tulay", "lubak", "manhole", "kanal",
    "estero", "drainage", "declog", "kalsada", "dalan", "tinampo", "tubo",
    "gripo", "primewater", "irigasyon", "riprap", "baha",
)

# Grievance / complaint markers used for sentiment polarity calibration.
GRIEVANCE_NEGATIVE_TERMS = (
    "reklamo", "irereklamo", "inirereklamo", "ireklamo", "sumbong", "isumbong",
    "patawag", "summon", "summons", "lupon", "utang", "away", "gulo", "alitan",
    "rambulan", "suntukan", "banta", "threat", "abuso", "perwisyo", "sira",
    "raot", "pundido", "barado", "delikado", "peligro", "hazard", "ingay",
    "ribok", "videoke", "magnanakaw", "nakaw", "holdap", "illegal",
    "hindi pagbabayad", "dai nagbabayad", "problema", "kwestyon", "husga",
)

# Praise markers that keep an otherwise complaint-adjacent message Positive.
PRAISE_TERMS = (
    "salamat", "mabalos", "dios mabalos", "thank you", "thanks", "kudos",
    "maganda", "maayos", "mahusay", "marhay", "maray", "nagpapasalamat",
    "congrats", "congratulations", "transparent", "appreciate",
)

# Keywords surfaced to the front-ends so they can extend SECTOR_KEYWORDS.
HEALTH_SANITATION_KEYWORDS = tuple(
    EXCREMENT_TERMS + SEWAGE_SEPTIC_TERMS + ODOR_TERMS
    + VECTOR_TERMS + WASTE_ACCUMULATION_TERMS + CLEANING_REQUEST_TERMS
)


def _has_term(text_lower: str, terms: tuple[str, ...]) -> bool:
    """Word-boundary safe membership test against a vocabulary tuple."""
    for term in terms:
        if re.search(r"\b" + re.escape(term) + r"\b", text_lower):
            return True
    return False


def _matched_terms(text_lower: str, terms: tuple[str, ...]) -> list[str]:
    return [
        term for term in terms
        if re.search(r"\b" + re.escape(term) + r"\b", text_lower)
    ]


def build_signals(raw_text: str) -> dict:
    """
    Extracts every domain signal from a citizen message in one pass.

    Returns a dict of booleans plus the concrete matched terms so callers can
    surface an audit trail (which word triggered the override).
    """
    text_lower = (raw_text or "").lower()

    excrement = _matched_terms(text_lower, EXCREMENT_TERMS)
    sewage = _matched_terms(text_lower, SEWAGE_SEPTIC_TERMS)
    odor = _matched_terms(text_lower, ODOR_TERMS)
    vector = _matched_terms(text_lower, VECTOR_TERMS)
    waste = _matched_terms(text_lower, WASTE_ACCUMULATION_TERMS)
    cleaning = _matched_terms(text_lower, CLEANING_REQUEST_TERMS)
    animal = _matched_terms(text_lower, ANIMAL_CONTEXT_TERMS)
    carcass = _matched_terms(text_lower, CARCASS_TERMS)
    neighbor = _matched_terms(text_lower, NEIGHBOR_DISPUTE_TERMS)
    dispute_conflict = _matched_terms(text_lower, DISPUTE_CONFLICT_TERMS)
    weapons = _matched_terms(text_lower, WEAPON_HAZARD_TERMS)
    infra = _matched_terms(text_lower, STRONG_INFRA_TERMS)
    grievance = _matched_terms(text_lower, GRIEVANCE_NEGATIVE_TERMS)
    praise = _matched_terms(text_lower, PRAISE_TERMS)
    has_carcass = bool(carcass) or (
        bool(animal) and bool(re.search(r"\b(dead|gadan|patay|bangkay|carcass)\b", text_lower))
    )
    has_neighbor_dispute = bool(neighbor) and bool(dispute_conflict)
    has_explicit_lupon = _has_term(text_lower, EXPLICIT_LUPON_TERMS)
    has_explicit_health_desk = _has_term(text_lower, EXPLICIT_HEALTH_DESK_TERMS)

    filth_terms = excrement + sewage + odor + vector + waste
    has_filth = bool(filth_terms)
    has_biohazard = bool(excrement or sewage)

    return {
        "excrement": excrement,
        "sewage": sewage,
        "odor": odor,
        "vector": vector,
        "waste": waste,
        "cleaning_request": cleaning,
        "animal_context": animal,
        "carcass": carcass,
        "neighbor": neighbor,
        "dispute_conflict": dispute_conflict,
        "has_carcass": has_carcass,
        "has_neighbor_dispute": has_neighbor_dispute,
        "has_explicit_lupon": has_explicit_lupon,
        "has_explicit_health_desk": has_explicit_health_desk,
        "weapons": weapons,
        "infra": infra,
        "grievance": grievance,
        "praise": praise,
        "filth_terms": filth_terms,
        "has_filth": has_filth,
        "has_biohazard": has_biohazard,
        "has_animal_context": bool(animal),
        "has_weapon_hazard": bool(weapons),
        "has_strong_infra": bool(infra),
        "has_cleaning_request": bool(cleaning),
        "is_sanitation": has_filth,
    }


def is_sanitation_grievance(raw_text: str) -> bool:
    """True when the message reports unsanitary conditions (filth/odor/vector)."""
    return build_signals(raw_text)["is_sanitation"]


def calibrate_sector(raw_text: str, sector: str | None) -> tuple[str, str | None]:
    """
    Force a sanitation complaint onto Health & Sanitation (Naga City Health
    Ordinance No. 2019-011) unless a weapon hazard or a genuine built-infra
    problem (streetlight / road / drainage) is the dominant signal.

    Returns (sector, reason) where reason is None when the model is trusted.
    """
    signals = build_signals(raw_text)
    normalized = sector or SECTOR_GENERAL

    if signals["has_weapon_hazard"]:
        return normalized, None  # Public Safety already handled upstream
    if signals["has_explicit_lupon"]:
        return SECTOR_PEACE, "explicit Lupon / patawag request"
    if signals["has_carcass"]:
        return SECTOR_HEALTH, "carcass/dead-animal sanitation"
    if signals["has_explicit_health_desk"]:
        return SECTOR_HEALTH, "explicit health/sanitation desk request"
    if signals["has_neighbor_dispute"]:
        return SECTOR_PEACE, "neighbor/boundary dispute (Lupon)"
    if signals["has_strong_infra"] and not signals["is_sanitation"]:
        return normalized, None
    if signals["is_sanitation"]:
        reason = "sanitation lexicon: " + ", ".join(signals["filth_terms"][:4])
        return SECTOR_HEALTH, reason
    return normalized, None


def calibrate_sentiment(raw_text: str, sentiment: str | None) -> tuple[str, str | None]:
    """
    Corrects polarity flips. Reporting filth, a hazard or a grievance is
    Negative; explicit civic praise stays Positive.
    """
    signals = build_signals(raw_text)
    current = sentiment or "Neutral"

    if signals["has_filth"] or signals["has_weapon_hazard"]:
        if current != "Negative":
            reason = "hazard/filth lexicon: " + ", ".join(signals["filth_terms"][:4] or signals["weapons"][:4])
            return "Negative", reason
        return current, None

    if signals["grievance"] and not signals["praise"]:
        if current != "Negative":
            reason = "grievance lexicon: " + ", ".join(signals["grievance"][:4])
            return "Negative", reason
        return current, None

    return current, None


def calibrate_priority(
    raw_text: str,
    sector: str | None,
    priority: str | None,
) -> tuple[str, str | None]:
    """
    Raises the priority floor for sanitation complaints. An unsanitary,
    disease-bearing condition next to homes cannot be a 'Low' ticket.
    """
    signals = build_signals(raw_text)
    order = {"Low": 0, "Medium": 1, "High": 2, "Urgent": 3}
    current = priority if priority in order else "Low"

    if signals["has_weapon_hazard"]:
        return current, None

    if signals["is_sanitation"]:
        target = "High" if (signals["has_biohazard"] or signals["vector"]) else "Medium"
        if order[current] < order[target]:
            reason = f"sanitation payload upgraded to {target}"
            return target, reason
    return current, None


def calibrate_triage(
    raw_text: str,
    sector: str | None,
    sentiment: str | None,
    priority: str | None,
) -> dict:
    """
    Applies sector, sentiment and priority guardrails together and returns
    both the corrected values and the reasons for every override.
    """
    new_sector, sector_reason = calibrate_sector(raw_text, sector)
    new_sentiment, sentiment_reason = calibrate_sentiment(raw_text, sentiment)
    new_priority, priority_reason = calibrate_priority(raw_text, new_sector, priority)

    return {
        "sector": new_sector,
        "sentiment": new_sentiment,
        "priority": new_priority,
        "reasons": {
            "sector": sector_reason,
            "sentiment": sentiment_reason,
            "priority": priority_reason,
        },
    }
