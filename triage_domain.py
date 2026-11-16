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
isolation and reused by the Flet prototype (prototype_main.py)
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
# Include Bikol-Naga spellings (suntokan, sundang) used in street reports.
WEAPON_HAZARD_TERMS = (
    "patalim", "baril", "kutsilyo", "saksak", "sasaksakin", "armas", "rambulan",
    "suntukan", "suntokan", "suntok", "sundang", "tabak", "tarom", "bolo",
    "itak", "naghahamon", "hahamon", "hamon nin", "hamon ning",
    "sunog", "apoy", "live wire", "emergency",
    "inatake", "gumuho", "nahulog", "disaster", "rescue",
)

# Road / lighting / utility fixtures. These never belong in Health or civic
# admin just because the model is unsure.
FIXTURE_INFRA_TERMS = (
    "street light", "streetlight", "streetlights", "ilaw", "poste", "bumbilya",
    "pundido", "kuryente", "casureco", "tulay", "lubak", "manhole",
    "tubo", "gripo", "primewater", "irigasyon", "pothole",
)

# Drainage / flood structures. Pig waste in a kanal stays Health; a clogged
# estero without biohazard stays Infrastructure.
WATERWAY_INFRA_TERMS = (
    "kanal", "estero", "drainage", "declog", "baha",
)

# Built-environment DAMAGE / utility terms. Mere location words such as
# "kalsada" / "dalan" are not enough: residents also say "videoke sa kalsada".
STRONG_INFRA_TERMS = FIXTURE_INFRA_TERMS + WATERWAY_INFRA_TERMS

# Darkness / damaged-fixture markers that make an infra ticket a grievance.
DARK_HAZARD_TERMS = (
    "madilim", "madulom", "dulom", "iirom", "mag-iirom", "magiirom",
    "madipisil", "dipisil", "dark", "guba", "sira", "peligroso", "peligro",
    "delikado", "delikadong",
)

# Place words that describe WHERE an incident happened, not WHAT is broken.
INFRA_LOCATION_TERMS = (
    "kalsada", "dalan", "tinampo", "street", "road", "zone", "purok", "sitio",
)

# Reckless driving / traffic enforcement — Public Safety, not a broken road.
TRAFFIC_SAFETY_TERMS = (
    "kaskas", "nagkakaskas", "nagmokaskas", "speeding", "overspeeding",
    "over speeding", "reckless", "reckless driving", "counterflow",
    "naka-counterflow", "walang helmet", "no helmet", "habal-habal",
    "nagmomotor", "motorista", "mga nagmomotor",
)

# Illegal / obstructive parking that squeezes walkers or rolling traffic.
PARKING_OBSTRUCTION_TERMS = (
    "nakaparada", "naka-parada", "nakaparadang", "naka paradang",
    "illegal parking", "double parking", "doble park", "parking",
    "balingasagon", "balingasag", "nakaabang", "nahaharangan",
)

SCHOOL_ZONE_TERMS = (
    "eskwelahan", "eskwela", "paaralan", "school", "estudyante", "estudiyante",
    "students", "klase",
)

PEDESTRIAN_SAFETY_TERMS = (
    "naglalakad", "naglakaw", "pedestrian", "jaywalk", "crosswalk",
    "daanan", "sidewalk", "bangketa", "sadiit",
)

NOISE_PEACE_TERMS = (
    "videoke", "karaoke", "ingay", "ribok", "karibokan", "karibok",
    "curfew", "quiet hours", "hatinggabi", "patugtog", "sound system",
    "inuman", "nag-iinuman", "nagiinuman", "lasing", "nakainom",
)

CIVIC_INQUIRY_TERMS = (
    "clearance", "indigency", "cedula", "certificate", "rekisitos",
    "requirements", "requirement", "scholarship", "iskolar", "jobseeker",
    "citizen charter", "barangay id", "brgy id",
    "paano kumuha", "paano po kumuha", "office hours",
    "barangay secretary", "front desk",
)

# Grievance / complaint markers used for sentiment polarity calibration.
GRIEVANCE_NEGATIVE_TERMS = (
    "reklamo", "irereklamo", "inirereklamo", "ireklamo", "sumbong", "isumbong",
    "patawag", "summon", "summons", "lupon", "utang", "away", "gulo", "alitan",
    "rambulan", "suntukan", "suntokan", "sundang", "banta", "threat", "abuso", "perwisyo", "sira",
    "raot", "pundido", "barado", "delikado", "delikadong", "peligro", "peligroso",
    "guba", "naputol", "madilim", "madulom", "iirom", "madipisil",
    "hazard", "ingay",
    "ribok", "videoke", "karibokan", "curfew", "magnanakaw", "nakaw", "holdap", "illegal",
    "hindi pagbabayad", "dai nagbabayad", "problema", "kwestyon", "husga",
    "kaskas", "nakaparada", "balingasagon", "sadiit",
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
    """Word-boundary & Philippine verb-affix safe membership test against a vocabulary tuple."""
    for term in terms:
        pattern = r"\b(?:(?:nag|mag|nagka|pinag)[a-z]{0,4})?" + re.escape(term) + r"\b"
        if re.search(pattern, text_lower):
            return True
    return False


def _matched_terms(text_lower: str, terms: tuple[str, ...]) -> list[str]:
    matched = []
    for term in terms:
        pattern = r"\b(?:(?:nag|mag|nagka|pinag)[a-z]{0,4})?" + re.escape(term) + r"\b"
        if re.search(pattern, text_lower):
            matched.append(term)
    return matched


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
    fixture_infra = _matched_terms(text_lower, FIXTURE_INFRA_TERMS)
    waterway_infra = _matched_terms(text_lower, WATERWAY_INFRA_TERMS)
    infra = fixture_infra + waterway_infra
    dark_hazard = _matched_terms(text_lower, DARK_HAZARD_TERMS)
    traffic = _matched_terms(text_lower, TRAFFIC_SAFETY_TERMS)
    parking = _matched_terms(text_lower, PARKING_OBSTRUCTION_TERMS)
    school = _matched_terms(text_lower, SCHOOL_ZONE_TERMS)
    pedestrian = _matched_terms(text_lower, PEDESTRIAN_SAFETY_TERMS)
    missing_tanod = bool(re.search(
        r"\b(wara|wala|walang|dai|dae|no)\b.{0,48}\btanod\b|\btanod\b.{0,48}\b(wara|wala|dai|dae)\b",
        text_lower,
    ))
    motor_context = bool(re.search(
        r"\b(motor|nagmomotor|tricycle|traysikel|habal-habal|sasakyan)\b",
        text_lower,
    ))
    has_parking_obstruction = bool(parking)
    has_school_zone_hazard = bool(school) and (
        bool(traffic) or missing_tanod or motor_context or bool(pedestrian)
    )
    has_pedestrian_hazard = bool(pedestrian) and (
        bool(parking)
        or _has_term(text_lower, ("delikado", "peligro", "hazard", "sadiit"))
    )
    has_road_safety = (
        bool(traffic) or has_parking_obstruction or has_school_zone_hazard or has_pedestrian_hazard
    )
    noise = _matched_terms(text_lower, NOISE_PEACE_TERMS)
    civic = _matched_terms(text_lower, CIVIC_INQUIRY_TERMS)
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
        "fixture_infra": fixture_infra,
        "waterway_infra": waterway_infra,
        "dark_hazard": dark_hazard,
        "traffic": traffic,
        "parking": parking,
        "school": school,
        "pedestrian": pedestrian,
        "missing_tanod": missing_tanod,
        "has_parking_obstruction": has_parking_obstruction,
        "has_school_zone_hazard": has_school_zone_hazard,
        "has_pedestrian_hazard": has_pedestrian_hazard,
        "noise": noise,
        "civic": civic,
        "grievance": grievance,
        "praise": praise,
        "filth_terms": filth_terms,
        "has_filth": has_filth,
        "has_biohazard": has_biohazard,
        "has_animal_context": bool(animal),
        "has_weapon_hazard": bool(weapons),
        "has_road_safety": has_road_safety,
        "has_strong_infra": bool(infra),
        "has_fixture_infra": bool(fixture_infra),
        "has_waterway_infra": bool(waterway_infra),
        "has_dark_hazard": bool(dark_hazard),
        "has_noise_disturbance": bool(noise),
        "has_civic_inquiry": bool(civic),
        "has_cleaning_request": bool(cleaning),
        "is_sanitation": has_filth,
    }


def is_sanitation_grievance(raw_text: str) -> bool:
    """True when the message reports unsanitary conditions (filth/odor/vector)."""
    return build_signals(raw_text)["is_sanitation"]


def is_administrative_inquiry(raw_text: str) -> bool:
    """
    True for Citizen's Charter / front-desk requests (clearance, indigency, hours).

    Duration phrases such as "pirang linggo" are not Sunday office hours.
    """
    text_lower = (raw_text or "").lower()
    if _has_term(text_lower, CIVIC_INQUIRY_TERMS):
        return True
    duration_weeks = bool(re.search(
        r"\b(pirang|ilang|mga|nang|ng)\s+linggo\b",
        text_lower,
    ))
    office = bool(re.search(
        r"\b(oras|opisina|open|bukas|hours|schedule|tanggap|secretary|office|"
        r"front desk|barangay hall)\b",
        text_lower,
    ))
    weekend = bool(re.search(r"\b(sabado|saturday|sunday)\b", text_lower))
    if office and weekend:
        return True
    if office and bool(re.search(r"\blinggo\b", text_lower)) and not duration_weeks:
        return True
    return bool(re.search(
        r"\b(clearance|indigency|cedula|rekisitos|requirement|requirements|"
        r"scholarship|iskolar|makua|magkuha|proseso)\b",
        text_lower,
    ))


def calibrate_sector(raw_text: str, sector: str | None) -> tuple[str, str | None]:
    """
    Map a citizen message onto exactly one of the five manuscript sectors:

      1. Public Safety
      2. Peace & Order
      3. Health & Sanitation
      4. Public Infrastructure
      5. Others / General (Administrative Services)

    Earlier rungs win. Fixture damage may correct a wrong Others/Health label,
    but pig waste in a kanal stays Health, videoke on a street stays Peace,
    and clearance inquiries stay Administrative Services.
    """
    signals = build_signals(raw_text)
    normalized = sector or SECTOR_GENERAL
    civic_only = is_administrative_inquiry(raw_text)

    # 1. Public Safety
    if signals["has_weapon_hazard"]:
        reason = "weapon/assault hazard: " + ", ".join(signals["weapons"][:4])
        return SECTOR_SAFETY, reason
    if signals["has_road_safety"]:
        bits = (
            signals["traffic"]
            + signals["parking"]
            + signals["school"]
            + signals["pedestrian"]
        )
        reason = "road/traffic/pedestrian safety: " + ", ".join(bits[:4] or ["tanod/school zone"])
        return SECTOR_SAFETY, reason

    # 2. Health & Sanitation — biohazard/vector outranks a mere kanal/estero word.
    if signals["has_carcass"]:
        return SECTOR_HEALTH, "carcass/dead-animal sanitation"
    if signals["has_explicit_health_desk"] and not civic_only:
        return SECTOR_HEALTH, "explicit health/sanitation desk request"
    has_health_payload = bool(
        signals["has_biohazard"] or signals["vector"] or signals["has_carcass"]
    )
    if has_health_payload:
        reason = "sanitation lexicon: " + ", ".join(signals["filth_terms"][:4])
        return SECTOR_HEALTH, reason

    # 3. Peace & Order
    if signals["has_noise_disturbance"]:
        return SECTOR_PEACE, "noise/curfew disturbance: " + ", ".join(signals["noise"][:4])
    if signals["has_explicit_lupon"]:
        return SECTOR_PEACE, "explicit Lupon / patawag request"

    # 4. Public Infrastructure — fixtures always; waterways if not a health dump.
    if signals["has_fixture_infra"] or signals["has_waterway_infra"]:
        if normalized != SECTOR_INFRA:
            return SECTOR_INFRA, "built-environment damage: " + ", ".join(signals["infra"][:4])
        return SECTOR_INFRA, None

    # Remaining sanitation (uncollected garbage, odor) with no canal/fixture.
    if signals["is_sanitation"]:
        reason = "sanitation lexicon: " + ", ".join(signals["filth_terms"][:4])
        return SECTOR_HEALTH, reason
    if signals["has_neighbor_dispute"]:
        return SECTOR_PEACE, "neighbor/boundary dispute (Lupon)"

    # 5. Others / General (Administrative Services)
    incident = (
        signals["is_sanitation"]
        or signals["has_strong_infra"]
        or signals["has_neighbor_dispute"]
        or signals["has_weapon_hazard"]
        or signals["has_road_safety"]
        or signals["has_noise_disturbance"]
    )
    if civic_only and not incident:
        bits = signals["civic"] or ["office hours / front desk"]
        return SECTOR_GENERAL, "civic document/service inquiry: " + ", ".join(bits[:4])
    return normalized, None


def calibrate_sentiment(raw_text: str, sentiment: str | None) -> tuple[str, str | None]:
    """
    Corrects polarity flips. Reporting filth, a hazard or a grievance is
    Negative; explicit civic praise stays Positive.
    """
    signals = build_signals(raw_text)
    current = sentiment or "Neutral"

    if signals["has_filth"] or signals["has_weapon_hazard"] or signals["has_road_safety"] or (
        signals["has_strong_infra"] and signals["has_dark_hazard"]
    ):
        if current != "Negative":
            reason = "hazard/filth lexicon: " + ", ".join(
                signals["filth_terms"][:4]
                or signals["weapons"][:4]
                or signals["traffic"][:4]
                or signals["parking"][:4]
                or signals["pedestrian"][:4]
                or signals["dark_hazard"][:4]
                or signals["infra"][:4]
            )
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
        if order[current] < order["Urgent"]:
            return "Urgent", "weapon/assault hazard upgraded to Urgent"
        return current, None

    if signals["has_road_safety"]:
        if order[current] < order["High"]:
            return "High", "traffic/parking/pedestrian hazard upgraded to High"
        return current, None

    if signals["is_sanitation"]:
        target = "High" if (signals["has_biohazard"] or signals["vector"]) else "Medium"
        if order[current] < order[target]:
            reason = f"sanitation payload upgraded to {target}"
            return target, reason
    if signals["has_strong_infra"] and signals["has_dark_hazard"]:
        if order[current] < order["High"]:
            return "High", "dark/damaged public fixture upgraded to High"
        return current, None
    if signals["has_noise_disturbance"]:
        if order[current] < order["Medium"]:
            return "Medium", "nighttime noise / curfew disturbance upgraded to Medium"
        return current, None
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
