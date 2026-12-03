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
    "baho", "mabaho", "mabahong", "bantot", "mabantot", "parong", "mabataon", "mabata",
    "amoy", "nangangamoy", "malangsi", "langsi", "sulasok", "nakakasulasok",
    "smell", "smelly", "stench", "stink", "foul", "odor", "odour",
)

# Disease vectors and public-health hazards.
VECTOR_TERMS = (
    "dengue", "lamok", "namok", "langaw", "nilalangaw", "ipis", "kino", "alulunte", "ulod",
    "worm", "parasite", "mosquito", "fly", "flies", "cockroach", "rat", "rats",
    "germ", "germs", "bacteria", "cholera", "typhoid", "leptospirosis",
    "pagtatae", "nagtatae", "magtatae", "diarrhea", "diarrhoea", "outbreak",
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
    "basura", "kalat", "kalarat", "nagkakalarat", "litter", "garbage", "trash",
    "refuse", "rubbish", "waste", "rotting", "dumpsite", "landfill", "silt",
    "supot", "sako", "tambak",
)

# Explicit cleaning / sanitation requests.
CLEANING_REQUEST_TERMS = (
    "palinigan", "palimigan", "palinis", "palinig", "linigan", "linisan",
    "linison", "maglinis", "paglinis", "linis", "pahid", "hugas",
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
# "patawag" and "lupon" are also in EXPLICIT_LUPON_TERMS. Both signals should
# fire: one names the Lupon desk, the other marks the message as a dispute.
DISPUTE_CONFLICT_TERMS = (
    "away", "alitan", "irereklamo", "ireklamo", "sumbong", "patawag", "lupon",
    "dispute", "neighbor", "neighbour",
)

# Hard public-safety hazards - these always outrank a sanitation nuisance.
# Include Bikol-Naga spellings (suntokan, sundang) used in street reports.
WEAPON_HAZARD_TERMS = (
    "patalim", "baril", "kutsilyo", "saksak", "sasaksakin", "armas",
    "sundang", "tabak", "tarom", "bolo",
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

# Drainage structures. "baha" is not here: Chapter 3 puts flooding in
# Public Safety, and a clogged canal in Health & Sanitation. Construction
# or a broken fixture still stays Public Infrastructure.
WATERWAY_INFRA_TERMS = (
    "kanal", "estero", "drainage", "declog",
)

# Manuscript: an unlit road is Public Safety. A streetlight repair is not.
UNLIT_THOROUGHFARE_PATTERN = (
    r"\b(?:madulom\w*|madilim\w*|madiklom\w*|mag-?iirom|iirom|madipisil|"
    r"dipisil|dilim|darkness|unlit|pitch[\s-]*black)\b"
    r"|walang\s+ilaw"
    r"|\bnone\b.{0,48}\b(?:lamps?|lights?|streetlights?)\b"
    r"|\b(?:lamps?|lights?|streetlights?)\b.{0,80}\b(?:out|broken|dead|dark)\b"
)
ROAD_PASSAGE_PATTERN = (
    r"\b(?:tinampo|kalsada|kalye|dalan|daan|eskinita|street|road|"
    r"thoroughfare|kanto)\b"
)

# Chapter 3 — Public Safety: flooding, fallen trees, dangling cables.
FLOOD_SAFETY_TERMS = (
    "baha", "bumaha", "pagbaha", "bahang", "flash flood", "flood", "flooding",
)
FALLEN_HAZARD_TERMS = (
    "natumba", "nabuwal", "tumba", "buwal", "fallen tree", "natumbang",
    "bumagsak", "matumba",
)
DANGLING_CABLE_TERMS = (
    "nakalawit", "nakalaylay", "nakabitay", "dangling",
)

# Chapter 3 — Health & Sanitation: drainage blockages, desilting, stagnant water.
BLOCKAGE_TERMS = (
    "barado", "baradong", "nabara", "mabara", "bara", "desilt", "desilting",
    "silt", "stagnant",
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
    "motorista", "sumalpok", "bumangga",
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
    "curfew", "quiet hours", "hatinggabi", "midnight", "patugtog", "sound system",
    "inuman", "nag-iinuman", "nagiinuman", "iirinumang", "lasing", "nakainom",
    "intoxicated", "rambulan", "baratilya", "nagkakagulo",
    "sigawan", "nagsisigawan", "shouting", "banging", "batuhan", "nagbabatuhan",
    "aaraway", "nag-aaraway", "suntukan", "suntokan", "suntok",
)

# Break-in and theft. A parked vehicle can be the victim, not the offense.
THEFT_TERMS = (
    "nakaw", "ninakaw", "nanakaw", "pinakaw", "stolen", "theft", "holdap",
    "pinasok", "limas", "burglary", "break-in",
)

# Sparking line or smoking transformer. "nag-aaso" here is smoke, not a dog.
ELECTRICAL_HAZARD_PATTERN = (
    r"\b(?:transformer|kirislap|kikirislap|spark(?:ing)?|short circuit)\b"
    r"|(?:\b(?:kuryente|kable|kawad|cable|linya|transformer)\b.{0,48}"
    r"\b(?:nag-?aaso|usok|smoke|spark|kirislap|kikirislap)\b)"
    r"|(?:\b(?:nag-?aaso|usok|smoke|spark|kirislap|kikirislap)\b.{0,48}"
    r"\b(?:kuryente|kable|kawad|cable|linya|transformer)\b)"
)

# A fire or leaking LPG tank is a safety emergency even when the resident says "amoy".
GAS_SAFETY_TERMS = (
    "lpg", "nagliliyab", "liyab", "tumatagas", "gas leak", "tangke ng gas",
)

# Health harm that must outrank an incidental utility word such as "kuryente".
HEALTH_CONSEQUENCE_TERMS = (
    "bakuna", "vaccine", "gamot", "bulong", "helang", "lagnat", "pasyente",
    "pasyenteng", "medicine",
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


# Longer stems may take a real Bikol/Filipino prefix, plus one reduplicated
# syllable (naglilinis, nagasira). Stems of 3 letters or fewer stay exact:
# a free gap of up to 4 letters made "tai" and "udo" match unrelated words.
_VERB_PREFIX = r"(?:nagpa|magpa|nagka|magka|pinag|naga|maga|naka|pina|ipa|nag|mag)"


def _term_pattern(term: str) -> str:
    escaped = re.escape(term)
    if " " in term or "-" in term or len(term) <= 3:
        return r"\b" + escaped + r"\b"
    redup = re.escape(term[:2])
    return rf"\b(?:{_VERB_PREFIX}(?:{redup})?)?{escaped}\b"


def _has_term(text_lower: str, terms: tuple[str, ...]) -> bool:
    """Word-boundary match. Short stems are exact; longer stems allow a real affix."""
    for term in terms:
        if re.search(_term_pattern(term), text_lower):
            return True
    return False


def _matched_terms(text_lower: str, terms: tuple[str, ...]) -> list[str]:
    matched = []
    for term in terms:
        if re.search(_term_pattern(term), text_lower):
            matched.append(term)
    return matched


def official_sector(sector: str | None) -> str:
    """Fold a model label onto one of the five manuscript sectors."""
    text = (sector or "").strip()
    if text in (SECTOR_HEALTH, SECTOR_SAFETY, SECTOR_INFRA, SECTOR_PEACE, SECTOR_GENERAL):
        return text
    folded = text.lower().replace("_", " ")
    if "health" in folded or "sanitation" in folded:
        return SECTOR_HEALTH
    if "infra" in folded:
        return SECTOR_INFRA
    if "safety" in folded:
        return SECTOR_SAFETY
    if "peace" in folded or "order" in folded or "dispute" in folded:
        return SECTOR_PEACE
    if "general" in folded or "other" in folded or "admin" in folded:
        return SECTOR_GENERAL
    return SECTOR_GENERAL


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
    flood = _matched_terms(text_lower, FLOOD_SAFETY_TERMS)
    fallen = _matched_terms(text_lower, FALLEN_HAZARD_TERMS)
    dangling = _matched_terms(text_lower, DANGLING_CABLE_TERMS)
    blockage = _matched_terms(text_lower, BLOCKAGE_TERMS)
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
    # "nakaparadang motor nadadamay" names the victim. Obstruction needs a blocking cue.
    obstruction_cue = bool(re.search(
        r"\b(balingasagon|balingasag|harang|naharang|nakaharang|nahaharangan|"
        r"daanan|sadiit|sidewalk|illegal|doble|blocking|nakaabang|bangketa)\b",
        text_lower,
    ))
    parked_victim = bool(re.search(
        r"\b(nadadamay|nadamay|nanakaw|ninakaw|stolen|nasira|nabasag|nabato|limas)\b",
        text_lower,
    ))
    has_parking_obstruction = bool(parking) and obstruction_cue and not parked_victim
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
    theft = _matched_terms(text_lower, THEFT_TERMS)
    has_electrical_hazard = bool(re.search(ELECTRICAL_HAZARD_PATTERN, text_lower))
    gas = _matched_terms(text_lower, GAS_SAFETY_TERMS)
    health_consequence = _matched_terms(text_lower, HEALTH_CONSEQUENCE_TERMS)
    civic = _matched_terms(text_lower, CIVIC_INQUIRY_TERMS)
    grievance = _matched_terms(text_lower, GRIEVANCE_NEGATIVE_TERMS)
    praise = _matched_terms(text_lower, PRAISE_TERMS)
    has_carcass = bool(carcass) or (
        bool(animal) and bool(re.search(r"\b(dead|gadan|patay|bangkay|carcass)\b", text_lower))
    )
    has_neighbor_dispute = bool(neighbor) and bool(dispute_conflict)
    has_explicit_lupon = _has_term(text_lower, EXPLICIT_LUPON_TERMS)
    has_explicit_health_desk = _has_term(text_lower, EXPLICIT_HEALTH_DESK_TERMS)
    # Dirty floodwater entering homes is a sanitation case, not a declogging ticket.
    has_contaminated_flood = bool(re.search(
        r"\bmarumi(?:ng|n)?\b|\bmadumi\b|\bkontaminado\b",
        text_lower,
    )) and bool(re.search(
        r"\b(umapaw|apaw|papasok|pasok|bahay|harong|balay)\b",
        text_lower,
    )) and bool(re.search(r"\b(baha|kanal|estero|tubig)\b", text_lower))
    # An angry neighbor cutting a private drop wire is a dispute, not a public-works job.
    has_private_line_cut = bool(re.search(
        r"\b(pinutol|putol|ginupit|galit)\b",
        text_lower,
    )) and bool(re.search(
        r"\b(kapitbahay|kataid|katabing|katabi)\b",
        text_lower,
    )) and bool(re.search(r"\b(kuryente|kawad)\b", text_lower)) and not bool(re.search(
        r"\b(streetlight|street light|poste|lubak|tulay|drainage|kanal|estero)\b",
        text_lower,
    ))

    filth_terms = excrement + sewage + odor + vector + waste
    has_filth = bool(filth_terms)
    has_biohazard = bool(excrement or sewage)
    has_flood_safety = bool(flood) and not has_contaminated_flood
    # A motorcycle tipping into a pothole is road damage, not a fallen tree or pole.
    vehicle_into_defect = bool(re.search(r"\b(lubak|pothole|tulay)\b", text_lower)) and bool(
        re.search(r"\b(matumba|tumba|sumesemplang|sesemplang|naka-motor|nagmomotor)\b", text_lower)
    ) and not bool(re.search(
        r"\b(kahoy|puno|poste|tree|natumba|nabuwal|bumagsak|natumbang)\b", text_lower
    ))
    has_fallen_hazard = bool(fallen) and not vehicle_into_defect
    has_dangling_cable = bool(dangling) and not has_private_line_cut
    # A clogged canal with no broken poste/streetlight is sanitation, not a civil-works job.
    has_drainage_blockage = bool(blockage) and bool(waterway_infra) and not bool(fixture_infra)
    has_unlit_thoroughfare = bool(re.search(UNLIT_THOROUGHFARE_PATTERN, text_lower)) and bool(
        re.search(ROAD_PASSAGE_PATTERN, text_lower)
    )
    is_info_question = bool(re.search(
        r"\b(ask ko|tanong ko|kailan|kelan|schedule|anong oras|what time|when is|when are)\b",
        text_lower,
    )) and not bool(re.search(
        r"\b(kagat|nakagat|gadan|patay|bangkay|emergency|sunog|apoy)\b",
        text_lower,
    ))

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
        "has_gas_hazard": bool(gas),
        "gas": gas,
        "has_health_consequence": bool(health_consequence),
        "health_consequence": health_consequence,
        "has_contaminated_flood": has_contaminated_flood,
        "has_private_line_cut": has_private_line_cut,
        "has_road_safety": has_road_safety,
        "flood": flood,
        "fallen": fallen,
        "dangling": dangling,
        "blockage": blockage,
        "has_flood_safety": has_flood_safety,
        "has_fallen_hazard": has_fallen_hazard,
        "has_unlit_thoroughfare": has_unlit_thoroughfare,
        "has_dangling_cable": has_dangling_cable,
        "has_drainage_blockage": has_drainage_blockage,
        "has_strong_infra": bool(infra),
        "has_fixture_infra": bool(fixture_infra),
        "has_waterway_infra": bool(waterway_infra),
        "has_dark_hazard": bool(dark_hazard),
        "has_noise_disturbance": bool(noise),
        "theft": theft,
        "has_theft": bool(theft),
        "has_electrical_hazard": has_electrical_hazard,
        "is_info_question": is_info_question,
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
    normalized = official_sector(sector)
    civic_only = is_administrative_inquiry(raw_text)

    # 1. Public Safety — a weapon, a gas fire, or reckless traffic.
    # A pothole that merely mentions a motorcycle falling in stays Infrastructure.
    if signals["has_weapon_hazard"]:
        reason = "weapon/assault hazard: " + ", ".join(signals["weapons"][:4])
        return SECTOR_SAFETY, reason
    if signals["has_gas_hazard"]:
        reason = "gas leak / LPG fire: " + ", ".join(signals["gas"][:4])
        return SECTOR_SAFETY, reason
    if signals["has_electrical_hazard"]:
        return SECTOR_SAFETY, "sparking line or smoking transformer"
    if signals["has_theft"]:
        return SECTOR_SAFETY, "theft or break-in: " + ", ".join(signals["theft"][:4])
    if signals["has_road_safety"]:
        bits = (
            signals["traffic"]
            + signals["parking"]
            + signals["school"]
            + signals["pedestrian"]
        )
        reason = "road/traffic/pedestrian safety: " + ", ".join(bits[:4] or ["tanod/school zone"])
        return SECTOR_SAFETY, reason

    # A schedule question is not a carcass, a clinic emergency, or a document complaint.
    pure_info = signals["is_info_question"] and not (
        signals["has_filth"] or signals["has_carcass"] or signals["has_fallen_hazard"]
        or signals["has_dangling_cable"] or signals["has_electrical_hazard"] or signals["has_theft"]
        or signals["has_unlit_thoroughfare"] or signals["has_flood_safety"] or signals["has_weapon_hazard"]
    )
    if pure_info:
        return SECTOR_GENERAL, "service information question"

    # 2. Health harm that must beat an incidental "kuryente", "kanal", or "baha".
    if signals["has_health_consequence"]:
        reason = "health harm: " + ", ".join(signals["health_consequence"][:4])
        return SECTOR_HEALTH, reason
    if signals["has_contaminated_flood"]:
        return SECTOR_HEALTH, "contaminated floodwater entering homes"

    # Biohazard/vector still outranks a mere kanal/estero word.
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

    # Manuscript Public Safety: flooding, fallen trees or poles, dangling cables,
    # and unlit roads. These are imminent hazards, not a repair ticket.
    if signals["has_flood_safety"]:
        return SECTOR_SAFETY, "flooding: " + ", ".join(signals["flood"][:4])
    if signals["has_fallen_hazard"]:
        return SECTOR_SAFETY, "fallen tree, pole, or debris: " + ", ".join(signals["fallen"][:4])
    if signals["has_dangling_cable"]:
        return SECTOR_SAFETY, "dangling cable: " + ", ".join(signals["dangling"][:4])
    if signals["has_unlit_thoroughfare"]:
        return SECTOR_SAFETY, "unlit thoroughfare"

    # 3. Peace & Order
    if signals["has_noise_disturbance"]:
        return SECTOR_PEACE, "noise/curfew disturbance: " + ", ".join(signals["noise"][:4])
    if signals["has_explicit_lupon"]:
        return SECTOR_PEACE, "explicit Lupon / patawag request"
    if signals["has_private_line_cut"]:
        return SECTOR_PEACE, "neighbor cut a private utility line"

    # A broken poste, streetlight, or bridge is a repair ticket. Garbage in the
    # same message does not move it to Health. Dengue, carcasses, and an unlit
    # road are already handled above.
    text_lower = (raw_text or "").lower()
    broken_fixture = bool(re.search(
        r"\b(?:pundido|guba|sira|nabasag|basag|broken)\b", text_lower
    )) and bool(re.search(
        r"\b(?:poste|streetlight|street light|bumbilya|tulay)\b", text_lower
    ))
    if broken_fixture:
        return SECTOR_INFRA, "broken public fixture"

    # Manuscript Health: solid waste, odor, animal waste, canal cleaning,
    # desilting, and stagnant water, when no broken public fixture was reported.
    if signals["has_drainage_blockage"]:
        return SECTOR_HEALTH, "drainage blockage / stagnant water: " + ", ".join(signals["blockage"][:4])
    if signals["is_sanitation"]:
        reason = "sanitation lexicon: " + ", ".join(signals["filth_terms"][:4] or signals["cleaning_request"][:4])
        return SECTOR_HEALTH, reason

    # 4. Public Infrastructure — streetlight, bridge, road, and water repairs.
    if signals["has_fixture_infra"] or signals["has_waterway_infra"]:
        if normalized != SECTOR_INFRA:
            return SECTOR_INFRA, "built-environment damage: " + ", ".join(signals["infra"][:4])
        return SECTOR_INFRA, None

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
    if signals["praise"] and not (
        signals["has_filth"] or signals["grievance"] or signals["has_theft"]
        or signals["has_weapon_hazard"] or signals["has_electrical_hazard"]
        or signals["has_fallen_hazard"] or signals["has_noise_disturbance"]
    ):
        return SECTOR_GENERAL, "positive feedback"
    return normalized, None


def calibrate_sentiment(raw_text: str, sentiment: str | None) -> tuple[str, str | None]:
    """
    Corrects polarity flips. Reporting filth, a hazard or a grievance is
    Negative; explicit civic praise stays Positive.
    """
    signals = build_signals(raw_text)
    current = sentiment or "Neutral"

    if signals["is_info_question"] and not (
        signals["has_filth"] or signals["has_weapon_hazard"] or signals["has_theft"]
        or signals["has_electrical_hazard"] or signals["has_fallen_hazard"]
        or signals["has_unlit_thoroughfare"] or signals["has_dangling_cable"]
    ):
        if current != "Neutral":
            return "Neutral", "information question"
        return current, None

    if signals["has_filth"] or signals["has_weapon_hazard"] or signals["has_gas_hazard"] or signals["has_theft"] or signals["has_electrical_hazard"] or signals["has_road_safety"] or signals["has_flood_safety"] or signals["has_fallen_hazard"] or signals["has_dangling_cable"] or signals["has_unlit_thoroughfare"] or signals["has_drainage_blockage"] or signals["has_noise_disturbance"] or (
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

    if signals["praise"] and not (
        signals["grievance"] or signals["has_filth"] or signals["has_theft"] or signals["has_weapon_hazard"]
    ):
        if current != "Positive":
            return "Positive", "civic praise"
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

    Missed garbage collection and a creek breeding site stay at High even
    when the model says Urgent. Those are sanitation jobs for the next
    collection or misting cycle. Urgent is reserved for a weapon, a gas
    fire, or a sparking line, so the urgent queue is not filled by tickets
    that are not immediately life-threatening.
    """
    signals = build_signals(raw_text)
    order = {"Low": 0, "Medium": 1, "High": 2, "Urgent": 3}
    current = priority if priority in order else "Low"

    if signals["is_info_question"] and not (
        signals["has_filth"] or signals["has_weapon_hazard"] or signals["has_theft"]
        or signals["has_electrical_hazard"] or signals["has_fallen_hazard"]
        or signals["has_unlit_thoroughfare"] or signals["has_carcass"]
    ):
        if current != "Low":
            return "Low", "information question lowered to Low"
        return current, None

    if signals["has_weapon_hazard"] or signals["has_gas_hazard"] or signals["has_electrical_hazard"]:
        if order[current] < order["Urgent"]:
            return "Urgent", "weapon or gas-leak hazard upgraded to Urgent"
        return current, None

    low = (raw_text or "").lower()
    missed_truck = bool(re.search(r"\b(truck|trak|koleksyon|collection)\b", low))
    scattered_bags = bool(re.search(r"\b(supot|sako|nagkakalarat)\b", low))
    blocked_canal = bool(re.search(r"\b(barado|nakabara|kanal|estero)\b", low))
    if (
        sector == "Health & Sanitation"
        and missed_truck
        and scattered_bags
        and not blocked_canal
        and not signals["has_carcass"]
    ):
        if current == "Urgent":
            return "High", "missed garbage collection capped at High"
        if order[current] < order["High"]:
            return "High", "missed garbage collection raised to High"
    creek = bool(re.search(r"\b(sapa|salog|creek)\b", low))
    breeding = bool(re.search(r"\b(ulod|namok|lamok)\b", low))
    if (
        current == "Urgent"
        and sector == "Health & Sanitation"
        and creek
        and breeding
        and not signals["has_carcass"]
    ):
        return "High", "creek breeding site capped at High"

    if signals["has_theft"] or signals["has_road_safety"] or signals["has_flood_safety"] or signals["has_fallen_hazard"] or signals["has_dangling_cable"] or signals["has_unlit_thoroughfare"]:
        if order[current] < order["High"]:
            return "High", "theft, traffic, flood, fallen-object, dangling-cable, or unlit-road hazard upgraded to High"
        return current, None

    if signals["has_health_consequence"] or signals["has_contaminated_flood"]:
        if order[current] < order["High"]:
            return "High", "health harm upgraded to High"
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
