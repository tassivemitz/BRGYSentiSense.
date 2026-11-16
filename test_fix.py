#!/usr/bin/env python3

import re
from pathlib import Path

# Copy the key data structures and functions from the notebook
CLEAN_SECTOR_KEYWORDS = {
    "Health & Sanitation": [
        # vector control & infectious disease
        "dengue", "mosquito", "lamok", "misting", "fogging", "larvicidal", "breeding",
        "stagnant", "gulong", "tires", "vector", "leptospirosis", "cholera", "typhoid",
        "lagnat", "fever", "impeksyon", "infection", "helang", "sakit", "pagsuka",
        "diarrhea", "rabies", "kagat", "ido", "idu", "ayam", "aso", "stray",
        # clinics, medicines, health workers
        "bhw", "bhert", "clinic", "klinika", "medicine", "gamot", "bulong", "hospital",
        "ospital", "doktor", "nurse", "midwife", "bakuna", "vaccine", "syringe",
        "hiringgilya", "health center", "health station", "barangay clinic", "medical",
        # waste, odor, sewage, sanitation ordinance
        "sanitation", "septic", "waste", "basura", "garbage", "tambak", "dump",
        "compost", "plastic", "fumes", "dumi", "maruming", "parong", "amoy", "odor",
        "stench", "umaapaw", "mag-awas", "overflow", "sewage", "sewer", "cesspool",
        "latrine", "palikuran", "toilet", "kontaminado", "contaminated", "magkalat",
        "uncollected", "open dumping", "solid waste", "mrf", "linigon", "udo", "bata", "mabata"
    ],
    "Public Infrastructure": [
        # roads, bridges, lighting
        "road", "street", "karsada", "kalsada", "dalan", "tinampo", "lubak", "pothole",
        "sidewalk", "bangketa", "tulay", "bridge", "manhole", "asphalt", "semento",
        "light", "streetlight", "poste", "bumbilya", "pundido", "ilaw", "madilim",
        "lamppost", "transformer",
        # drainage, water, power utilities (Naga)
        "drainage", "kanal", "declog", "barado", "baradong", "clogged", "estero",
        "imburnal", "culvert", "water", "tubig", "pipe", "tubo", "gripo",
        "primewater", "casureco", "kuryente", "brownout", "outage", "powerline",
        "power line", "linya", "buminagting", "kawaran",
        # property landmarks / obstruction of lines
        "raot", "sirang", "infrastructure", "muhon", "bakod", "boundary", "lote",
        "hangganan", "encroachment", "usurpation", "landmark", "harigi",
    ],
    "Public Safety": [
        # hazards, fire, flood, collapse, excavation
        "hazard", "electrical", "wire", "live wire", "kislap", "fire", "sunog", "apoy",
        "kalayo", "flood", "baha", "accident", "aksidente", "peligro", "delikado",
        "emergency", "imerhencia", "rescue", "bumbero", "disaster", "excavation",
        "buho", "bangin", "gumuho", "guho", "landslide", "nahulog", "collapse",
        "collapsed", "caution", "riprap", "kemikal", "chemical", "imbakan",
        "electrocution", "explosion", "putok", "lpg", "drowning", "nalunod",
        # weapons, injuries, threats, reckless driving
        "baril", "patalim", "saksak", "sundang", "tabak", "kutsilyo", "armas",
        "suntok", "pasa", "lugad", "nalugadan", "dugo", "pananakit", "sugod",
        "lagari", "batuta", "banta", "threat", "threats", "duel", "maltreatment",
        "reckless", "sagasa", "bangga", "mabangga", "paputok", "checkpoint",
        "physical injuries", "attempted murder",
    ],
    "Peace & Order": [
        # noise, intoxication, public disturbance
        "noise", "ingay", "ribok", "videoke", "karaoke", "curfew", "quiet hours",
        "altercation", "away", "inuman", "lasing", "nakainom", "drunk", "rambulan",
        "gulo", "suntukan", "sigawan", "kurahaw", "pigkurahaw", "alarms",
        "scandal", "disturbance",
        # defamation, rumors, honor, online harm
        "paninirang-puri", "tsismis", "chismis", "alitan", "kasupganan", "panlalait",
        "paninira", "defamation", "libel", "slander", "intriga", "honor",
        "reputasyon", "dangog", "pinahiya", "palsipikado", "bareta", "fake news",
        "social media", "pekeng", "publication", "utterances",
        # trespass, coercion, neighbor disputes (non-letterhead)
        "trespass", "coercion", "panggigipit", "harassment", "sugal",
    ],
    "Others / General": [
        # frontline barangay services (not KP letterhead)
        "citizen charter", "indigency", "clearance", "certificate", "residency",
        "cedula", "scholarship", "front desk", "inquiry", "jobseeker", "assistance",
        "ayuda", "schedule", "requirements", "opisina", "transaksyon", "padrino",
        # money, checks, estafa, theft, documents
        "utang", "tseke", "pera", "kwarta", "cash", "hiniram", "binabayaran",
        "pondo", "promissory", "estafa", "swindling", "deceit", "theft", "tinakaw",
        "nakaw", "fencing", "mortgaged", "collection", "bounced",
        "fictitious", "false certificate", "insignia", "seduction",
        "lasciviousness", "unlawful arrest",
    ],
}

FOLDER_TO_SECTOR = {
    "Health_and_Sanitation": "Health & Sanitation",
    "Health & Sanitation": "Health & Sanitation",
    "Public_Infrastructure": "Public Infrastructure",
    "Public Infrastructure": "Public Infrastructure",
    "Peace_and_Order": "Peace & Order",
    "Peace & Order": "Peace & Order",
    "Public_Safety": "Public Safety",
    "Public Safety": "Public Safety",
    "Others_General": "Others / General",
    "Others / General": "Others / General",
}

OFFENSE_SECTOR_MAP = {
    # 1. Public Safety
    "Physical Injuries Inflicted in a Tumultuous Affray": "Public Safety",
    "Less Serious Physical Injuries": "Public Safety",
    "Slight Physical Injuries and Maltreatment": "Public Safety",
    "Grave Threats": "Public Safety",
    "Light Threats": "Public Safety",
    "Other Light Threats": "Public Safety",
    "Attempted Murder": "Public Safety",
    "Responsibility of Participants in a Duel": "Public Safety",
    "Abandonment of a Person in Danger and Abandonment of One's Own Victim": "Public Safety",
    "Giving Assistance to Consummated Suicide": "Public Safety",
    "Alarms and Scandals": "Public Safety",

    # 2. Public Infrastructure
    "Anti-Obstruction of Power Lines Act": "Public Infrastructure",
    "Occupation of Real Property or Usurpation of Real Rights in Property": "Public Infrastructure",
    "Altering Boundaries or Landmarks": "Public Infrastructure",
    "Special Cases of Malicious Mischief (if value not exceeding Php1,000.00)": "Public Infrastructure",
    # 3. Peace & Order
    "Oral Defamation": "Peace & Order",
    "Intriguing Against Honor": "Peace & Order",
    "Unlawful Use of Means of Publication and Unlawful Utterances": "Peace & Order",
    "Prohibiting Publication of Acts Referred to in Official Proceedings": "Peace & Order",
    "Threatening to Publish and Offer to Prevent Publication for Compensation": "Peace & Order",
    "Other Forms of Trespass": "Peace & Order",
    "Qualified Trespass to Dwelling": "Peace & Order",
    "Grave Coercion": "Peace & Order",
    "Light Coercion": "Peace & Order",
    "Other Similar Coercions (Compulsory Purchase & Wages by Tokens)": "Peace & Order",
    "Prohibition of Combination of Labor through Violence or Threats": "Peace & Order",
    "Discovering Secrets through Seizure and Correspondence": "Peace & Order",

    # 4. Others / General
    "Collection for a Sum of Money": "Others / General",
    "Issuing Checks without Sufficient Funds": "Others / General",
    "Swindling or Estafa (if amount does not exceed Php200.00)": "Others / General",
    "Other Forms of Swindling": "Others / General",
    "Swindling a Minor": "Others / General",
    "Other Deceits": "Others / General",
    "Qualified Theft (if amount does not exceed Php500.00)": "Others / General",
    "Fencing of Stolen Properties if Property Involved is Not More than Php50.00": "Others / General",
    "Removal, Sale or Pledge of Mortgaged Property": "Others / General",
    "Using False Certificates": "Others / General",
    "Using Fictitious Names and Concealing True Names": "Others / General",
    "Abandoning a Minor (Under Seven [7] Years Old)": "Others / General",
    "Abandonment of a Minor by Persons Entrusted; Indifference of Parents": "Others / General",
    "Inducing a Minor to Abandon His/Her Home": "Others / General",
    "Simple Seduction": "Others / General",
    "Acts of Lasciviousness with Consent of Offended Party": "Others / General",
    "Unlawful Arrest": "Others / General",
    "Illegal Use of Uniforms and Insignias": "Others / General",
    "Incriminating Innocent Persons": "Others / General",
    "Other Mischiefs (if value not exceeding Php1,000.00)": "Others / General",
}

def determine_sector_original(for_title: str, complaint_narrative: str, parent_dir: str = "") -> str:
    """Original function with the bug - folder-based classification first"""
    mapped_folder = FOLDER_TO_SECTOR.get(parent_dir, parent_dir)
    if mapped_folder in CLEAN_SECTOR_KEYWORDS:
        return mapped_folder

    comp_lower = f"{for_title} {complaint_narrative}".lower()

    # Match offense title against standard KP offense mapping
    clean_for = re.sub(r"[^a-zA-Z0-9\s]", "", for_title).strip().lower()
    for off, sec in OFFENSE_SECTOR_MAP.items():
        clean_off = re.sub(r"[^a-zA-Z0-9\s]", "", off).strip().lower()
        if clean_off in clean_for or clean_for in clean_off:
            return sec

    # Keyword matching across complaint narrative and offense title
    scores = {sec: 0 for sec in CLEAN_SECTOR_KEYWORDS}
    for sec, kws in CLEAN_SECTOR_KEYWORDS.items():
        for kw in kws:
            if re.search(r"\b" + re.escape(kw) + r"\b", comp_lower):
                scores[sec] += 1
    best_sec = max(scores, key=scores.get)
    return best_sec if scores[best_sec] > 0 else "Others / General"

def determine_sector_fixed(for_title: str, complaint_narrative: str, parent_dir: str = "") -> str:
    """Fixed function - text-based classification first"""
    comp_lower = f"{for_title} {complaint_narrative}".lower()

    # Match offense title against standard KP offense mapping
    clean_for = re.sub(r"[^a-zA-Z0-9\s]", "", for_title).strip().lower()
    for off, sec in OFFENSE_SECTOR_MAP.items():
        clean_off = re.sub(r"[^a-zA-Z0-9\s]", "", off).strip().lower()
        if clean_off in clean_for or clean_for in clean_off:
            return sec

    # Keyword matching across complaint narrative and offense title
    scores = {sec: 0 for sec in CLEAN_SECTOR_KEYWORDS}
    for sec, kws in CLEAN_SECTOR_KEYWORDS.items():
        for kw in kws:
            if re.search(r"\b" + re.escape(kw) + r"\b", comp_lower):
                scores[sec] += 1
    best_sec = max(scores, key=scores.get)
    if scores[best_sec] > 0:
        return best_sec

    # Fallback to folder-based classification only if text analysis fails
    mapped_folder = FOLDER_TO_SECTOR.get(parent_dir, parent_dir)
    if mapped_folder in CLEAN_SECTOR_KEYWORDS:
        return mapped_folder

    return "Others / General"

# Test cases
test_cases = [
    # Case 1: PDF from Health folder but content about public safety
    {
        "for_title": "Grave Threats",
        "complaint_narrative": "Someone threatened to kill my family with a gun",
        "parent_dir": "Health_and_Sanitation",
        "expected_original": "Health & Sanitation",  # Wrong! Based on folder
        "expected_fixed": "Public Safety"             # Correct! Based on content
    },
    # Case 2: PDF from Public Safety folder but content about health
    {
        "for_title": "Dengue outbreak",
        "complaint_narrative": "Many children in our barangay have dengue fever",
        "parent_dir": "Public_Safety",
        "expected_original": "Public Safety",         # Wrong! Based on folder
        "expected_fixed": "Health & Sanitation"       # Correct! Based on content
    },
    # Case 3: PDF from Peace folder with clear peace-related content
    {
        "for_title": "Oral Defamation",
        "complaint_narrative": "My neighbor spread false rumors about me",
        "parent_dir": "Peace_and_Order",
        "expected_original": "Peace & Order",         # Correct (matches both)
        "expected_fixed": "Peace & Order"             # Correct (matches both)
    },
    # Case 4: PDF from Infrastructure folder with infrastructure content
    {
        "for_title": "Pothole on main road",
        "complaint_narrative": "Big pothole on Marcos Avenue causing accidents",
        "parent_dir": "Public_Infrastructure",
        "expected_original": "Public Infrastructure", # Correct (matches both)
        "expected_fixed": "Public Infrastructure"     # Correct (matches both)
    }
]

print("Testing sector determination functions...")
print("=" * 60)

for i, test_case in enumerate(test_cases, 1):
    original_result = determine_sector_original(
        test_case["for_title"],
        test_case["complaint_narrative"],
        test_case["parent_dir"]
    )

    fixed_result = determine_sector_fixed(
        test_case["for_title"],
        test_case["complaint_narrative"],
        test_case["parent_dir"]
    )

    print(f"Test Case {i}:")
    print(f"  Folder: {test_case['parent_dir']}")
    print(f"  Offense: {test_case['for_title']}")
    print(f"  Complaint: {test_case['complaint_narrative'][:50]}...")
    print(f"  Original result: {original_result} {'✓' if original_result == test_case['expected_original'] else '✗'}")
    print(f"  Fixed result:    {fixed_result} {'✓' if fixed_result == test_case['expected_fixed'] else '✗'}")
    print()

print("=" * 60)
print("Summary:")
print("- Original function: Uses folder-based classification first (BUGGY)")
print("- Fixed function:    Uses text-based classification first, folder as fallback")