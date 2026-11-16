"""Weak-supervision helpers for generating candidate labels from complaint text.

These labels are for annotation prioritization only. They are not gold labels and
must not be used as model targets or as the model evaluation reference.
"""

import re
from pathlib import Path


OFFENSE_SECTOR_MAP = {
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
    "Anti-Obstruction of Power Lines Act": "Public Infrastructure",
    "Occupation of Real Property or Usurpation of Real Rights in Property": "Public Infrastructure",
    "Altering Boundaries or Landmarks": "Public Infrastructure",
    "Special Cases of Malicious Mischief (if value not exceeding Php1,000.00)": "Public Infrastructure",
    "Other Mischiefs (if value not exceeding Php1,000.00)": "Public Infrastructure",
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
}


CLEAN_SECTOR_KEYWORDS = {
    "Health & Sanitation": [
        "dengue", "mosquito", "lamok", "misting", "fogging", "larvicidal", "breeding",
        "stagnant", "gulong", "tires", "vector", "leptospirosis", "cholera", "typhoid",
        "lagnat", "fever", "impeksyon", "infection", "helang", "sakit", "pagsuka",
        "diarrhea", "rabies", "kagat", "ido", "idu", "ayam", "aso", "stray",
        "bhw", "bhert", "clinic", "klinika", "medicine", "gamot", "bulong", "hospital",
        "ospital", "doktor", "nurse", "midwife", "bakuna", "vaccine", "syringe",
        "hiringgilya", "health center", "health station", "barangay clinic", "medical",
        "sanitation", "septic", "waste", "basura", "garbage", "tambak", "dump",
        "compost", "plastic", "fumes", "dumi", "maruming", "parong", "amoy", "odor",
        "stench", "umaapaw", "mag-awas", "overflow", "sewage", "sewer", "cesspool",
        "latrine", "palikuran", "toilet", "kontaminado", "contaminated", "magkalat",
        "uncollected", "open dumping", "solid waste", "mrf", "linigon", "udo", "bata", "mabata",
    ],
    "Public Infrastructure": [
        "road", "street", "karsada", "kalsada", "dalan", "tinampo", "lubak", "pothole",
        "sidewalk", "bangketa", "tulay", "bridge", "manhole", "asphalt", "semento",
        "light", "streetlight", "poste", "bumbilya", "pundido", "ilaw", "madilim",
        "lamppost", "transformer", "drainage", "kanal", "declog", "barado", "baradong",
        "clogged", "estero", "imburnal", "culvert", "water", "tubig", "pipe", "tubo", "gripo",
        "primewater", "casureco", "kuryente", "brownout", "outage", "powerline", "power line",
        "linya", "buminagting", "kawaran", "raot", "sirang", "infrastructure", "muhon",
        "bakod", "boundary", "lote", "hangganan", "encroachment", "usurpation", "landmark", "harigi",
    ],
    "Public Safety": [
        "hazard", "electrical", "wire", "live wire", "kislap", "fire", "sunog", "apoy",
        "kalayo", "flood", "baha", "accident", "aksidente", "peligro", "delikado", "emergency",
        "imerhencia", "rescue", "bumbero", "disaster", "excavation", "buho", "bangin", "gumuho",
        "guho", "landslide", "nahulog", "collapse", "collapsed", "caution", "riprap", "kemikal",
        "chemical", "imbakan", "electrocution", "explosion", "putok", "lpg", "drowning", "nalunod",
        "baril", "patalim", "saksak", "sundang", "tabak", "kutsilyo", "armas", "suntok", "pasa",
        "lugad", "nalugadan", "dugo", "pananakit", "sugod", "lagari", "batuta", "banta", "threat",
        "threats", "duel", "maltreatment", "reckless", "sagasa", "bangga", "mabangga", "paputok",
        "checkpoint", "physical injuries", "attempted murder",
    ],
    "Peace & Order": [
        "noise", "ingay", "ribok", "videoke", "karaoke", "curfew", "quiet hours", "altercation",
        "away", "inuman", "lasing", "nakainom", "drunk", "rambulan", "gulo", "suntukan", "sigawan",
        "kurahaw", "pigkurahaw", "alarms", "scandal", "disturbance", "paninirang-puri", "tsismis",
        "chismis", "alitan", "kasupganan", "panlalait", "paninira", "defamation", "libel", "slander",
        "intriga", "honor", "reputasyon", "dangog", "pinahiya", "palsipikado", "bareta", "fake news",
        "social media", "pekeng", "publication", "utterances", "trespass", "coercion", "panggigipit",
        "harassment", "sugal",
    ],
    "Others / General": [
        "citizen charter", "indigency", "clearance", "certificate", "residency", "cedula", "scholarship",
        "front desk", "inquiry", "jobseeker", "assistance", "ayuda", "schedule", "requirements", "opisina",
        "transaksyon", "padrino", "utang", "tseke", "pera", "kwarta", "cash", "hiniram", "binabayaran",
        "pondo", "promissory", "estafa", "swindling", "deceit", "theft", "tinakaw", "nakaw", "fencing",
        "mortgaged", "collection", "bounced", "fictitious", "false certificate", "insignia", "seduction",
        "lasciviousness", "unlawful arrest",
    ],
}


URGENT_SIGNALS = [
    "patalim", "baril", "saksak", "sunog", "kamatayan", "emergency", "peligro", "delikado",
    "rabies", "urgent", "attempted murder", "duel", "suntok", "sinikaran", "lugad", "dugo",
    "pananakit", "sugod", "dengue", "sundang", "tabak", "pumatay", "gadan", "gadanon", "kalayo",
    "imerhencia", "nalugadan", "aksidente", "hospital", "ospital", "critical", "agaw-buhay", "pulis",
]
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

HIGH_SIGNALS = [
    "away", "ribok", "perwisyo", "raot", "pundido", "barado", "utang", "kasupganan",
    "panlalait", "paninira", "tinakaw", "trespass", "alitan", "panggigipit", "pan-aabala", "banta",
    "mandaraya", "parapanloko", "magnanakaw", "parahabon", "maghabon", "sira", "gulo", "videoke",
    "nag-iingay", "ingay", "baho", "ma'ati", "laboy", "lapa", "pigsa", "kolog", "suka", "gatol",
    "namok", "mara'ot", "anggot", "maghibi", "hibi", "abu", "masakit", "dipisil", "takot", "matakot",
    "tsismis", "chismis", "sigawan", "panlilinlang",
]
POSITIVE_SIGNALS = [
    "salamat", "maayos", "maganda", "good", "approved", "pasasalamat", "kasunduan", "nagkasundo",
    "peaceful", "ayos na", "marhay", "maray", "magayon", "magayonon", "malanggayon", "mabalos",
    "bwenas", "ayus", "kaogmahan", "naayos", "tapos na", "solusyon",
]
NEUTRAL_SIGNALS = [
    "inquiry", "schedule", "certificate", "clarification", "beripikasyon", "sukat", "kahilingan",
    "pakiusap", "tanong", "paglilinaw", "proseso", "clearance", "residency", "cedula", "scholarship",
    "assistance", "indigency",
]


def strip_kp_boilerplate(text: str) -> str:
    """Drop KP Form letterhead / jurisdiction clauses that leak the word reklamo."""
    cleaned = text or ""
    cleaned = re.sub(
        r"I/WE,? hereby complain against.*?following manner:\s*",
        " ",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(
        r"An nag\s*dedepensa nag-iistar sa barangay na ini.*?(?:Ciudad kan Naga|City of Naga)\.?",
        " ",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(
        r"THEREFORE, I/WE pray.*",
        " ",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def determine_sector(for_title: str, complaint_narrative: str, parent_dir: str = "") -> str:
    """Generate a candidate sector label; this is not a gold annotation."""
    mapped_folder = FOLDER_TO_SECTOR.get(parent_dir, parent_dir)
    if mapped_folder in CLEAN_SECTOR_KEYWORDS:
        return mapped_folder

    text = f"{for_title} {complaint_narrative}".lower()
    clean_title = re.sub(r"[^a-zA-Z0-9\s]", "", for_title).strip().lower()
    for offense, sector in OFFENSE_SECTOR_MAP.items():
        clean_offense = re.sub(r"[^a-zA-Z0-9\s]", "", offense).strip().lower()
        if clean_title and (clean_offense in clean_title or clean_title in clean_offense):
            return sector

    scores = {sector: 0 for sector in CLEAN_SECTOR_KEYWORDS}
    for sector, keywords in CLEAN_SECTOR_KEYWORDS.items():
        for keyword in keywords:
            if re.search(r"\b" + re.escape(keyword) + r"\b", text):
                scores[sector] += 1
    best_sector = max(scores, key=scores.get)
    return best_sector if scores[best_sector] else "Others / General"


def infer_sentiment_and_priority(for_title: str, complaint_narrative: str) -> tuple[str, str]:
    """Generate candidate sentiment and priority labels; neither is verified ground truth."""
    text = strip_kp_boilerplate(f"{for_title} {complaint_narrative}").lower()
    if any(signal in text for signal in URGENT_SIGNALS):
        return "Negative", "Urgent"
    if any(signal in text for signal in HIGH_SIGNALS):
        return "Negative", "High"
    if any(signal in text for signal in POSITIVE_SIGNALS):
        return "Positive", "Low"
    if any(signal in text for signal in NEUTRAL_SIGNALS):
        return "Neutral", "Low"
    return "Negative", "Medium"


def preannotate_text(raw_text: str, for_title: str = "", parent_dir: str = "") -> dict[str, str]:
    """Return explicitly weak candidate labels for human review."""
    text = raw_text if isinstance(raw_text, str) else ""
    sector = determine_sector(for_title, text, parent_dir)
    sentiment, priority = infer_sentiment_and_priority(for_title, text)
    return {
        "weak_sector": sector,
        "weak_sentiment": sentiment,
        "weak_priority": priority,
    }


def parse_summons_pdf_file(args):
    """Extract one PDF and return its text plus weak candidate labels."""
    from pypdf import PdfReader

    idx, pdf_path_str = args
    try:
        reader = PdfReader(pdf_path_str)
        pages = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pages.append(page_text.strip())
        full_text = "\n".join(pages).strip()
        if len(full_text) < 20:
            return None

        case_match = re.search(r"Barangay Case No\.?\s*([^\n\r_]+)", full_text, re.IGNORECASE)
        case_no = case_match.group(1).strip() if case_match else "N/A"
        for_match = re.search(
            r"For:\s*(.*?)(?=\n\s*_{2,}|\n\s*COMPLAINT|\n\s*PRAYER|\Z)",
            full_text,
            re.DOTALL | re.IGNORECASE,
        )
        for_title = " ".join(for_match.group(1).split()) if for_match else "General Dispute"
        for_title = re.sub(r"_+", "", for_title).strip()
        complaint_match = re.search(
            r"COMPLAINT\s*\n\s*(?:I/WE[^\n]*\n)?(.*?)(?=THEREFORE|\Z)",
            full_text,
            re.DOTALL | re.IGNORECASE,
        )
        complaint = complaint_match.group(1).strip() if complaint_match else ""
        complaint = re.sub(r"_+", "", complaint).strip()
        narrative = re.split(
            r"\n\s*4\.\s*(?:Huli ta|Dahil|Huli pan|Sapagkat|An nag)",
            complaint,
            flags=re.IGNORECASE,
        )[0].strip() or complaint
        narrative = strip_kp_boilerplate(narrative)
        training_text = narrative or full_text
        pdf_path = Path(pdf_path_str)
        weak_labels = preannotate_text(training_text, for_title, pdf_path.parent.name.strip())

        return {
            "record_id": f"pdf:{idx}:{pdf_path.name}",
            "file_name": pdf_path.name,
            "parent_folder": pdf_path.parent.name.strip(),
            "case_no": case_no,
            "for_title": for_title,
            "complaint_narrative": narrative,
            "raw_text": training_text,
            **weak_labels,
        }
    except Exception:
        return None
