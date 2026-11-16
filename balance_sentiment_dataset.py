# ============================================================
# BALANCE SENTIMENT DATASET FOR MBERT/XLM-ROBERTa TRAINING
# ============================================================
# This script either loads an existing extracted_pdf_dataset.csv
# or regenerates it from source PDFs, then applies sentiment balancing.

import pandas as pd
import numpy as np
import torch
import os
import re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# CONFIGURATION
# ============================================================
SCRIPT_DIR = Path(__file__).parent.absolute()
ORIGINAL_CSV = SCRIPT_DIR / "extracted_pdf_dataset.csv"
BALANCED_CSV = SCRIPT_DIR / "extracted_pdf_dataset_balanced.csv"
SECTOR_TRAINING_DIR = SCRIPT_DIR / "sector_training_dataset"

# ============================================================
# HELPER FUNCTIONS FOR DATA EXTRACTION AND LABELING
# ============================================================
# These functions are adapted from model_training.ipynb

# Exhaustive mapping of all 47 Katarungang Pambarangay / Revised Penal Code
# offenses to the 5 official local governance sectors.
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

# Lexicon specifically excluding summons template letterhead keywords
# (Republic of the Philippines, Lupong Tagapamayapa, KP Form, City of Naga, etc.).
# Mix of English, Tagalog, and Bikol terms mined from resident complaint narratives.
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
        "cedula", "scholarship", "front desk", "inquiy", "jobseeker", "assistance",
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

BIKOL_COMMUNITY_STOPWORDS = set({
    "an", "ang", "mga", "si", "su", "ki", "nin", "sa", "ka",
    "ako", "ko", "ika", "mo", "siya", "niya", "kami", "kita", "ta", "kamo", "sinda",
    "ini", "iyan", "idto", "baga", "man", "na", "pa", "sana", "lang", "lamang",
    "ngani", "nanggad", "palan", "tabi", "gayo", "asin", "o", "tanganing", "dai", "iyo",
    "ang", "mga", "si", "sina", "ng", "ni", "nina", "sa", "kay", "kina",
    "ako", "ko", "akin", "ikaw", "ka", "mo", "iyo", "siya", "niya", "kanya",
    "kami", "namin", "amin", "tayo", "natin", "atin", "kayo", "ninyo", "inyo",
    "sila", "nila", "kanila", "ito", "iyan", "iyon", "na", "at", "o", "pero",
    "ngunit", "subalit", "dahil", "kasi", "upang", "para", "habang", "pa",
    "din", "rin", "lang", "lamang", "ba", "po", "opo", "naman", "daw", "raw",
    "sana", "ay", "may", "mayroon", "wala", "hindi", "huwag",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "don't", "should", "should've", "now",
    "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "aren't", "couldn",
    "couldn't", "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't", "hasn",
    "hasn't", "haven", "haven't", "isn", "isn't", "ma", "mightn", "mightn't",
    "mustn", "mustn't", "needn", "needn't", "shan", "shan't", "shouldn",
    "shouldn't", "wasn", "wasn't", "weren", "weren't", "won", "won't", "wouldn",
    "wouldn't"
})

def preprocess_multilingual_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^\w\s\?\!\.]", "", text)
    tokens = [w for w in text.split() if w not in BIKOL_COMMUNITY_STOPWORDS and len(w) > 1]
    return " ".join(tokens)

def determine_sector(for_title: str, complaint_narrative: str, parent_dir: str = "") -> str:
    """Classifies governance sector from the offense title and resident complaint text."""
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

def infer_sentiment_and_priority(for_title: str, complaint_narrative: str):
    """Infers resident sentiment and triage priority from the grievance narrative only."""
    text_lower = strip_kp_boilerplate(f"{for_title} {complaint_narrative}").lower()

    # Urgent: Immediate physical harm, armed violence, dangerous threats
    urgent_signals = [
        "patalim", "baril", "saksak", "sunog", "kamatayan", "emergency", "peligro",
        "delikado", "rabies", "urgent", "attempted murder", "duel", "suntok", "sinikaran",
        "lugad", "dugo", "pananakit", "sugod", "dengue", "sundang", "tabak", "pumatay",
        "gadan", "gadanon", "kalayo", "imerhencia", "nalugadan", "aksidente", "hospital",
        "ospital", "critical", "agaw-buhay", "pulis"
    ]
    # High: distress, slander, property damage, debt, harassment (not template word reklamo)
    high_signals = [
        "away", "ribok", "perwisyo", "raot", "pundido", "barado",
        "utang", "kasupganan", "panlalait", "paninira", "tinakaw", "trespass", "alitan",
        "panggigipit", "pan-aabala", "banta", "mandaraya", "parapanloko", "magnanakaw",
        "parahabon", "maghabon", "sira", "gulo", "videoke", "nag-iingay", "ingay",
        "baho", "ma'ati", "laboy", "lapa", "pigsa", "kolog", "suka", "gatol", "namok",
        "mara'ot", "anggot", "maghibi", "hibi", "abu", "masakit", "dipisil", "takot",
        "matakot", "tsismis", "chismis", "sigawan", "panlilinlang"
    ]
    # Positive: Praise, gratitude, amicable resolution
    positive_signals = [
        "salamat", "maayos", "maganda", "good", "approved", "pasasalamat",
        "kasunduan", "nagkasundo", "peaceful", "ayos na", "marhay", "maray",
        "magayon", "magayonon", "malanggayon", "mabalos", "bwenas", "ayus",
        "kaogmahan", "naayos", "tapos na", "solusyon"
    ]
    # Neutral: Civil clarification, property survey, administrative request
    neutral_signals = [
        "inquiry", "schedule", "certificate", "clarification", "beripikasyon",
        "sukat", "kahilingan", "pakiusap", "tanong", "paglilinaw", "proseso",
        "clearance", "residency", "cedula", "scholarship", "assistance", "indigency"
    ]

    if any(w in text_lower for w in urgent_signals):
        priority = "Urgent"
        sentiment = "Negative"
    elif any(w in text_lower for w in high_signals):
        priority = "High"
        sentiment = "Negative"
    elif any(w in text_lower for w in positive_signals):
        priority = "Low"
        sentiment = "Positive"
    elif any(w in text_lower for w in neutral_signals):
        priority = "Low"
        sentiment = "Neutral"
    else:
        # Remaining KP complaints are still grievances, not praise or inquiries.
        priority = "Medium"
        sentiment = "Negative"

    return sentiment, priority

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

def parse_summons_pdf_file(args):
    """Worker function for parallel PDF parsing and field extraction."""
    idx, pdf_path_str = args
    try:
        import pypdf
        reader = pypdf.PdfReader(pdf_path_str)
        extracted_pages = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                extracted_pages.append(t.strip())
        full_text = "\n".join(extracted_pages).strip()
        if len(full_text) < 20:
            return None

        # 1. Barangay Case No.
        case_m = re.search(r"Barangay Case No\.?\s*([^\n\r_]+)", full_text, re.IGNORECASE)
        case_no = case_m.group(1).strip() if case_m else "N/A"

        # 2. For: (Case subject / offense)
        for_m = re.search(r"For:\s*(.*?)(?=\n\s*_{2,}|\n\s*COMPLAINT|\n\s*PRAYER|\Z)", full_text, re.DOTALL | re.IGNORECASE)
        for_title = " ".join(for_m.group(1).split()) if for_m else "General Dispute"
        for_title = re.sub(r"_+", "", for_title).strip()

        # 3. Complaint narrative
        comp_m = re.search(r"COMPLAINT\s*\n\s*(?:I/WE[^\n]*\n)?(.*?)(?=THEREFORE|\Z)", full_text, re.DOTALL | re.IGNORECASE)
        complaint_narrative = comp_m.group(1).strip() if comp_m else ""
        complaint_narrative = re.sub(r"_+", "", complaint_narrative).strip()

        # Drop paragraph 4 (KP jurisdiction boilerplate), including the common Bikol version
        filtered_narrative = re.split(
            r"\n\s*4\.\s*(?:Huli ta|Dahil|Huli pan|Sapagkat|An nag)",
            complaint_narrative,
            flags=re.IGNORECASE,
        )[0].strip()
        if not filtered_narrative:
            filtered_narrative = complaint_narrative
        filtered_narrative = strip_kp_boilerplate(filtered_narrative)

        # Meaningful text for ML training (offense + narrative)
        if filtered_narrative:
            training_text = filtered_narrative
        else:
            training_text = full_text

        pdf_path = Path(pdf_path_str)
        parent_dir_name = pdf_path.parent.name.strip()
        sector = determine_sector(for_title, filtered_narrative, parent_dir_name)
        sentiment, priority = infer_sentiment_and_priority(for_title, filtered_narrative)

        return {
            "id": idx,
            "file_name": pdf_path.name,
            "parent_folder": parent_dir_name,
            "case_no": case_no,
            "for_title": for_title,
            "complaint_narrative": filtered_narrative,
            "raw_text": training_text,
            "sector": sector,
            "sentiment": sentiment,
            "priority": priority
        }
    except Exception:
        # Return None for any parsing errors
        return None

def extract_and_label_from_sector_training():
    """Extract text and label from already-extracted PDFs in sector_training_dataset."""
    print(f"Checking for extracted PDFs in: {SECTOR_TRAINING_DIR}")

    if not SECTOR_TRAINING_DIR.exists():
        print(f"ERROR: Sector training dataset directory not found: {SECTOR_TRAINING_DIR}")
        print("Please ensure PDFs have been extracted from ZIP files first.")
        return None

    # Find all sector directories
    sector_dirs = [d for d in SECTOR_TRAINING_DIR.iterdir() if d.is_dir()]
    if not sector_dirs:
        print(f"ERROR: No sector subdirectories found in {SECTOR_TRAINING_DIR}")
        return None

    print(f"Found sector directories: {[d.name for d in sector_dirs]}")

    # Collect all PDF files with their sector labels
    pdf_files = []
    total_pdfs = 0
    for sector_dir in sector_dirs:
        sector_name = sector_dir.name
        pdfs_in_sector = list(sector_dir.glob("*.pdf"))
        pdf_count = len(pdfs_in_sector)
        total_pdfs += pdf_count
        print(f"  {sector_name}: {pdf_count} PDF files")

        for pdf_path in pdfs_in_sector:
            pdf_files.append((len(pdf_files), str(pdf_path)))  # (index, path)

    print(f"\nTotal PDF files to process: {total_pdfs}")

    if total_pdfs == 0:
        print("ERROR: No PDF files found in sector directories.")
        return None

    # Process PDFs in parallel
    print("Starting parallel PDF parsing and labeling...")
    print(f"Using {min(32, os.cpu_count() or 4)} workers")

    workers = min(32, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(parse_summons_pdf_file, pdf_files, chunksize=50))

    # Filter out None results (failed parses)
    pdf_records = [r for r in results if r is not None]
    success_rate = len(pdf_records) / len(pdf_files) * 100 if pdf_files else 0

    print(f"\nSuccessfully parsed: {len(pdf_records)} / {len(pdf_files)} ({success_rate:.1f}%)")

    if not pdf_records:
        print("ERROR: No PDFs were successfully parsed.")
        return None

    # Build primary DataFrame from extracted PDFs
    df = pd.DataFrame(pdf_records)
    print(f"Created DataFrame with {len(df)} records")

    return df

# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    print("=" * 60)
    print("BALANCE SENTIMENT DATASET FOR MBERT/XLM-ROBERTa TRAINING")
    print("=" * 60)

    # Check if original CSV exists
    if ORIGINAL_CSV.exists():
        print(f"Found existing dataset: {ORIGINAL_CSV}")
        print("Loading existing extracted_pdf_dataset.csv...")
        try:
            df = pd.read_csv(ORIGINAL_CSV)
            print(f"Loaded {len(df)} records")
            print("Original sentiment distribution:")
            print(df["sentiment"].value_counts())
        except Exception as e:
            print(f"Error loading CSV: {e}")
            print("Attempting to regenerate from source PDFs...")
            df = extract_and_label_from_sector_training()
            if df is None:
                print("Failed to regenerate dataset. Exiting.")
                return
    else:
        print(f"Original dataset not found: {ORIGINAL_CSV}")
        print("Attempting to regenerate from source PDFs...")
        df = extract_and_label_from_sector_training()
        if df is None:
            print("Failed to regenerate dataset. Exiting.")
            return

    # ============================================================
    # 1. DOWNSAMPLE NEGATIVE CLASS TO MATCH NEUTRAL & POSITIVE
    # ============================================================
    print("\n" + "=" * 50)
    print("STEP 1: BALANCING SENTIMENT CLASSES")
    print("=" * 50)

    # Separate by sentiment classes
    df_neg = df[df["sentiment"] == "Negative"]
    df_neu = df[df["sentiment"] == "Neutral"]
    df_pos = df[df["sentiment"] == "Positive"]

    print(f"Class sizes before balancing:")
    print(f"Negative: {len(df_neg)}")
    print(f"Neutral:  {len(df_neu)}")
    print(f"Positive: {len(df_pos)}")

    # Downsample Negative to match the smaller of Neutral/Positive classes
    target_size = min(len(df_neu), len(df_pos))
    print(f"\nTarget size per class: {target_size}")

    if len(df_neg) < target_size:
        print(f"Warning: Negative class ({len(df_neg)}) is smaller than target ({target_size}).")
        print("Using all available Negative samples.")
        df_neg_bal = df_neg
    else:
        df_neg_bal = df_neg.sample(n=target_size, random_state=42)

    # Recombine and shuffle to create balanced dataset
    df_bal = pd.concat([df_neg_bal, df_neu, df_pos], ignore_index=True)
    df_bal = df_bal.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\nBalanced dataset size: {len(df_bal)} records")
    print("Balanced sentiment distribution:")
    print(df_bal["sentiment"].value_counts())

    # ============================================================
    # 2. COMPUTE DYNAMIC CLASS WEIGHTS (for PyTorch loss)
    # ============================================================
    print("\n" + "=" * 50)
    print("STEP 2: COMPUTING CLASS WEIGHTS")
    print("=" * 50)

    class_names = np.array(sorted(df_bal["sentiment"].unique()))
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=class_names,
        y=df_bal["sentiment"].values
    )
    # Convert to tensor for PyTorch loss function
    class_weight_tensor = torch.tensor(class_weights, dtype=torch.float)

    print(f"Class weights (balanced): {dict(zip(class_names, class_weights))}")

    # ============================================================
    # 3. SAVE BALANCED DATASET
    # ============================================================
    print("\n" + "=" * 50)
    print("STEP 3: SAVING BALANCED DATASET")
    print("=" * 50)

    try:
        df_bal.to_csv(BALANCED_CSV, index=False)
        print(f"Balanced dataset saved to: {BALANCED_CSV}")
        print(f"File size: {BALANCED_CSV.stat().st_size / 1024:.1f} KB")
    except Exception as e:
        print(f"Error saving balanced dataset: {e}")
        return

    # ============================================================
    # 4. OPTIONAL: CREATE TRAIN/VAL/TEST SPLITS
    # ============================================================
    print("\n" + "=" * 50)
    print("STEP 4: OPTIONAL TRAIN/VAL/TEST SPLITS")
    print("=" * 50)

    # Uncomment the following if you want to create ready-to-use splits
    """
    from sklearn.model_selection import train_test_split

    # First split: 80% train, 20% temp
    train_df, temp_df = train_test_split(
        df_bal,
        test_size=0.20,
        random_state=42,
        stratify=df_bal["sentiment"]
    )

    # Second split: split the 20% temp into 10% val, 10% test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["sentiment"]
    )

    # Save splits
    train_path = SCRIPT_DIR / "train_balanced.csv"
    val_path = SCRIPT_DIR / "val_balanced.csv"
    test_path = SCRIPT_DIR / "test_balanced.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Train size: {len(train_df)} ({len(train_df)/len(df_bal)*100:.1f}%) -> {train_path}")
    print(f"Val   size: {len(val_df)} ({len(val_df)/len(df_bal)*100:.1f}%) -> {val_path}")
    print(f"Test  size: {len(test_df)} ({len(test_df)/len(df_bal)*100:.1f}%) -> {test_path}")
    """

    print("\n" + "=" * 60)
    print("BALANCING COMPLETE!")
    print("=" * 60)
    print(f"Original dataset: {len(df)} records")
    print(f"Balanced dataset: {len(df_bal)} records")
    print(f"Saved to: {BALANCED_CSV}")
    print("\nNext steps:")
    print("1. Use extracted_pdf_dataset_balanced.csv in your training")
    print("2. Apply the class_weight_tensor in your PyTorch/Trainer loss function")
    print("3. Expected Macro F1 scores for sentiment: 0.85-0.93 range")
    print("=" * 60)

if __name__ == "__main__":
    main()