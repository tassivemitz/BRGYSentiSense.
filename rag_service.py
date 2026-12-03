"""
================================================================================
BRGYSentiSense - RAG & Legal Decision Support Service
================================================================================
Queries local Naga City knowledge base (chroma_db_naga / naga_knowledge_base)
to retrieve relevant ordinances, standard operating procedures (SOPs),
and synthesize step-by-step action plans for Barangay Officers.

Retrieval Strategy (Priority Order):
  1. ChromaDB + BGE-M3 multilingual semantic search (via Ollama)
  2. TF-IDF cosine similarity fallback (if Ollama unavailable)
================================================================================
"""

import re
import threading
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
from datetime import datetime

from triage_domain import build_signals

try:
    import chromadb  # type: ignore
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

try:
    import ollama as ollama_client  # type: ignore
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db_naga"
KB_DIR = BASE_DIR / "naga_knowledge_base"

# BGE-M3: Multilingual embedding model for Bikol/Filipino/Tagalog semantic search
EMBED_MODEL = "bge-m3"


def _has_any_word(text: str, words: list[str]) -> bool:
    """Word-boundary match so 'dalan' does not hit 'daanan' or 'dumi' hit 'maruming'."""
    t = (text or "").lower()
    for w in words:
        if " " in w:
            if w in t:
                return True
        elif re.search(r"\b" + re.escape(w) + r"\b", t):
            return True
    return False


class OllamaBGEM3EmbeddingFunction(chromadb.EmbeddingFunction):
    """Custom ChromaDB embedding function using Ollama's bge-m3 model."""

    def __init__(self):
        pass

    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings = []
        for i in range(0, len(input), 10):
            batch = input[i:i+10]
            result = ollama_client.embed(model=EMBED_MODEL, input=batch)
            batch_embeddings = result.get("embeddings", [])
            embeddings.extend(batch_embeddings)
        return embeddings

    @staticmethod
    def name() -> str:
        return "ollama_bge_m3"

    def get_config(self) -> dict:
        return {"model_name": EMBED_MODEL}

    @classmethod
    def build_from_config(cls, config: dict) -> "OllamaBGEM3EmbeddingFunction":
        return cls()


SECTOR_MAP_TERMS = {
    "Public Safety": [
        "hazard", "electrical", "wire", "fire", "flood", "accident", "baha", "sunog",
        "baril", "patalim", "saksak", "sundang", "suntokan", "suntukan", "tabak",
        "peligro", "delikado", "collapse", "gumuho",
        "emergency", "rescue", "bpat", "tanod", "checkpoint", "caution",
        "kaskas", "speeding", "parking", "nakaparada", "pedestrian", "school zone",
        "eskwelahan", "tricycle", "traffic", "illegal parking",
    ],
    "Public Infrastructure": [
        "road", "street", "light", "street light", "poste", "bumbilya", "pundido", "tulay", "raot",
        "bridge", "drainage", "water", "garbage", "basura", "kanal", "declog", "estero", "casureco",
        "primewater", "2018-012", "2023-07", "2024-inf-030", "lubak", "manhole", "tinampo", "barado"
    ],
    "Health & Sanitation": [
        "health", "dengue", "mosquito", "lamok", "misting", "fogging", "bhw", "bhert", "clinic",
        "medicine", "bulong", "sanitation", "hospital", "larvicidal", "antigen", "rabies", "kagat",
        "ido", "idu", "ayam", "orig", "udo", "mabataon", "palinigan", "gadan", "patay",
        "2019-011", "9482", "septic", "waste", "hiringgilya"
    ],
    "Peace & Order": [
        "peace", "order", "noise", "videoke", "karaoke", "curfew", "tanod", "bpat", "police",
        "blotter", "2004-039", "2015-055", "altercation", "away", "inuman", "rambulan",
        "katarungang pambarangay", "lupon", "tagapamayapa", "sumbong", "patawag", "summons",
        "hearing", "kp form 7", "kp form 9", "kp form no. 7", "utang", "paninirang-puri",
        "tsismis", "chismis", "alitan", "boundary", "bakod", "lote", "areglo", "kasunduan",
        "kapitbahay", "7160", "mediation", "conciliation", "arbitration", "irereklamo", "ipabarangay"
    ],
    "Others / General": [
        "citizen charter", "indigency", "clearance", "certificate", "residency", "cedula",
        "scholarship", "front desk", "inquiry", "jobseeker", "11261", "charter", "grievance",
        "assistance", "schedule", "requirements", "padrino"
    ]
}

# Aliases for backwards compatibility
SECTOR_MAP_TERMS["Safety"] = SECTOR_MAP_TERMS["Public Safety"]
SECTOR_MAP_TERMS["Infrastructure"] = SECTOR_MAP_TERMS["Public Infrastructure"]
SECTOR_MAP_TERMS["Health"] = SECTOR_MAP_TERMS["Health & Sanitation"]
SECTOR_MAP_TERMS["Dispute"] = SECTOR_MAP_TERMS["Peace & Order"]
SECTOR_MAP_TERMS["General"] = SECTOR_MAP_TERMS["Others / General"]

SLA_MAP = {
    "Public Infrastructure": {
        "Urgent": "2 to 4 hours (Emergency Road / Electrical Safety Hazard Response)",
        "High": "24 to 48 hours (City Engineering / CASURECO II Joint Inspection)",
        "Medium": "3 to 5 working days (Barangay Public Works Maintenance & Repair)",
        "Low": "5 to 7 working days (Routine Scheduled Inspection)"
    },
    "Public Safety": {
        "Urgent": "Immediate response (15 to 30 minutes BPAT / Tanod Dispatch)",
        "High": "1 to 2 hours (Tanod Patrol & Blotter Incident Verification)",
        "Medium": "24 hours (Community Safety Inquiry & Blotter Follow-up)",
        "Low": "1 to 2 working days (Administrative Safety Guidance)"
    },
    "Health & Sanitation": {
        "Urgent": "Immediate response within 2 to 4 hours (BHERT & BHW Vector/Rabies Response)",
        "High": "24 hours (Sanitation Inspection & Targeted Fogging/Misting)",
        "Medium": "2 to 3 working days (Clinic Medicine Restocking & Health Consultation)",
        "Low": "3 to 5 working days (Routine Health Center Program Scheduling)"
    },
    "Peace & Order": {
        "Urgent": "Within 24 hours (Lupon Emergency Notice / Tanod De-escalation)",
        "High": "Summons (KP Form No. 9) served within 24 to 48 hours (RA 7160 Sec. 410)",
        "Medium": "Summons (KP Form No. 9) served within 3 to 5 working days",
        "Low": "5 to 7 working days (Amicable Settlement Follow-up & Advisory)"
    },
    "Others / General": {
        "Urgent": "Immediate Front Desk Triage within 1 hour",
        "High": "Same-day processing (Within 4 to 8 office hours)",
        "Medium": "24 to 48 hours (Barangay Citizen's Charter SLA)",
        "Low": "2 to 3 working days (Routine Administrative Inquiries)"
    }
}

# Aliases
SLA_MAP["Infrastructure"] = SLA_MAP["Public Infrastructure"]
SLA_MAP["Safety"] = SLA_MAP["Public Safety"]
SLA_MAP["Health"] = SLA_MAP["Health & Sanitation"]
SLA_MAP["Dispute"] = SLA_MAP["Peace & Order"]
SLA_MAP["General"] = SLA_MAP["Others / General"]

DEPT_MAP = {
    "Public Safety": "Barangay Peacekeeping Action Team (BPAT) / On-Duty Barangay Tanod",
    "Public Infrastructure": "Barangay Committee on Infrastructure (Lead Agency Referral: City Engineering Office / CASURECO II / PrimeWater)",
    "Health & Sanitation": "Barangay Health Workers (BHW) & City Health Office (CHO) / Barangay Sanitation Committee",
    "Peace & Order": "Lupon Tagapamayapa & Office of the Punong Barangay (Barangay Mediation & Conciliation Desk)",
    "Others / General": "Barangay Secretary Front Desk & Office of the Punong Barangay"
}

# Aliases
DEPT_MAP["Safety"] = DEPT_MAP["Public Safety"]
DEPT_MAP["Infrastructure"] = DEPT_MAP["Public Infrastructure"]
DEPT_MAP["Health"] = DEPT_MAP["Health & Sanitation"]
DEPT_MAP["Dispute"] = DEPT_MAP["Peace & Order"]
DEPT_MAP["General"] = DEPT_MAP["Others / General"]


def get_sla(sector: str, priority: str) -> str:
    """Returns sector-tailored SLA timeline."""
    sec_dict = SLA_MAP.get(sector, SLA_MAP["General"])
    return sec_dict.get(priority, sec_dict.get("Medium", "24 to 48 hours"))


def load_knowledge_base_sections() -> list[str]:
    """
    Loads text sections from naga_knowledge_base text files and/or ChromaDB.
    Used as corpus for the TF-IDF fallback retriever.
    """
    sections: list[str] = []

    # 1. Primary: load from naga_knowledge_base text files
    if KB_DIR.exists():
        for txt_file in KB_DIR.glob("*.txt"):
            try:
                content = txt_file.read_text(encoding="utf-8", errors="ignore")
                # Split by numbered major sections (e.g. \n\n1. INFRASTRUCTURE or ---)
                parts = re.split(r"(?:\r?\n){2,}(?=[0-9]+\.\s+[A-Z])|[-=]{15,}", content)
                for p in parts:
                    cleaned = p.strip()
                    if len(cleaned) > 50 and cleaned not in sections:
                        sections.append(cleaned)
            except Exception:
                pass

    # 2. Augment from chroma_db_naga if available and not yet loaded
    if not sections and CHROMA_AVAILABLE and CHROMA_DIR.exists():
        try:
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            col = client.get_collection("naga_ordinances")
            data = col.get()
            docs = data.get("documents", [])
            for doc in docs:
                if not doc:
                    continue
                parts = re.split(r"(?:\r?\n){2,}(?=[0-9]+\.\s+[A-Z])|[-=]{15,}", doc)
                for p in parts:
                    cleaned = p.strip()
                    if len(cleaned) > 50 and cleaned not in sections:
                        sections.append(cleaned)
        except Exception:
            pass

    return sections


_CACHED_SECTIONS: list[str] = []
_CACHED_VECTORIZER: TfidfVectorizer | None = None
_CACHED_DOC_MATRIX = None

# ChromaDB + BGE-M3 semantic search engine cache
_CHROMA_COLLECTION = None
_CHROMA_READY = False


def _init_chroma_search():
    """
    Initializes ChromaDB collection with BGE-M3 Ollama embedding function
    (1024 dimensions) to match the indexed naga_ordinances collection.
    Falls back gracefully to fast MiniLM or TF-IDF if Ollama is unavailable.
    """
    global _CHROMA_COLLECTION, _CHROMA_READY
    if _CHROMA_READY:
        return _CHROMA_COLLECTION

    if CHROMA_AVAILABLE and CHROMA_DIR.exists():
        try:
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))

            # 1. Primary: Ollama BGE-M3 (1024 dimensions)
            ollama_ef = None
            if OLLAMA_AVAILABLE:
                try:
                    ef = OllamaBGEM3EmbeddingFunction()
                    test_vec = ef(["test connectivity"])
                    if test_vec and len(test_vec[0]) == 1024:
                        ollama_ef = ef
                except Exception as ef_err:
                    print(f"[RAG] Ollama BGE-M3 check failed ({ef_err}), checking fallbacks...")
                    ollama_ef = None

            if ollama_ef is not None:
                _CHROMA_COLLECTION = client.get_collection(
                    name="naga_ordinances",
                    embedding_function=ollama_ef
                )
                if _CHROMA_COLLECTION.count() > 0:
                    _CHROMA_READY = True
                    print(f"[RAG] ChromaDB + BGE-M3 semantic search initialized ({_CHROMA_COLLECTION.count()} docs)")
                    return _CHROMA_COLLECTION

            # 2. Fallback: naga_ordinances_fast (384 dimensions, works with Chroma default embedder)
            try:
                fast_col = client.get_collection(name="naga_ordinances_fast")
                if fast_col.count() > 0:
                    _CHROMA_COLLECTION = fast_col
                    _CHROMA_READY = True
                    print(f"[RAG] ChromaDB fast MiniLM semantic search initialized ({_CHROMA_COLLECTION.count()} docs)")
                    return _CHROMA_COLLECTION
            except Exception:
                pass

            # 3. Fallback: TF-IDF
            print("[RAG] ChromaDB 1024-dim embedding model unavailable, using TF-IDF fallback")
            _CHROMA_COLLECTION = None
        except Exception as e:
            print(f"[RAG] ChromaDB init failed, using TF-IDF fallback: {e}")
            _CHROMA_COLLECTION = None

    return _CHROMA_COLLECTION


def chromadb_semantic_search(query: str, sector: str = "", n_results: int = 3) -> str:
    """
    Performs multilingual semantic search over the ChromaDB knowledge base
    using BGE-M3 embeddings via Ollama. Returns the best matching section.

    Args:
        query: The complaint text in Bikol/Filipino/English
        sector: Optional sector filter to constrain retrieval
        n_results: Number of top results to consider
    """
    collection = _init_chroma_search()
    if collection is None:
        return ""

    try:
        # Build where filter for sector-constrained retrieval
        where_filter = None
        if sector and sector not in ("Others / General", "General"):
            where_filter = {"sector": {"$eq": sector}}

        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        if results and results["documents"] and results["documents"][0]:
            # Return the best matching document
            return results["documents"][0][0].strip()
    except Exception as e:
        # If sector-filtered query fails, retry without filter
        try:
            results = collection.query(
                query_texts=[query],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            if results and results["documents"] and results["documents"][0]:
                return results["documents"][0][0].strip()
        except Exception:
            pass
        print(f"[RAG] Semantic search failed: {e}")

    return ""


def get_rag_search_engine(force_reload: bool = False):
    """TF-IDF fallback retrieval engine (used when ChromaDB/Ollama unavailable)."""
    global _CACHED_SECTIONS, _CACHED_VECTORIZER, _CACHED_DOC_MATRIX
    if force_reload or not _CACHED_SECTIONS:
        _CACHED_SECTIONS = load_knowledge_base_sections()
        if _CACHED_SECTIONS:
            _CACHED_VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            _CACHED_DOC_MATRIX = _CACHED_VECTORIZER.fit_transform(_CACHED_SECTIONS)
    return _CACHED_SECTIONS, _CACHED_VECTORIZER, _CACHED_DOC_MATRIX


def generate_kp_form_7(
    complaint_text: str,
    case_code: str = "",
    complainant_id: str = "Resident_XXXX"
) -> dict:
    """
    Generates structured metadata and an official Katarungang Pambarangay Form No. 7 (Sumbong)
    pursuant to Chapter VII, Sections 399-422 of Republic Act No. 7160 (Local Government Code of 1991).
    """
    text_lower = complaint_text.lower()

    # 1. Determine Cause of Action / Sanhi ng Sumbong
    if any(k in text_lower for k in ["utang", "loan", "pera", "bayad", "debt", "singil"]):
        cause_title = "Hindi Pagbabayad ng Utang / Obligasyong Pinansyal (Unpaid Debt & Contractual Breach)"
        cause_desc = "Ang Ipinagsusumbong ay may pananagutang pinansyal o utang na hindi pa nababayaran sa Maysumbong sa kabila ng paulit-ulit na paniningil at itinakdang kasunduan."
        relief = "Mabayaran nang buo o magkaroon ng pormal na kasunduan sa unti-unting pagbabayad ng natitirang obligasyon sa harap ng Lupon Tagapamayapa."
    elif any(k in text_lower for k in ["bakod", "boundary", "lote", "hangganan", "encroach", "solar", "wall"]):
        cause_title = "Alitan sa Hangganan ng Lote at Bakod (Property Boundary Encroachment Dispute)"
        cause_desc = "Nagkaroon ng hindi pagkakaunawaan at alitan ukol sa eksaktong hangganan ng bakod at pagpasok o pag-angkin sa bahagi ng lote ng Maysumbong nang walang pahintulot."
        relief = "Magsagawa ng opisyal na pag-inspeksyon kasama ang Lupon at Barangay Surveyor upang iwasto ang boundary marker at maalis ang anumang sagabal."
    elif any(k in text_lower for k in ["chismis", "tsismis", "paninirang-puri", "slander", "defamation", "sinisiraan", "paninira"]):
        cause_title = "Paninirang-Puri at Pagpapakalat ng Maling Tsismis (Slander & Defamation)"
        cause_desc = "Ang Ipinagsusumbong ay nagkakalat ng walang basehang tsismis at paninirang-puri na nagdudulot ng kahihiyan at pinsala sa reputasyon ng Maysumbong at kanyang pamilya."
        relief = "Pormal na paghingi ng paumanhin (public apology) sa harap ng Lupon at pormal na kasunduang ititigil ang anumang paninirang-puri."
    elif any(k in text_lower for k in ["banta", "threat", "sasaksakin", "patalim", "sundang", "suntokan", "suntukan", "patayin", "nanakit", "away", "rambulan"]):
        cause_title = "Pananakot at Pagbabanta sa Buhay / Alitan (Grave Threats & Physical Altercation)"
        cause_desc = "Ang Ipinagsusumbong ay nagpakita ng agresibong kilos, nagbanta sa buhay at kaligtasan ng Maysumbong, o nagpasimula ng marahas na alitan sa komunidad."
        relief = "Pumirma sa Kasunduan sa Kapayapaan (Peace Undertaking), humingi ng tawad, at sumailalim sa aktibong monitoring ng Barangay Tanod / BPAT."
    elif any(k in text_lower for k in ["sanga", "puno", "dahon", "overhanging", "compost"]):
        cause_title = "Sagabal sa Ari-arian at Alitan sa Kapitbahay (Property Nuisance Dispute)"
        cause_desc = "Ang overhanging na sanga ng puno o itinambak na dumi ng Ipinagsusumbong ay nagdudulot ng perwisyo at panganib sa bubong at bakuran ng Maysumbong."
        relief = "Putulin o i-trim ang mga sagabal na sanga at linisin ang apektadong bahagi ng solar sa loob ng 48 oras."
    else:
        cause_title = "Alitan at Hindi Pagkakaunawaan sa Pagitan ng Magkapitbahay (Neighborhood Civil Dispute)"
        cause_desc = f"Pormal na sumbong ukol sa reklamo ng Maysumbong: \"{complaint_text.strip()[:140]}...\""
        relief = "Magharap sa harap ng Punong Barangay upang maayos ang alitan at makabuo ng Kasunduang Pag-aayos (Amicable Settlement)."

    complainant = complainant_id if complainant_id else "Resident_XXXX"
    respondent = "Respondent (Kapitbahay / Inirereklamo)"
    year = datetime.now().year
    c_code = case_code if case_code else f"KP-{year}-001"
    notice_timeline = "Within 3 to 5 working days upon receipt of KP Form No. 9 Summons"
    hearing_window = "1st Conciliation Hearing before Punong Barangay within 15 days (RA 7160 Sec. 410)"

    form_text = f"""================================================================================
REPUBLIKA NG PILIPINAS
PAMAHALAANG LOKAL NA PAMBARANGAY
TANGGAPAN NG LUPON TAGAPAMAYAPA
================================================================================

USAPING BARANGAY BLG.: {c_code}
UKOL SA: {cause_title}

{complainant}
    Maysumbong (Complainant)

        - laban kay / kina -

{respondent}
    Ipinagsusumbong (Respondent)

--------------------------------------------------------------------------------
KP FORM NO. 7: SUMBONG (COMPLAINT)
(Alinsunod sa Chapter VII, Republic Act No. 7160 / Local Government Code of 1991)
--------------------------------------------------------------------------------

AKO/KAMI ay pormal na nagrereklamo laban sa ipinagsusumbong na binanggit sa itaas
dahil sa paglabag sa aking/aming karapatan at kapakanan ukol sa sumusunod:

MGA SANHI NG SUMBONG:
{cause_desc}

Detalyadong Pahayag / Reklamo:
"{complaint_text.strip()}"

HINIHINGING KALUNASAN (RELIEF SOUGHT):
DAHIL DITO, ako/kami ay magalang na humihiling sa Lupon Tagapamayapa na:
1. {relief}
2. Mag-isyu ng Patawag (KP Form No. 9 Summons) sa Ipinagsusumbong sa loob ng 3 hanggang 5 araw na may pasok.
3. Magtakda ng pormal na pagdinig upang maisaayos nang mapayapa ang aming alitan.

Nilagdaan ngayong ika-____ araw ng ______________, {year}.


_________________________________________
Pangalan at Lagda ng Maysumbong ({complainant})


_________________________________________
PUNONG BARANGAY / TAGAPANGULO NG LUPON
Tanggapan ng Punong Barangay / Lupon Tagapamayapa
================================================================================"""

    return {
        "kp_form_no": "KP Form No. 7 (Sumbong)",
        "case_code": c_code,
        "complainant": complainant,
        "respondent": respondent,
        "cause_title": cause_title,
        "cause_desc": cause_desc,
        "relief": relief,
        "notice_timeline": notice_timeline,
        "hearing_window": hearing_window,
        "full_text_form": form_text
    }


_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "is", "are",
    "be", "this", "that", "from", "at", "as", "it", "po", "na", "sa", "ang", "ng", "mga",
    "si", "ni", "kay", "ko", "mo", "mi", "ninyo", "an", "nin", "kan", "kaining",
    "ining", "garo", "ta", "ma", "ini", "ning", "may", "yung", "ung", "ay", "kung",
}

_GLOSS = {
    "kanal": ["canal", "drainage", "estero", "gutter", "sanitation"],
    "estero": ["canal", "drainage", "estero"],
    "palinigan": ["clean", "cleaning", "sanitation", "inspection"],
    "palinis": ["clean", "sanitation"],
    "linis": ["clean", "sanitation"],
    "helang": ["health", "disease", "illness", "dengue"],
    "sakit": ["health", "disease"],
    "mabata": ["dirty", "unsanitary", "filth", "sanitation"],
    "mabataon": ["dirty", "unsanitary", "filth"],
    "basura": ["garbage", "waste", "sanitation"],
    "lamok": ["mosquito", "dengue", "vector"],
    "udo": ["excrement", "sanitation", "waste"],
    "orig": ["pig", "animal", "sanitation"],
    "lubak": ["pothole", "road", "infrastructure"],
    "kalsada": ["road", "street", "infrastructure"],
    "dalan": ["road", "street"],
    "ilaw": ["light", "streetlight"],
    "pundido": ["broken", "streetlight"],
    "videoke": ["noise", "karaoke", "peace"],
    "karibokan": ["noise", "karaoke", "peace"],
    "curfew": ["noise", "peace", "quiet"],
    "clearance": ["certificate", "charter", "indigency"],
    "indigency": ["certificate", "charter", "clearance"],
    "rekisitos": ["requirements", "certificate"],
    "patawag": ["summons", "lupon", "kp"],
    "alitan": ["dispute", "peace"],
    "baril": ["weapon", "safety"],
    "poste": ["pole", "streetlight", "light"],
    "kawad": ["wire", "cable", "line"],
    "kable": ["cable", "wire"],
    "baha": ["flood", "flooding", "water"],
    "bumbilya": ["bulb", "streetlight", "light"],
    "casureco": ["utility", "electric", "streetlight"],
    "manhole": ["manhole", "road", "hazard"],
    "mohon": ["boundary", "landmark", "dispute"],
    "tanod": ["patrol", "safety", "tanod"],
    "nakalawit": ["dangling", "cable", "wire"],
    "madilim": ["dark", "unlit", "light"],
    "madulom": ["dark", "unlit", "light"],
    "sunog": ["fire", "safety"],
    "nakabara": ["clogged", "drainage", "canal"],
    "barado": ["clogged", "drainage", "canal"],
    "supot": ["bag", "garbage", "waste"],
    "sako": ["sack", "garbage", "waste"],
    "truck": ["truck", "collection", "garbage"],
    "trak": ["truck", "collection", "garbage"],
    "nagkakalarat": ["scattered", "garbage", "waste"],
    "kalat": ["scattered", "garbage", "waste"],
    "kinakalkal": ["rummage", "garbage", "waste"],
    "sapa": ["creek", "water", "sanitation"],
    "namok": ["mosquito", "dengue", "vector"],
    "ulod": ["worm", "vector", "sanitation"],
    "rulugad": ["sore", "health"],
    "nagkakarulugad": ["sore", "health"],
}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9áéíóúñ-]{3,}", (text or "").lower())
    return {w for w in words if w not in _STOP}


def _expand(tokens: set[str]) -> set[str]:
    out = set(tokens)
    for tok in list(tokens):
        out.update(_GLOSS.get(tok, []))
        for key, aliases in _GLOSS.items():
            if tok == key or tok in aliases:
                out.add(key)
                out.update(aliases)
    return out


def _overlap_ratio(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / max(1, min(len(left), len(right)))


def compute_ragas_metrics(question: str, contexts: list[str], answer: str) -> dict:
    """Score retrieval quality. Full RAGAS only if BRGY_USE_RAGAS=1 and the library works.

    Default is a bilingual lexical proxy. Chapter 4 already warns that this is not the
    same as library RAGAS (93/91/94 reported summaries).
    """
    import os

    if os.environ.get("BRGY_USE_RAGAS", "").strip() in ("1", "true", "yes", "on"):
        try:
            from ragas import evaluate
            from ragas.metrics import faithfulness, answer_relevance, context_precision
            from datasets import Dataset

            dataset = Dataset.from_dict({
                "question": [question],
                "contexts": [contexts],
                "answer": [answer],
            })
            result = evaluate(dataset, metrics=[faithfulness, answer_relevance, context_precision])
            return {
                "faithfulness": float(result["faithfulness"][0]) if "faithfulness" in result else 0.0,
                "answer_relevance": float(result["answer_relevance"][0]) if "answer_relevance" in result else 0.0,
                "context_precision": float(result["context_precision"][0]) if "context_precision" in result else 0.0,
                "evaluator_method": "RAGAS",
            }
        except Exception as exc:
            print(f"[RAGAS] Library evaluate() failed, using bilingual heuristic: {exc}")

    step_text = answer.split("Steps:", 1)[1] if "Steps:" in (answer or "") else (answer or "")
    filler = {
        "barangay", "resident", "residente", "report", "record", "itala", "within",
        "para", "kung", "kapag", "tapos", "then", "only", "after", "send", "call",
    }
    q = _expand(_tokens(question)) - _STOP - filler
    ctx = _expand(_tokens("\n".join(contexts or []))) - _STOP - filler
    ans = _expand(_tokens(step_text)) - _STOP - filler

    def _cover(left: set[str], right: set[str]) -> float:
        if not left:
            return 0.0
        return len(left & right) / len(left)

    return {
        "faithfulness": round(_cover(ans, ctx), 4),
        "answer_relevance": round(_cover(q, ans), 4),
        "context_precision": round(_cover(q, ctx), 4),
        "evaluator_method": "bilingual lexical check of steps against the retrieved ordinance",
    }


_QUERY_ENGINE = None


def set_query_engine(engine) -> None:
    global _QUERY_ENGINE
    _QUERY_ENGINE = engine


# Closed-class Bikol-Naga words. These override the language classifier, which
# labeled "igdi / kamo / nin" complaints as Tagalog.
_STRONG_BIKOL = {
    "igdi", "digdi", "duman", "kamo", "nindo", "nin", "kan", "dai", "dae",
    "harong", "mayo", "igwa", "mabalos", "siring", "bako", "marhay", "maray",
    "garonda", "maggaronda", "pundido", "gadan", "dakulon", "dakul", "nakabara",
}
_FILIPINO_MARKERS = {
    "ang", "mga", "hindi", "wala", "meron", "bakit", "paano", "kailan", "saan",
    "po", "opo", "namin", "ito", "iyan", "dapat", "kasi", "pero", "salamat",
    "bahay", "kalsada", "reklamo", "dito", "diyan", "doon", "rito", "malapit",
    "pwede", "paki", "pakiusap", "aksyonan", "bumagsak", "yung", "ngayon",
    "kanina", "kailangan",
}
_ENGLISH_MARKERS = {
    "the", "is", "are", "was", "and", "or", "to", "for", "with", "please",
    "complaint", "street", "road", "what", "where", "when", "why", "there",
}


def _words(text: str) -> list[str]:
    raw = [w.strip(".,!?\"'():;") for w in str(text).lower().split() if w.strip(".,!?\"'():;")]
    words = []
    for word in raw:
        words.append(word)
        for prefix in ("mag-", "nag-", "paki-", "ipa-"):
            if word.startswith(prefix) and len(word) > len(prefix):
                words.append(word[len(prefix):])
    return words


def complaint_language(text: str) -> str:
    """Language the action steps should use: Bikol-Naga, Filipino, or English."""
    words = _words(text)
    bikol = sum(1 for w in words if w in _STRONG_BIKOL)
    filipino = sum(1 for w in words if w in _FILIPINO_MARKERS)
    english = sum(1 for w in words if w in _ENGLISH_MARKERS)
    # One closed-class Bikol word wins over po/pwede/paki, which Bikol speakers also use.
    if bikol >= 1:
        return "Bikol-Naga"
    if filipino >= 2 and filipino >= english:
        return "Filipino"
    if english >= 2:
        return "English"
    if bikol >= 1 and bikol >= filipino:
        return "Bikol-Naga"
    if filipino >= 1:
        return "Filipino"
    return "English"


def canonical_reply_language(label: str | None, text: str) -> str:
    """Use the detected language shown in the portal, then the word check."""
    if complaint_language(text) == "Bikol-Naga":
        return "Bikol-Naga"
    name = (label or "").strip()
    if name in ("Tagalog/Filipino", "Tagalog", "Filipino"):
        return "Filipino"
    if name == "Bikol-Naga":
        return "Bikol-Naga"
    if name == "English":
        return "English"
    if name == "Taglish/Bikolish":
        guessed = complaint_language(text)
        return "Bikol-Naga" if guessed == "Bikol-Naga" else "Filipino"
    return complaint_language(text)


def _language_lock(language: str) -> str:
    if language == "Bikol-Naga":
        return (
            "Write every step in Bikol-Naga only. Do not write English or Filipino sentences. "
            "Do not add a note. Example shape, do not copy the facts: "
            "'1. Ipadaara an tanod sa lugar.' '2. Rekordohon an report sa blotter.'"
        )
    if language == "Filipino":
        return "Write every step in Filipino only. Do not write English sentences. Do not add a note."
    return "Write every step in English only. Do not add a note."


def _step_lines(content: str) -> list[str]:
    steps = []
    for line in content.splitlines():
        raw = line.strip()
        if not raw or not any(ch.isalpha() for ch in raw):
            continue
        low = raw.lower()
        if low.startswith(("note", "(note", "here are", "the following", "i only", "there are only")):
            continue
        step = re.sub(r"^\d+[\).:-]\s*", "", raw).strip(" .")
        if step:
            steps.append(step)
    return steps[:6]


def _matches_language(steps: list[str], language: str) -> bool:
    if language == "English":
        return True
    text = " ".join(steps)
    words = _words(text)
    if language == "Bikol-Naga":
        return sum(1 for w in words if w in _STRONG_BIKOL or w in {"an", "sa", "ang", "mag", "ipa", "paki"}) >= 2
    filipino_hits = sum(1 for w in words if w in _FILIPINO_MARKERS or w in {"ang", "ng", "sa", "mga"})
    english_hits = sum(1 for w in words if w in _ENGLISH_MARKERS)
    return filipino_hits >= 2 and filipino_hits >= english_hits


def _ask_llama(system: str, user: str) -> str:
    result = ollama_client.chat(
        model="llama3",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        options={"temperature": 0},
    )
    return (result.get("message") or {}).get("content") or ""


# NLLB-200 includes Tagalog (tgl_Latn). Central Bikol is not in this checkpoint.
_NLLB_NAME = "facebook/nllb-200-distilled-600M"
_NLLB_TARGET = {"Filipino": "tgl_Latn"}
_nllb_bundle = None
_nllb_lock = threading.Lock()
step_generator = "Llama 3 (local) grounded on retrieved ordinances"


def _load_nllb():
    global _nllb_bundle
    if _nllb_bundle is not None:
        return _nllb_bundle
    with _nllb_lock:
        if _nllb_bundle is not None:
            return _nllb_bundle
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(_NLLB_NAME)
        # Stay on CPU. The live demo already holds the sector models and Llama 3.
        model = AutoModelForSeq2SeqLM.from_pretrained(_NLLB_NAME)
        model.to("cpu")
        model.eval()
        _nllb_bundle = (tokenizer, model)
        print("[OK] NLLB-200 ready for Tagalog on CPU", flush=True)
        return _nllb_bundle


def preload_nllb() -> None:
    try:
        _load_nllb()
    except Exception as exc:
        print(f"[WARN] NLLB-200 unavailable, steps stay with Llama 3: {exc}", flush=True)


def translate_steps(steps: list[str], language: str) -> list[str]:
    """Translate English steps into Tagalog with NLLB-200."""
    code = _NLLB_TARGET.get(language)
    if not code:
        return steps
    try:
        tokenizer, model = _load_nllb()
        bos = tokenizer.convert_tokens_to_ids(code)
        if bos == tokenizer.unk_token_id:
            raise ValueError(f"{code} is not a trained NLLB language")
    except Exception as exc:
        print(f"[WARN] NLLB-200 unavailable, keeping the current steps: {exc}", flush=True)
        return steps
    translated = []
    for step in steps:
        try:
            tokenizer.src_lang = "eng_Latn"
            inputs = tokenizer(step, return_tensors="pt", truncation=True, max_length=256)
            generated = model.generate(**inputs, forced_bos_token_id=bos, max_length=128)
            text = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
            translated.append(text or step)
        except Exception as exc:
            print(f"[WARN] NLLB-200 step failed, keeping the English line: {exc}", flush=True)
            translated.append(step)
    return translated


def _draft_in_language(complaint_text: str, sector: str, excerpt: str, language: str) -> list[str]:
    """Ask Llama 3 for steps in one language. Used for Bikol, which NLLB does not cover."""
    system = (
        "You are a barangay records officer in Naga City. Using ONLY the ordinance excerpt, "
        "write 4 numbered administrative steps. Do not invent laws, offices, or penalties "
        "that are not in the excerpt. Keep ordinance titles, KP form names, and office names "
        "in their official wording. "
        + _language_lock(language)
    )
    user = (
        f"Reply language: {language}\n"
        f"Sector: {sector}\n"
        f"Complaint: {complaint_text[:800]}\n"
        f"Excerpt:\n{(excerpt or '')[:1600]}\n"
    )
    steps = _step_lines(_ask_llama(system, user))
    if language != "English" and not _matches_language(steps, language):
        rewritten = _ask_llama(
            _language_lock(language) + " Output only the numbered steps.",
            "Rewrite these steps in " + language + ". Keep the same actions.\n" + "\n".join(
                f"{i}. {step}" for i, step in enumerate(steps, start=1)
            ),
        )
        steps = _step_lines(rewritten)
    return steps


def _llama3_reason(
    complaint_text: str,
    sector: str,
    excerpt: str,
    language: str | None = None,
) -> list[str] | None:
    """Draft steps in English with Llama 3, then use NLLB when the complaint is not English."""
    global step_generator
    language = canonical_reply_language(language, complaint_text)
    system = (
        "You are a barangay records officer in Naga City. Using ONLY the ordinance excerpt, "
        "write 4 numbered administrative steps in English. Do not invent laws, offices, or penalties "
        "that are not in the excerpt. Keep ordinance titles, KP form names, and office names "
        "in their official wording. Do not add a note."
    )
    user = (
        f"Sector: {sector}\n"
        f"Complaint: {complaint_text[:800]}\n"
        f"Excerpt:\n{(excerpt or '')[:1600]}\n"
    )
    if not OLLAMA_AVAILABLE:
        return None
    try:
        if language == "Bikol-Naga":
            steps = _draft_in_language(complaint_text, sector, excerpt, language)
            if len(steps) >= 2 and _matches_language(steps, language):
                step_generator = "Llama 3 Bikol-Naga steps grounded on retrieved ordinances"
                return steps
            return None
        steps = _step_lines(_ask_llama(system, user))
        if len(steps) >= 2 and language in _NLLB_TARGET:
            translated = translate_steps(steps, language)
            if len(translated) >= 2:
                step_generator = "Llama 3 English draft translated by NLLB-200 Tagalog"
                return translated
        if len(steps) >= 2:
            step_generator = "Llama 3 (local) grounded on retrieved ordinances"
            return steps
    except Exception as exc:
        print(f"[RAG] Ollama llama3 unavailable: {exc}", flush=True)
    engine = _QUERY_ENGINE
    if engine is None:
        return None
    try:
        response = str(engine.query(system + "\n" + user))
        if language == "Bikol-Naga":
            return None
        steps = _step_lines(response)
        if len(steps) >= 2 and language in _NLLB_TARGET:
            translated = translate_steps(steps, language)
            if len(translated) >= 2:
                step_generator = "Llama 3 English draft translated by NLLB-200 Tagalog"
                return translated
        if len(steps) >= 2:
            step_generator = "Llama 3 (local) grounded on retrieved ordinances"
            return steps
    except Exception as exc:
        print(f"[RAG] LlamaIndex query failed: {exc}", flush=True)
    return None


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    """Match whole words. A bare 'tree' must not fire inside 'street'."""
    for word in words:
        if " " in word:
            if word in text:
                return True
        elif re.search(r"\b" + re.escape(word) + r"\b", text):
            return True
    return False


def _health_incident(text: str) -> str | None:
    """Separate a missed garbage truck from a creek with worms and mosquitoes.

    A blocked canal stays on the drainage pack. Dogs rummaging bags are not a carcass.
    """
    canal = _has_any(text, ("barado", "baradong", "nakabara", "kanal", "estero"))
    bags = _has_any(text, ("supot", "sako", "nagkakalarat", "kalat", "basura", "garbage"))
    missed_truck = _has_any(text, ("truck", "trak", "koleksyon", "collection"))
    rummage = _has_any(text, ("kinakalkal", "kalkal", "kinukutkot"))
    if (missed_truck or rummage) and bags and not canal:
        return "collection"
    creek = _has_any(text, ("sapa", "salog", "creek"))
    breeding = _has_any(text, ("ulod", "namok", "lamok", "rulugad", "lugad", "mosquito"))
    if creek and breeding:
        return "creek"
    return None


def _action_topic(sector: str, complaint_text: str) -> str:
    """Match the steps to the incident. The sector is only the fallback."""
    signals = build_signals(complaint_text)
    text = complaint_text.lower()

    def has(*words: str) -> bool:
        return _has_any(text, words)

    if signals["is_info_question"] and not (
        signals["has_filth"] or signals["has_theft"] or signals["has_fallen_hazard"]
        or signals["has_electrical_hazard"] or signals["has_dangling_cable"]
    ):
        return "info"
    if signals["praise"] and not (
        signals["has_filth"] or signals["grievance"] or signals["has_theft"]
        or signals["has_noise_disturbance"] or signals["has_fallen_hazard"]
    ):
        return "thanks"

    if signals["has_weapon_hazard"] or has("patalim", "baril", "sundang", "tarom", "saksak", "sinaksak", "duwelo", "pamalo"):
        return "assault"
    if signals["has_electrical_hazard"] or has("spark", "kislap", "transformer", "live wire"):
        return "electrical"
    if signals["has_dangling_cable"] or has("nakalawit", "nakalaylay", "live wire") or (
        has("sanga", "kahoy") and has("linya", "kawad", "kuryente", "kable")
    ):
        return "dangling_cable"
    if has("sunog", "apoy", "nasusunog", "fire"):
        return "fire"
    if signals["has_contaminated_flood"]:
        return "waste"
    if signals["has_flood_safety"] or has("baha", "bumaha", "gurob"):
        return "flood"

    tree = has("puno", "kahoy", "tree")
    pole = has("poste", "streetlight", "bumbilya")
    if signals["has_fallen_hazard"] and tree:
        return "fallen_tree"
    if signals["has_fallen_hazard"] and pole:
        return "fallen_pole"
    broken_light = has("streetlight", "street light", "bumbilya", "busted") or (
        has("ilaw", "bumbilya") and has("poste", "pundido", "sira", "raot", "ayuson", "ayos", "pakiayos")
    )
    if broken_light and not signals["has_fallen_hazard"]:
        return "light_repair"
    if signals["has_unlit_thoroughfare"] or has("madilim", "madulom", "iirom", "pitch black", "walang ilaw", "mayong ilaw"):
        return "unlit_road"
    if has("nabangga", "binangga", "pinaharurot", "hit-and-run"):
        return "hit_and_run"
    if signals["has_school_zone_hazard"] or (
        has("reckless", "speeding", "marikas", "nagpapadalagan") and has("motor", "motorsiklo", "sasakyan")
    ):
        return "traffic"
    if signals["has_parking_obstruction"] or has("barong", "easement", "bangketa", "sidewalk", "nakaharang"):
        return "obstruction"
    if has("pader", "pundasyon", "matumba", "maluyahon"):
        return "collapse"
    stolen = has("hinabon", "nakaw", "ninakaw", "nanakaw", "pinakaw", "holdap", "limas", "stolen", "theft")
    if stolen or (signals["has_theft"] and not has("harong", "bahay", "compound")):
        return "theft"

    if has("kagat", "nakagat"):
        return "bite"
    if signals["has_carcass"] or has("bangkay"):
        return "animal"
    if has("layas") and has("ayam", "ido", "aso", "idu", "iring"):
        return "stray"
    if has("septic", "poso", "umaapaw", "sewage", "overflow", "burak"):
        return "septic"
    incident = _health_incident(text)
    if incident:
        return incident
    if has("barado", "baradong", "nakabara", "declog", "desilt") or (
        has("kanal", "estero") and has("basura", "tambak", "semento", "bato", "drainage")
    ):
        return "waste"
    if has("dengue", "lamok", "namok", "fogging", "misting", "larvicidal") or (
        has("gulong", "goma", "tires") and has("tubig", "water", "stagnant")
    ):
        return "dengue"
    if has("tambak", "nabubulok", "langaw", "nilalangaw", "sako", "supot", "basura", "garbage", "kalat", "nagkakalarat", "rotting", "dumpsite"):
        return "pile"

    if has("primewater", "gripo", "tagas", "leak") or (has("tubo", "water") and has("tagas", "leak", "walang tubig", "mayong tubig")):
        return "water"
    if has("lubak", "manhole", "pothole") or (
        has("tulay", "bridge") and has("sira", "raot", "guba", "bagsak", "damaged", "broken")
    ) or (
        has("kalsada", "dalan", "tinampo", "road", "daan") and has("sira", "raot", "lubak", "pundido", "damaged", "broken")
    ):
        return "road"

    if has("videoke", "karaoke", "patugtog"):
        return "noise"
    if has("suntukan", "suruntukan", "suntok", "sinuntok", "nagwala", "inuman", "lasing", "intoxicated", "pagkaburat", "bubog"):
        return "disturbance"
    if has("ribok", "karibokan", "ingay", "curfew") and not has("suntok", "suntukan", "sinuntok"):
        return "noise"
    if has("mohon", "inusog", "boundary", "landmark"):
        return "boundary"
    if has("pumasok", "pinasok", "trespass", "encroach") or (has("harong", "bahay", "compound") and has("sulod", "loob", "pasok")):
        return "trespass"
    if has("panlalait", "tsismis", "dangal", "paninira", "defamation", "pasaring", "paninirang"):
        return "defamation"
    if has("utang", "siningil", "nangutang", "nagsingil"):
        return "debt"
    if has("pinuwersa", "hinarangan", "panggigipit", "coercion"):
        return "coercion"
    if has("binayaan", "pinabayaan", "iniwan") and has("aki", "anak", "minor", "bata"):
        return "child_welfare"
    if has("estafa", "dinaya", "palsipikado", "tseke", "tumalbog", "swindling", "pekeng", "palsong"):
        return "deceit"
    if has("clearance", "indigency", "sertipiko", "certificate", "residency", "jobseeker"):
        return "certificate"

    if sector == "Health & Sanitation":
        if has("bakuna", "gamot", "bulong", "health center", "health station", "doktor", "lagnat", "konsulta"):
            return "clinic"
        if signals["is_sanitation"]:
            return "pile"
        return "clinic"
    if sector == "Public Infrastructure":
        if has("kanal", "estero", "drainage"):
            return "drainage"
        return "facility"
    if sector == "Public Safety":
        return "hazard"
    if sector == "Peace & Order":
        if signals["has_noise_disturbance"]:
            return "disturbance"
        return "dispute"
    return "admin"


_ACTION_TOPICS = {
    "fallen_pole": {
        "section": "1. INFRASTRUCTURE",
        "steps": {
            "Filipino": [
                "Ipadala ang naka-duty na Tanod sa natumbang poste sa loob ng 15 minuto, at ilayo ang mga residente sa mga kawad.",
                "Lagyan ng hazard cone at caution tape ang paligid ng poste at ang kalsadang katabi nito.",
                "Ipasa ang natumbang poste sa Barangay Infrastructure Committee at sa CASURECO II para iangat at ayusin.",
                "Itala sa blotter ang lugar, ang sira, at ang oras, tapos sabihin sa residente kapag malinis na ang daan.",
            ],
            "Bikol-Naga": [
                "Ipadaara an naka-duty na Tanod sa natumbang poste sa laog nin 15 minutos, asin ilayo an mga residente sa mga kawad.",
                "Lagyan nin hazard cone asin caution tape an palibot kan poste asin an kalsadang kataid kaini.",
                "Ipasa an natumbang poste sa Barangay Infrastructure Committee asin sa CASURECO II tanganing iangat asin ayuson.",
                "Itala sa blotter an lugar, an sira, asin an oras, tapos sabihon sa residente kun malinis na an dalan.",
            ],
            "English": [
                "Send the on-duty Tanod to the fallen pole within 15 minutes and keep residents away from the wires.",
                "Place hazard cones and caution tape around the fallen pole and the road beside it.",
                "Endorse the fallen pole to the Barangay Infrastructure Committee and CASURECO II for lifting and repair.",
                "Record the place, the damage, and the time in the barangay blotter, then tell the resident when the path is clear.",
            ],
        },
    },
    "dangling_cable": {
        "section": "8. SAFETY",
        "steps": {
            "Filipino": [
                "Ilayo ang mga residente sa nakalawit na kawad at papuntahin ang Tanod sa loob ng 15 minuto.",
                "Huwag hayaang hipuin ang kawad. Lagyan ng hazard cone ang paligid.",
                "Tawagan ang CASURECO II para patayin at ayusin ang linya.",
                "Itala sa blotter at alisin ang marker kapag ligtas na ang linya.",
            ],
            "Bikol-Naga": [
                "Ilayo an mga residente sa nakalawit na kawad asin ipadaara an Tanod sa laog nin 15 minutos.",
                "Dai pagtugutan na kaputan an kawad. Lagyan nin hazard cone an palibot.",
                "Apudon an CASURECO II tanganing patyon asin ayuson an linya.",
                "Itala sa blotter asin halion an marker kun ligtas na an linya.",
            ],
            "English": [
                "Keep residents away from the dangling cable and send the Tanod within 15 minutes.",
                "Do not let anyone touch the wire. Mark the spot with hazard cones.",
                "Call CASURECO II to isolate and repair the line.",
                "Record the incident in the blotter and remove the marker only after the line is safe.",
            ],
        },
    },
    "flood": {
        "section": "8. SAFETY",
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod sa binahang kalsada at ilayo ang mga residente sa malalim na tubig.",
                "Isara ang daan gamit ang hazard cone at caution tape.",
                "Iulat ang lalim at ang lugar sa barangay disaster team at sa CDRRMO.",
                "Itala ang report at buksan muli ang daan kapag bumaba na ang tubig.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod sa binahang dalan asin ilayo an mga residente sa hararom na tubig.",
                "Isara an dalan gamit an hazard cone asin caution tape.",
                "Ipabareta an rarom asin an lugar sa barangay disaster team asin sa CDRRMO.",
                "Itala an report asin bukasan liwat an dalan kun bumaba na an tubig.",
            ],
            "English": [
                "Send the Tanod to the flooded road and move residents away from the deep water.",
                "Close the road with hazard cones and caution tape.",
                "Report the depth and location to the barangay disaster team and CDRRMO.",
                "Record the report and reopen the road only after the water has gone down.",
            ],
        },
    },
    "fallen_tree": {
        "section": "8. SAFETY",
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod sa natumbang puno sa loob ng 15 minuto at ilayo ang mga tao sa mga sanga at kawad.",
                "Lagyan ng hazard cone at caution tape ang kalsadang naharangan.",
                "Ipasa ang pag-aangat ng puno sa Barangay Infrastructure Committee.",
                "Itala sa blotter at sabihin sa residente kapag malinis na ang daan.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod sa natumbang kahoy sa laog nin 15 minutos asin ilayo an mga tawo sa mga sanga asin kawad.",
                "Lagyan nin hazard cone asin caution tape an dalan na nabara.",
                "Ipasa an pag-aangat kan kahoy sa Barangay Infrastructure Committee.",
                "Itala sa blotter asin sabihon sa residente kun malinis na an dalan.",
            ],
            "English": [
                "Send the Tanod to the fallen tree within 15 minutes and keep people away from the branches and wires.",
                "Mark the blocked road with hazard cones and caution tape.",
                "Endorse removal of the tree to the Barangay Infrastructure Committee.",
                "Record the blotter and tell the resident when the road is clear.",
            ],
        },
    },
    "unlit_road": {
        "section": "1. INFRASTRUCTURE",
        "steps": {
            "Filipino": [
                "Ipasuri ang madilim na kalsada sa loob ng target na oras.",
                "Maglagay ng pansamantalang ilaw o hazard cone sa dinadaanan ng mga tao.",
                "Ipasa ang sirang ilaw sa Infrastructure Committee at sa CASURECO II.",
                "Balikan ang kalsada sa gabi at isara ang report kapag may ilaw na.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat an madiklom na dalan sa laog kan target na oras.",
                "Magbugtak nin temporaryong ilaw o hazard cone sa pigtatahakan kan mga tawo.",
                "Ipasa an sirang ilaw sa Infrastructure Committee asin sa CASURECO II.",
                "Balikan an dalan sa banggi asin isara an report kun may ilaw na.",
            ],
            "English": [
                "Inspect the dark stretch of road within the target response time.",
                "Put temporary lights or hazard cones where people are walking.",
                "Endorse the broken or missing light to the Infrastructure Committee and CASURECO II.",
                "Check the road again at night and close the report when it is lit.",
            ],
        },
    },
    "fire": {
        "section": "8. SAFETY",
        "steps": {
            "Filipino": [
                "Tawagan agad ang Bureau of Fire Protection at papuntahin ang Tanod sa loob ng 15 minuto.",
                "Ilayo ang mga residente at huwag hayaang bumalik sa apoy o sa usok.",
                "Isara ang paligid gamit ang hazard cone hanggang dumating ang bumbero.",
                "Itala sa blotter ang oras at ang lugar. Kung may nasaktan, i-refer sa PNP.",
            ],
            "Bikol-Naga": [
                "Apudon tulos an Bureau of Fire Protection asin ipadaara an Tanod sa laog nin 15 minutos.",
                "Ilayo an mga residente asin dai pagtugutan na magbalik sa kalayo o sa aso.",
                "Isara an palibot gamit an hazard cone sagkod mag-abot an bumbero.",
                "Itala sa blotter an oras asin an lugar. Kun may nasakitan, i-refer sa PNP.",
            ],
            "English": [
                "Call the Bureau of Fire Protection at once and send the Tanod within 15 minutes.",
                "Move residents away and do not let them return to the fire or the smoke.",
                "Close the area with hazard cones until the firefighters arrive.",
                "Record the time and place in the blotter. If someone is hurt, refer the case to the PNP.",
            ],
        },
    },
    "disturbance": {
        "section": "5. SAFETY",
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod at ang BPAT sa loob ng 15 minuto para paghiwalayin ang nagsisigawan o nagsusuntukan.",
                "Ilayo ang ibang residente at tingnan kung may sugat.",
                "Itala sa blotter ang oras, ang mga kasangkot, at ang mga saksi.",
                "Kung may injury o hindi tumitigil ang gulo, i-refer sa PNP.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod asin an BPAT sa laog nin 15 minutos tanganing paghurulayon an nagsusuntukan.",
                "Ilayo an ibang residente asin hilingon kun may lugad.",
                "Itala sa blotter an oras, an mga kasali, asin an mga testigo.",
                "Kun may injury o dai nagtitindog an gulo, i-refer sa PNP.",
            ],
            "English": [
                "Send the Tanod and BPAT within 15 minutes to separate the people who are fighting.",
                "Move other residents away and check whether anyone is injured.",
                "Record the time, the people involved, and the witnesses in the blotter.",
                "If someone is hurt or the fight does not stop, refer the case to the PNP.",
            ],
        },
    },
    "hazard": {
        "section": "8. SAFETY",
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod sa lugar sa loob ng 15 minuto at ilayo ang mga residente sa panganib.",
                "Lagyan ng hazard cone ang paligid hanggang ligtas nang dumaan.",
                "Tawagan ang opisina na may hawak sa nireport na panganib at sundin ang kanilang safety instruction.",
                "Itala sa blotter ang lugar at ang oras, tapos sabihin sa residente ang susunod na aksyon.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod sa lugar sa laog nin 15 minutos asin ilayo an mga residente sa peligro.",
                "Lagyan nin hazard cone an palibot sagkod ligtas nang mag-agi.",
                "Apudon an opisina na igwa kan pinagbareta na peligro asin sunudon an saindang safety instruction.",
                "Itala sa blotter an lugar asin an oras, tapos sabihon sa residente an masunod na aksyon.",
            ],
            "English": [
                "Send the Tanod to the site within 15 minutes and keep residents away from the hazard.",
                "Mark the area with hazard cones until people can pass safely.",
                "Call the office that owns the reported hazard and follow its safety instruction.",
                "Record the place and time in the blotter, then tell the resident the next action.",
            ],
        },
    },
    "light_repair": {
        "section": "1. INFRASTRUCTURE",
        "steps": {
            "Filipino": [
                "Ipasuri ang sirang ilaw sa Barangay Infrastructure Committee sa loob ng target na oras.",
                "Kung madilim ang daanan, maglagay muna ng pansamantalang ilaw o hazard cone.",
                "Ipaayos ang bumbilya, wiring, o poste sa CASURECO II.",
                "Balikan ang lugar sa gabi at isara ang report kapag may ilaw na.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat an sirang ilaw sa Barangay Infrastructure Committee sa laog kan target na oras.",
                "Kun madiklom an dalan, magbugtak muna nin temporaryong ilaw o hazard cone.",
                "Ipaayos an bumbilya, wiring, o poste sa CASURECO II.",
                "Balikan an lugar sa banggi asin isara an report kun may ilaw na.",
            ],
            "English": [
                "Have the Barangay Infrastructure Committee inspect the broken light within the target time.",
                "If the path is dark, put up a temporary light or hazard cones first.",
                "Endorse the bulb, wiring, or pole repair to CASURECO II.",
                "Check the site at night and close the report when the light works.",
            ],
        },
    },
    "drainage": {
        "section": "2. INFRASTRUCTURE",
        "steps": {
            "Filipino": [
                "Ipasuri ang baradong kanal sa loob ng 24 oras.",
                "Paalisin ang bara, banlik, at basura, at isama ang CENRO sa paghakot.",
                "Magbigay ng babala sa mga katabing bahay laban sa pagtatapon sa kanal.",
                "Tingnan kung umaagos na ang tubig bago isara ang report.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat an baradong kanal sa laog nin 24 oras.",
                "Halion an bara, banlik, asin basura, asin isabay an CENRO sa paghakot.",
                "Magtao nin patanid sa mga kataid na harong tumang sa pag-apon sa kanal.",
                "Hilingon kun nag-aagos na an tubig bago isara an report.",
            ],
            "English": [
                "Inspect the blocked canal within 24 hours.",
                "Clear the blockage, silt, and garbage, and coordinate hauling with CENRO.",
                "Warn the nearby households not to dump waste into the canal.",
                "Check that water is flowing before closing the report.",
            ],
        },
    },
    "road": {
        "section": "3. INFRASTRUCTURE",
        "steps": {
            "Filipino": [
                "Ipasuri ang kalsada, tulay, o lubak sa Infrastructure Committee sa loob ng 24 oras.",
                "Maglagay ng hazard cone o caution tape habang hindi pa naaayos.",
                "Ipasa ang pag-aayos sa Municipal Engineering Office o sa DPWH.",
                "Balikan kasama ang nagrereklamo kapag tapos na, tapos isara ang report.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat an dalan, tulay, o lubak sa Infrastructure Committee sa laog nin 24 oras.",
                "Magbugtak nin hazard cone o caution tape mantang dai pa naaayos.",
                "Ipasa an pag-aayos sa Municipal Engineering Office o sa DPWH.",
                "Balikan kaiba an nagreklamo kun tapos na, tapos isara an report.",
            ],
            "English": [
                "Inspect the road, bridge, or pothole with the Infrastructure Committee within 24 hours.",
                "Place hazard cones or caution tape until the repair is done.",
                "Endorse the repair to the Municipal Engineering Office or DPWH.",
                "Return with the resident after the repair, then close the report.",
            ],
        },
    },
    "water": {
        "ordinance": "Barangay protocol for municipal water connection and leak repair",
        "precedent": "Barangay Infrastructure water-service referral to the utility and Municipal Engineering Office",
        "steps": {
            "Filipino": [
                "Ipasuri ang gripo, tubo, o koneksyon ng tubig sa Infrastructure Committee.",
                "Kung may tagas o walang tubig, markahan ang lugar para hindi bumaha ang paligid.",
                "Ipasa ang repair sa water utility o sa Municipal Engineering Office.",
                "Balikan ang residente kapag may tubig na at isara ang report.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat an gripo, tubo, o koneksyon nin tubig sa Infrastructure Committee.",
                "Kun may tagas o mayong tubig, markahan an lugar tanganing dai magbaha an palibot.",
                "Ipasa an repair sa water utility o sa Municipal Engineering Office.",
                "Balikan an residente kun may tubig na asin isara an report.",
            ],
            "English": [
                "Inspect the faucet, pipe, or water connection with the Infrastructure Committee.",
                "If it is leaking or there is no water, mark the site so the area does not flood.",
                "Endorse the repair to the water utility or the Municipal Engineering Office.",
                "Return to the resident when water is restored and close the report.",
            ],
        },
    },
    "facility": {
        "ordinance": "Barangay Public Infrastructure and facility repair protocol",
        "precedent": "Barangay Infrastructure inspection and endorsement for the reported public facility",
        "steps": {
            "Filipino": [
                "Ipasuri ang nireport na pasilidad sa Infrastructure Committee sa loob ng target na oras.",
                "Kung delikado ang daanan, maglagay ng hazard cone o caution tape.",
                "Ipasa ang pag-aayos sa opisina na may hawak ng pasilidad.",
                "Balikan ang residente kapag naayos na at isara ang report.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat an pinagbareta na pasilidad sa Infrastructure Committee sa laog kan target na oras.",
                "Kun delikado an dalan, magbugtak nin hazard cone o caution tape.",
                "Ipasa an pag-aayos sa opisina na igwa kan pasilidad.",
                "Balikan an residente kun naayos na asin isara an report.",
            ],
            "English": [
                "Inspect the reported facility with the Infrastructure Committee within the target time.",
                "If the path is dangerous, place hazard cones or caution tape.",
                "Endorse the repair to the office that maintains the facility.",
                "Return to the resident after the repair and close the report.",
            ],
        },
    },
    "animal": {
        "section": "7. HEALTH",
        "steps": {
            "Filipino": [
                "Papuntahin ang sanitation crew na may PPE sa loob ng 4 hanggang 6 na oras kung may bangkay.",
                "Maglagay ng chlorinated lime at ibaon nang maayos. Huwag itapon sa kanal.",
                "Kung may kagat, dalhin agad ang biktima sa Animal Bite Treatment Center para sa anti-rabies.",
                "Ipa-impound ang ligaw na hayop sa City Veterinary Office.",
            ],
            "Bikol-Naga": [
                "Ipadaara an sanitation crew na igwang PPE sa laog nin 4 sagkod 6 na oras kun may bangkay.",
                "Magbugtak nin chlorinated lime asin lubungan nin tama. Dai pag-apon sa kanal.",
                "Kun may kagat, darhon tulos an biktima sa Animal Bite Treatment Center para sa anti-rabies.",
                "Ipa-impound an layas na hayop sa City Veterinary Office.",
            ],
            "English": [
                "Send the sanitation crew with PPE within 4 to 6 hours if there is a carcass.",
                "Apply chlorinated lime and bury it properly. Do not dump it in a canal.",
                "If someone was bitten, take the patient at once to the Animal Bite Treatment Center for anti-rabies vaccine.",
                "Ask the City Veterinary Office to impound the stray animal.",
            ],
        },
    },
    "dengue": {
        "sla": "24 hours (Mosquito search-and-destroy and misting)",
        "section": "6. HEALTH",
        "steps": {
            "Filipino": [
                "Papuntahin ang BHW at BHERT sa loob ng 24 oras para sa search-and-destroy ng pinamumugaran ng lamok.",
                "I-schedule ang misting o larvicidal treatment sa City Health Office.",
                "Sabihan ang may lagnat na pumunta sa Barangay Health Station para sa NS1 test.",
                "Itala ang mga kaso sa health ledger ng purok.",
            ],
            "Bikol-Naga": [
                "Ipadaara an BHW asin BHERT sa laog nin 24 oras para sa search-and-destroy kan pinag-iistaran kan lamok.",
                "I-schedule an misting o larvicidal treatment sa City Health Office.",
                "Sabihon an igwang lagnat na magduman sa Barangay Health Station para sa NS1 test.",
                "Itala an mga kaso sa health ledger kan purok.",
            ],
            "English": [
                "Send the BHW and BHERT within 24 hours to search for and destroy mosquito breeding sites.",
                "Schedule misting or larvicidal treatment with the City Health Office.",
                "Tell residents with fever to go to the Barangay Health Station for an NS1 test.",
                "Record the cases in the purok health ledger.",
            ],
        },
    },
    "collection": {
        "section": "2. INFRASTRUCTURE",
        "sla": "24 hours (Garbage truck collection and hauling)",
        "ordinance": "Naga City Ordinance No. 2023-07 (Solid Waste Management & Drainage Canal Clearing Protocol)",
        "precedent": "Barangay Environmental Order #2024-ENV-019 (Uncollected garbage and scattered bags)",
        "steps": {
            "Filipino": [
                "Itala na hindi dumaan ang garbage truck at nagkalat ang mga supot sa kanto.",
                "Ipakuha agad ang mga nakakalat na supot sa collection crew at sa CENRO sa loob ng 24 oras.",
                "Ilayo ang mga aso sa tambak at ilagay sa sako ang basurang kinakalkal habang hinihintay ang truck.",
                "Sabihin sa residente ang susunod na koleksyon at isara ang report kapag nahakot na.",
            ],
            "Bikol-Naga": [
                "Itala na dai naaagi an garbage truck asin nagkakalarat an mga supot sa kanto.",
                "Ipahakot tulos an mga nagkakalarat na supot sa collection crew asin sa CENRO sa laog nin 24 oras.",
                "Ilayo an mga ayam sa tambak asin isulod sa sako an basura na kinakalkal mantang pighahalat an truck.",
                "Sabihon sa residente an sunod na koleksyon asin isara an report kun nahakot na.",
            ],
            "English": [
                "Record that the garbage truck has not passed and bags are scattered at the corner.",
                "Have the collection crew and CENRO haul the scattered bags within 24 hours.",
                "Keep dogs off the pile and bag the waste they are rummaging while waiting for the truck.",
                "Tell the resident the next collection and close the report after the bags are hauled.",
            ],
        },
    },
    "creek": {
        "section": "6. HEALTH",
        "sla": "24 hours (Creek cleanup, worm and mosquito control, child referral)",
        "ordinance": "City Health Ordinance No. 2019-011 (Sanitation and Dengue Vector Control Code)",
        "precedent": "City Health Protocol No. 2024-HP-015 (Creek breeding site and child skin complaint)",
        "steps": {
            "Filipino": [
                "Ipasuri ng BHW ang sapa sa purok sa loob ng 24 oras: tumatayong tubig, ulod, at pinamumugaran ng lamok.",
                "Linisin ang gilid ng sapa at alisin ang pinamumugaran ng lamok at ulod.",
                "Dalhin sa Barangay Health Station ang mga batang nagkakarulugad dahil sa ulod para magamot.",
                "Mag-iskedyul ng misting sa gabi dahil maraming lamok, at itala ang purok sa health ledger.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat kan BHW an sapa sa purok sa laog nin 24 oras: natitindog na tubig, ulod, asin pinag-iistaran nin namok.",
                "Linigan an gilid kan sapa asin halion an pinag-iistaran nin namok asin ulod.",
                "Darhon sa Barangay Health Station an mga aking nagkakarulugad huli sa ulod para magamot.",
                "I-schedule an misting pag banggi ta dakulon an namok, asin itala an purok sa health ledger.",
            ],
            "English": [
                "Have the BHW inspect the creek in the purok within 24 hours for standing water, worms, and mosquito breeding.",
                "Clean the creek edge and remove the mosquito and worm breeding site.",
                "Bring the children with sores from the worms to the Barangay Health Station for treatment.",
                "Schedule night misting because there are many mosquitoes, and record the purok in the health ledger.",
            ],
        },
    },
    "waste": {
        "section": "2. INFRASTRUCTURE",
        "sla": "24 hours (Canal clearing and garbage hauling)",
        "steps": {
            "Filipino": [
                "Ipasuri ng Barangay Sanitation Committee at BHW ang kalat, baho, o baradong kanal sa loob ng 24 oras.",
                "Magbigay ng sanitary order sa responsableng bahay na linisin ito sa loob ng 48 oras, sa ilalim ng Naga City Ordinance No. 2023-07.",
                "Maglagay ng chlorinated lime at isama ang CENRO sa paghakot ng basura.",
                "Balikan ang lugar, itala sa health ledger, at isara ang report kapag malinis na.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat kan Barangay Sanitation Committee asin BHW an kalat, parong, o baradong kanal sa laog nin 24 oras.",
                "Magtao nin sanitary order sa responsableng harong na linigon ini sa laog nin 48 oras, sa irarom kan Naga City Ordinance No. 2023-07.",
                "Magbugtak nin chlorinated lime asin isabay an CENRO sa paghakot nin basura.",
                "Balikan an lugar, itala sa health ledger, asin isara an report kun malinig na.",
            ],
            "English": [
                "Have the Barangay Sanitation Committee and BHW inspect the waste, odor, or blocked canal within 24 hours.",
                "Serve a sanitary order on the responsible household to clean it within 48 hours under Naga City Ordinance No. 2023-07.",
                "Apply chlorinated lime and coordinate garbage hauling with CENRO.",
                "Re-inspect the site, record it in the health ledger, and close the report when it is clean.",
            ],
        },
    },
    "clinic": {
        "ordinance": "Barangay Health Station services under the city health protocol",
        "precedent": "Barangay Health Station consultation and referral record",
        "steps": {
            "Filipino": [
                "Tanggapin ang residente sa Barangay Health Station at kunin ang vital signs.",
                "Tingnan kung may available na gamot o oral rehydration, at ibigay kung qualified.",
                "I-schedule sa visiting physician kung kailangan ng konsultasyon.",
                "Itala ang case number sa health ledger para sa follow-up.",
            ],
            "Bikol-Naga": [
                "Akuon an residente sa Barangay Health Station asin kuahon an vital signs.",
                "Hilingon kun igwang available na gamot o oral rehydration, asin itao kun qualified.",
                "I-schedule sa visiting physician kun kaipuhan an konsultasyon.",
                "Itala an case number sa health ledger para sa follow-up.",
            ],
            "English": [
                "Receive the resident at the Barangay Health Station and take the vital signs.",
                "Check whether medicine or oral rehydration is available, and give it if the resident qualifies.",
                "Schedule a consultation with the visiting physician when one is needed.",
                "Record the case number in the health ledger for follow-up.",
            ],
        },
    },
    "noise": {
        "section": "4. SAFETY",
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod o BPAT sa loob ng 15 minuto.",
                "Tingnan kung lumalampas sa 10:00 PM quiet hours at magbigay ng verbal warning.",
                "Itala ang insidente sa blotter.",
                "Kung umuulit, mag-issue ng KP Form No. 9 para sa Lupon Tagapamayapa.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod o BPAT sa laog nin 15 minutos.",
                "Hilingon kun luminampas sa 10:00 PM quiet hours asin magtao nin verbal warning.",
                "Itala an insidente sa blotter.",
                "Kun nauulit, mag-issue nin KP Form No. 9 para sa Lupon Tagapamayapa.",
            ],
            "English": [
                "Send the Tanod or BPAT within 15 minutes.",
                "Check whether the noise is past the 10:00 PM quiet hours and give a verbal warning.",
                "Record the incident in the blotter.",
                "If it happens again, issue KP Form No. 9 for the Lupon Tagapamayapa.",
            ],
        },
    },
    "dispute": {
        "section": "8. DISPUTE",
        "steps": {
            "Filipino": [
                "Itala ang reklamo sa Lupon docket at gumawa ng KP Form No. 7.",
                "Mag-issue ang Punong Barangay ng KP Form No. 9 sa loob ng 3 hanggang 5 araw.",
                "Itakda ang unang mediation sa loob ng 15 araw.",
                "Kung walang ayos, bumuo ng Pangkat o mag-issue ng Certificate to File Action, KP Form No. 20.",
            ],
            "Bikol-Naga": [
                "Itala an reklamo sa Lupon docket asin gibuhon an KP Form No. 7.",
                "Mag-issue an Punong Barangay nin KP Form No. 9 sa laog nin 3 sagkod 5 aldaw.",
                "Itakda an enot na mediation sa laog nin 15 aldaw.",
                "Kun mayong ayos, gibuhon an Pangkat o mag-issue nin Certificate to File Action, KP Form No. 20.",
            ],
            "English": [
                "Enter the complaint in the Lupon docket and prepare KP Form No. 7.",
                "The Punong Barangay issues KP Form No. 9 within 3 to 5 days.",
                "Set the first mediation within 15 days.",
                "If there is no settlement, form a Pangkat or issue a Certificate to File Action, KP Form No. 20.",
            ],
        },
    },
    "electrical": {
        "section": "8. SAFETY",
        "sla": "Immediate response (15 to 30 minutes BPAT / Tanod Dispatch)",
        "steps": {
            "Filipino": [
                "Ilayo agad ang mga residente sa transformer o kawad na may spark.",
                "Huwag hayaang hipuin ang linya. Lagyan ng hazard cone ang paligid.",
                "Tawagan ang CASURECO II para patayin at ayusin ang linya.",
                "Itala sa blotter at alisin ang marker kapag ligtas na.",
            ],
            "Bikol-Naga": [
                "Ilayo tulos an mga residente sa transformer o kawad na igwang spark.",
                "Dai pagtugutan na kaputan an linya. Lagyan nin hazard cone an palibot.",
                "Apudon an CASURECO II tanganing patyon asin ayuson an linya.",
                "Itala sa blotter asin halion an marker kun ligtas na.",
            ],
            "English": [
                "Move residents away from the sparking transformer or wire at once.",
                "Do not let anyone touch the line. Mark the area with hazard cones.",
                "Call CASURECO II to isolate and repair the line.",
                "Record the blotter and remove the marker only after the line is safe.",
            ],
        },
    },
    "theft": {
        "section": "8. SAFETY",
        "sla": "1 to 2 hours (Tanod Patrol & Blotter Incident Verification)",
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod sa lugar at huwag galawin ang nasirang kandado o ang pinangyarihan.",
                "Itala sa blotter ang oras, ang nawalang gamit, at ang mga saksi.",
                "I-refer ang nakawan o break-in sa PNP.",
                "Sabihin sa residente ang blotter number at ang susunod na aksyon.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod sa lugar asin dai pag-ulayon an sirang kandado o an pinangyarihan.",
                "Itala sa blotter an oras, an nawarang gamit, asin an mga testigo.",
                "I-refer an nakawan o break-in sa PNP.",
                "Sabihon sa residente an blotter number asin an masunod na aksyon.",
            ],
            "English": [
                "Send the Tanod to the place and do not disturb the broken lock or the scene.",
                "Record the time, the missing property, and the witnesses in the blotter.",
                "Refer the theft or break-in to the PNP.",
                "Give the resident the blotter number and the next action.",
            ],
        },
    },
    "collapse": {
        "section": "8. SAFETY",
        "sla": "Immediate response (15 to 30 minutes BPAT / Tanod Dispatch)",
        "steps": {
            "Filipino": [
                "Ilayo ang mga tao, lalo na ang mga estudyante, sa pader o estrukturang maaaring matumba.",
                "Lagyan ng hazard cone at caution tape ang paligid.",
                "Ipasyal agad ng engineering team ang pundasyon bago pa ito bumigay.",
                "Itala sa blotter at sabihin sa residente kapag ligtas nang dumaan.",
            ],
            "Bikol-Naga": [
                "Ilayo an mga tawo, lalo na an mga estudyante, sa pader o estruktura na pwedeng matumba.",
                "Lagyan nin hazard cone asin caution tape an palibot.",
                "Ipasiyasat tulos kan engineering team an pundasyon bago pa ini mabari.",
                "Itala sa blotter asin sabihon sa residente kun ligtas nang mag-agi.",
            ],
            "English": [
                "Keep people, especially students, away from the wall or structure that may collapse.",
                "Mark the area with hazard cones and caution tape.",
                "Have the engineering team inspect the foundation before it gives way.",
                "Record the blotter and tell the resident when it is safe to pass.",
            ],
        },
    },
    "info": {
        "ordinance": "Barangay Health Station and City Veterinary service information",
        "precedent": "Barangay service-information reply, not an incident dispatch",
        "sla": "2 to 3 working days (Routine Administrative Inquiries)",
        "steps": {
            "Filipino": [
                "Ito ay tanong tungkol sa schedule, hindi insidente ng kagat o bangkay.",
                "Ibigay ang posted schedule ng libreng anti-rabies vaccination ng Barangay Health Station o City Veterinary Office.",
                "Sabihin kung anong record ng alagang hayop ang dadalhin sa araw ng vaccination.",
                "Itala ang tanong bilang inquiry at isara kapag nabigay na ang schedule.",
            ],
            "Bikol-Naga": [
                "Ini tanong manungod sa schedule, bako insidente nin kagat o bangkay.",
                "Sabihon an posted schedule kan libreng anti-rabies vaccination kan Barangay Health Station o City Veterinary Office.",
                "Sabihon kun anong record kan alagang hayop an dadarahon sa aldaw nin vaccination.",
                "Itala an hapot bilang inquiry asin isara kun naitao na an schedule.",
            ],
            "English": [
                "This is a schedule question, not a bite or carcass incident.",
                "Give the posted free anti-rabies vaccination schedule of the Barangay Health Station or City Veterinary Office.",
                "Say which pet record to bring on vaccination day.",
                "Log the question as an inquiry and close it once the schedule has been given.",
            ],
        },
    },
    "thanks": {
        "section": "10. GENERAL",
        "sla": "2 to 3 working days (Routine Administrative Inquiries)",
        "steps": {
            "Filipino": [
                "Itala ang mensahe bilang positibong feedback, hindi bilang kahilingan ng clearance.",
                "Ipaabot ang pasasalamat sa opisina na naglabas ng ayuda.",
                "Huwag gumawa ng KP form o certificate para sa mensaheng ito.",
                "Isara ang ticket bilang civic feedback.",
            ],
            "Bikol-Naga": [
                "Itala an mensahe bilang positibong feedback, bako bilang kahagad nin clearance.",
                "Ipabareta an pasasalamat sa opisina na nagluwas kan ayuda.",
                "Dai maggibo nin KP form o certificate para sa mensaheng ini.",
                "Isara an ticket bilang civic feedback.",
            ],
            "English": [
                "Record the message as positive feedback, not as a clearance request.",
                "Pass the thanks to the office that released the aid.",
                "Do not prepare a KP form or a certificate for this message.",
                "Close the ticket as civic feedback.",
            ],
        },
    },
    "pile": {
        "section": "2. INFRASTRUCTURE",
        "sla": "24 hours (Garbage hauling of the scattered or rotting pile)",
        "precedent": "Barangay Environmental Order #2024-ENV-019 (Scattered and rotting waste hauling)",
        "status": {
            "Bikol-Naga": "Tambak nin basura: Nairekord an report mo manungod sa nabubulok o nagkakalat na basura. Ipinasa ini sa CENRO asin sa sanitation crew para hakoton, susog sa {ord}.",
            "Filipino": "Tambak ng basura: Naitala ang report mo tungkol sa nabubulok o nagkalat na basura. Ipinasa ito sa CENRO at sa sanitation crew para hakutin, alinsunod sa {ord}.",
            "English": "Waste pile: Your report of rotting or scattered garbage is logged. It goes to CENRO and the sanitation crew for hauling pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Ipasuri ang tambak ng basura, ang amoy, at ang langaw sa loob ng 24 oras.",
                "Ipahakot ang nabubulok na sako at supot sa CENRO o SWMO.",
                "Ilarawan sa blotter kung sino ang nagtambak, kung may nakilalang residente.",
                "Balikan ang lugar pagkatapos ng hakot at isara ang report kapag malinis na.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat an tambak nin basura, an parong, asin an mga langaw sa laog nin 24 oras.",
                "Ipahakot an nabubulok na sako asin supot sa CENRO o SWMO.",
                "Ilarawan sa blotter kun siisay an nagtambak, kun may midbid na residente.",
                "Balikan an lugar pagkatapos kan hakot asin isara an report kun malinig na.",
            ],
            "English": [
                "Inspect the garbage pile, the odor, and the flies within 24 hours.",
                "Have CENRO or SWMO haul the rotting sacks and bags.",
                "Write in the blotter who dumped it, when a resident can be identified.",
                "Return after the hauling and close the report when the site is clean.",
            ],
        },
    },
    "septic": {
        "section": "2. INFRASTRUCTURE",
        "sla": "24 hours (Septic overflow inspection and sanitary order)",
        "precedent": "Barangay Sanitation Order (Septic tank and poso negro overflow)",
        "status": {
            "Bikol-Naga": "Septic asin poso negro: Nairekord an report mo manungod sa umaapaw na septic. Ipapasyar ini kan Sanitation Committee asin matao nin sanitary order sa kagsadiri, susog sa {ord}.",
            "Filipino": "Septic at poso negro: Naitala ang report mo tungkol sa umaapaw na septic. Ipasisuri ito ng Sanitation Committee at bibigyan ng sanitary order ang may-ari, alinsunod sa {ord}.",
            "English": "Septic overflow: Your report of an overflowing septic tank is logged. The Sanitation Committee will inspect it and serve a sanitary order on the owner pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Ipasuri ng Sanitation Committee ang umaapaw na septic tank o poso negro sa loob ng 24 oras.",
                "Markahan ang lugar na dinadaluyan ng sewage para maiwasan ang pagtapak.",
                "Magbigay ng sanitary order sa may-ari ng tangke na ipaayos ito.",
                "Ipa-siphon ang overflow at isara ang report kapag tumigil na ang pag-apaw.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat kan Sanitation Committee an umaapaw na septic tank o poso negro sa laog nin 24 oras.",
                "Markahan an lugar na pigtutubuan nin sewage tanganing dai matatakan.",
                "Magtao nin sanitary order sa kagsadiri kan tangke na ipaayos ini.",
                "Ipa-siphon an overflow asin isara an report kun nahunong na an pag-apaw.",
            ],
            "English": [
                "Have the Sanitation Committee inspect the overflowing septic tank or poso negro within 24 hours.",
                "Mark the path of the sewage so people do not step in it.",
                "Serve a sanitary order on the tank owner to have it repaired.",
                "Have the overflow siphoned and close the report when it stops overflowing.",
            ],
        },
    },
    "bite": {
        "section": "7. HEALTH",
        "sla": "Immediate response within 2 to 4 hours (Animal bite and anti-rabies referral)",
        "precedent": "City Health Protocol No. 2024-HP-032 (Animal bite referral and stray impounding)",
        "status": {
            "Bikol-Naga": "Kagat nin hayop: Nairekord an report mo. Dadarahon an nakagat sa Animal Bite Treatment Center para sa anti-rabies, asin ipapa-impound an hayop, susog sa {ord}.",
            "Filipino": "Kagat ng hayop: Naitala ang report mo. Dadalhin ang nakagat sa Animal Bite Treatment Center para sa anti-rabies, at ipapa-impound ang hayop, alinsunod sa {ord}.",
            "English": "Animal bite: Your report is logged. The person who was bitten goes to the Animal Bite Treatment Center for anti-rabies vaccine, and the animal will be impounded pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Dalhin agad ang nakagat sa Animal Bite Treatment Center para sa anti-rabies.",
                "Hugasin ang kagat ng umaagos na tubig at sabon habang hinihintay ang referral.",
                "Ipa-impound ang hayop sa City Veterinary Office at itala kung may bakuna ito.",
                "Irekord sa health ledger ang biktima, ang hayop, at ang oras ng kagat.",
            ],
            "Bikol-Naga": [
                "Darhon tulos an nakagat sa Animal Bite Treatment Center para sa anti-rabies.",
                "Hugasan an kagat nin nabulos na tubig asin sabon mantang pighahalat an referral.",
                "Ipa-impound an hayop sa City Veterinary Office asin itala kun igwa ining bakuna.",
                "Irekord sa health ledger an biktima, an hayop, asin an oras kan kagat.",
            ],
            "English": [
                "Take the person who was bitten to the Animal Bite Treatment Center at once for anti-rabies vaccine.",
                "Wash the bite with running water and soap while the referral is arranged.",
                "Ask the City Veterinary Office to impound the animal and record whether it was vaccinated.",
                "Enter the patient, the animal, and the time of the bite in the health ledger.",
            ],
        },
    },
    "stray": {
        "section": "7. HEALTH",
        "sla": "24 hours (Stray animal impounding)",
        "precedent": "City Health Protocol No. 2024-HP-032 (Stray animal impounding)",
        "status": {
            "Bikol-Naga": "Layas na hayop: Nairekord an report mo. Ipapaimpound an layas na hayop sa City Veterinary Office, susog sa {ord}.",
            "Filipino": "Layas na hayop: Naitala ang report mo. Ipapa-impound ang layas na hayop sa City Veterinary Office, alinsunod sa {ord}.",
            "English": "Stray animal: Your report is logged. The stray will be referred to the City Veterinary Office for impounding pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Itala kung saan huling nakita ang layas na aso o pusa.",
                "Ipaalam sa City Veterinary Office para sa impounding.",
                "Sabihan ang residente na lumayo sa hayop habang hinihintay ang team.",
                "Isara ang report kapag nakuha na ang hayop o nailipat ang referral.",
            ],
            "Bikol-Naga": [
                "Itala kun sain huri nahiling an layas na ayam o ikos.",
                "Ipaaram sa City Veterinary Office para sa impounding.",
                "Sabihon sa residente na magrayo sa hayop mantang pighahalat an team.",
                "Isara an report kun nakua na an hayop o nailipat na an referral.",
            ],
            "English": [
                "Record where the stray dog or cat was last seen.",
                "Notify the City Veterinary Office for impounding.",
                "Tell the resident to keep away from the animal while the team is coming.",
                "Close the report when the animal is collected or the referral is sent.",
            ],
        },
    },
    "assault": {
        "section": "5. SAFETY",
        "sla": "Immediate response (15 to 30 minutes BPAT / Tanod Dispatch)",
        "precedent": "Barangay Safety Incident Report #2024-SAF-067 (Weapon threat and physical injury)",
        "status": {
            "Bikol-Naga": "Peligro sa tawo: Nairekord an report mo manungod sa patalim, kulog, o atake. Ipinadara an Tanod, itatala sa blotter, asin irerefer sa PNP kun may injury, susog sa {ord}.",
            "Filipino": "Panganib sa tao: Naitala ang report mo tungkol sa patalim, sugat, o atake. Ipinadala ang Tanod, itatala sa blotter, at irerefer sa PNP kung may injury, alinsunod sa {ord}.",
            "English": "Assault: Your report of a weapon, a wound, or an attack is logged. The Tanod is sent, the blotter is opened, and an injury is referred to the PNP pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod sa loob ng 15 minuto at ilayo ang ibang residente.",
                "Dalhin sa klinika ang may sugat at itala ang injury sa blotter.",
                "I-refer sa PNP kapag may patalim, baril, o seryosong injury.",
                "Ilista ang mga saksi at ang oras, tapos sabihin sa nagrereklamo ang blotter number.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod sa laog nin 15 minutos asin ilayo an ibang residente.",
                "Darhon sa klinika an igwang lugad asin itala an injury sa blotter.",
                "I-refer sa PNP kun may patalim, baril, o grabeng injury.",
                "Ilista an mga testigo asin an oras, tapos sabihon sa nagrereklamo an blotter number.",
            ],
            "English": [
                "Send the Tanod within 15 minutes and keep other residents away.",
                "Take an injured person to the clinic and record the injury in the blotter.",
                "Refer the case to the PNP when a blade, a gun, or a serious injury is involved.",
                "List the witnesses and the time, then give the complainant the blotter number.",
            ],
        },
    },
    "hit_and_run": {
        "section": "5. SAFETY",
        "sla": "Immediate response (15 to 30 minutes BPAT / Tanod Dispatch)",
        "precedent": "Barangay Safety Incident Report (Hit-and-run and abandoned injured person)",
        "status": {
            "Bikol-Naga": "Binangga asin binayaan: Nairekord an report mo. Dadarahon an biktima sa klinika, ipapahanap an sasakyan, asin itatala sa blotter, susog sa {ord}.",
            "Filipino": "Binangga at iniwan: Naitala ang report mo. Dadalhin ang biktima sa klinika, ipahahanap ang sasakyan, at itatala sa blotter, alinsunod sa {ord}.",
            "English": "Hit-and-run: Your report is logged. The injured person goes to the clinic, the vehicle is identified for a PNP referral, and the blotter is opened pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Dalhin agad sa klinika ang tinamaan at papuntahin ang Tanod.",
                "Itala ang plaka, ang kulay, at ang direksyon ng sasakyang umalis.",
                "I-refer ang hit-and-run sa PNP at sa traffic office.",
                "Ibigay sa pamilya ang blotter number at ang pangalan ng klinikang pinagdalhan.",
            ],
            "Bikol-Naga": [
                "Darhon tulos sa klinika an tinamaan asin ipadaara an Tanod.",
                "Itala an plaka, an kolor, asin an direksyon kan sasakyan na naghali.",
                "I-refer an hit-and-run sa PNP asin sa traffic office.",
                "Itatao sa pamilya an blotter number asin an ngaran kan klinikang pinagdarahan.",
            ],
            "English": [
                "Take the injured person to the clinic at once and send the Tanod.",
                "Record the plate, the color, and the direction of the vehicle that left.",
                "Refer the hit-and-run to the PNP and the traffic office.",
                "Give the family the blotter number and the clinic where the patient was taken.",
            ],
        },
    },
    "traffic": {
        "section": "5. SAFETY",
        "sla": "1 to 2 hours (Tanod traffic control)",
        "precedent": "Barangay Safety Incident Report (Reckless driving and school-zone traffic)",
        "status": {
            "Bikol-Naga": "Trapiko: Nairekord an report mo manungod sa marikas na motor o peligro sa agihan. Ipinadara an Tanod para sa traffic control, susog sa {ord}.",
            "Filipino": "Trapiko: Naitala ang report mo tungkol sa mabilis na motor o panganib sa daan. Ipinadala ang Tanod para sa traffic control, alinsunod sa {ord}.",
            "English": "Traffic hazard: Your report of speeding or a dangerous stretch of road is logged. The Tanod is assigned to traffic control pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "I-deploy ang Tanod sa lugar na nireport, lalo na sa oras ng dismissal kung malapit sa eskwelahan.",
                "Itala ang oras, ang sasakyan, at kung may muntik nang tamaan.",
                "Magbigay ng verbal warning o i-refer sa traffic office ang paulit-ulit na speeding.",
                "Sabihin sa nagrereklamo kung anong oras muling magpapatrol.",
            ],
            "Bikol-Naga": [
                "I-deploy an Tanod sa lugar na pinagbareta, lalo na sa oras nin dismissal kun harani sa eskwelahan.",
                "Itala an oras, an sasakyan, asin kun may muntik nang tamaan.",
                "Magtao nin verbal warning o i-refer sa traffic office an paulet-ulet na speeding.",
                "Sabihon sa nagrereklamo kun anong oras liwat magpapatrol.",
            ],
            "English": [
                "Post the Tanod at the reported spot, including dismissal time when it is near a school.",
                "Record the time, the vehicle, and whether someone was nearly hit.",
                "Give a verbal warning or refer repeated speeding to the traffic office.",
                "Tell the complainant when the next patrol will pass.",
            ],
        },
    },
    "obstruction": {
        "section": "3. INFRASTRUCTURE",
        "sla": "24 hours (Clear the blocked sidewalk or easement)",
        "precedent": "Barangay Infrastructure Resolution #2024-INF-045 (Sidewalk and easement clearance)",
        "status": {
            "Bikol-Naga": "Nakasalakay sa agihan: Nairekord an report mo manungod sa barong, easement, o bangketa na natakpan. Papahaleon an nakasalakay, susog sa {ord}.",
            "Filipino": "Nakaharang sa daan: Naitala ang report mo tungkol sa barong, easement, o bangketa na natakpan. Papalayasin ang nakaharang, alinsunod sa {ord}.",
            "English": "Blocked path: Your report of a structure or vehicle blocking the sidewalk or easement is logged. The obstruction will be cleared pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Ipasuri ang barong, easement, o sasakyang nakaharang sa sidewalk sa loob ng 24 oras.",
                "Maglagay ng hazard cone habang hindi makadaan ang tao.",
                "Magbigay ng notice sa may-ari na alisin ang nakaharang.",
                "I-verify na bukas na ang agihan at isara ang report.",
            ],
            "Bikol-Naga": [
                "Ipasiyasat an barong, easement, o sasakyan na nakasalakay sa sidewalk sa laog nin 24 oras.",
                "Magbugtak nin hazard cone mantang dai makakaagi an tawo.",
                "Magtao nin notice sa kagsadiri na halion an nakasalakay.",
                "I-verify na bukas na an agihan asin isara an report.",
            ],
            "English": [
                "Inspect the structure or vehicle blocking the sidewalk or easement within 24 hours.",
                "Place hazard cones while people cannot pass.",
                "Give the owner a notice to remove the obstruction.",
                "Confirm that the path is open and close the report.",
            ],
        },
    },
    "boundary": {
        "section": "8. DISPUTE",
        "sla": "Summons (KP Form No. 9) served within 3 to 5 working days",
        "precedent": "Barangay Settlement Record Case #2024-KP-055 (Moved mohon and boundary dispute)",
        "status": {
            "Bikol-Naga": "Mohon asin boundary: Nairekord an report mo manungod sa inusog na mohon. Igwa nin KP Form No. 7 asin patawag para sa mediation, susog sa {ord}.",
            "Filipino": "Mohon at boundary: Naitala ang report mo tungkol sa inusog na mohon. May KP Form No. 7 at patawag para sa mediation, alinsunod sa {ord}.",
            "English": "Boundary marker: Your report of a moved mohon is logged. KP Form No. 7 is opened and a summons is issued for mediation pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Itala sa Lupon docket ang inusog na mohon at gumawa ng KP Form No. 7.",
                "Huwag galawin ang natitirang marker hanggang sa inspeksyon.",
                "Mag-issue ng KP Form No. 9 sa kabilang partido sa loob ng 3 hanggang 5 araw.",
                "Itakda ang mediation at, kung kailangan, hingin ang survey sa City Engineering Office.",
            ],
            "Bikol-Naga": [
                "Itala sa Lupon docket an inusog na mohon asin gibuhon an KP Form No. 7.",
                "Dai pag-usogon an natadang marker sagkod an inspeksyon.",
                "Mag-issue nin KP Form No. 9 sa ibong na partido sa laog nin 3 sagkod 5 aldaw.",
                "Itakda an mediation asin, kun kaipuhan, hagadon an survey sa City Engineering Office.",
            ],
            "English": [
                "Enter the moved mohon in the Lupon docket and prepare KP Form No. 7.",
                "Leave the remaining marker in place until the inspection.",
                "Issue KP Form No. 9 to the other party within 3 to 5 days.",
                "Set the mediation and, when needed, ask the City Engineering Office for a survey.",
            ],
        },
    },
    "trespass": {
        "section": "8. DISPUTE",
        "sla": "Within 24 hours (Tanod verification and KP summons)",
        "precedent": "Barangay Settlement Record (Trespass into a dwelling or compound)",
        "status": {
            "Bikol-Naga": "Pagsulod sa harong: Nairekord an report mo. Ipinadara an Tanod para sa blotter asin KP summons, susog sa {ord}.",
            "Filipino": "Papasok sa bahay: Naitala ang report mo. Ipinadala ang Tanod para sa blotter at KP summons, alinsunod sa {ord}.",
            "English": "Trespass: Your report of a forced entry into the house or compound is logged. The Tanod will blotter it and a KP summons will follow pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod at itala sa blotter ang oras ng pagpasok.",
                "Tingnan kung may sira sa pinto, kandado, o bakod.",
                "Mag-issue ng KP Form No. 7 at ng patawag sa taong pumasok.",
                "I-refer sa PNP kapag may pananakot o ayaw umalis.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod asin itala sa blotter an oras kan pagsulod.",
                "Hilingon kun may sira sa pinto, kandado, o bakod.",
                "Mag-issue nin KP Form No. 7 asin nin patawag sa tawong naglaog.",
                "I-refer sa PNP kun may pananakot o habo maghali.",
            ],
            "English": [
                "Send the Tanod and record the time of the entry in the blotter.",
                "Check whether the door, lock, or fence was damaged.",
                "Issue KP Form No. 7 and a summons to the person who entered.",
                "Refer the case to the PNP when there is a threat or the person refuses to leave.",
            ],
        },
    },
    "defamation": {
        "section": "9. DISPUTE",
        "sla": "Summons (KP Form No. 9) served within 3 to 5 working days",
        "precedent": "Barangay Settlement Record (Oral defamation and public insult)",
        "status": {
            "Bikol-Naga": "Panlalait: Nairekord an report mo manungod sa panlalait o tsismis. Igwa nin KP Form No. 7 para sa mediation, susog sa {ord}.",
            "Filipino": "Panlalait: Naitala ang report mo tungkol sa panlalait o tsismis. May KP Form No. 7 para sa mediation, alinsunod sa {ord}.",
            "English": "Defamation: Your report of a public insult or rumor is logged. KP Form No. 7 is opened for mediation pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Isulat sa KP Form No. 7 ang sinabing panlalait, kung saan, at kung sino ang nakarinig.",
                "Hingin ang pangalan ng mga saksi o ang kopya ng post kung nasa social media.",
                "Mag-issue ng KP Form No. 9 para sa mediation.",
                "Itala ang resulta ng mediation o ang Certificate to File Action kung walang ayos.",
            ],
            "Bikol-Naga": [
                "Isurat sa KP Form No. 7 an sinabing panlalait, kun sain, asin kun siisay an nakadangog.",
                "Hagadon an ngaran kan mga testigo o an kopya kan post kun yaon sa social media.",
                "Mag-issue nin KP Form No. 9 para sa mediation.",
                "Itala an resulta kan mediation o an Certificate to File Action kun mayong ayos.",
            ],
            "English": [
                "Write on KP Form No. 7 the insult, the place, and who heard it.",
                "Ask for the witnesses or a copy of the post when it is on social media.",
                "Issue KP Form No. 9 for mediation.",
                "Record the mediation result, or the Certificate to File Action when there is no settlement.",
            ],
        },
    },
    "debt": {
        "section": "9. DISPUTE",
        "sla": "Summons (KP Form No. 9) served within 3 to 5 working days",
        "precedent": "Barangay Settlement Record Case #2024-KP-078 (Unpaid loan mediation)",
        "status": {
            "Bikol-Naga": "Utang: Nairekord an report mo manungod sa utang na dai nabayadan. Igwa nin KP mediation asin schedule nin bayad, susog sa {ord}.",
            "Filipino": "Utang: Naitala ang report mo tungkol sa utang na hindi nabayaran. May KP mediation at schedule ng bayad, alinsunod sa {ord}.",
            "English": "Unpaid debt: Your report is logged. KP mediation is set and a payment schedule can be written in the settlement pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Kunin ang kopya ng kasunduan o promissory note at ilagay sa KP Form No. 7.",
                "Mag-issue ng KP Form No. 9 sa nangutang.",
                "Sa mediation, isulat ang halaga at ang petsa ng bayad sa kasunduan.",
                "Kapag walang ayos, ihanda ang Certificate to File Action.",
            ],
            "Bikol-Naga": [
                "Kuahon an kopya kan kasuratan o promissory note asin ibugtak sa KP Form No. 7.",
                "Mag-issue nin KP Form No. 9 sa nangutang.",
                "Sa mediation, isurat an kantidad asin an petsa nin bayad sa kasunduan.",
                "Kun mayong ayos, andamon an Certificate to File Action.",
            ],
            "English": [
                "Take a copy of the note or agreement and attach it to KP Form No. 7.",
                "Issue KP Form No. 9 to the person who owes the money.",
                "At mediation, write the amount and the payment date into the settlement.",
                "When there is no settlement, prepare the Certificate to File Action.",
            ],
        },
    },
    "coercion": {
        "section": "8. DISPUTE",
        "sla": "Within 24 hours (Tanod verification and KP summons)",
        "precedent": "Barangay Settlement Record (Coercion and blocked access)",
        "status": {
            "Bikol-Naga": "Panggigipit: Nairekord an report mo manungod sa pagharang o pagpuwersa. Ipinadara an Tanod asin igwa nin KP summons, susog sa {ord}.",
            "Filipino": "Panggigipit: Naitala ang report mo tungkol sa pagharang o pagpuwersa. Ipinadala ang Tanod at may KP summons, alinsunod sa {ord}.",
            "English": "Coercion: Your report of a blocked door or a forced demand is logged. The Tanod will verify it and a KP summons will be issued pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod at itala kung ano ang hinarang o pinuwersa.",
                "Alisin ang troso o harang kung delikado ang labasan.",
                "Mag-issue ng KP Form No. 7 at ng patawag.",
                "I-refer sa PNP kapag may pananakot na may armas o ayaw umalis ang harang.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod asin itala kun ano an hinarang o pinuwersa.",
                "Halion an troso o harang kun delikado an labasan.",
                "Mag-issue nin KP Form No. 7 asin nin patawag.",
                "I-refer sa PNP kun may pananakot na may armas o habo maghali an harang.",
            ],
            "English": [
                "Send the Tanod and record what was blocked or what the person was forced to do.",
                "Remove a beam or barrier when the exit is unsafe.",
                "Issue KP Form No. 7 and a summons.",
                "Refer the case to the PNP when the threat includes a weapon or the barrier stays up.",
            ],
        },
    },
    "child_welfare": {
        "section": "10. GENERAL",
        "sla": "Immediate Front Desk Triage within 1 hour",
        "precedent": "Barangay Council for the Protection of Children referral",
        "status": {
            "Bikol-Naga": "Aki na binayaan: Nairekord an report mo. Irerefer ini sa BCPC asin CSWDO, asin itatala sa blotter, susog sa {ord}.",
            "Filipino": "Batang iniwan: Naitala ang report mo. Irerefer ito sa BCPC at CSWDO, at itatala sa blotter, alinsunod sa {ord}.",
            "English": "Child left without a guardian: Your report is logged. It is referred to the BCPC and CSWDO, and a blotter is opened pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Papuntahin ang Tanod at dalhin ang bata sa ligtas na lugar sa barangay hall.",
                "I-refer agad sa Barangay Council for the Protection of Children at sa CSWDO.",
                "Itala sa blotter ang oras, ang lugar, at kung sino ang huling kasama ng bata.",
                "Huwag ilabas ang pangalan ng bata sa public notice.",
            ],
            "Bikol-Naga": [
                "Ipadaara an Tanod asin darhon an aki sa seguradong lugar sa barangay hall.",
                "I-refer tulos sa Barangay Council for the Protection of Children asin sa CSWDO.",
                "Itala sa blotter an oras, an lugar, asin kun siisay an huring kaibanan kan aki.",
                "Dai iluwas an ngaran kan aki sa public notice.",
            ],
            "English": [
                "Send the Tanod and bring the child to a safe room at the barangay hall.",
                "Refer the case at once to the Barangay Council for the Protection of Children and to the CSWDO.",
                "Record the time, the place, and who was last with the child.",
                "Keep the child's name off any public notice.",
            ],
        },
    },
    "deceit": {
        "section": "9. DISPUTE",
        "sla": "24 to 48 hours (Blotter and document preservation)",
        "precedent": "Barangay blotter referral for alleged fraud or a bounced check",
        "status": {
            "Bikol-Naga": "Pandaya o tseke: Nairekord an report mo. Itaan an resibo o tseke, itala sa blotter, asin i-refer sa PNP, susog sa {ord}.",
            "Filipino": "Pandaya o tseke: Naitala ang report mo. Itatabi ang resibo o tseke, itatala sa blotter, at ire-refer sa PNP, alinsunod sa {ord}.",
            "English": "Alleged fraud: Your report is logged. The receipt or check is kept, a blotter is opened, and the case is referred to the PNP pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Kunin at i-photocopy ang resibo, tseke, o chat na pruweba. Ibalik ang original sa nagrereklamo.",
                "Itala sa blotter ang halaga, ang petsa, at ang pangalan ng taong sinisingil.",
                "I-refer sa PNP ang pekeng dokumento, ang tumalbog na tseke, o ang hindi nagbabalik na bayad.",
                "Sabihin sa nagrereklamo ang blotter number at ang opisina ng referral.",
            ],
            "Bikol-Naga": [
                "Kuahon asin i-photocopy an resibo, tseke, o chat na pruweba. Ibalik an original sa nagrereklamo.",
                "Itala sa blotter an kantidad, an petsa, asin an ngaran kan tawong pigtutumangan.",
                "I-refer sa PNP an pekeng dokumento, an tumalbog na tseke, o an bayad na dai nagbalik.",
                "Sabihon sa nagrereklamo an blotter number asin an opisina kan referral.",
            ],
            "English": [
                "Copy the receipt, the check, or the chat, and return the original to the complainant.",
                "Record the amount, the date, and the name of the person complained of in the blotter.",
                "Refer a fake document, a bounced check, or a payment that was not returned to the PNP.",
                "Give the complainant the blotter number and the office that received the referral.",
            ],
        },
    },
    "certificate": {
        "section": "10. GENERAL",
        "sla": "24 to 48 hours (Barangay Citizen's Charter SLA)",
        "precedent": "Barangay Citizen Grievance & Administrative Redressal Record #2024-ADM-003",
        "status": {
            "Bikol-Naga": "Clearance o indigency: Nairekord an kahagadan mo. I-verify an residency asin ihanda an dokumento para sa pirma, susog sa {ord}.",
            "Filipino": "Clearance o indigency: Naitala ang hiling mo. I-verify ang residency at ihanda ang dokumento para sa pirma, alinsunod sa {ord}.",
            "English": "Certificate request: Your request is logged. Residency is checked and the document is prepared for signature pursuant to {ord}.",
        },
        "steps": {
            "Filipino": [
                "Tingnan sa front desk kung clearance, indigency, o residency ang hinihingi.",
                "I-verify ang pangalan sa barangay masterlist.",
                "Ihanda ang dokumento para sa pirma ng Punong Barangay.",
                "I-release ito sa loob ng Citizen's Charter at itala ang transaksyon.",
            ],
            "Bikol-Naga": [
                "Hilingon sa front desk kun clearance, indigency, o residency an hinahagad.",
                "I-verify an ngaran sa barangay masterlist.",
                "Andamon an dokumento para sa pirma kan Punong Barangay.",
                "I-release ini sa laog kan Citizen's Charter asin itala an transaksyon.",
            ],
            "English": [
                "Check at the front desk whether the request is for a clearance, an indigency certificate, or proof of residency.",
                "Verify the name against the barangay masterlist.",
                "Prepare the document for the Punong Barangay's signature.",
                "Release it within the Citizen's Charter time and record the transaction.",
            ],
        },
    },
    "admin": {
        "section": "10. GENERAL",
        "steps": {
            "Filipino": [
                "Itala sa front desk ang hinihinging serbisyo o inquiry.",
                "Tukuyin kung aling opisina ang may hawak ng hiling.",
                "Sabihin ang oras ng release ayon sa Citizen's Charter.",
                "Ibigay ang reference number ng transaksyon.",
            ],
            "Bikol-Naga": [
                "Itala sa front desk an hinahagad na serbisyo o inquiry.",
                "Tubaron kun arin na opisina an igwa kan kahagadan.",
                "Sabihon an oras nin release susog sa Citizen's Charter.",
                "Itatao an reference number kan transaksyon.",
            ],
            "English": [
                "Record the requested service or inquiry at the front desk.",
                "Identify which office handles the request.",
                "Tell the resident the release time in the Citizen's Charter.",
                "Give the transaction reference number.",
            ],
        },
    },
}


def generate_action_plan(
    complaint_text: str,
    sector: str,
    priority: str,
    query_engine = None,
    case_code: str = "",
    complainant_id: str = "Resident_XXXX",
    reply_language: str | None = None,
) -> dict:
    """
    Synthesizes an actionable Barangay Officer decision support plan
    backed by Naga City Ordinances and SOPs retrieved from knowledge base,
    strictly matching the complaint sector and sub-topic.
    """
    if query_engine is not None:
        set_query_engine(query_engine)

    # Parameter swap resilience (e.g. if called as generate_action_plan(sector, text, priority))
    known_sectors = {
        "Public Infrastructure", "Infrastructure",
        "Public Safety", "Safety",
        "Health & Sanitation", "Health",
        "Peace & Order", "Peace and Order",
        "Others / General", "Others", "General", "Dispute"
    }
    if complaint_text in known_sectors and sector not in known_sectors:
        complaint_text, sector = sector, complaint_text

    # Normalize sector to manuscript 5 sectors
    sec_norm = sector.strip()
    if sec_norm in ("Health", "Health & Sanitation"):
        sector = "Health & Sanitation"
    elif sec_norm in ("Infrastructure", "Public Infrastructure"):
        sector = "Public Infrastructure"
    elif sec_norm in ("Safety", "Public Safety"):
        sector = "Public Safety"
    elif sec_norm in ("Dispute", "Peace & Order", "Peace and Order"):
        sector = "Peace & Order"
    elif sec_norm in ("General", "Others / General", "Others/General", "General / Others"):
        sector = "Others / General"

    sections, vectorizer, doc_matrix = get_rag_search_engine()

    def get_section_sector(sec_text: str) -> str:
        header = sec_text.splitlines()[0].upper() if sec_text else ""
        if any(k in header for k in ["1. INFRASTRUCTURE", "2. INFRASTRUCTURE", "3. INFRASTRUCTURE"]):
            return "Public Infrastructure"
        if any(k in header for k in ["5. SAFETY", "8. SAFETY", "PUBLIC SAFETY"]):
            return "Public Safety"
        if any(k in header for k in ["6. HEALTH", "7. HEALTH"]):
            return "Health & Sanitation"
        if any(k in header for k in ["4. SAFETY: PEACE", "8. DISPUTE", "9. DISPUTE"]):
            return "Peace & Order"
        if any(k in header for k in ["10. GENERAL", "CITIZEN"]):
            return "Others / General"
        return "Others / General"

    sector_filtered_sections = [
        sec for sec in sections if get_section_sector(sec) == sector
    ]
    if not sector_filtered_sections:
        sector_filtered_sections = sections

    # Keyword sub-topic routing first so ordinance/steps match the complaint,
    # even if Chroma MiniLM returns a same-sector but wrong ordinance.
    best_sec = ""
    c_lower = complaint_text.lower()
    topic = _action_topic(sector, complaint_text)
    pack = _ACTION_TOPICS.get(topic)
    if pack and pack.get("section"):
        sec_matches = [s for s in sections if pack["section"] in s]
        if sec_matches:
            best_sec = sec_matches[0]
    if not best_sec and not (pack and pack.get("ordinance")) and sector == "Public Infrastructure":
        if any(w in c_lower for w in ["street light", "streetlight", "ilaw", "poste", "bumbilya", "pundido", "kuryente", "casureco"]):
            sec_matches = [s for s in sector_filtered_sections if "1. INFRASTRUCTURE" in s]
            if sec_matches:
                best_sec = sec_matches[0]
        elif any(w in c_lower for w in ["kanal", "estero", "barado", "basura", "drainage", "declog", "garbage"]):
            sec_matches = [s for s in sector_filtered_sections if "2. INFRASTRUCTURE" in s]
            if sec_matches:
                best_sec = sec_matches[0]
        elif any(w in c_lower for w in ["kalsada", "dalan", "tinampo", "tulay", "bridge", "lubak", "manhole", "daan", "raot", "road"]):
            sec_matches = [s for s in sector_filtered_sections if "3. INFRASTRUCTURE" in s]
            if sec_matches:
                best_sec = sec_matches[0]
    elif not best_sec and not (pack and pack.get("ordinance")) and sector == "Health & Sanitation":
        if any(w in c_lower for w in ["ido", "idu", "ayam", "kagat", "rabies", "gadan", "patay", "bangkay", "dead", "carcass", "dog", "aso"]):
            sec_matches = [s for s in sector_filtered_sections if "7. HEALTH" in s]
            if sec_matches:
                best_sec = sec_matches[0]
        elif any(w in c_lower for w in ["dengue", "lamok", "fogging", "misting", "larvicidal"]):
            sec_matches = [s for s in sector_filtered_sections if "6. HEALTH" in s]
            if sec_matches:
                best_sec = sec_matches[0]
        elif any(w in c_lower for w in ["basura", "garbage", "uncollected", "kalat", "udo", "orig", "mabataon", "palinigan", "septic", "baho"]):
            sec_matches = [s for s in sector_filtered_sections if "6. HEALTH" in s]
            if sec_matches:
                best_sec = sec_matches[0]
    elif not best_sec and not (pack and pack.get("ordinance")) and sector == "Peace & Order":
        if any(w in c_lower for w in ["videoke", "karaoke", "ingay", "ribok", "karibokan", "curfew", "patugtog", "sound", "inuman"]):
            sec_matches = [s for s in sector_filtered_sections if "4. SAFETY" in s or "VIDEOKE" in s]
            if sec_matches:
                best_sec = sec_matches[0]
        elif any(w in c_lower for w in ["utang", "loan", "pera", "boundary", "bakod", "lote", "tsismis", "patawag", "summons", "lupon", "kp form", "alitan", "kapitbahay", "kataid"]):
            sec_matches = [s for s in sector_filtered_sections if "8. DISPUTE" in s or "9. DISPUTE" in s]
            if sec_matches:
                best_sec = sec_matches[0]
    elif not best_sec and not (pack and pack.get("ordinance")) and sector == "Public Safety":
        # A fallen pole is a safety hazard, but the curfew ordinance is the wrong excerpt.
        if any(w in c_lower for w in ["poste", "streetlight", "bumbilya", "kuryente"]):
            sec_matches = [s for s in sections if "1. INFRASTRUCTURE" in s]
        elif any(w in c_lower for w in ["baha", "bumaha", "flood", "puno", "nakalawit", "kable", "cable", "live wire"]):
            sec_matches = [s for s in sections if "3. INFRASTRUCTURE" in s or "5. SAFETY" in s]
        elif any(w in c_lower for w in ["madilim", "madulom", "iirom", "dilim", "unlit", "walang ilaw"]):
            sec_matches = [s for s in sections if "1. INFRASTRUCTURE" in s]
        else:
            sec_matches = [s for s in sector_filtered_sections if "5. SAFETY" in s]
        if sec_matches:
            best_sec = sec_matches[0]
    elif not best_sec and not (pack and pack.get("ordinance")) and sector == "Others / General":
        sec_matches = [s for s in sector_filtered_sections if "10. GENERAL" in s]
        if sec_matches:
            best_sec = sec_matches[0]

    if not best_sec and not (pack and pack.get("ordinance")):
        best_sec = chromadb_semantic_search(complaint_text, sector=sector, n_results=3)

    if not best_sec and not (pack and pack.get("ordinance")) and sector_filtered_sections:
        try:
            sub_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            sub_mat = sub_vec.fit_transform(sector_filtered_sections)
            q_vec = sub_vec.transform([complaint_text])
            sims = cosine_similarity(q_vec, sub_mat)[0].copy()
            c_words = [w.strip(".,!?\"'():;") for w in complaint_text.lower().split() if len(w) >= 3]
            for idx, sec in enumerate(sector_filtered_sections):
                sec_lower = sec.lower()
                overlap = sum(1 for w in c_words if w in sec_lower)
                sims[idx] += overlap * 0.15
            best_idx = int(sims.argmax())
            best_sec = sector_filtered_sections[best_idx]
        except Exception:
            best_sec = sector_filtered_sections[0] if sector_filtered_sections else ""

    # 2. Parse Ordinance Title
    ord_match = re.search(r"\[(?:Ordinance|Law)\]:\s*([^\n\r]+)", best_sec) if best_sec else None
    if ord_match:
        ordinance_title = ord_match.group(1).strip()
    else:
        if sector == "Public Safety":
            ordinance_title = "Barangay Public Safety & Emergency Response Code (BPAT Protocol)"
        elif sector == "Public Infrastructure":
            ordinance_title = "Barangay Public Infrastructure & Streetlight Maintenance Protocol"
        elif sector == "Health & Sanitation":
            ordinance_title = "Barangay Sanitation, Vector Control & Health Center Protocol"
        elif sector == "Peace & Order":
            ordinance_title = "Barangay Anti-Noise Disturbance Regulation / RA 7160 Katarungang Pambarangay"
        else:
            ordinance_title = "Barangay Citizen's Charter & Administrative Services Protocol"

    # 3. Parse Precedent Citation
    prec_match = re.search(r'Precedent Reference:\s*"([^"]+)"', best_sec) if best_sec else None
    if prec_match:
        precedent_citation = prec_match.group(1).strip()
    else:
        if sector == "Public Safety":
            precedent_citation = "Barangay Public Safety Record #SF-019 (Emergency Hazard Mitigation and Rapid Tanod Response)"
        elif sector == "Public Infrastructure":
            precedent_citation = "Barangay Infrastructure Resolution #INF-088 (Local Streetlight & Road Restoration Protocol)"
        elif sector == "Health & Sanitation":
            precedent_citation = "Barangay Health Protocol #HP-015 (Purok Dengue Misting and Sanitation Action)"
        elif sector == "Peace & Order":
            precedent_citation = "Barangay Lupon Conciliation Record #KP-042 (Community Dispute Mediation Protocol)"
        else:
            precedent_citation = "Barangay Citizen Grievance & Administrative Redressal Record #ADM-003"

    if pack and pack.get("precedent"):
        precedent_citation = pack["precedent"]
    if pack and pack.get("ordinance") and not (best_sec and pack.get("section") and pack["section"] in best_sec):
        ordinance_title = pack["ordinance"]

    sla = pack.get("sla") if pack and pack.get("sla") else get_sla(sector, priority)
    department = DEPT_MAP.get(sector, DEPT_MAP["Others / General"])
    t_lower = complaint_text.lower()
    steps_localized = False
    language = canonical_reply_language(reply_language, complaint_text)

    # 4. Tailored Step-by-Step Officer Action Protocol
    if pack:
        steps = list(pack["steps"].get(language) or pack["steps"]["English"])
        steps_localized = True
    elif sector == "Public Infrastructure":
        if any(k in t_lower for k in ["ilaw", "light", "street light", "streetlight", "poste", "bumbilya", "pundido", "kuryente"]):
            steps = [
                "Inspection & Triage: Deploy Barangay Committee on Infrastructure to inspect the reported fixture within target SLA.",
                "Hazard Mitigation: If pedestrian path or bridge is dark, set up temporary solar hazard markers and high-visibility cones.",
                "Fixture Replacement: Coordinate replacement of defective LED lighting fixtures, wiring, or bulbs with the utility maintenance crew.",
                "Verification & Resolution: Perform nighttime illumination inspection with purok leader and mark ticket resolved in database."
            ]
        elif any(k in t_lower for k in ["basura", "kanal", "estero", "barado", "dumi", "drainage", "declog", "garbage"]):
            steps = [
                "Sanitation Dispatch: Deploy Barangay Sanitation Committee and clean-up crew to inspect canal blockage within 24 hours.",
                "Declogging & Debris Hauling: Unclog obstructed drainage canal, clear silt/solid waste, and coordinate hauling truck with Municipal Environment Office.",
                "Environmental Enforcement: Issue official citation warning to adjacent residents under Local Anti-Dumping & Solid Waste Management Code.",
                "Waterflow Verification: Verify unobstructed rainwater run-off post-declogging to prevent residential localized flooding."
            ]
        else:
            steps = [
                "Hazard Inspection: Deploy Barangay Committee on Infrastructure to inspect the reported road hazard or pavement within 24 hours.",
                "Accident Prevention: Deploy temporary safety hazard markers (high-visibility warning cones, caution tape, or warning lights).",
                "Agency Referral: Issue urgent coordination endorsement to Municipal Engineering Office (MEO) or DPWH for structural repair.",
                "Verification & Closure: Conduct post-repair inspection with reporting resident and update status to 'Resolved' in database."
            ]

    elif sector == "Public Safety":
        if any(k in t_lower for k in ["poste", "streetlight", "bumbilya"]):
            pole_language = canonical_reply_language(reply_language, complaint_text)
            if pole_language == "Filipino":
                steps = [
                    "Ipadala ang naka-duty na Tanod sa natumbang poste sa loob ng 15 minuto, at ilayo ang mga residente sa mga kawad.",
                    "Lagyan ng hazard cone at caution tape ang paligid ng poste at ang kalsadang katabi nito.",
                    "Ipasa ang natumbang poste sa Barangay Infrastructure Committee at sa CASURECO II para iangat at ayusin.",
                    "Itala sa blotter ang lugar, ang sira, at ang oras, tapos sabihin sa residente kapag malinis na ang daan.",
                ]
                steps_localized = True
            elif pole_language == "Bikol-Naga":
                steps = [
                    "Ipadaara an naka-duty na Tanod sa natumbang poste sa laog nin 15 minutos, asin ilayo an mga residente sa mga kawad.",
                    "Lagyan nin hazard cone asin caution tape an palibot kan poste asin an kalsadang kataid kaini.",
                    "Ipasa an natumbang poste sa Barangay Infrastructure Committee asin sa CASURECO II tanganing iangat asin ayuson.",
                    "Itala sa blotter an lugar, an sira, asin an oras, tapos sabihon sa residente kun malinis na an dalan.",
                ]
                steps_localized = True
            else:
                steps = [
                    "Send the on-duty Tanod to the fallen pole within 15 minutes and keep residents away from the wires.",
                    "Place hazard cones and caution tape around the fallen pole and the road beside it.",
                    "Endorse the fallen pole to the Barangay Infrastructure Committee and CASURECO II for lifting and repair.",
                    "Record the place, the damage, and the time in the barangay blotter, then tell the resident when the path is clear.",
                ]
        elif any(k in t_lower for k in ["nakalawit", "kable", "cable", "live wire"]):
            steps = [
                "Keep people away from the dangling cable and send the Tanod to the site within 15 minutes.",
                "Mark the cable with hazard cones and do not let residents touch the wire.",
                "Call CASURECO II to isolate and repair the line.",
                "Record the incident in the blotter and clear the marker only after the line is safe."
            ]
        elif any(k in t_lower for k in ["baha", "bumaha", "flood"]):
            steps = [
                "Send the Tanod to the flooded stretch and move residents away from the deep water.",
                "Close the flooded road with cones and caution tape.",
                "Report the flood depth and location to the barangay disaster team.",
                "Record the report and reopen the road only after the water has gone down."
            ]
        elif any(k in t_lower for k in ["madilim", "madulom", "iirom", "dilim", "unlit", "walang ilaw"]):
            steps = [
                "Inspect the dark stretch of road within the target response time.",
                "Put temporary warning lights or cones where people are walking.",
                "Endorse the broken or missing light to the Infrastructure Committee and CASURECO II.",
                "Check the road again at night and close the report when it is lit."
            ]
        else:
            steps = [
                "Emergency Dispatch: Mobilize on-duty Tanods and BPAT patrol unit to site within 15 minutes to de-escalate situation.",
                "Hazard Assessment: Secure perimeter, clear residents from active physical, fire, or electrical hazards, and set up hazard cones.",
                "Blotter Recording: Document complete incident timeline, witness testimonies, and damage in Barangay Police Blotter.",
                "Escalation Protocol: If physical injuries, fire, or live wires were involved, immediately escalate to Local Police Station (PNP) or Fire Bureau."
            ]

    elif sector == "Peace & Order":
        if any(k in t_lower for k in ["videoke", "karaoke", "ingay", "ribok", "karibokan", "curfew", "patugtog", "sound", "inuman"]):
            steps = [
                "Triage & Dispatch: Dispatch on-duty Barangay Peacekeeping Action Team (BPAT) or Tanod to site within 15 minutes.",
                "Sound Verification: Measure noise disturbance, verify compliance with 10:00 PM quiet hours, and issue official verbal warning.",
                "Blotter Logging: Record incident and respondent details in the Barangay Police Blotter.",
                "Mediation Escalation: For repeated offenses, issue KP Form No. 9 Summons before the Lupon Tagapamayapa."
            ]
        else:
            steps = [
                "Docket Entry & KP Form 7: Record dispute in Lupon Docket and auto-generate official KP Form No. 7 (Sumbong ng Maysumbong).",
                "Summons Issuance (KP Form 9): Punong Barangay issues formal summons to respondent within 3 to 5 working days (RA 7160 Sec. 410).",
                "1st Mediation Hearing: Convene both parties before the Punong Barangay / Lupon Chairman within 15 days to reach an Amicable Settlement.",
                "Pangkat or Certification: If conciliation fails after 15 days, constitute 3-member Pangkat ng Tagapagkasundo or issue Certificate to File Action (KP Form 20)."
            ]

    elif sector == "Health & Sanitation":
        if any(k in t_lower for k in ["gadan", "patay", "bangkay", "ido", "idu", "ayam", "rabies", "kagat", "dead", "carcass", "dog", "aso"]):
            steps = [
                "Sanitary Containment: Deploy Barangay Sanitation Workers with protective PPE within 4 to 6 hours.",
                "Deep Burial / Disinfection: Apply chlorinated lime and execute deep sanitary burial of animal carcass pursuant to Health Code.",
                "Rabies & Animal Control: Coordinate with Municipal Veterinary Office for impounding stray animals in the purok.",
                "Victim Referral: If animal bite occurred, immediately refer patient to Municipal Animal Bite Treatment Center for anti-rabies vaccination."
            ]
        elif any(k in t_lower for k in [
            "udo", "udu", "umudo", "dumi", "ati", "tai", "tae", "basura", "kalat",
            "baho", "mabaho", "parong", "amoy", "nangangamoy", "septic", "poso",
            "laboy", "sanitation", "sanitasyon", "palinisan", "palinis", "linis",
            "excrement", "sewage", "nuisance", "garbage", "uncollected", "trash",
        ]):
            steps = [
                "Sanitary Inspection: Deploy the Barangay Sanitation Committee and BHW to inspect the unsanitary condition within 24 hours.",
                "Nuisance Abatement Notice: Serve a written sanitary order on the responsible household to clear the stagnant waste or excrement within 48 hours (City Health Ordinance No. 2019-011).",
                "Disinfection & Hauling: Apply chlorinated lime on the affected area and coordinate residual waste hauling with the City Environment & Natural Resources Office (CENRO).",
                "Animal & Vector Control: If livestock waste is the source, coordinate pen relocation or impounding with the City Veterinary Office, and conduct residual misting to stop fly and rodent breeding.",
                "Verification & Closure: Re-inspect the site, record compliance in the barangay health ledger, and mark the ticket resolved."
            ]
        elif any(k in t_lower for k in ["dengue", "lamok", "fogging", "misting", "larvicidal"]):
            steps = [
                "BHW Deployment: Mobilize Barangay Health Workers (BHW) and BHERT for Aksyon 4S search-and-destroy inspection within 24 hours.",
                "Vector Control: Coordinate scheduled chemical misting or larvicidal treatment with the Municipal Health Office (MHO).",
                "Medical Assistance: Direct symptomatic residents to the Barangay Health Center for free NS1 Dengue Rapid Testing.",
                "Purok Surveillance: Maintain active fever tracking in the purok cluster and log resolution in barangay health ledger."
            ]
        else:
            steps = [
                "Health Station Triage: BHW front desk receives resident and checks vital signs at Barangay Health Station.",
                "Medicine Dispensing: Check inventory and dispense available maintenance medications or oral rehydration salts.",
                "Doctor Referral: Schedule patient for the visiting Municipal Health Physician consultation on weekly clinic hours.",
                "Follow-up Monitoring: Log patient case number in health center ledger for community wellness tracking."
            ]

    else:  # Others / General
        steps = [
            "Front Desk Triage: Front Desk Officer reviews applicant documentation under the Anti-Padrino chronological queue.",
            "Eligibility Verification: Validate residency status against the Barangay Masterlist or indigent record ledger.",
            "Document Endorsement: Prepare Certificate of Indigency, Barangay Clearance, or Jobseeker Certificate for Punong Barangay signature.",
            "Issuance & Archiving: Release official document to resident within Citizen's Charter SLA and log transaction in database."
        ]

    # 5. Clean Excerpt
    clean_excerpt = ""
    if best_sec:
        lines = [l.strip() for l in best_sec.splitlines() if l.strip() and not l.startswith("===")]
        clean_excerpt = "\n".join(lines[:6])

    # 6. Automated KP Form 7 Trigger (For Peace & Order / Disputes / Summons complaints)
    kp_form_data = None
    is_dispute = (sector == "Peace & Order") or any(
        w in t_lower for w in [
            "summon", "patawag", "lupon", "kp form", "kp form 7", "kp form no. 7",
            "kapitbahay", "inirereklamo", "irereklamo", "ireklamo", "ipabarangay",
            "alitan", "sumbong", "utang", "paninirang-puri", "boundary", "bakod"
        ]
    )
    if is_dispute and sector not in ["Public Infrastructure", "Health & Sanitation"]:
        kp_form_data = generate_kp_form_7(complaint_text, case_code=case_code, complainant_id=complainant_id)

    # 7. Compute actual RAGAS metrics (replacing hardcoded values)
    # Prepare context and answer for RAGAS evaluation
    rag_contexts = [best_sec] if best_sec else []
    rag_answer = f"Ordinance: {ordinance_title}\nPrecedent: {precedent_citation}\nDepartment: {department}\nSLA: {sla}\nSteps: {'; '.join(steps)}"

    llm_steps = None
    excerpt_tokens = _tokens(clean_excerpt)
    complaint_tokens = _expand(_tokens(complaint_text))
    excerpt_on_topic = bool(excerpt_tokens and complaint_tokens and (excerpt_tokens & complaint_tokens))
    if excerpt_on_topic and not steps_localized:
        llm_steps = _llama3_reason(
            complaint_text, sector, clean_excerpt, language=reply_language
        )
    generator = "Template SOP + RAG retrieval"
    if steps_localized:
        llm_steps = None
        generator = "Steps in the complaint language"
    elif llm_steps:
        steps = llm_steps
        generator = step_generator
    else:
        language = canonical_reply_language(reply_language, complaint_text)
        if language == "Filipino":
            try:
                translated = translate_steps(steps, "Filipino")
                if len(translated) >= 2:
                    steps = translated
                    generator = "Template SOP translated by NLLB-200 Tagalog"
            except Exception as exc:
                print(f"[RAG] Tagalog step translation failed: {exc}", flush=True)
        elif language == "Bikol-Naga" and OLLAMA_AVAILABLE:
            try:
                rewritten = _step_lines(_ask_llama(
                    _language_lock("Bikol-Naga") + " Output only the numbered steps.",
                    "Rewrite these steps in Bikol-Naga. Keep the same actions.\n" + "\n".join(
                        f"{i}. {step}" for i, step in enumerate(steps, start=1)
                    ),
                ))
                if len(rewritten) >= 2 and _matches_language(rewritten, "Bikol-Naga"):
                    steps = rewritten
                    generator = "Template SOP rewritten in Bikol-Naga by Llama 3"
            except Exception as exc:
                print(f"[RAG] Bikol step rewrite failed: {exc}", flush=True)
    rag_answer = f"Ordinance: {ordinance_title}\nPrecedent: {precedent_citation}\nDepartment: {department}\nSLA: {sla}\nSteps: {'; '.join(steps)}"

    # Compute actual RAGAS metrics
    ragas_scores = compute_ragas_metrics(complaint_text, rag_contexts, rag_answer)

    return {
        "sector": sector,
        "ordinance": ordinance_title,
        "department": department,
        "sla": sla,
        "steps": steps,
        "precedent": precedent_citation,
        "excerpt": clean_excerpt,
        "retriever": "ChromaDB BGE-M3 / TF-IDF fallback",
        "generator": generator,
        "generator_model": generator,
        "kp_form_7": kp_form_data,
        "triplet": {
            "sector": sector,
            "context": "Emergency Hazard" if priority == "Urgent" else ("Public Complaint" if "reklamo" in t_lower else "Community Feedback"),
            "priority": priority
        },
        "ragas": {
            "faithfulness": ragas_scores["faithfulness"],
            "answer_relevance": ragas_scores["answer_relevance"],
            "context_precision": ragas_scores["context_precision"],
            "evaluator_method": ragas_scores.get("evaluator_method") or "word-overlap heuristic",
        },
        "ragas_metrics": {
            "faithfulness": ragas_scores["faithfulness"],
            "answer_relevance": ragas_scores["answer_relevance"],
            "context_precision": ragas_scores["context_precision"],
            "evaluator_method": ragas_scores.get("evaluator_method") or "word-overlap heuristic",
        }
    }