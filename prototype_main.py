# BRGYSentiSense build: production-clean + Flet 1.0 profile picker fix
import os
import sys
import asyncio
import base64
from pathlib import Path

# Global UI scale for readability on desktop and larger displays.
# sync_viewport() lowers this on tablet and phone widths.
UI_SCALE = 1.18
_VIEWPORT = {"width": 1280.0, "height": 860.0}

def ui(value):
    """Scale visual dimensions while keeping layout logic readable."""
    return round(float(value) * UI_SCALE, 1)

def sync_viewport(width=None, height=None):
    """Remember the live window size and pick a readable scale for it."""
    global UI_SCALE
    try:
        w = float(width) if width else 0.0
    except (TypeError, ValueError):
        w = 0.0
    try:
        h = float(height) if height else 0.0
    except (TypeError, ValueError):
        h = 0.0
    if w >= 280:
        _VIEWPORT["width"] = w
    if h >= 280:
        _VIEWPORT["height"] = h
    live_w = _VIEWPORT["width"]
    if live_w < 700:
        UI_SCALE = 0.94
    elif live_w < 1100:
        UI_SCALE = 1.05
    else:
        UI_SCALE = 1.18

def viewport_width():
    return _VIEWPORT["width"]

def viewport_height():
    return _VIEWPORT["height"]

def layout_bucket(width=None):
    w = viewport_width() if width is None else float(width)
    if w < 480:
        return "xs"
    if w < 700:
        return "sm"
    if w < 1100:
        return "md"
    return "lg"

def phone_layout():
    return viewport_width() < 700

def fit_width(preferred, gutter=80):
    """Cap a fixed control width so it stays inside the current window."""
    try:
        preferred = float(preferred)
    except (TypeError, ValueError):
        return preferred
    available = viewport_width() - gutter
    return round(min(preferred, max(220.0, available)), 1)

def fit_height(preferred, gutter=120):
    """Cap a dialog or panel height so it stays inside short windows."""
    try:
        preferred = float(preferred)
    except (TypeError, ValueError):
        return preferred
    available = viewport_height() - gutter
    return round(min(preferred, max(180.0, available)), 1)



def _load_local_env():
    """Load simple KEY=VALUE pairs from a project-local .env file.

    Existing environment variables always win, and values are never printed.
    This keeps optional Barangay Decision Support System runtime settings outside source code.
    """
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception as exc:
        print(f"[ENV WARNING] Could not read .env: {exc}", flush=True)


_load_local_env()

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


import re
import json
import random
import sqlite3
from datetime import datetime

# Suppress Hugging Face parallelism and symlink warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import threading
import flet as ft
from rag_service import (
    canonical_reply_language,
    complaint_language,
    generate_action_plan,
    set_query_engine,
    _health_incident,
    _action_topic,
    _ACTION_TOPICS,
)
from triage_domain import (
    HEALTH_SANITATION_KEYWORDS,
    NOISE_PEACE_TERMS,
    WEAPON_HAZARD_TERMS,
    TRAFFIC_SAFETY_TERMS,
    PARKING_OBSTRUCTION_TERMS,
    SCHOOL_ZONE_TERMS,
    PEDESTRIAN_SAFETY_TERMS,
    build_signals,
    calibrate_triage,
    is_administrative_inquiry,
)
from pii_anonymizer import anonymize_text, engine_status as pii_engine_status
import database


def fold_shared_terms(text: str) -> str:
    """Same preprocessor stored inside sector_classifier.pkl.

    The notebook pickled this function as __main__.fold_shared_terms, so it
    has to exist here before the sector model is loaded.
    """
    folds = (
        (r"\b(?:linderos|lindero|boundary|landmark|muhon)\b", " mohon "),
        (r"\b(?:pigisog|inisog|inusog|ginalaw)\b", " inusog "),
        (r"\b(?:konkretong|konkreto)\b", " concrete "),
        (r"\b(?:kudal|bakod)\b", " bakod "),
        (r"\b(?:gagabaon|bubungalon|raoton|sisirain|siraon)\b", " raoton "),
        (r"\b(?:paghadit|pangamba|kahaditan)\b", " pangamba "),
        (r"\b(?:pinasok|naglaog|pumasok)\b", " naglaog "),
        (r"\b(?:bahay|harong)\b", " harong "),
        (r"\b(?:pinto|pwerta)\b", " pinto "),
    )
    folded = f" {text} "
    for pattern, replacement in folds:
        folded = re.sub(pattern, replacement, folded)
    return re.sub(r"\s+", " ", folded).strip()


import inference_runtime as ir

try:
    import chromadb  # type: ignore
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext  # type: ignore
    from llama_index.vector_stores.chroma import ChromaVectorStore  # type: ignore
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # type: ignore
    from llama_index.llms.ollama import Ollama  # type: ignore
    RAG_MODULES_AVAILABLE = True
except ImportError:
    RAG_MODULES_AVAILABLE = False

# ==========================================
# 1. INITIALIZE RAG & CHROMADB ENGINE
# ==========================================
def init_rag_engine():
    if not RAG_MODULES_AVAILABLE:
        return None
    db = chromadb.PersistentClient(path="./chroma_db_naga")
    chroma_collection = db.get_or_create_collection("naga_ordinances")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Keep the embedder on CPU. Loading bge-m3 onto a full GPU aborts the
    # sector transformers that are already resident, and every later vote fails.
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device="cpu")
    llm = Ollama(model="llama3", temperature=0, request_timeout=120.0)

    if chroma_collection.count() > 0:
        index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
    else:
        documents = SimpleDirectoryReader("./naga_knowledge_base", required_exts=[".txt"]).load_data()
        index = VectorStoreIndex.from_documents(
            documents, storage_context=storage_context, embed_model=embed_model
        )
    return index.as_query_engine(llm=llm, embed_model=embed_model)


query_engine = None

def _boot_rag_engine():
    global query_engine
    flag = os.environ.get("BRGY_INIT_RAG", "auto").strip().lower()
    if flag in ("0", "false", "no", "off"):
        print("[INFO] LlamaIndex RAG boot skipped", flush=True)
        return
    try:
        # Build locally, then publish. A complaint submitted during boot still
        # sees query_engine is None and uses the ordinance templates.
        ready = init_rag_engine()
        set_query_engine(ready)
        query_engine = ready
        print("[OK] LlamaIndex + Llama 3 query engine ready", flush=True)
    except (Exception, KeyboardInterrupt) as _rag_err:
        print(f"[WARN] RAG engine unavailable, using retrieval templates: {_rag_err}", flush=True)
        query_engine = None

threading.Thread(target=_boot_rag_engine, daemon=True, name="boot-rag").start()

# ==========================================
# 2. TRAINED NLP MODELS (Sector, Priority, Sentiment)
# ==========================================
MODELS_DIR = Path(os.path.dirname(os.path.abspath(__file__))) / "models"
LOAD_DEEP_TRANSFORMER = ir.should_load_transformer()
sector_model = ir.sector_model
priority_model = ir.priority_model
sentiment_model = ir.sentiment_model
language_model = ir.language_model

# ==========================================
# 3. PERSISTENT STORAGE (SQLite)
# ==========================================
DB_PATH = str(database.DB_PATH)

def get_db():
    return database.get_connection()

def init_db():
    database.init_db()

# 5 Governance Sectors aligned with Chapter 3 Table 1 & Page 25 Schema
SECTOR_KEYWORDS = {
    "Public Infrastructure": [
        "street light", "streetlight", "streetlights", "ilaw", "poste", "bumbilya", "pundido",
        "tulay", "raot", "lubak", "manhole", "sira ang kalsada", "sira na kalsada",
        "kanal", "barado", "estero", "drainage", "declog", "tubig", "tubo", "gripo",
        "primewater", "casureco", "kuryente"
    ],
    "Public Safety": [
        "sunog", "apoy", "emergency", "salog", "riprap", "hazard", "live wire", "kislap",
        "excavation", "bangin", "gumuho", "nahulog", "disaster", "rescue", "patalim", "baril",
        "banta", "sasaksakin", "delikado", "peligro", "checkpoint", "armas", "kutsilyo", "saksak",
        "sundang", "tabak", "tarom", "bolo", "itak", "suntokan", "suntukan", "suntok", "naghahamon"
    ],
    "Health & Sanitation": [
        "dengue", "lamok", "fogging", "misting", "gadan", "patay", "bangkay", "rabies",
        "kagat", "ido", "idu", "ayam", "sakit", "gamot", "bulong", "ospital", "clinic",
        "klinika", "health center", "health station", "bakuna", "doktor", "nurse", "bhw", "bhert",
        "septic", "amoy", "parong", "hiringgilya", "larvicidal", "basura", "compost"
    ],
    "Peace & Order": [
        "videoke", "karaoke", "ingay", "ribok", "karibokan", "karibok", "curfew",
        "tanod", "bpat", "lasing", "nakainom", "inuman", "nag-iinuman",
        "away", "rambulan", "gulo", "suntukan", "magnanakaw", "nakaw", "nanloloob", "holdap",
        "summon", "summons", "patawag", "lupon", "kp form 7", "kp form 9", "kp form",
        "kapitbahay", "kataid", "irereklamo", "inirereklamo", "ireklamo", "reklamo sa",
        "ipabarangay", "ipa-barangay", "alitan", "sumbong", "utang", "paninirang-puri",
        "tsismis", "chismis", "paninira", "bakod", "lote", "boundary", "hangganan",
        "areglo", "katarungan", "kasunduan"
    ],
    "Others / General": [
        "indigency", "certificate", "clearance", "cedula", "scholarship", "charter",
        "inquiry", "schedule", "requirements", "rekisitos", "first time jobseeker", "jobseeker", "front desk",
        "padrino", "residency", "transaksyon", "ayuda", "assembly", "opisina"
    ]
}

# Bikol-Naga sanitation lexicon (udo, orig, palinigan, mabataon) so keyword
# routing does not lose to a lone neighbor word such as "kataid".
SECTOR_KEYWORDS["Health & Sanitation"] = list(dict.fromkeys(
    SECTOR_KEYWORDS["Health & Sanitation"] + list(HEALTH_SANITATION_KEYWORDS)
))
SECTOR_KEYWORDS["Peace & Order"] = list(dict.fromkeys(
    SECTOR_KEYWORDS["Peace & Order"] + list(NOISE_PEACE_TERMS)
))
SECTOR_KEYWORDS["Public Safety"] = list(dict.fromkeys(
    SECTOR_KEYWORDS["Public Safety"]
    + [
        w for w in WEAPON_HAZARD_TERMS
        if w not in ("sunog", "apoy", "live wire", "emergency", "disaster", "rescue")
    ]
    + list(TRAFFIC_SAFETY_TERMS)
    + list(PARKING_OBSTRUCTION_TERMS)
    + list(SCHOOL_ZONE_TERMS)
    + list(PEDESTRIAN_SAFETY_TERMS)
    + ["tricycle", "traysikel", "sasakyan"]
))

def normalize_sector(sec: str | None) -> str:
    """Normalizes any legacy or variant sector tag to the 5 official manuscript sectors."""
    s = (sec or "").strip().lower().replace("_", " ")
    if "health" in s or "sanitation" in s:
        return "Health & Sanitation"
    if "infra" in s:
        return "Public Infrastructure"
    if "safety" in s:
        return "Public Safety"
    if "peace" in s or "order" in s or "dispute" in s or "lupon" in s:
        return "Peace & Order"
    if "general" in s or "other" in s or "admin" in s:
        return "Others / General"
    return "Others / General"

NEGATIVE_WORDS = ["wala", "sira", "baho", "delikado", "peligro", "sobra",
                   "matagal na", "puro", "nakakatakot", "nakakaabot", "matiis", "lubak", "dilim", "dae", "dai"]
POSITIVE_WORDS = ["salamat", "maayos", "maganda", "okay na", "nagpapasalamat", "mabilis", "linis", "marhay", "mabalos"]

PRECEDENT_MAP = {
    "Public Infrastructure": "Barangay Infrastructure Maintenance Protocol & Solid Waste Management Act (RA 9003)",
    "Public Safety": "Barangay Public Safety & Emergency Response Protocol (RA 10121) & BPAT Protocol",
    "Health & Sanitation": "Barangay Health & Sanitation Code (PD 856 & Vector Control Program)",
    "Peace & Order": "Barangay Peace & Order Code (Anti-Noise Pollution) & RA 7160 Katarungang Pambarangay (KP Form No. 7)",
    "Others / General": "Barangay Citizen's Charter & RA 11032 (Ease of Doing Business & Public Assistance Protocol)"
}

def detect_language(text: str) -> str:
    """
    Identifies the primary linguistic classification of raw citizen feedback.
    Explicitly labels and returns four distinct targets:
      - 'Bikol-Naga'
      - 'Tagalog/Filipino'
      - 'English'
      - 'Taglish/Bikolish'
    """
    if not isinstance(text, str) or not text.strip():
        return "Bikol-Naga"

    text_lower = text.lower()
    bikol_markers = {
        "ido", "idu", "gadan", "pundido", "dalan", "balay", "sana", "patawag",
        "dae", "dai", "saamo", "saamong", "harong", "uran", "ma-uran", "kanto", "aki", "suodma",
        "gurang", "tugang", "maray", "marhay", "igwa", "mayo", "duman", "digdi", "igdi", "tano", "madya", "sain",
        "pano", "tabi", "siring", "ngani", "simbag", "nakakaabot", "matiis", "saindo",
        "kamu", "kasuodma", "nindo", "kamo", "bako", "iyo", "masiram", "tubo",
        "aldaw", "aga", "banggi", "dios", "mabalos", "dulom", "tinampo", "bulong", "umboy",
        "sira", "ati", "ogma", "makusog", "habo", "amo", "buraot", "sigida",
        "pigtatambakan", "naghahamon", "alitan", "natad", "kataid", "ayam",
        "bumbilya", "areglo", "padara", "madasig", "nagkaigwa", "nin", "kan", "ta"
    }
    filipino_markers = {
        "ang", "mga", "hindi", "wala", "meron", "tayo", "kami", "bakit", "paano", "kailan",
        "saan", "sobra", "po", "opo", "namin", "natin", "inyo", "lahat", "ito", "iyan",
        "iyon", "dapat", "talaga", "masyado", "puro", "sobrang", "gabi", "araw", "oras",
        "kumusta", "kamusta", "magandang", "umaga", "hapon", "salamat", "tulong", "gusto", "ko",
        "nais", "aking", "aming", "kapitbahay", "kalsada", "bata", "problema", "tubig",
        "bahay", "reklamo", "sumbong", "dahil", "ayaw", "pakiayos", "ayos", "kasi", "pero", "ng"
    }
    english_markers = {
        "the", "is", "are", "was", "were", "and", "or", "in", "on", "at", "to", "for",
        "with", "without", "please", "concern", "complaint", "street", "road", "garbage",
        "light", "lights", "water", "repair", "health", "hospital", "danger", "urgent", "very", "neighbor",
        "hello", "hi", "hey", "how", "what", "where", "when", "why", "who", "good", "morning",
        "afternoon", "evening", "thanks", "thank", "you", "need", "help", "can", "there",
        "issue", "drainage", "blackout", "report", "request", "immediate", "residents",
        "action", "office", "formal", "session", "hearing", "schedule", "incident", "dispute", "illegal"
    }

    raw_words = [w.strip(".,!?\"'():;") for w in text_lower.split() if w.strip(".,!?\"'():;")]
    words = []
    for w in raw_words:
        words.append(w)
        for prefix in ["ipa-", "paki-", "nag-", "naga-", "mag-", "pag-", "ka-", "i-", "pig-"]:
            if w.startswith(prefix) and len(w) > len(prefix):
                words.append(w[len(prefix):])

    bikol_matches = sum(1 for w in words if w in bikol_markers)
    fil_matches = sum(1 for w in words if w in filipino_markers)
    eng_matches = sum(1 for w in words if w in english_markers)

    # Closed-class Bikol words beat the classifier. "igdi / kamo / nin" was labeled Tagalog.
    if complaint_language(text) == "Bikol-Naga":
        return "Bikol-Naga"

    # 1. Primary: trained language classifier. No held-out accuracy is stored for this pickle.
    if ir.language_model is not None:
        try:
            pred_lang = str(ir.language_model.predict([text])[0])
            if pred_lang in ("Bikol-Naga", "Tagalog/Filipino", "English", "Taglish/Bikolish"):
                return pred_lang
        except Exception:
            pass

    # 2. Heuristic Code-switching Fallback (Bikol + Tagalog, or Bikol/Tagalog + English)
    if (bikol_matches >= 2 and fil_matches >= 2) or (bikol_matches >= 1 and fil_matches >= 1 and abs(bikol_matches - fil_matches) <= 1) or (eng_matches >= 1 and (bikol_matches >= 1 or fil_matches >= 1)):
        return "Taglish/Bikolish"

    # 3. Linguistic Density Fallback
    if bikol_matches > fil_matches and bikol_matches > eng_matches:
        return "Bikol-Naga"
    if fil_matches > bikol_matches and fil_matches > eng_matches:
        return "Tagalog/Filipino"
    if eng_matches > 0:
        return "English"

    return "Bikol-Naga"


def resident_status_reply(user_text: str, triage: dict) -> str:
    """Resident-facing status line in the same language as the complaint."""
    sec = triage.get("sector")
    sent = triage.get("sentiment")
    prio = triage.get("priority")
    plan = triage.get("action_plan") or {}
    ordinance = plan.get("ordinance") or "Barangay Governance Protocol"
    low = (user_text or "").lower()
    language = canonical_reply_language(triage.get("language"), user_text or "")
    topic = _action_topic(sec or "", user_text or "")
    pack_status = ((_ACTION_TOPICS.get(topic) or {}).get("status") or {}).get(language)
    if pack_status:
        return pack_status.format(ord=ordinance)

    signals = build_signals(user_text or "")
    waste_words = (
        "basura", "kanal", "nakabara", "barado", "kalat", "baho", "udo", "estero",
        "dumi", "supot", "sako", "tambak", "waste", "rotting", "langaw", "sulasok",
    )
    if signals["is_info_question"] and not signals["has_filth"] and not signals["has_carcass"]:
        key = "info"
    elif signals["praise"] and not signals["has_filth"] and not signals["grievance"] and not signals["has_theft"]:
        key = "positive"
    elif sec == "Health & Sanitation" and (signals["has_carcass"] or any(w in low for w in ["kagat", "nakagat", "bangkay", "gadan"])):
        key = "health_animal"
    elif sec == "Health & Sanitation" and _health_incident(low) == "collection":
        key = "collection"
    elif sec == "Health & Sanitation" and _health_incident(low) == "creek":
        key = "creek"
    elif sec == "Health & Sanitation" and any(w in low for w in ["dengue", "lamok", "namok", "fogging", "misting"]):
        key = "health_dengue"
    elif sec == "Health & Sanitation" and (signals["is_sanitation"] or any(w in low for w in waste_words)):
        key = "health_waste"
    elif sec == "Health & Sanitation":
        key = "health"
    elif signals["has_electrical_hazard"]:
        key = "electrical"
    elif signals["has_theft"]:
        key = "theft"
    elif signals["has_fallen_hazard"] and any(w in low for w in ["pader", "pundasyon", "matumba", "maluyahon"]):
        key = "collapse"
    elif sec == "Public Infrastructure" and any(w in low for w in ["street light", "streetlight", "ilaw", "poste", "bumbilya", "pundido", "kuryente"]):
        key = "streetlight"
    elif sec == "Public Infrastructure" and any(w in low for w in ["kanal", "estero", "barado", "basura", "drainage", "declog"]):
        key = "drainage"
    elif sec == "Public Infrastructure":
        key = "infra"
    elif sec == "Peace & Order" and any(w in low for w in ["videoke", "karaoke", "ingay", "ribok", "karibokan", "curfew", "patugtog"]):
        key = "noise"
    elif sec == "Peace & Order" and signals["has_noise_disturbance"]:
        key = "disturbance"
    elif sec == "Peace & Order":
        key = "lupon"
    elif signals["has_dangling_cable"]:
        key = "cable"
    elif signals["has_unlit_thoroughfare"]:
        key = "unlit"
    elif sec == "Public Safety" and signals["has_parking_obstruction"]:
        key = "parking"
    elif sec == "Public Safety" and any(w in low for w in ["kaskas", "eskwelahan", "eskwela", "estudyante", "paaralan", "tricycle", "nagmomotor"]):
        key = "school"
    elif sec == "Public Safety" and prio == "Urgent":
        key = "urgent"
    elif sec == "Public Safety":
        key = "safety"
    elif prio == "Urgent":
        key = "urgent"
    elif sent == "Positive":
        key = "positive"
    else:
        key = "admin"

    messages = {
        "Bikol-Naga": {
            "urgent": "Agarang aksyon: Nairekord an report mo bilang URGENT. Naalerto na an naka-duty na Barangay Tanod asin BPAT para magresponso sa lugar sa laog nin 15 minutos, susog sa {ord}.",
            "health_animal": "Kalusugan asin hayop: Nairekord an report mo manungod sa gadan na hayop o rabies. Ipinadara na an Barangay Sanitation Committee asin City Veterinary Office para sa sanitary containment, chlorinated lime disinfection, asin deep burial, susog sa {ord}.",
            "collection": "Dai naaagi an truck: Nairekord an report mo manungod sa mga supot na nagkakalarat sa kanto na kinakalkal kan mga ayam. Ipinasa ini sa CENRO asin sa collection crew para hakoton, susog sa {ord}.",
            "creek": "Sapa, ulod, asin namok: Nairekord an report mo manungod sa sapa sa purok, sa ulod, asin sa mga aking nagkakarulugad. Ipasiyasat ini kan BHW, lilinigan an sapa, asin darhon an mga aki sa Health Station, susog sa {ord}.",
            "health_dengue": "Dengue asin lamok: Nairekord an report mo manungod sa pinag-iitlogan nin lamok. Ipinasa ini sa Barangay Health Workers (BHW) para sa Aksyon 4S search-and-destroy asin misting, susog sa {ord}.",
            "health_waste": "Basura asin kanal: Nairekord an report mo manungod sa basura na nakabara o nagkakalat. Ipinasa ini sa Barangay Sanitation Committee asin CENRO para sa paglinig asin paghakot, susog sa {ord}.",
            "electrical": "Peligro sa kuryente: Nairekord an report mo manungod sa transformer o linya na nagkikirislap. Ilalayo an mga tawo asin apudon an CASURECO II, susog sa {ord}.",
            "theft": "Nakawan: Nairekord an report mo manungod sa nakawan o pinasok na lugar. Ipinadara an Tanod para sa blotter asin referral sa PNP, susog sa {ord}.",
            "collapse": "Peligro na matumba: Nairekord an report mo manungod sa pader o estruktura na pwedeng matumba. Ilalayo an mga tawo asin ipapasyar ini sa engineering, susog sa {ord}.",
            "disturbance": "Gulo sa lugar: Nairekord an report mo manungod sa irinuman, sigaw, o batuhan. Ipinadara an Tanod para pahaleon an gulo asin itala sa blotter, susog sa {ord}.",
            "info": "Impormasyon: Ini tanong manungod sa schedule o serbisyo, bako insidente. Ipinasa sa opisina na igwa kan schedule, susog sa {ord}.",
            "cable": "Nakalawit na kable: Nairekord an report mo. Ilalayo an mga tawo sa kawad asin apudon an CASURECO II, susog sa {ord}.",
            "unlit": "Madiklom na dalan: Nairekord an report mo manungod sa dalan na mayong ilaw. May hazard marker muna, tapos ipapasyar an ilaw, susog sa {ord}.",
            "health": "Kalusugan asin sanitasyon: Nairekord an report mo asin ipinasa sa Barangay Health Station asin City Health Office para sa agarang inspeksyon, susog sa {ord}.",
            "streetlight": "Poste nin ilaw: Nairekord an report mo manungod sa pundidong poste o ilaw. Ipinasa ini sa Barangay Committee on Infrastructure asin CASURECO II para sa inspeksyon asin pagsalida kan fixture, susog sa {ord}.",
            "drainage": "Drainage asin basura: Nairekord an report mo manungod sa baradong kanal o natiripon na basura. Nakaiskedyul ini sa Barangay Clean-up Crew asin CENRO/SWMO para sa paglinig, susog sa {ord}.",
            "infra": "Pampublikong imprastraktura: Nairekord an report mo manungod sa sira na kalsada o tulay. Ipinasa ini sa City Engineering Office asin Barangay Works Committee para sa inspeksyon asin pag-ayo, susog sa {ord}.",
            "noise": "Kapayapaan asin ribok: Nairekord an reklamo mo manungod sa sobrang videoke o ribok. Ipinadara an naka-duty na BPAT Tanod para ipatupad an Naga City Quiet Hours (10:00 PM – 6:00 AM) asin magtao nin verbal citation, susog sa {ord}.",
            "lupon": "Kapayapaan asin Lupon Tagapamayapa: Nairekord an dispute mo sa Lupon Docket. Nakagibo an sistema nin KP Form No. 7 (Complainant's Grievance) para sa conciliation asin patawag sa Lupon Tagapamayapa, susog sa {ord}.",
            "parking": "Pampublikong kaligtasan: Nairekord an report mo manungod sa nakaparadang salakay asin naiipot na daanan. Inspesyunan kan BPAT / Tanod an lugar, papahaleon an nagsasalakay na sasakyan, asin ibalik an ligtas na daanan, susog sa {ord}.",
            "school": "Pampublikong kaligtasan: Nairekord an report mo manungod sa padagos na pagmaneho asin kakulangan nin Tanod harani sa eskwelahan. Hinahagad an BPAT / Tanod para sa traffic control sa oras nin dismissal, susog sa {ord}.",
            "safety": "Pampublikong kaligtasan: Nairekord an report mo manungod sa peligro sa komunidad. Ipinadara an BPAT asin Tanod para sa beripikasyon sa lugar asin pagrekord kan insidente, susog sa {ord}.",
            "positive": "Salamat sa positibong feedback asin kooperasyon mo sa administrasyon kan barangay. Padagos kaming nagseserbisyo nin maabtik asin hayag.",
            "admin": "Nairekord an inquiry o transaksyon mo sa Barangay Secretary Front Desk, susog sa {ord}.",
        },
        "Filipino": {
            "urgent": "Agarang aksyon: Naitala ang report mo bilang URGENT. Naalerto na ang naka-duty na Barangay Tanod at BPAT para tumugon sa lugar sa loob ng 15 minuto, alinsunod sa {ord}.",
            "health_animal": "Kalusugan at hayop: Naitala ang report mo tungkol sa patay na hayop o rabies. Ipinadala na ang Barangay Sanitation Committee at City Veterinary Office para sa sanitary containment, chlorinated lime disinfection, at deep burial, alinsunod sa {ord}.",
            "collection": "Hindi dumaan ang truck: Naitala ang report mo tungkol sa mga supot na nagkalat sa kanto na kinakalkal ng mga aso. Ipinasa ito sa CENRO at sa collection crew para hakutin, alinsunod sa {ord}.",
            "creek": "Sapa, ulod, at lamok: Naitala ang report mo tungkol sa sapa sa purok, sa ulod, at sa mga batang nagkakarulugad. Ipasisuri ito ng BHW, lilinisin ang sapa, at dadalhin ang mga bata sa Health Station, alinsunod sa {ord}.",
            "health_dengue": "Dengue at lamok: Naitala ang report mo tungkol sa pinangingitlugan ng lamok. Ipinasa ito sa Barangay Health Workers (BHW) para sa Aksyon 4S search-and-destroy at misting, alinsunod sa {ord}.",
            "health_waste": "Basura at kanal: Naitala ang report mo tungkol sa basurang nakabara o nagkalat. Ipinasa ito sa Barangay Sanitation Committee at CENRO para sa paglilinis at paghakot, alinsunod sa {ord}.",
            "electrical": "Panganib sa kuryente: Naitala ang report mo tungkol sa transformer o linyang may spark. Ilalayo ang mga tao at tatawagan ang CASURECO II, alinsunod sa {ord}.",
            "theft": "Nakawan: Naitala ang report mo tungkol sa pagnanakaw o pasok sa lugar. Ipinadala ang Tanod para sa blotter at referral sa PNP, alinsunod sa {ord}.",
            "collapse": "Panganib na matumba: Naitala ang report mo tungkol sa pader o estrukturang maaaring matumba. Ilalayo ang mga tao at ipapasyal ito sa engineering, alinsunod sa {ord}.",
            "disturbance": "Gulo sa lugar: Naitala ang report mo tungkol sa inuman, sigawan, o batuhan. Ipinadala ang Tanod para pigilan ang gulo at itala sa blotter, alinsunod sa {ord}.",
            "info": "Impormasyon: Tanong ito tungkol sa schedule o serbisyo, hindi insidente. Ipinasa sa opisina na may hawak ng schedule, alinsunod sa {ord}.",
            "cable": "Nakalawit na kable: Naitala ang report mo. Ilalayo ang mga tao sa kawad at tatawagan ang CASURECO II, alinsunod sa {ord}.",
            "unlit": "Madilim na kalsada: Naitala ang report mo tungkol sa kalsadang walang ilaw. May hazard marker muna, tapos ipapasyal ang ilaw, alinsunod sa {ord}.",
            "health": "Kalusugan at sanitasyon: Naitala ang report mo at ipinasa sa Barangay Health Station at City Health Office para sa agarang inspeksyon, alinsunod sa {ord}.",
            "streetlight": "Poste ng ilaw: Naitala ang report mo tungkol sa sirang poste o ilaw. Ipinasa ito sa Barangay Committee on Infrastructure at CASURECO II para sa inspeksyon at pagpapalit ng fixture, alinsunod sa {ord}.",
            "drainage": "Drainage at basura: Naitala ang report mo tungkol sa baradong kanal o naipong basura. Naka-iskedyul ito sa Barangay Clean-up Crew at CENRO/SWMO para sa paglilinis, alinsunod sa {ord}.",
            "infra": "Pampublikong imprastraktura: Naitala ang report mo tungkol sa sirang kalsada o tulay. Ipinasa ito sa City Engineering Office at Barangay Works Committee para sa inspeksyon at pagkukumpuni, alinsunod sa {ord}.",
            "noise": "Kapayapaan at ingay: Naitala ang reklamo mo tungkol sa malakas na videoke o ingay. Ipinadala ang naka-duty na BPAT Tanod para ipatupad ang Naga City Quiet Hours (10:00 PM – 6:00 AM) at magbigay ng verbal citation, alinsunod sa {ord}.",
            "lupon": "Kapayapaan at Lupon Tagapamayapa: Naitala ang dispute mo sa Lupon Docket. Nakagawa ang sistema ng KP Form No. 7 (Complainant's Grievance) para sa conciliation at patawag sa Lupon Tagapamayapa, alinsunod sa {ord}.",
            "parking": "Pampublikong kaligtasan: Naitala ang report mo tungkol sa nakaharang na sasakyan at masisikip na daanan. Iinspeksyon ng BPAT / Tanod ang lugar, papalayasin ang nakaharang na sasakyan, at ibabalik ang ligtas na daanan, alinsunod sa {ord}.",
            "school": "Pampublikong kaligtasan: Naitala ang report mo tungkol sa mabilis na pagmamaneho at kakulangan ng Tanod malapit sa paaralan. Hiniling ang BPAT / Tanod para sa traffic control sa oras ng dismissal, alinsunod sa {ord}.",
            "safety": "Pampublikong kaligtasan: Naitala ang report mo tungkol sa panganib sa komunidad. Ipinadala ang BPAT at Tanod para sa beripikasyon sa lugar at pagtatala ng insidente, alinsunod sa {ord}.",
            "positive": "Salamat sa positibong feedback at kooperasyon mo sa administrasyon ng barangay. Patuloy kaming maglilingkod nang maagap at hayag.",
            "admin": "Naitala ang inquiry o transaksyon mo sa Barangay Secretary Front Desk, alinsunod sa {ord}.",
        },
        "English": {
            "urgent": "Emergency Alert / Immediate Response: Your report has been officially categorized as URGENT. On-duty Barangay Tanod and BPAT patrol units have been alerted for immediate scene response within 15 minutes pursuant to {ord}.",
            "health_animal": "Public Health & Animal Sanitation: Your report regarding a dead animal or rabies hazard has been recorded. The Barangay Sanitation Committee and City Veterinary Office have been dispatched for sanitary containment, chlorinated lime disinfection, and deep burial pursuant to {ord}.",
            "collection": "Missed collection: Your report is logged. The garbage truck has not passed and bags at the corner are being rummaged by dogs. This goes to CENRO and the collection crew for hauling pursuant to {ord}.",
            "creek": "Creek, worms, and mosquitoes: Your report about the creek, the worms, and the children with sores is logged. The BHW will inspect and clean the creek and refer the children to the Health Station pursuant to {ord}.",
            "health_dengue": "Dengue & Vector-Borne Disease Control: Your report regarding mosquito breeding grounds and dengue risk has been recorded. It has been referred to Barangay Health Workers (BHW) for Aksyon 4S search-and-destroy inspection and targeted misting pursuant to {ord}.",
            "health_waste": "Waste and canal: Your report about scattered or rotting garbage has been recorded. It has been referred to the Barangay Sanitation Committee and CENRO for clearing and hauling pursuant to {ord}.",
            "electrical": "Electrical hazard: Your report of a sparking transformer or line has been recorded. People will be kept away and CASURECO II will be called pursuant to {ord}.",
            "theft": "Theft: Your report of a break-in or stolen property has been recorded. The Tanod will blotter it and refer it to the PNP pursuant to {ord}.",
            "collapse": "Collapse risk: Your report of a wall or structure that may fall has been recorded. People will be kept away and engineering will inspect it pursuant to {ord}.",
            "disturbance": "Public disturbance: Your report of drinking, shouting, or stone-throwing has been recorded. The Tanod will stop the disturbance and blotter it pursuant to {ord}.",
            "info": "Information: This is a question about a schedule or a service, not an incident. It was sent to the office that keeps the schedule pursuant to {ord}.",
            "cable": "Dangling cable: Your report has been recorded. People will be kept away from the wire and CASURECO II will be called pursuant to {ord}.",
            "unlit": "Unlit road: Your report of a road with no working lights has been recorded. A hazard marker goes up first, then the lights are inspected pursuant to {ord}.",
            "health": "Public Health & Sanitation: Your public health report has been recorded and referred to the Barangay Health Station and City Health Office for immediate sanitary inspection pursuant to {ord}.",
            "streetlight": "Public Infrastructure / Streetlight Restoration: Your report regarding a damaged streetlight or electrical fixture has been recorded. It has been endorsed to the Barangay Committee on Infrastructure and CASURECO II for joint technical inspection and fixture replacement pursuant to {ord}.",
            "drainage": "Drainage & Waste Management: Your report regarding blocked drainage or solid waste accumulation has been recorded. It has been scheduled with the Barangay Clean-up Crew and CENRO/SWMO for desilting and declogging pursuant to {ord}.",
            "infra": "Public Infrastructure: Your report regarding damaged public road or bridge facilities has been recorded and endorsed to the City Engineering Office and Barangay Works Committee for inspection and structural repair pursuant to {ord}.",
            "noise": "Peace & Order / Anti-Noise Enforcement: Your complaint regarding excessive videoke or noise disturbance has been recorded. The on-duty BPAT Tanod patrol has been deployed to enforce Naga City Quiet Hours (10:00 PM – 6:00 AM) and issue an official verbal citation pursuant to {ord}.",
            "lupon": "Peace & Order / Lupon Tagapamayapa: Your dispute report has been recorded in the Lupon Docket. The system has auto-generated KP Form No. 7 (Complainant's Grievance) for formal conciliation and summons issuance before the Lupon Tagapamayapa pursuant to {ord}.",
            "parking": "Public Safety / Illegal Parking & Pedestrian Hazard: Your report regarding obstructive parking and a narrowed walkway has been recorded. On-duty BPAT / Tanod units will inspect the corridor, clear blocking vehicles, and restore a safe pedestrian path pursuant to {ord}.",
            "school": "Public Safety / School-Zone Traffic Control: Your report regarding reckless driving and the lack of Tanod assistance near the school has been recorded. BPAT / Tanod deployment for dismissal-hour traffic control and student crossing assistance has been requested pursuant to {ord}.",
            "safety": "Public Safety & Community Security: Your report regarding this community safety hazard has been recorded. The Barangay Peacekeeping Action Team (BPAT) and Tanod patrol have been mobilized for scene verification and incident recording pursuant to {ord}.",
            "positive": "Civic Feedback: Thank you for your positive feedback and cooperation with our barangay administration! We remain dedicated to prompt, transparent public service.",
            "admin": "Administrative Services: Your inquiry or transaction request has been recorded at the Barangay Secretary Front Desk pursuant to {ord}.",
        },
    }
    return messages[language][key].format(ord=ordinance)


def analyze_message_intent(text: str) -> dict:
    text_lower = text.strip().lower()
    clean_words = [w.strip(".,!?\"'():;") for w in text_lower.split() if w.strip(".,!?\"'():;")]
    if not clean_words:
        return {"intent": "clarification"}

    greetings = {"hello", "hi", "hey", "kumusta", "kamusta", "musta", "marhay", "maray", "halo", "hai", "yo"}
    greeting_phrases = [
        "good morning", "good afternoon", "good evening", "good day",
        "magandang umaga", "magandang hapon", "magandang gabi", "magandang araw",
        "marhay na aldaw", "marhay na aga", "marhay na banggi", "maray na aldaw", "maray na aga", "maray na banggi",
        "kumusta po", "kamusta po", "magandang gabi po", "magandang umaga po", "magandang araw po"
    ]
    if any(phrase in text_lower for phrase in greeting_phrases) or (len(clean_words) <= 2 and any(w in greetings for w in clean_words)):
        return {"intent": "greeting"}

    gratitude = {"salamat", "thanks", "thank you", "mabalos", "dios mabalos"}
    if any(g in text_lower for g in gratitude) and len(clean_words) <= 4:
        return {"intent": "gratitude"}

    # Administrative inquiries (documents, hours, IDs) — not incident reports
    has_active_grievance = any(
        re.search(r"\b" + re.escape(k) + r"\b", text_lower)
        for sec in ["Public Infrastructure", "Public Safety", "Health & Sanitation", "Peace & Order"]
        for k in SECTOR_KEYWORDS[sec]
    )
    if is_administrative_inquiry(text_lower) and not has_active_grievance:
        return {"intent": "inquiry"}

    # Conversational open-ended help requests & banter (prevent false complaint filing)
    conversational_prompts = [
        # Tagalog / Filipino
        "may problem", "may problema", "may concern", "may itatanong", "pwede magtanong",
        "pwede po magtanong", "tulungan nyo", "tulungan mo", "help po", "ano po gagawin",
        "paano po", "may reklamo sana", "may irereklamo sana", "may sumbong sana", "need help",
        "lasing na ko", "uuwi pa ba", "ano gagawin", "may sasabihin", "may gusto sabihin",
        "may irereklamo", "mayroon akong", "may problema ako", "problema ko", "tanong ko lang",
        "gusto ko magtanong", "gusto ko mag-reklamo", "paki-tulong", "tulungan nyo po",
        # Bikol-Naga
        "igwa akong", "igwa ako", "igwa po akong", "may problema po", "igwa nin problema",
        "igwa akong problema", "igwa akong reklamo", "may reklamo", "may concern po",
        "tabi po", "tabi tabang", "tabang po", "tabangan nyo", "tabangan po",
        "igwa sana", "igwa po sana", "may itatanong po", "magtanong po", "magsabi po",
        "siring po", "halat po", "ano po ini", "ano ini", "pano po ini", "paano po ini",
        "may sasabihon", "may irereklamo po", "may isasumbong", "may isasumbong po",
        "igwa problema", "igwa reklamo", "igwa concern", "may gusto ireklamo",
        "gusto ko magsumbong", "gusto ko mag-sumbong", "magreklamo po", "mag-reklamo po",
        # English
        "i have a problem", "i have a concern", "i need help", "can you help",
        "i want to report", "i want to complain", "i need assistance", "help me",
        "i have an issue", "there is a problem", "something happened"
    ]
    if any(p in text_lower for p in conversational_prompts) and not has_active_grievance:
        return {"intent": "clarification"}

    if len(clean_words) <= 2 and clean_words[0] in {"ok", "okay", "test", "asdf", "yes", "no", "oo", "hindi", "dae", "dai"}:
        return {"intent": "clarification"}

    # VAGUENESS GUARD: If message is short (≤5 words) and has ZERO sector-specific keywords,
    # it is too vague for auto-triage — ask for more details instead of misclassifying.
    if len(clean_words) <= 5 and not has_active_grievance:
        return {"intent": "clarification"}

    return {"intent": "complaint"}


def _is_service_inquiry(text_lower: str) -> bool:
    return is_administrative_inquiry(text_lower)


def build_inquiry_reply(text: str) -> dict:
    """Return a topic-specific service answer. Hall name stays generic until configured."""
    t = (text or "").lower()
    wants_hours = bool(re.search(
        r"\b(sabado|saturday|sunday|linggo|oras|hours|opisina|secretary|tanggapan|bukas|open)\b",
        t,
    ))
    wants_id = bool(
        re.search(r"\b(barangay id|brgy id)\b", t)
        or (re.search(r"\bid\b", t) and "barangay" in t)
    )
    wants_clearance = "clearance" in t
    wants_indigency = "indigency" in t or "scholarship" in t or "iskolar" in t
    wants_docs = wants_clearance or wants_indigency

    hall = "the Barangay Hall"
    desk = "the Barangay Secretary / front desk"
    hours_line = "Regular hours: Monday – Friday, 8:00 AM – 5:00 PM"
    weekend_line = "Saturday and Sunday: usually closed for regular transactions unless a special schedule is posted"
    req_line = "Common requirements: valid government ID (if available), Cedula, and proof of residency"

    if wants_hours and not wants_docs:
        bullets = [
            f"Location: {hall} front desk",
            hours_line,
            weekend_line,
            f"{desk} follows the same weekday hours; confirm on-site if you need a specific officer.",
        ]
        if wants_id:
            bullets.append(
                "Barangay ID is requested at the front desk during regular hours. "
                "Bring proof of residency and 1×1 / 2×2 photos if required."
            )
        return {
            "title": "Barangay Hall hours",
            "intro": "Default walk-in schedule (confirm at the front desk if a special day is posted):",
            "details": "\n".join(f"• {b}" for b in bullets),
            "footer": "If you need a document instead, ask about Barangay Clearance, Certificate of Indigency, or Barangay ID.",
        }

    if wants_id and not wants_docs:
        return {
            "title": "Barangay ID",
            "intro": f"Barangay ID requests are processed at {desk}.",
            "details": "\n".join(f"• {b}" for b in [
                f"Location: {hall} front desk",
                hours_line,
                weekend_line,
                "Typically bring proof of residency and 1×1 / 2×2 photos. Staff will confirm the current checklist.",
            ]),
            "footer": "If you would like to file a complaint or incident report, type the details below.",
        }

    if wants_indigency and wants_clearance:
        return {
            "title": "Barangay Clearance and Certificate of Indigency",
            "intro": f"Both documents are requested at {desk}.",
            "details": "\n".join(f"• {b}" for b in [
                f"Location: {hall} front desk",
                hours_line,
                req_line,
                "Certificate of Indigency for scholarship: state the school or program so staff can note the purpose on the certificate.",
                "Barangay Clearance: usually for employment, school, or local transactions; processing follows the barangay citizen’s charter.",
            ]),
            "footer": "If you would like to file a complaint or incident report, type the details below.",
        }

    if wants_indigency:
        return {
            "title": "Certificate of Indigency",
            "intro": f"Request this at {desk}. Mention if it is for scholarship, medical, or other assistance.",
            "details": "\n".join(f"• {b}" for b in [
                f"Location: {hall} front desk",
                hours_line,
                req_line,
                "Bring any school or agency form that must be attached to the certificate.",
            ]),
            "footer": "If you would like to file a complaint or incident report, type the details below.",
        }

    if wants_clearance:
        return {
            "title": "Barangay Clearance",
            "intro": f"Barangay Clearance is issued at {desk}.",
            "details": "\n".join(f"• {b}" for b in [
                f"Location: {hall} front desk",
                hours_line,
                req_line,
            ]),
            "footer": "If you would like to file a complaint or incident report, type the details below.",
        }

    return {
        "title": "Barangay services and inquiries",
        "intro": f"For documents and other official transactions at {hall}:",
        "details": "\n".join(f"• {b}" for b in [
            "Location: Barangay Hall front desk",
            hours_line,
            weekend_line,
            req_line,
        ]),
        "footer": "Ask about a specific document or schedule, or type a complaint below to log a case.",
    }


def make_inquiry_reply_column(
    payload: dict | None = None,
    *,
    text_dark: str = "#0F172A",
    text_muted: str = "#64748B",
    border: str = "#E2E8F0",
    accent: str = "#2F5DA8",
) -> ft.Control:
    data = payload or build_inquiry_reply("")
    return ft.Column([
        ft.Text(data.get("title") or "Barangay services and inquiries", size=ui(12.5), color=text_dark, weight="bold"),
        ft.Divider(color=border, height=ui(6)),
        ft.Text(data.get("intro") or "", size=ui(11), color=text_muted, weight="bold"),
        ft.Text(data.get("details") or "", size=ui(10.5), color=text_muted),
        ft.Container(height=ui(3)),
        ft.Text(data.get("footer") or "", size=ui(11), color=accent, italic=True),
    ], spacing=3)


def classify_complaint(raw_text: str) -> dict:
    original_input = raw_text or ""
    scrub = anonymize_text(original_input)
    # Classification keeps the resident's wording. database.create_complaint
    # runs anonymize_text again and stores only that scrubbed text.
    # Perform model inference and linguistic triage on the actual input text
    # so critical grievance vocabulary (e.g. 'nagsusuntukan', 'live wire') is never destroyed
    text = original_input.lower()
    used_ml_sector = False
    used_ml_sentiment = False
    confidence_val = 50

    # 1. Language Detection
    language = detect_language(original_input)

    # One snapshot so sector, sentiment, and priority come from the same publish.
    models = ir.live_snapshot()

    # 2. Sector Classification with Hybrid Validation & Safety-First Guardrails
    sector = None
    ml_sec_prob = 0.0
    live_sector_model = models["sector"]
    if live_sector_model is not None:
        try:
            raw_sec_pred = str(live_sector_model.predict([original_input])[0])
            sector = normalize_sector(raw_sec_pred)
            if hasattr(live_sector_model, "predict_proba"):
                probs = live_sector_model.predict_proba([original_input])[0]
                ml_sec_prob = float(max(probs))
            used_ml_sector = True
        except Exception:
            sector = None

    if not sector and models["tfidf_sector"] is not None:
        try:
            sector = normalize_sector(str(models["tfidf_sector"].predict([original_input])[0]))
            used_ml_sector = True
        except Exception:
            sector = None

    # Keyword fallback only when the trained model returns nothing.
    # Manuscript overrides happen once, in calibrate_triage, so a weak word
    # such as "utang" or "poste" cannot replace the model first.
    if not sector:
        sector_scores = {}
        for s, kws in SECTOR_KEYWORDS.items():
            score = 0
            for k in kws:
                pattern = r"\b(?:(?:nag|mag|nagka|pinag)[a-z]{0,4})?" + re.escape(k) + r"\b"
                if re.search(pattern, text):
                    score += 2 if " " in k else 1
            sector_scores[s] = score
        best_kw_sec = max(sector_scores, key=sector_scores.get) if sector_scores and max(sector_scores.values()) > 0 else None
        sector = best_kw_sec or "Others / General"
    sector = normalize_sector(sector)

    # 3. Sentiment Classification & Score
    sentiment = None
    sentiment_prob = None
    if models["sentiment"] is not None:
        try:
            sentiment = str(models["sentiment"].predict([original_input])[0])
            if hasattr(models["sentiment"], "predict_proba"):
                sentiment_prob = float(max(models["sentiment"].predict_proba([original_input])[0]))
                confidence_val = int(sentiment_prob * 100)
            used_ml_sentiment = True
        except Exception:
            sentiment = None

    if sentiment is None and models["tfidf_sentiment"] is not None:
        try:
            sentiment = str(models["tfidf_sentiment"].predict([original_input])[0])
            if hasattr(models["tfidf_sentiment"], "predict_proba"):
                sentiment_prob = float(max(models["tfidf_sentiment"].predict_proba([original_input])[0]))
                confidence_val = int(sentiment_prob * 100)
            used_ml_sentiment = True
        except Exception:
            sentiment = None

    if sentiment is not None:
        mag = sentiment_prob if sentiment_prob is not None else 0.85
        if sentiment == "Negative":
            score = -mag
        elif sentiment == "Positive":
            score = mag * 0.8
        else:
            score = 0.0
        score = max(-0.95, min(0.6, score))
    else:
        neg_hits = sum(text.count(w) for w in NEGATIVE_WORDS)
        pos_hits = sum(text.count(w) for w in POSITIVE_WORDS)
        raw_score = (pos_hits - neg_hits) / max(1, (pos_hits + neg_hits + 1))
        score = max(-0.95, min(0.6, raw_score - 0.35))
        sentiment = "Negative" if score < -0.15 else ("Positive" if score > 0.15 else "Neutral")

    # 4. Priority Triage - Composite Scoring (Manuscript Page 28-29)
    used_ml_priority = False
    priority = None
    if models["priority"] is not None:
        try:
            priority = str(models["priority"].predict([original_input])[0])
            used_ml_priority = True
        except Exception:
            priority = None

    if not priority and models["tfidf_priority"] is not None:
        try:
            priority = str(models["tfidf_priority"].predict([original_input])[0])
            used_ml_priority = True
        except Exception:
            priority = None

    if not priority:
        priority = "Medium" if sentiment == "Negative" else "Low"

    calibration = calibrate_triage(original_input, sector, sentiment, priority)
    # Single 5-sector authority: Safety, Peace, Health, Infrastructure, Others/Admin.
    sector = normalize_sector(calibration["sector"])
    if calibration["sentiment"] != sentiment:
        sentiment = calibration["sentiment"]
        if sentiment == "Negative":
            score = min(score, -0.80)
        elif sentiment == "Positive":
            score = max(score, 0.40)
        else:
            score = 0.0
    if calibration["priority"] != priority:
        priority = calibration["priority"]

    confidence = f"{max(1, min(99, confidence_val))}%"
    model = ir.active_model_label(
        used_ml_sector, used_ml_priority, used_ml_sentiment, snapshot=models
    )

    tags = [kw for kws in SECTOR_KEYWORDS.values() for kw in kws if kw in text][:3]
    if not tags:
        tags = ["baho", "basura", "estero"] if "estero" in text else ["barangay-concern"]

    # 5. RAG Action Plan Generation
    action_plan = None
    try:
        action_plan = generate_action_plan(
            text, sector, priority, query_engine=query_engine, reply_language=language
        )
        precedent = f"{action_plan['ordinance']} | Precedent: {action_plan['precedent']}"
    except Exception:
        precedent = PRECEDENT_MAP.get(sector, PRECEDENT_MAP["Others / General"])

    # Structured Triplet: (Sentiment, Sector, Context) - Manuscript Page 25
    triplet_ctx = "Emergency Hazard" if priority == "Urgent" else ("Citizen Grievance" if sentiment == "Negative" else "Civic Feedback")
    if action_plan and action_plan.get("kp_form_7"):
        triplet_ctx = f"KP Patawag: {action_plan['kp_form_7'].get('cause_title', '')[:35]}..."

    triplet = {
        "sentiment": sentiment,
        "sector": sector,
        "context": triplet_ctx
    }

    votes = []
    try:
        votes = ir.raw_model_votes(original_input)
    except Exception:
        votes = []

    return {
        "sector": sector,
        "sentiment": sentiment,
        "language": language,
        "score": round(score, 2),
        "priority": priority,
        "confidence": confidence,
        "model": model,
        "tags": tags,
        "precedent": precedent,
        "action_plan": action_plan,
        "triplet": triplet,
        "pii_engine": scrub.get("engine"),
        "pii_entities": scrub.get("entities") or [],
        "model_votes": votes,
    }

TEXT_DARK = "#0F172A"
TEXT_MUTED = "#64748B"

def format_ragas_value(value) -> str:
    """Show a stored RAGAS score, or Not evaluated when no real value exists."""
    if value is None:
        return "Not evaluated"
    try:
        return f"{float(value):.0%}"
    except (TypeError, ValueError):
        return "Not evaluated"


def load_ragas_metrics(case_code: str | None = None, plan: dict | None = None) -> dict | None:
    """Prefer rag_evaluations rows; fall back to scores attached to the action plan."""
    metrics = None
    if case_code:
        try:
            metrics = database.get_latest_rag_evaluation_for_case(case_code)
        except Exception:
            metrics = None

    if not metrics and plan:
        ragas_data = plan.get("ragas") or plan.get("ragas_metrics")
        if isinstance(ragas_data, dict) and ragas_data:
            metrics = {
                "faithfulness": ragas_data.get("faithfulness"),
                "answer_relevance": ragas_data.get("answer_relevance"),
                "context_precision": ragas_data.get("context_precision"),
                "evaluator_method": ragas_data.get("evaluator_method") or "bilingual lexical check",
                "evaluated_at": ragas_data.get("evaluated_at"),
            }
    return metrics


def _action_palette(dark: bool) -> dict:
    """Colors for the recommended-action card. Light stays as the original card."""
    if not dark:
        return {
            "card": "#FFFFFF",
            "border": "#D8E4EF",
            "soft": "#F6F9FC",
            "wash": "#F7FAFD",
            "wash_border": "#E1E8F0",
            "ragas": "#EFF6FF",
            "ragas_border": "#BFDBFE",
            "text": TEXT_DARK,
            "muted": TEXT_MUTED,
            "title": "#22324A",
            "accent": "#2F5DA8",
            "accent_text": "#1D4ED8",
            "value": "#1E40AF",
            "sla": "#8A6426",
            "divider": "#E1E8F0",
            "kp": "#F8FAFD",
            "kp_border": "#CBD8E6",
            "kp_title": "#334E73",
        }
    return {
        "card": "#151F2D",
        "border": "#2A394B",
        "soft": "#192433",
        "wash": "#192433",
        "wash_border": "#2A394B",
        "ragas": "#1A2738",
        "ragas_border": "#2E4664",
        "text": "#E7EDF5",
        "muted": "#9AA9BC",
        "title": "#E7EDF5",
        "accent": "#79A8F2",
        "accent_text": "#9EC0F6",
        "value": "#9EC0F6",
        "sla": "#E2C48A",
        "divider": "#2A394B",
        "kp": "#192433",
        "kp_border": "#2A394B",
        "kp_title": "#D8E5F8",
    }


def make_ragas_metrics_ui(metrics: dict | None, dark: bool = False) -> ft.Control:
    """Render Faithfulness, Answer Relevance, and Context Precision from stored RAGAS evidence."""
    palette = _action_palette(dark)

    def chip(label: str, value) -> ft.Control:
        return ft.Container(
            bgcolor=palette["soft"],
            border=ft.Border.all(1, palette["border"]),
            border_radius=6,
            padding=ft.Padding.symmetric(horizontal=8, vertical=6),
            content=ft.Column([
                ft.Text(label, size=ui(8.5), color=palette["muted"]),
                ft.Text(format_ragas_value(value), size=ui(11), weight="bold", color=palette["value"]),
            ], spacing=1),
        )

    has_scores = bool(
        metrics and any(
            metrics.get(key) is not None
            for key in ("faithfulness", "answer_relevance", "context_precision")
        )
    )
    if has_scores:
        method = metrics.get("evaluator_method") or "bilingual lexical check"
        evaluated_at = str(metrics.get("evaluated_at") or "").replace("T", " ")[:19]
        caption = "Steps checked against the retrieved ordinance"
        if "RAGAS" == str(method).strip():
            caption = "Library RAGAS evaluation"
        if evaluated_at:
            caption += f" · {evaluated_at}"
    else:
        caption = "Not evaluated — no RAGAS row in rag_evaluations yet."

    return ft.Container(
        bgcolor=palette["ragas"],
        border=ft.Border.all(1, palette["ragas_border"]),
        border_radius=7,
        padding=8,
        content=ft.Column([
            ft.Text("Retrieval quality check", size=ui(10), weight="bold", color=palette["accent_text"]),
            ft.Text(caption, size=ui(8.5), color=palette["muted"]),
            ft.Row([
                chip("Faithfulness", metrics.get("faithfulness") if metrics else None),
                chip("Answer Relevance", metrics.get("answer_relevance") if metrics else None),
                chip("Context Precision", metrics.get("context_precision") if metrics else None),
            ], spacing=6, run_spacing=6, wrap=True),
        ], spacing=5, tight=True),
    )


def make_model_votes_ui(votes: list | None) -> ft.Control:
    """Show mBERT, XLM-RoBERTa, TF-IDF, and ensemble votes for one complaint."""
    if not votes:
        return ft.Container()
    rows = []
    for vote in votes:
        name = vote.get("model_name") or vote.get("model") or "Model"
        marker = " (live)" if vote.get("is_primary") else ""
        conf = vote.get("sector_confidence", vote.get("sector_conf"))
        conf_txt = ""
        try:
            if conf is not None and str(conf) != "":
                conf_txt = f" · {float(conf) * 100:.0f}% sector"
        except (TypeError, ValueError):
            conf_txt = ""
        rows.append(
            ft.Text(
                f"{name}{marker}: {vote.get('sector') or '—'} · {vote.get('sentiment') or '—'} · {vote.get('priority') or '—'}{conf_txt}",
                size=ui(10.5),
                color=TEXT_MUTED,
            )
        )
    return ft.Column([
        ft.Text("Model comparison", size=ui(10.5), weight="bold", color=TEXT_MUTED),
        *rows,
    ], spacing=2)


def make_action_plan_ui(plan: dict | None, triplet: dict | None = None, case_code: str | None = None, dark: bool = False) -> ft.Control:
    """Render the RAG action plan plus stored RAGAS scores for the linked case."""
    if not plan:
        return ft.Container()
    palette = _action_palette(dark)

    steps_controls = [
        ft.Text(f"• {step}", size=ui(10), color=palette["text"])
        for step in plan.get("steps", [])
    ]

    col_items = [
        ft.Row([
            ico("policy", size=ui(15), color=palette["accent"]),
            ft.Text(
                "Recommended Barangay Action",
                size=ui(10.5),
                weight="bold",
                color=palette["title"],
            ),
        ], spacing=6),
        make_ragas_metrics_ui(load_ragas_metrics(case_code, plan), dark=dark),
        ft.Text(
            f"Policy Reference: {plan.get('ordinance', 'Barangay Ordinance')}",
            size=ui(10.5),
            weight="bold",
            color=palette["text"],
        ),
        ft.Container(
            bgcolor=palette["soft"],
            border=ft.Border.all(1, palette["border"]),
            border_radius=7,
            padding=8,
            content=ft.Column([
                ft.Row([
                    ft.Text("Assigned Office", size=ui(9), color=palette["muted"]),
                    ft.Text(
                        plan.get("department", "Barangay Office"),
                        size=ui(9.5),
                        weight="bold",
                        color=palette["text"],
                        text_align=ft.TextAlign.RIGHT,
                        expand=True,
                    ),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([
                    ft.Text("Target Response", size=ui(9), color=palette["muted"]),
                    ft.Text(
                        plan.get("sla", "24-48 hours"),
                        size=ui(9.5),
                        weight="bold",
                        color=palette["sla"],
                        text_align=ft.TextAlign.RIGHT,
                        expand=True,
                    ),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ], spacing=4),
        ),
    ]

    if triplet:
        col_items.append(
            ft.Container(
                bgcolor=palette["wash"],
                border=ft.Border.all(1, palette["wash_border"]),
                border_radius=6,
                padding=6,
                content=ft.Text(
                    f"Classification: {triplet.get('sentiment')} · {triplet.get('sector')} · {triplet.get('context')}",
                    size=ui(9),
                    color=palette["muted"],
                ),
            )
        )

    col_items.extend([
        ft.Divider(color=palette["divider"], height=ui(8)),
        ft.Text("Recommended next steps", size=ui(10), weight="bold", color=palette["text"]),
        *steps_controls,
        ft.Text(
            f"Precedent: {plan.get('precedent', 'General Protocol')}",
            size=ui(9.5),
            color=palette["muted"],
            italic=True,
        ),
    ])

    if plan.get("kp_form_7"):
        kp = plan["kp_form_7"]
        col_items.append(
            ft.Container(
                bgcolor=palette["kp"],
                border=ft.Border.all(1, palette["kp_border"]),
                border_radius=7,
                padding=9,
                content=ft.Column([
                    ft.Row([
                        ft.Text(
                            "Katarungang Pambarangay — KP Form No. 7",
                            size=ui(10),
                            weight="bold",
                            color=palette["kp_title"],
                            expand=True,
                        ),
                        ft.Text("RA 7160 Sec. 410", size=ui(8.5), color=palette["muted"]),
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.Text(
                        f"Cause of Action: {kp.get('cause_title', '')}",
                        size=ui(9.5),
                        weight="bold",
                        color=palette["text"],
                    ),
                    ft.Text(
                        f"Complainant: {kp.get('complainant')}  |  Respondent: {kp.get('respondent')}",
                        size=ui(9),
                        color=palette["muted"],
                    ),
                    ft.Text(
                        f"Relief Sought: {kp.get('relief', '')}",
                        size=ui(9),
                        color=palette["muted"],
                        italic=True,
                    ),
                    ft.Text(
                        f"Summons Timeline: {kp.get('notice_timeline', '3-5 days')}",
                        size=ui(8.5),
                        color=palette["muted"],
                    ),
                ], spacing=3),
            )
        )

    return ft.Container(
        bgcolor=palette["card"],
        border=ft.Border.all(1, palette["border"]),
        border_radius=8,
        padding=10,
        margin=ft.Margin.only(top=4, bottom=4),
        content=ft.Column(col_items, spacing=5, tight=True),
    )


def insert_complaint(
    raw_text: str,
    submitted_by: str = "Resident User",
    classification: dict | None = None,
    resident_user_id: int | None = None,
) -> tuple[str, str]:
    """Store one complaint atomically and return (case_code, tracking_pin).

    The database replaces raw_text with the anonymized form before INSERT.
    """
    if classification is None:
        classification = classify_complaint(raw_text)
    tracking_pin = database.generate_tracking_pin()
    case_code = database.create_complaint(
        raw_text,
        classification,
        submitted_by=submitted_by,
        resident_token=database.hash_tracking_pin(tracking_pin),
        resident_user_id=resident_user_id,
        source="Resident_Portal",
        is_demo=False,
    )
    return case_code, tracking_pin


def training_corpus_lines() -> list[str]:
    """Counts from the saved training report, not the older 500-record table."""
    root = Path(__file__).resolve().parent
    try:
        report = json.loads((root / "models" / "synthetic_evaluation_report.json").read_text(encoding="utf-8"))
        data = report.get("dataset") or {}
        total = int(data.get("total_samples") or 0)
        train = int(data.get("train_samples") or 0)
        test = int(data.get("test_samples") or 0)
        gap = json.loads((root / "models" / "manuscript_gap_report.json").read_text(encoding="utf-8"))
        validation = int((gap.get("split") or {}).get("validation_rows") or 0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return ["Training corpus counts were not found in the saved evaluation reports."]
    if not total or not train or not test or not validation:
        return ["Training corpus counts were not found in the saved evaluation reports."]
    return [
        f"Compiled corpus: {total:,} rows.",
        f"Least-similar split: fit {train:,}, validation {validation:,}, test {test:,}.",
        "No family is shared across fit, validation, and test. This is not the older 500-record, 70/15/15 table.",
    ]


def fetch_all_complaints():
    """Return only real resident submissions for the production dashboard."""
    return database.list_complaints(include_demo=False)

def update_complaint_status(
    case_id,
    new_status,
    reviewed_by="Barangay Officer",
    notes="",
):
    return database.update_case_status(
        case_id,
        new_status,
        reviewed_by=reviewed_by,
        notes=notes,
    )

def compute_kpis():
    """Production KPI summary based only on real, non-demo submissions."""
    conn = get_db()
    real_filter = "COALESCE(is_demo, 0)=0"
    total = conn.execute(
        f"SELECT COUNT(*) FROM complaints WHERE {real_filter}"
    ).fetchone()[0] or 0
    urgent_high = conn.execute(
        f"SELECT COUNT(*) FROM complaints WHERE {real_filter} AND priority IN ('Urgent','High')"
    ).fetchone()[0] or 0
    pending = conn.execute(
        f"SELECT COUNT(*) FROM complaints WHERE {real_filter} AND status = 'Pending'"
    ).fetchone()[0] or 0
    avg_score_row = conn.execute(
        f"SELECT AVG(score) FROM complaints WHERE {real_filter}"
    ).fetchone()[0]

    conf_rows = conn.execute(
        f"SELECT confidence FROM complaints WHERE {real_filter} AND confidence IS NOT NULL AND confidence != ''"
    ).fetchall()
    conf_vals = []
    for r in conf_rows:
        try:
            conf_vals.append(float(str(r[0]).replace("%", "").strip()))
        except (ValueError, TypeError):
            pass
    avg_conf = f"{sum(conf_vals)/len(conf_vals):.1f}%" if conf_vals else "0.0%"

    conn.close()
    return {
        "total": total,
        "urgent_high": urgent_high,
        "pending": pending,
        "avg_score": round(avg_score_row, 2) if avg_score_row is not None else 0.0,
        "avg_conf": avg_conf,
    }

def compute_sentiment_trends():
    """Extracts actual 7-day longitudinal sentiment volume and detects spikes dynamically from SQLite."""
    conn = get_db()
    rows = conn.execute("""
        SELECT 
            SUBSTR(submitted_at, 1, 10) as dt,
            COUNT(*) as total_cnt,
            SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) as neg_cnt,
            AVG(score) as avg_sc
        FROM complaints 
        WHERE COALESCE(is_demo, 0)=0
          AND submitted_at IS NOT NULL AND LENGTH(submitted_at) >= 10
        GROUP BY dt 
        ORDER BY dt DESC 
        LIMIT 7
    """).fetchall()

    if not rows:
        conn.close()
        return [
            {"day": "—", "neg_h": 0, "score": "0.00", "spike": False}
            for _ in range(7)
        ], "No sentiment data has been recorded yet."

    # Reverse chronologically (oldest to newest)
    rows = list(reversed(rows))
    max_neg = max((r["neg_cnt"] or 0) for r in rows) if rows else 1
    trend_days = []
    spike_day_label = None
    spike_dt = None

    for r in rows:
        dt_str = r["dt"]
        try:
            day_name = datetime.strptime(dt_str, "%Y-%m-%d").strftime("%a")
        except Exception:
            day_name = dt_str[-5:]
        
        neg_c = r["neg_cnt"] or 0
        avg_sc = r["avg_sc"] or -0.50
        # Peak spike condition
        is_spike = (neg_c >= 25) or (neg_c == max_neg and neg_c > 15 and avg_sc < -0.60)
        if is_spike and spike_day_label is None:
            spike_day_label = day_name
            spike_dt = dt_str

        scaled_h = min(95, max(25, int((neg_c / (max_neg if max_neg > 0 else 1)) * 85)))
        trend_days.append({
            "day": day_name,
            "neg_h": scaled_h,
            "score": f"{avg_sc:.2f}",
            "spike": is_spike
        })

    if spike_dt:
        top_sec_row = conn.execute("""
            SELECT sector, COUNT(*) as cnt 
            FROM complaints 
            WHERE COALESCE(is_demo, 0)=0
              AND SUBSTR(submitted_at, 1, 10) = ? 
            GROUP BY sector 
            ORDER BY cnt DESC 
            LIMIT 1
        """, (spike_dt,)).fetchone()
        sec_name = normalize_sector(top_sec_row[0]) if top_sec_row else "Infrastructure"
        spike_warning = f"⚠️ Spike ({spike_day_label}): High Volume of {sec_name} Citizen Grievances"
    else:
        spike_warning = "✓ Stable Trend: Normal distribution across all 5 municipal sectors"

    conn.close()
    return trend_days, spike_warning

def export_complaints_to_csv():
    """Exports all complaints in SQLite to a CSV file in the exports directory."""
    try:
        import csv
        conn = get_db()
        rows = conn.execute("""
            SELECT case_code, submitted_at, sector, sentiment, score, priority, confidence, status, raw_text, precedent 
            FROM complaints 
            WHERE COALESCE(is_demo, 0)=0
            ORDER BY id DESC
        """).fetchall()
        conn.close()
        export_dir = os.path.join(os.path.dirname(__file__), "exports")
        os.makedirs(export_dir, exist_ok=True)
        export_path = os.path.join(export_dir, "exported_complaints.csv")
        with open(export_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Case Code", "Timestamp", "Sector", "Sentiment", "Sentiment Score", 
                "Priority", "Model Confidence", "Status", "Complaint Text", "Precedent / Legal Citation"
            ])
            for r in rows:
                writer.writerow([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]])
        return True, len(rows), export_path
    except Exception as ex:
        return False, 0, str(ex)


def compute_sector_breakdown():
    """Sector totals for real submissions only; empty production DB renders zeros."""
    conn = get_db()
    total = conn.execute(
        "SELECT COUNT(*) FROM complaints WHERE COALESCE(is_demo, 0)=0"
    ).fetchone()[0] or 0
    if total == 0:
        conn.close()
        return [
            {"sector": "Health & Sanitation", "count": 0, "pct": 0},
            {"sector": "Public Safety", "count": 0, "pct": 0},
            {"sector": "Public Infrastructure", "count": 0, "pct": 0},
            {"sector": "Peace & Order", "count": 0, "pct": 0},
            {"sector": "Others / General", "count": 0, "pct": 0},
        ]
    rows = conn.execute(
        """SELECT sector, COUNT(*) as cnt
           FROM complaints
           WHERE COALESCE(is_demo, 0)=0
           GROUP BY sector
           ORDER BY cnt DESC"""
    ).fetchall()
    conn.close()
    counts = {normalize_sector(r["sector"]): int(r["cnt"] or 0) for r in rows}
    sectors = [
        "Health & Sanitation",
        "Public Safety",
        "Public Infrastructure",
        "Peace & Order",
        "Others / General",
    ]
    return [
        {"sector": sector, "count": counts.get(sector, 0),
         "pct": round((counts.get(sector, 0) / total) * 100) if total else 0}
        for sector in sectors
    ]

def fetch_accuracy_ratings_stats():
    return database.get_evaluation_stats()


def _kappa_lines(eval_stats) -> list[str]:
    kappa = eval_stats.get("kappa") or {}
    rubric = kappa.get("rubric") or {}
    rubric_k = rubric.get("cohen_kappa")
    n_cases = rubric.get("n_paired_cases") or 0
    if rubric_k is not None:
        flag = "meets κ ≥ 0.70" if rubric.get("meets_threshold") else "below κ ≥ 0.70"
        rubric_line = f"Cohen's κ (intervenor rubric): {rubric_k:.2f} from {n_cases} paired cases · {flag}"
    else:
        rubric_line = "Cohen's κ (intervenor rubric): Not evaluated (Administrator + Domain Expert must rate the same cases)"
    ann_k = kappa.get("annotation_kappa")
    if ann_k is not None:
        ann = kappa.get("annotation") or {}
        flag = "meets κ ≥ 0.70" if ann.get("meets_threshold") else "below κ ≥ 0.70"
        annotation_line = f"Cohen's κ (dataset annotators): {ann_k:.2f} · {flag}"
    else:
        annotation_line = "Cohen's κ (dataset annotators): Not evaluated (need 3 independent annotator labels)"
    return [rubric_line, annotation_line]

def record_accuracy_rating(
    case_code,
    evaluator_group,
    sent_acc,
    sec_corr,
    rec_rel,
    sys_usa,
    notes,
):
    return database.record_human_evaluation(
        case_code=case_code,
        evaluator_group=evaluator_group,
        sentiment_accuracy=sent_acc,
        sector_correctness=sec_corr,
        recommendation_relevance=rec_rel,
        system_usability=sys_usa,
        feedback_notes=notes,
    )

# ==========================================
# 4. MAIN FLET APPLICATION (FIGURE 1 & 2)
# ==========================================
def ico(name, size=ui(16), color=None):
    if isinstance(name, str):
        enum_name = name.upper().replace(" ", "_").replace("-", "_")
        icon_data = getattr(ft.Icons, enum_name, ft.Icons.CIRCLE)
    else:
        icon_data = name
    return ft.Icon(icon_data, size=size, color=color)

def main(page: ft.Page):
    page.title = "Barangay Decision Support System"
    print("[BUILD] Barangay DSS resident layout v2", flush=True)
    page.padding = 0
    page.spacing = 0
    try:
        page.window.width = 1420
        page.window.height = 880
        page.window.min_width = 360
        page.window.min_height = 560
    except Exception:
        pass
    _VIEWPORT["width"] = 1280.0
    _VIEWPORT["height"] = 860.0
    sync_viewport(getattr(page, "width", None), getattr(page, "height", None))

    def make_border(color_hex, width=ui(1)):
        return ft.Border.all(width, color_hex)

    content_area = ft.Container(expand=True)
    session_user = {"user": None}  # Admin/officer session
    resident_user = {"user": None}  # Registered resident account session
    resident_access = {"mode": None}  # None | "guest" | "account"
    gateway_mode = {"value": "resident"}  # resident | official | register
    resident_session_credentials = {}  # guest/legacy cases linked by Case ID + PIN during this runtime
    current_view = {"name": "gateway"}
    admin_refresh_generation = {"value": 0}

    # Tracks new resident complaints for in-app Admin popup notifications.
    # Existing complaints are used only as the baseline, so the Admin is not
    # flooded with old notifications when first opening the dashboard.
    admin_notification_state = {
        "initialized": False,
        "last_seen_id": 0,
        "popup_open": False,
        "unread": 0,
    }

    # Admin workspace state. Rebuilding the Flet page keeps the selected tab
    # and queue filters instead of returning to the Dashboard every time.
    admin_tab_state = {
        "value": "dashboard",          # dashboard | case_queue | case_review | sentiment | feedback_logs
        "selected_case_code": None,
    }
    admin_queue_state = {
        "search": "",
        "sector": "All Sectors",
        "sort": "Sector (A-Z)",
    }

    # Local UI preferences. Profile photos are stored as base64 on this device only.
    UI_PREFS_PATH = Path(__file__).with_name("ui_preferences.json")
    ui_preferences = {
        "admin_dark": False,
        "resident_dark": False,
        "admin_photo": "",
        "resident_photo": "",
        "resident_name": "Resident User",
    }
    try:
        if UI_PREFS_PATH.exists():
            saved_prefs = json.loads(UI_PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved_prefs, dict):
                ui_preferences.update(saved_prefs)
    except Exception as exc:
        print(f"[UI PREFS WARNING] {exc}", flush=True)

    def save_ui_preferences():
        try:
            UI_PREFS_PATH.write_text(
                json.dumps(ui_preferences, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[UI PREFS SAVE WARNING] {exc}", flush=True)

    def resident_display_name():
        user = resident_user.get("user") or {}
        if user:
            return (user.get("display_name") or user.get("email") or "Resident").strip()
        if resident_access.get("mode") == "guest":
            return "Guest Resident"
        return (ui_preferences.get("resident_name") or "Resident User").strip() or "Resident User"

    def resident_email():
        user = resident_user.get("user") or {}
        if user:
            return (user.get("email") or "").strip()
        return "Guest access" if resident_access.get("mode") == "guest" else ""

    def resident_is_guest():
        return resident_access.get("mode") == "guest" and not resident_user.get("user")

    def resident_is_registered():
        return bool(resident_user.get("user"))

    def current_admin_name():
        user = session_user.get("user") or {}
        return user.get("display_name") or user.get("username") or "Barangay Officer"

    def is_current_super_admin():
        user = session_user.get("user") or {}
        role = str(user.get("role") or "").strip().lower().replace(" ", "").replace("-", "_")
        return bool(user.get("is_super_admin") or role in ("superadmin", "super_admin"))

    def current_admin_role_label():
        user = session_user.get("user") or {}
        if user.get("is_super_admin"):
            return "Super Admin"
        return str(user.get("role") or "admin").replace("_", " ").title()

    def show_toast(msg):
        sb = ft.SnackBar(content=ft.Text(str(msg)), duration=2500)
        try:
            # Older Flet versions expose snack_bar; newer versions may expose open().
            if hasattr(page, "snack_bar"):
                page.snack_bar = sb
                sb.open = True
                page.update()
                return
            opener = getattr(page, "open", None)
            if callable(opener):
                opener(sb)
                return
            if hasattr(page, "overlay"):
                page.overlay.append(sb)
                sb.open = True
                page.update()
        except Exception as exc:
            print(f"[SNACKBAR ERROR] {type(exc).__name__}: {exc}", flush=True)

    def open_dialog(dlg):
        """Open a dialog across old and new Flet Page APIs."""
        try:
            show_dialog = getattr(page, "show_dialog", None)
            if callable(show_dialog):
                show_dialog(dlg)
                return
            opener = getattr(page, "open", None)
            if callable(opener):
                opener(dlg)
                return
            if hasattr(page, "dialog"):
                page.dialog = dlg
                dlg.open = True
                page.update()
                return
            if hasattr(page, "overlay"):
                if dlg not in page.overlay:
                    page.overlay.append(dlg)
                dlg.open = True
                page.update()
                return
            raise RuntimeError("No supported dialog API is available in this Flet version")
        except Exception as exc:
            print(f"[DIALOG ERROR] {type(exc).__name__}: {exc}", flush=True)

    def close_dialog(dlg=None):
        if dlg is None:
            return
        try:
            closer = getattr(page, "close", None)
            if callable(closer):
                closer(dlg)
                return
            pop_dialog = getattr(page, "pop_dialog", None)
            if callable(pop_dialog):
                pop_dialog()
                return
            if hasattr(dlg, "open"):
                dlg.open = False
            if hasattr(page, "overlay") and dlg in page.overlay:
                page.overlay.remove(dlg)
            page.update()
        except Exception as exc:
            print(f"[DIALOG CLOSE ERROR] {type(exc).__name__}: {exc}", flush=True)

    def _profile_avatar(role: str, radius=ui(18), accent="#2F5DA8", bg="#EEF4FA"):
        photo_b64 = ui_preferences.get(f"{role}_photo") or ""
        photo_url = ""
        if role == "resident" and resident_user.get("user"):
            stored = resident_user["user"].get("profile_image") or ""
            if str(stored).startswith(("http://", "https://")):
                photo_url = str(stored)
            elif stored:
                photo_b64 = str(stored)
        diameter = radius * 2
        if photo_url:
            return ft.Container(
                width=diameter, height=diameter, border_radius=radius,
                clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
                content=ft.Image(
                    src=photo_url,
                    width=diameter,
                    height=diameter,
                    fit=ft.BoxFit.COVER,
                    gapless_playback=True,
                ),
            )
        if photo_b64:
            try:
                return ft.Container(
                    width=diameter, height=diameter, border_radius=radius,
                    clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
                    content=ft.Image(
                        src=photo_b64,
                        width=diameter,
                        height=diameter,
                        fit=ft.BoxFit.COVER,
                        gapless_playback=True,
                    ),
                )
            except Exception:
                pass
        return ft.CircleAvatar(
            content=ico("person_outline", size=max(16, radius), color=accent),
            bgcolor=bg, radius=radius,
        )

    def open_profile_dialog(role: str):
        """Open the admin/resident profile editor.

        Flet 1.0+ browser mode does not expose a local filesystem path for a
        picked file, so the picker requests the image bytes directly with
        ``with_data=True``. A manual path is still accepted when the app is
        running natively on a machine where that path is available.
        """
        is_admin = role == "admin"
        display_name = current_admin_name() if is_admin else resident_display_name()

        path_field = ft.TextField(
            label="Selected image / local path",
            hint_text=r"Choose Browse, or paste C:\Users\...\Pictures\photo.jpg",
            text_size=ui(11),
        )
        name_field = ft.TextField(
            label="Display name",
            value=display_name,
            width=fit_width(430),
            text_size=ui(11),
            read_only=is_admin,
        )
        error_text = ft.Text("", size=ui(10), color="#B45353")
        selected_text = ft.Text("No new image selected.", size=ui(9.5), color="#6B7A90")

        # Flet 1.0+ FilePicker state. In WEB_BROWSER mode FilePickerFile.path is
        # normally None, so keep the selected bytes and file name here.
        picker_holder = {
            "picker": None,
            "photo_bytes": None,
            "photo_name": None,
            "photo_path": None,
        }

        def on_pick_result(e):
            files = getattr(e, "files", None) or []
            if not files:
                selected_text.value = "No image selected."
                page.update()
                return

            selected = files[0]
            picked_bytes = getattr(selected, "bytes", None)
            picked_name = getattr(selected, "name", None) or "Selected image"
            picked_path = getattr(selected, "path", None)
            picked_size = getattr(selected, "size", None)

            picker_holder["photo_bytes"] = picked_bytes
            picker_holder["photo_name"] = picked_name
            picker_holder["photo_path"] = picked_path

            path_field.value = picked_path or picked_name
            if picked_size is not None:
                selected_text.value = f"Selected: {picked_name} ({picked_size / 1024:.1f} KB)"
            else:
                selected_text.value = f"Selected: {picked_name}"
            error_text.value = ""
            page.update()

        try:
            picker = ft.FilePicker(on_result=on_pick_result)
            picker_holder["picker"] = picker
            if hasattr(page, "services"):
                try:
                    if picker not in page.services:
                        page.services.append(picker)
                except Exception:
                    pass
        except Exception as exc:
            print(f"[FILE PICKER ERROR] {type(exc).__name__}: {exc}", flush=True)
            picker_holder["picker"] = None

        def save_profile(e):
            # This entire block intentionally lives INSIDE save_profile(), so
            # picked_bytes is always defined before it is checked.
            path_text = (path_field.value or "").strip().strip('"')
            picked_bytes = picker_holder.get("photo_bytes")
            picked_name = picker_holder.get("photo_name") or ""
            resident_photo_b64 = None

            if picked_bytes:
                if len(picked_bytes) > 5 * 1024 * 1024:
                    error_text.value = "Please use an image smaller than 5 MB."
                    page.update()
                    return

                suffix = Path(picked_name).suffix.lower()
                if suffix and suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
                    error_text.value = "Use a PNG, JPG, JPEG, or WEBP image."
                    page.update()
                    return

                encoded_photo = base64.b64encode(picked_bytes).decode("ascii")
                ui_preferences[f"{role}_photo"] = encoded_photo
                if not is_admin:
                    resident_photo_b64 = encoded_photo

            elif path_text:
                p = Path(path_text)
                if not p.is_file():
                    error_text.value = (
                        "Image file was not found. Use Browse in browser mode "
                        "instead of typing a file name."
                    )
                    page.update()
                    return

                if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                    error_text.value = "Use a PNG, JPG, JPEG, or WEBP image."
                    page.update()
                    return

                try:
                    data = p.read_bytes()
                    if len(data) > 5 * 1024 * 1024:
                        error_text.value = "Please use an image smaller than 5 MB."
                        page.update()
                        return

                    encoded_photo = base64.b64encode(data).decode("ascii")
                    ui_preferences[f"{role}_photo"] = encoded_photo
                    if not is_admin:
                        resident_photo_b64 = encoded_photo
                except Exception as exc:
                    error_text.value = f"Could not read image: {exc}"
                    page.update()
                    return

            if not is_admin:
                new_name = (name_field.value or "Resident User").strip() or "Resident User"
                ui_preferences["resident_name"] = new_name

                if resident_user.get("user"):
                    try:
                        resident_user["user"] = database.update_resident_profile(
                            resident_user["user"]["id"],
                            display_name=new_name,
                            profile_image=resident_photo_b64,
                        )
                    except Exception as exc:
                        error_text.value = f"Could not save resident profile: {exc}"
                        page.update()
                        return

            save_ui_preferences()
            close_dialog(profile_dlg)
            show_toast("Profile updated.")
            set_active_view("admin" if is_admin else "resident")

        def remove_photo(e):
            ui_preferences[f"{role}_photo"] = ""

            if not is_admin and resident_user.get("user"):
                try:
                    resident_user["user"] = database.update_resident_profile(
                        resident_user["user"]["id"],
                        display_name=(name_field.value or resident_display_name()).strip(),
                        profile_image="",
                    )
                except Exception as exc:
                    error_text.value = f"Could not remove resident photo: {exc}"
                    page.update()
                    return

            save_ui_preferences()
            close_dialog(profile_dlg)
            show_toast("Profile photo removed.")
            set_active_view("admin" if is_admin else "resident")

        picker = picker_holder.get("picker")
        if picker is not None:
            browse_button = ft.Button(
                content="Browse",
                icon=ft.Icons.FOLDER_OPEN,
                action=ft.PickFiles(
                    picker,
                    allow_multiple=False,
                    with_data=True,
                    file_type=ft.FilePickerFileType.CUSTOM,
                    allowed_extensions=["png", "jpg", "jpeg", "webp"],
                ),
            )
        else:
            browse_button = ft.Button(
                content="Browse unavailable",
                disabled=True,
            )

        profile_dlg = ft.AlertDialog(
            title=ft.Text("Admin Profile" if is_admin else "Resident Profile", weight="bold"),
            content=ft.Container(
                width=fit_width(500),
                content=ft.Column([
                    ft.Row([
                        _profile_avatar(role, radius=ui(28)),
                        ft.Column([
                            ft.Text(display_name, size=ui(13), weight="bold"),
                            ft.Text(
                                "Choose a PNG, JPG, JPEG, or WEBP image up to 5 MB.",
                                size=ui(9.5),
                                color="#6B7A90",
                            ),
                        ], spacing=2, expand=True),
                    ], spacing=12),
                    ft.Divider(height=ui(10)),
                    name_field,
                    ft.ResponsiveRow([
                        ft.Container(content=path_field, col={"xs": 12, "sm": 8}),
                        ft.Container(content=browse_button, col={"xs": 12, "sm": 4}),
                    ], spacing=7, run_spacing=8),
                    selected_text,
                    error_text,
                ], spacing=8, tight=True),
            ),
            actions=[
                ft.TextButton(content=ft.Text("Remove Photo", size=ui(13.5)), on_click=remove_photo),
                ft.TextButton(content=ft.Text("Cancel", size=ui(13.5)), on_click=lambda ev: close_dialog(profile_dlg)),
                ft.Button(content=ft.Text("Save Profile", size=ui(14.5)), bgcolor="#2F5DA8", color="white", on_click=save_profile),
            ],
        )
        open_dialog(profile_dlg)

    def toggle_portal_theme(portal: str):
        key = f"{portal}_dark"
        ui_preferences[key] = not bool(ui_preferences.get(key, False))
        save_ui_preferences()
        set_active_view(portal)

    def request_admin_access(target_view="admin"):
        """Require a real database-backed Admin/Officer account.

        On a fresh database, the first authorized account can be created from the
        setup dialog. After that, every Admin entry requires username/password.
        """
        first_setup = database.count_active_admins() == 0
        username_field = ft.TextField(
            label="Admin username" if first_setup else "Username",
            width=fit_width(330),
            autofocus=True,
            hint_text="e.g. barangayadmin",
        )
        display_name_field = ft.TextField(
            label="Display name",
            width=fit_width(330),
            hint_text="e.g. Barangay Administrator",
        )
        password_field = ft.TextField(
            label="Password",
            password=True,
            can_reveal_password=True,
            width=fit_width(330),
        )
        confirm_field = ft.TextField(
            label="Confirm password",
            password=True,
            can_reveal_password=True,
            width=fit_width(330),
        )
        login_error = ft.Text("", color="#EF4444", size=ui(11))

        def verify_or_create(e):
            username = (username_field.value or "").strip()
            password = password_field.value or ""
            if first_setup:
                if not username:
                    login_error.value = "Username is required."
                    page.update()
                    return
                if len(password) < 8:
                    login_error.value = "Password must be at least 8 characters."
                    page.update()
                    return
                if password != (confirm_field.value or ""):
                    login_error.value = "Passwords do not match."
                    page.update()
                    return
                try:
                    database.create_or_update_user(
                        username,
                        password,
                        role="admin",
                        display_name=(display_name_field.value or username).strip(),
                        actor="First-run setup",
                        is_super_admin=True,
                    )
                    user = database.authenticate_user(username, password)
                except Exception as exc:
                    login_error.value = f"Could not create account: {exc}"
                    page.update()
                    return
            else:
                user = database.authenticate_user(username, password)

            if not user:
                login_error.value = "Invalid username or password."
                page.update()
                return

            session_user["user"] = user
            close_dialog(login_dialog)
            set_active_view(target_view)
            show_toast(f"Welcome, {user.get('display_name') or user.get('username')}.")

        fields = [
            ft.Text(
                "Create the first Super Admin account for this database."
                if first_setup
                else "Authorized Barangay officials and staff only.",
                size=ui(11),
                color="#64748B",
            ),
            username_field,
        ]
        if first_setup:
            fields.append(display_name_field)
        fields.append(password_field)
        if first_setup:
            fields.append(confirm_field)
        fields.append(login_error)

        login_dialog = ft.AlertDialog(
            title=ft.Row([
                ico("lock_outline", size=ui(22), color="#17304E" if not ui_preferences.get("admin_dark") else "#3D7AEE"),
                ft.Text(
                    "First Super Admin Setup" if first_setup else "Barangay Staff Login",
                    size=ui(15),
                    weight="bold",
                ),
            ], spacing=8),
            content=ft.Container(
                width=fit_width(370),
                content=ft.Column(fields, spacing=8, tight=True),
            ),
            actions=[
                ft.TextButton(content=ft.Text("Cancel", size=ui(13.5)), on_click=lambda e: close_dialog(login_dialog)),
                ft.Button(
                    "Create Super Admin" if first_setup else "Sign In",
                    bgcolor="#17304E" if not ui_preferences.get("admin_dark") else "#3D7AEE",
                    color="white",
                    on_click=verify_or_create,
                ),
            ],
        )
        open_dialog(login_dialog)

    def open_intervenor_rating_dialog(case_code, current_sector="Others / General", current_sentiment="Neutral", on_complete=None, resident_feedback=False):
        if not case_code:
            show_toast("Select or submit a case before opening the evaluation rubric.")
            return
        role_dropdown = ft.Dropdown(
            label="Evaluator",
            value="Resident" if resident_feedback else "Administrator",
            options=[
                ft.dropdown.Option("Administrator"),
                ft.dropdown.Option("Domain Expert"),
                ft.dropdown.Option("Resident"),
            ],
            text_size=ui(11),
            dense=True,
            disabled=False,
        )

        sent_slider = ft.Slider(min=1, max=5, divisions=4, value=5, label="{value} Stars")
        sec_slider = ft.Slider(min=1, max=5, divisions=4, value=5, label="{value} Stars")
        rec_slider = ft.Slider(min=1, max=5, divisions=4, value=5, label="{value} Stars")
        sus_slider = ft.Slider(min=1, max=5, divisions=4, value=5, label="{value} Stars")
        notes_field = ft.TextField(
            label="Qualitative Comments & Observations / Komento at Obserbasyon",
            multiline=True, min_lines=2, max_lines=3, text_size=ui(11),
            hint_text="Enter comments on plausibility, legal grounding, or tone... / Ilagay ang iyong komento sa katotohanan, batayang legal, at tono ng sagot...",
        )

        def submit_rating(e):
            record_accuracy_rating(
                case_code=case_code,
                evaluator_group=role_dropdown.value,
                sent_acc=int(sent_slider.value),
                sec_corr=int(sec_slider.value),
                rec_rel=int(rec_slider.value),
                sys_usa=int(sus_slider.value),
                notes=notes_field.value or "Evaluated via Intervenor Rubric"
            )
            close_dialog(rating_dlg)
            show_toast(f"Feedback recorded for {case_code}.")
            if on_complete:
                on_complete()

        rating_dlg = ft.AlertDialog(
            modal=True,
            scrollable=True,
            title=ft.Row([
                ico("star", size=ui(22), color="#F59E0B"),
                ft.Text("Resident Feedback" if resident_feedback else "Case Evaluation", size=ui(14), weight="bold")
            ], spacing=8),
            content=ft.Container(
                width=fit_width(480),
                content=ft.Column([
                    ft.Text(f"Case Target: {case_code} | Sector: {current_sector} | Sentiment: {current_sentiment}", size=ui(11), color="#17304E" if not ui_preferences.get("resident_dark") else "#3D7AEE", weight="bold"),
                    ft.Text(
                        "Cohen's κ needs two rater groups on the same case (Administrator and Domain Expert for the 30-case pack)."
                        if not resident_feedback
                        else "Select whether the evaluator is a Resident, Administrator, or Domain Expert, then rate the case.",
                        size=ui(10),
                        color="#64748B",
                        italic=True,
                    ),
                    ft.Divider(height=ui(10)),
                    role_dropdown,
                    ft.Row([
                        ft.Text("1. Sentiment Accuracy / Katumpakan ng Sentimyento (1–5):", size=ui(10.5), weight="bold", expand=True),
                        ft.Text("Tone matches native language & cultural context", size=ui(9), color="#64748B")
                    ]),
                    sent_slider,
                    ft.Row([
                        ft.Text("2. Sector Correctness / Tugma ng Sektor (1–5):", size=ui(10.5), weight="bold", expand=True),
                        ft.Text("Sector fits problem stated by resident", size=ui(9), color="#64748B")
                    ]),
                    sec_slider,
                    ft.Row([
                        ft.Text("3. Recommendation Relevance / Kaugnayan ng Rekomendasyon (1–5):", size=ui(10.5), weight="bold", expand=True),
                        ft.Text("Administrative recommendation is legally sound & appropriate", size=ui(9), color="#64748B")
                    ]),
                    rec_slider,
                    ft.Row([
                        ft.Text("4. System Usability (SUS) / Kakayahang Gamitin ng System (1–5):", size=ui(10.5), weight="bold", expand=True),
                        ft.Text("Interface is responsive, intuitive, and accessible", size=ui(9), color="#64748B")
                    ]),
                    sus_slider,
                    notes_field
                ], spacing=5, tight=True, scroll=ft.ScrollMode.AUTO),
                height=fit_height(430)
            ),
            actions=[
                ft.TextButton(content=ft.Text("Cancel", size=ui(13.5)), on_click=lambda e: close_dialog(rating_dlg)),
                ft.Button(content=ft.Text("Submit Rating / Isumite ang Rating", size=ui(14.5)), bgcolor="#17304E" if not ui_preferences.get("resident_dark") else "#3D7AEE", color="white", on_click=submit_rating)
            ]
        )
        open_dialog(rating_dlg)

    def open_blgu_validation_dialog():
        eval_stats = database.get_evaluation_stats()
        rag_stats = database.get_rag_evaluation_stats()
        kappa_lines = _kappa_lines(eval_stats)
        realism = eval_stats.get("overall_avg") if eval_stats.get("total") else None
        dark_box = bool(ui_preferences.get("resident_dark") or ui_preferences.get("admin_dark"))
        box_bg = "#17352E" if dark_box else "#ECFDF5"
        box_border = "#2F6B58" if dark_box else "#A7F3D0"
        box_title = "#8FD3B9" if dark_box else "#065F46"
        box_text = "#C9E7DB" if dark_box else "#047857"
        blgu_dlg = ft.AlertDialog(
            title=ft.Row([
                ico("verified", size=ui(24), color="#10B981"),
                ft.Text("LGU System Validation & RA 10173 Compliance", size=ui(14), weight="bold")
            ], spacing=8),
            content=ft.Container(
                width=fit_width(500),
                content=ft.Column([
                    ft.Container(
                        bgcolor=box_bg, border=ft.Border.all(1, box_border), border_radius=6, padding=10,
                        content=ft.Column([
                            ft.Text("LOCAL GOVERNMENT UNIT SYSTEM VALIDATION", size=ui(10), weight="bold", color=box_title),
                            ft.Text("Scope: Barangay Governance Decision Support Framework", size=ui(11), weight="bold", color=box_text),
                            ft.Text("Validation Instrument: Realism & Plausibility Rating Rubric across Summons & Inquiries", size=ui(10), color=box_title),
                            ft.Text(
                                f"Recorded rubric average: {realism:.2f} / 5.0 from {eval_stats.get('total', 0)} ratings"
                                if realism else "Recorded rubric average: Not evaluated",
                                size=ui(10.5), weight="bold", color=box_text
                            ),
                            ft.Text(kappa_lines[0], size=ui(10), color=box_title),
                            ft.Text(kappa_lines[1], size=ui(10), color=box_title),
                            ft.Text(
                                f"RAGAS faithfulness: {rag_stats['faithfulness']:.0%}" if rag_stats.get("faithfulness") is not None else "RAGAS faithfulness: Not evaluated",
                                size=ui(10), color=box_title
                            ),
                        ], spacing=2)
                    ),
                    ft.Divider(height=ui(10)),
                    ft.Text("DATA PRIVACY ACT OF 2012 (RA 10173) AUDIT:", size=ui(10.5), weight="bold", color=box_title if dark_box else "#1E293B"),
                    ft.Text("• Shift to Synthetic Dataset: Raw personal records protected from disclosure.", size=ui(10), color=box_text if dark_box else "#475569"),
                    ft.Text("• Pseudonymized Identifiers: Masked to standard citizen tokens.", size=ui(10), color=box_text if dark_box else "#475569"),
                    ft.Text("• Intake scrubbing: Microsoft Presidio when installed, otherwise local phone/email/address/name masks.", size=ui(10), color=box_text if dark_box else "#475569"),
                    ft.Divider(height=ui(10)),
                    ft.Text("TRAINING CORPUS USED BY THIS SYSTEM:", size=ui(10.5), weight="bold", color=box_title if dark_box else "#1E293B"),
                    *[ft.Text("• " + line, size=ui(10), color=box_text if dark_box else "#475569") for line in training_corpus_lines()],
                ], spacing=6, tight=True, scroll=ft.ScrollMode.AUTO),
                height=fit_height(380)
            ),
            actions=[
                ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(blgu_dlg))
            ]
        )
        open_dialog(blgu_dlg)

    # Real-state Session State (starts clean/unsubmitted)
    current_session_case = {
        "code": None,
        "sector": "—",
        "sentiment": "—",
        "language": "—",
        "confidence": "—",
        "status": "Ready",
        "precedent": None,
        "tracking_pin": None,
    }

    # Preserved resident chat history across tab switches
    # Clean initial state: only welcoming prompt & sector starter chips
    resident_chat_history = [
        {
            "role": "bot",
            "kind": "welcome",
            "text": "Welcome to the Barangay Decision Support System Resident Feedback Portal. You may submit a complaint, concern, or service inquiry in Bikol, Filipino, or English."
        },
        {
            "role": "bot",
            "kind": "prompt",
            "title": "What type of concern would you like to report?",
            "subtitle": "Select a category below or directly type your concern in the input field:"
        }
    ]

    # ------------------------------------------------------------
    # FIGURE 1: RESIDENT FEEDBACK CHATBOT (LIGHT THEME)
    # ------------------------------------------------------------
    def build_resident_portal():
        dark_mode = bool(ui_preferences.get("resident_dark", False))
        page.theme_mode = ft.ThemeMode.DARK if dark_mode else ft.ThemeMode.LIGHT

        # Cream light theme and navy dark theme, shared with the admin portal.
        PAGE_BG = "#0E141C" if dark_mode else "#F3F0E8"
        CARD_BG = "#17202B" if dark_mode else "#FFFCF7"
        HEADER_BG = "#0C1218" if dark_mode else "#F7F4EE"
        BORDER_COLOR = "#2A3544" if dark_mode else "#E4DDD2"
        TEXT_DARK = "#F4F7FB" if dark_mode else "#1C2430"
        TEXT_MUTED = "#8B97A8" if dark_mode else "#8A8175"
        TEXT_SECONDARY = "#A8B3C2" if dark_mode else "#5C6570"
        PRIMARY_BLUE = "#3D7AEE" if dark_mode else "#17304E"
        PRIMARY_BLUE_DARK = "#F4F7FB" if dark_mode else "#1C2430"
        SOFT_BLUE = "#243044" if dark_mode else "#EFEAE2"
        CHIP_BG = "#1C2836" if dark_mode else "#F3EFE7"
        SURFACE_ALT = "#121A24" if dark_mode else "#F7F4EE"
        NEUTRAL_BG = "#243044" if dark_mode else "#EFEAE2"
        SUCCESS_BG = "#17352E" if dark_mode else "#ECFDF5"
        WARNING_BG = "#3A2F1D" if dark_mode else "#FEF3C7"
        DANGER_BG = "#3B2328" if dark_mode else "#FEE2E2"
        SUCCESS_TEXT = "#8FD3B9" if dark_mode else "#047857"
        WARNING_TEXT = "#D9B875" if dark_mode else "#D97706"
        DANGER_TEXT = "#E39B9B" if dark_mode else "#DC2626"
        page.bgcolor = PAGE_BG

        def go_to_resident_auth(mode="resident"):
            gateway_mode["value"] = mode
            set_active_view("gateway")

        def show_guest_account_prompt():
            dlg = ft.AlertDialog(
                title=ft.Text("Keep your complaint history", weight="bold", color=TEXT_DARK),
                content=ft.Container(
                    width=fit_width(410),
                    content=ft.Column([
                        ft.Text(
                            "Guest access does not require registration. Your current cases can still be tracked using the Case ID and private PIN.",
                            size=ui(10.5), color=TEXT_DARK,
                        ),
                        ft.Text(
                            "Create an account only if you want your complaints and status history to appear automatically whenever you sign in.",
                            size=ui(10), color=TEXT_MUTED,
                        ),
                    ], spacing=8, tight=True),
                ),
                actions=[
                    ft.TextButton(content=ft.Text("Continue as Guest", size=ui(13.5)), on_click=lambda e: close_dialog(dlg)),
                    ft.TextButton(content=ft.Text("Sign In", size=ui(13.5)), on_click=lambda e: (close_dialog(dlg), go_to_resident_auth("resident"))),
                    ft.Button(content=ft.Text("Create Account", size=ui(14.5)), bgcolor=PRIMARY_BLUE, color="white", on_click=lambda e: (close_dialog(dlg), go_to_resident_auth("register"))),
                ],
            )
            open_dialog(dlg)

        def _resident_cases_for_session():
            cases_by_id = {}
            user = resident_user.get("user")
            if user:
                try:
                    for case in database.list_resident_complaints(user["id"]):
                        cases_by_id[case["id"]] = case
                except Exception as exc:
                    print(f"[RESIDENT CASES WARNING] {exc}", flush=True)

            stale = []
            for code, pin in resident_session_credentials.items():
                case = database.get_case_by_tracking(code, pin)
                if case:
                    cases_by_id[case["id"]] = case
                else:
                    stale.append(code)
            for code in stale:
                resident_session_credentials.pop(code, None)
            return sorted(cases_by_id.values(), key=lambda c: c.get("id", 0), reverse=True)

        def _tracking_stage(status):
            if status in ("Resolved",):
                return "Resolved", "#2F7D67", "#EEF7F4"
            if status in ("Assigned", "Approved"):
                return "Assigned to Committee", "#2F5DA8", "#EEF4FA"
            if status in ("Escalated", "Overridden"):
                return status, "#A34A4A", "#FAEEEE"
            return "Pending Review", "#9A6E2E", "#FBF6EA"

        def show_resident_case_history(case):
            history = database.get_case_history(case["id"])
            timeline = []
            for h in history:
                timeline.append(
                    ft.Container(
                        padding=10,
                        border=ft.Border.all(1, BORDER_COLOR),
                        border_radius=7,
                        bgcolor=SURFACE_ALT,
                        content=ft.Column([
                            ft.Row([
                                ft.Text(h.get("new_status") or "Updated", size=ui(10.5), weight="bold", color=PRIMARY_BLUE),
                                ft.Text(str(h.get("changed_at", "")).replace("T", " "), size=ui(8.5), color=TEXT_MUTED),
                            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                            ft.Text(h.get("notes") or "Case status updated.", size=ui(9.5), color=TEXT_DARK),
                            ft.Text(f"Updated by: {h.get('changed_by') or 'System'}", size=ui(8.5), color=TEXT_MUTED),
                        ], spacing=3),
                    )
                )
            if not timeline:
                timeline.append(ft.Text("No status history recorded yet.", size=ui(10), color=TEXT_MUTED))
            detail_dlg = ft.AlertDialog(
                title=ft.Column([
                    ft.Text(case.get("case_code", "Case"), size=ui(14), weight="bold", color=TEXT_DARK),
                    ft.Text(case.get("status") or "Pending", size=ui(9.5), color=PRIMARY_BLUE),
                ], spacing=1),
                content=ft.Container(
                    width=fit_width(560), height=fit_height(430),
                    content=ft.Column([
                        ft.Text("Complaint", size=ui(9), weight="bold", color=TEXT_MUTED),
                        ft.Text(case.get("raw_text") or "", size=ui(11), color=TEXT_DARK),
                        ft.Row([
                            ft.Text(f"Sector: {case.get('sector') or '—'}", size=ui(9.5), color=TEXT_MUTED),
                            ft.Text(f"Priority: {case.get('priority') or '—'}", size=ui(9.5), color=TEXT_MUTED),
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Divider(color=BORDER_COLOR),
                        ft.Text("Case History", size=ui(11), weight="bold", color=TEXT_DARK),
                        ft.Column(timeline, spacing=7),
                    ], spacing=7, scroll=ft.ScrollMode.AUTO),
                ),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(detail_dlg))],
            )
            open_dialog(detail_dlg)

        def show_my_complaints():
            user_cases = _resident_cases_for_session()
            if not user_cases and resident_is_guest():
                show_guest_account_prompt()
                return
            if not user_cases:
                show_toast("No complaints are linked to this account yet.")
                return
            items = []
            if resident_is_guest():
                items.append(
                    ft.Container(
                        padding=10,
                        border=ft.Border.all(1, BORDER_COLOR),
                        border_radius=8,
                        bgcolor=SOFT_BLUE,
                        content=ft.Column([
                            ft.Text("Guest session", size=ui(10.5), weight="bold", color=PRIMARY_BLUE_DARK),
                            ft.Text(
                                "These cases are available during this session. Save each Case ID and private PIN for later tracking, or create an account for persistent complaint history.",
                                size=ui(9.5), color=TEXT_MUTED,
                            ),
                            ft.TextButton(content=ft.Text("Create an account", size=ui(13.5)), on_click=lambda e: go_to_resident_auth("register")),
                        ], spacing=3),
                    )
                )
            for uc in user_cases:
                st = uc.get("status", "Pending")
                stage_text, stage_color, stage_bg = _tracking_stage(st)
                prio = uc.get("priority", "Medium")
                prio_col = "#DC2626" if prio == "Urgent" else ("#F59E0B" if prio == "High" else PRIMARY_BLUE)
                items.append(
                    ft.Container(
                        padding=12, border=make_border(BORDER_COLOR), border_radius=8, bgcolor=SURFACE_ALT,
                        content=ft.Column([
                            ft.Row([
                                ft.Row([
                                    ft.Text(uc["case_code"], weight="bold", size=ui(12), color=PRIMARY_BLUE),
                                    ft.Container(content=ft.Text(prio, weight="bold", size=ui(8.5), color="white"), bgcolor=prio_col, padding=ft.Padding.only(left=5, right=5, top=1, bottom=1), border_radius=4),
                                ], spacing=6),
                                ft.Text(st, weight="bold", size=ui(9), color=stage_color),
                            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                            ft.Text(f'"{uc["raw_text"]}"', size=ui(11), color=TEXT_DARK, max_lines=3, overflow=ft.TextOverflow.ELLIPSIS),
                            ft.Container(
                                bgcolor=stage_bg, border=ft.Border.all(1, "#DBEAFE"), border_radius=4,
                                padding=ft.Padding.symmetric(horizontal=8, vertical=4),
                                content=ft.Row([
                                    ico("timeline", size=ui(13), color=stage_color),
                                    ft.Text(stage_text, size=ui(9.5), weight="bold", color=stage_color),
                                ], spacing=5),
                            ),
                            ft.Row([
                                ft.Text(f"Sector: {uc.get('sector', 'General')}", size=ui(9), color=TEXT_MUTED),
                                ft.Text(f"Date: {str(uc.get('submitted_at', ''))[:10]}", size=ui(9), color=TEXT_MUTED),
                            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                            ft.Row([
                                ft.Container(expand=True),
                                ft.OutlinedButton(content=ft.Text("View History", size=ui(14)), on_click=lambda e, c=uc: show_resident_case_history(c)),
                            ]),
                        ], spacing=5),
                    )
                )
            dlg = ft.AlertDialog(
                title=ft.Row([ico("assignment", size=ui(20), color=PRIMARY_BLUE), ft.Text("My Complaints", weight="bold", size=ui(14))], spacing=8),
                content=ft.Container(width=fit_width(540), height=fit_height(390), content=ft.Column(items, scroll=ft.ScrollMode.AUTO, spacing=10)),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(dlg))],
            )
            open_dialog(dlg)

        def show_notifications():
            cases = _resident_cases_for_session()
            notifications = []
            for case in cases:
                history = database.get_case_history(case["id"])
                for h in history:
                    notifications.append((h.get("changed_at", ""), case["case_code"], h))
            notifications.sort(key=lambda x: x[0], reverse=True)
            items = []
            for _, code, h in notifications[:30]:
                new_status = h.get("new_status") or "Updated"
                col = "#10B981" if new_status == "Resolved" else ("#DC2626" if new_status in ("Escalated", "Overridden") else PRIMARY_BLUE)
                items.append(
                    ft.Container(
                        padding=10, border=make_border(BORDER_COLOR), border_radius=8, bgcolor=SURFACE_ALT,
                        content=ft.Column([
                            ft.Row([ft.Text(code, weight="bold", color=PRIMARY_BLUE), ft.Text(new_status, weight="bold", size=ui(10), color=col)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                            ft.Text(f"{h.get('old_status') or 'Submitted'} → {new_status}", size=ui(10.5), weight="bold", color=TEXT_DARK),
                            ft.Text(h.get("notes") or "Case status updated.", size=ui(10), color=TEXT_MUTED),
                            ft.Text(str(h.get("changed_at", "")).replace("T", " "), size=ui(9), color=TEXT_MUTED),
                        ], spacing=3),
                    )
                )
            if not items:
                items = [ft.Text("No notifications for your tracked cases yet.", color=TEXT_MUTED)]
            dlg = ft.AlertDialog(
                title=ft.Row([ico("notifications", size=ui(20), color=PRIMARY_BLUE), ft.Text("Notifications", weight="bold", size=ui(14))], spacing=8),
                content=ft.Container(width=fit_width(520), height=fit_height(380), content=ft.Column(items, scroll=ft.ScrollMode.AUTO, spacing=8)),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(dlg))],
            )
            open_dialog(dlg)

        def show_track_case_dialog():
            case_field = ft.TextField(label="Case ID", hint_text="BRGY-2026-000123", width=fit_width(330))
            pin_field = ft.TextField(label="Tracking PIN", password=True, can_reveal_password=True, width=fit_width(330))
            error_text = ft.Text("", color="#DC2626", size=ui(10))

            def track_case(e):
                code = (case_field.value or "").strip().upper()
                pin = (pin_field.value or "").strip()
                case = database.get_case_by_tracking(code, pin)
                if not case:
                    error_text.value = "Case ID or tracking PIN is incorrect."
                    page.update()
                    return
                resident_session_credentials[code] = pin
                if resident_user.get("user"):
                    try:
                        database.link_case_to_resident(code, pin, resident_user["user"]["id"])
                    except Exception as exc:
                        error_text.value = str(exc)
                        page.update()
                        return
                current_session_case.update({
                    "code": code,
                    "sector": case.get("sector") or "—",
                    "sentiment": case.get("sentiment") or "—",
                    "language": "—",
                    "confidence": case.get("confidence") or "—",
                    "status": case.get("status") or "Pending",
                    "precedent": case.get("precedent"),
                    "tracking_pin": pin,
                })
                close_dialog(dlg)
                show_toast(f"{code} linked to this session.")
                set_active_view("resident")

            dlg = ft.AlertDialog(
                title=ft.Row([ico("search", size=ui(20), color=PRIMARY_BLUE), ft.Text("Track a Case", weight="bold", size=ui(14))], spacing=8),
                content=ft.Container(width=fit_width(360), content=ft.Column([
                    ft.Text("Enter the Case ID and private tracking PIN given when the complaint was submitted.", size=ui(10.5), color=TEXT_MUTED),
                    case_field, pin_field, error_text,
                ], spacing=8, tight=True)),
                actions=[
                    ft.TextButton(content=ft.Text("Cancel", size=ui(13.5)), on_click=lambda e: close_dialog(dlg)),
                    ft.Button(content=ft.Text("Track Case", size=ui(14.5)), bgcolor=PRIMARY_BLUE, color="white", on_click=track_case),
                ],
            )
            open_dialog(dlg)

        def show_privacy_dialog():
            dlg = ft.AlertDialog(
                title=ft.Row([ico("privacy_tip", size=ui(20), color=PRIMARY_BLUE), ft.Text("Privacy & Case Access", weight="bold", size=ui(14))], spacing=8),
                content=ft.Container(width=fit_width(500), content=ft.Column([
                    ft.Text("Barangay Decision Support System supports both guest access and optional resident accounts.", size=ui(11), color=TEXT_DARK),
                    ft.Text(
                        "• Guest access does not require registration. Save your Case ID and private tracking PIN.\n"
                        "• Registered residents can keep a persistent complaint history linked to their account.\n"
                        "• Do not share your tracking PIN.\n"
                        "• Resident accounts never provide access to the Admin Dashboard.",
                        size=ui(10.5), color=TEXT_MUTED,
                    ),
                ], spacing=8, tight=True)),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(dlg))],
            )
            open_dialog(dlg)

        def start_new_conversation(e=None):
            """Start a fresh visible chat without deleting any saved complaint records."""
            resident_chat_history[:] = [
                {
                    "role": "bot",
                    "kind": "welcome",
                    "text": (
                        "Welcome to the Barangay Decision Support System Resident Feedback Portal. "
                        "You may submit a complaint, concern, or service inquiry in "
                        "Bikol, Filipino, or English."
                    ),
                },
                {
                    "role": "bot",
                    "kind": "prompt",
                    "title": "What type of concern would you like to report?",
                    "subtitle": "Select a category below or directly type your concern in the input field:",
                },
            ]
            current_session_case.update({
                "code": None,
                "sector": "—",
                "sentiment": "—",
                "language": "—",
                "confidence": "—",
                "status": "Ready",
                "precedent": None,
                "tracking_pin": None,
            })
            # Keep resident_session_credentials intact: New Conversation must never
            # delete or unlink saved complaints from the current guest/account session.
            set_active_view("resident")
            show_toast("New conversation started. Saved complaints were not deleted.")

        # SSS-inspired top masthead and navigation
        notification_count = sum(
            len(database.get_case_history(c["id"]))
            for c in _resident_cases_for_session()
        )

        resident_top_header = ft.Container(
            bgcolor=HEADER_BG,
            border=ft.Border.only(bottom=ft.BorderSide(1, BORDER_COLOR)),
            padding=ft.Padding.symmetric(horizontal=14, vertical=10),
            content=ft.ResponsiveRow(
                controls=[
                    ft.Container(
                        col={"xs": 12, "sm": 7},
                        content=ft.Row([
                            ft.Container(
                                width=ui(42), height=ui(42),
                                bgcolor=PRIMARY_BLUE,
                                border_radius=8,
                                alignment=ft.Alignment.CENTER,
                                content=ico("account_balance", size=ui(21), color="white"),
                            ),
                            ft.Column([
                                ft.Text(
                                    "Barangay DSS" if phone_layout() else "Barangay Decision Support System",
                                    size=ui(16 if phone_layout() else 17),
                                    weight="bold",
                                    color=PRIMARY_BLUE_DARK,
                                    max_lines=1,
                                    overflow=ft.TextOverflow.ELLIPSIS,
                                ),
                                ft.Text(
                                    "Resident Portal" if phone_layout() else "Resident Feedback and Case Tracking Portal",
                                    size=ui(10),
                                    color=TEXT_MUTED,
                                    max_lines=1,
                                    overflow=ft.TextOverflow.ELLIPSIS,
                                ),
                            ], spacing=1, expand=True),
                        ], spacing=10),
                    ),
                    ft.Container(
                        col={"xs": 12, "sm": 5},
                        content=ft.Row([
                            ft.IconButton(
                                icon_size=ui(23),
                                icon=ft.Icons.LIGHT_MODE_OUTLINED if dark_mode else ft.Icons.DARK_MODE_OUTLINED,
                                icon_color=PRIMARY_BLUE,
                                tooltip="Switch to light mode" if dark_mode else "Switch to dark mode",
                                on_click=lambda e: toggle_portal_theme("resident"),
                            ),
                            ft.Container(
                                border_radius=8, padding=ft.Padding.symmetric(horizontal=6, vertical=4),
                                on_click=(
                                    (lambda e: open_profile_dialog("resident"))
                                    if resident_is_registered()
                                    else (lambda e: show_guest_account_prompt())
                                ),
                                content=ft.Row([
                                    ft.Column([
                                        ft.Text(resident_display_name(), size=ui(11), weight="bold", color=TEXT_DARK, text_align=ft.TextAlign.RIGHT, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                        ft.Text(resident_email() or "Resident Services", size=ui(8.5), color=TEXT_MUTED, text_align=ft.TextAlign.RIGHT, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                    ], spacing=0, horizontal_alignment=ft.CrossAxisAlignment.END),
                                    _profile_avatar("resident", radius=ui(18), accent=PRIMARY_BLUE_DARK, bg=SOFT_BLUE),
                                ], spacing=9),
                            ),
                        ], spacing=5, alignment=ft.MainAxisAlignment.END),
                    ),
                ],
                spacing=8,
                run_spacing=6,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        )

        def nav_item(icon_name, label, handler, active=False, badge=None):
            short = {
                "New Conversation": "New",
                "My Complaints": "Complaints",
                "Track Case": "Track",
                "Notifications": "Alerts",
                "Create Account": "Account",
                "Exit Guest": "Exit",
                "Sign Out": "Exit",
            }
            shown = short.get(label, label) if phone_layout() else label
            controls = [ico(icon_name, size=ui(16), color=PRIMARY_BLUE if active else TEXT_SECONDARY),
                        ft.Text(shown, size=ui(11.5), weight="bold" if active else "normal", color=PRIMARY_BLUE if active else TEXT_SECONDARY)]
            if badge is not None:
                controls.append(
                    ft.Container(
                        content=ft.Text(str(badge), size=ui(8.5), color="white", weight="bold"),
                        bgcolor=PRIMARY_BLUE,
                        padding=ft.Padding.symmetric(horizontal=5, vertical=1),
                        border_radius=8,
                    )
                )
            return ft.Container(
                padding=ft.Padding.symmetric(horizontal=8 if phone_layout() else 12, vertical=8),
                bgcolor=SOFT_BLUE if active else HEADER_BG,
                border_radius=6,
                content=ft.Row(controls, spacing=6),
                on_click=handler,
            )

        resident_nav_bar = ft.Container(
            bgcolor=HEADER_BG,
            border=ft.Border.only(bottom=ft.BorderSide(1, BORDER_COLOR)),
            padding=ft.Padding.symmetric(horizontal=10, vertical=5),
            content=ft.Row([
                nav_item("add_comment_outlined", "New Conversation", start_new_conversation, active=True),
                nav_item("assignment_outlined", "My Complaints", lambda e: show_my_complaints()),
                nav_item("search", "Track Case", lambda e: show_track_case_dialog()),
                nav_item("notifications_none", "Notifications", lambda e: show_notifications(), badge=notification_count),
                nav_item("privacy_tip_outlined", "Privacy", lambda e: show_privacy_dialog()),
                nav_item(
                    "person_add_alt_1" if resident_is_guest() else "person_outline",
                    "Create Account" if resident_is_guest() else "Profile",
                    (lambda e: go_to_resident_auth("register")) if resident_is_guest() else (lambda e: open_profile_dialog("resident")),
                ),
                nav_item("logout", "Exit Guest" if resident_is_guest() else "Sign Out", lambda e: sign_out_resident()),
            ], spacing=4, scroll=ft.ScrollMode.AUTO),
        )

        def bot_bubble(content_control, width=600):
            body = content_control if isinstance(content_control, ft.Control) else ft.Text(str(content_control), size=ui(12.5), color=TEXT_DARK)
            return ft.Row([
                ft.Container(
                    content=body,
                    bgcolor=SURFACE_ALT,
                    border=ft.Border.all(1, BORDER_COLOR),
                    padding=12,
                    border_radius=8,
                ),
            ])

        def user_bubble(text, width=400):
            return ft.Row([
                ft.Container(expand=1 if phone_layout() else 3),
                ft.Container(
                    expand=6 if phone_layout() else 4,
                    content=ft.Text(text, size=ui(12.5), color="white"),
                    bgcolor=PRIMARY_BLUE,
                    padding=12,
                    border_radius=8,
                ),
            ], vertical_alignment=ft.CrossAxisAlignment.START)

        def send_preset_sector(sector_title, sample_text):
            input_field.value = sample_text
            page.update()

        chips_row = ft.Row([
            ft.OutlinedButton(
                        content=ft.Text("Health & Sanitation", size=ui(14)),
                on_click=lambda e: send_preset_sector("Health & Sanitation", "Paki-schedule po nin fogging ta dakol na an lamok asin dengue sa samong purok."),
            ),
            ft.OutlinedButton(
                        content=ft.Text("Public Safety", size=ui(14)),
                on_click=lambda e: send_preset_sector("Public Safety", "May nakatambay na naghahamon nin away asin may dalang patalim sa may kanto, delikado an sitwasyon!"),
            ),
            ft.OutlinedButton(
                        content=ft.Text("Public Infrastructure", size=ui(14)),
                on_click=lambda e: send_preset_sector("Public Infrastructure", "Dae na naililimpyo an estero saamo. Puro basura na, nakakaabot na saamong harong an baho. Pundido man an poste!"),
            ),
            ft.OutlinedButton(
                        content=ft.Text("Peace & Order", size=ui(14)),
                on_click=lambda e: send_preset_sector("Peace & Order", "Gusto ko magpatawag sa Lupon para sa KP Form 7 ta dai nagbabayad nin utang na 20,000 pesos an sakong kataid."),
            ),
            ft.OutlinedButton(
                        content=ft.Text("Others / General", size=ui(14)),
                on_click=lambda e: send_preset_sector("Others / General", "Ano po an mga rekisitos para sa pagkuha nin Barangay Clearance asin Indigency Certificate?"),
            ),
        ], spacing=7, wrap=True)

        chat_list = ft.Column(
            spacing=12,
            tight=True,
            visible=False,
            controls=[]
        )

        for item in resident_chat_history:
            if item.get("kind") in ("welcome", "prompt"):
                continue
            if item.get("role") == "user":
                chat_list.controls.append(user_bubble(item.get("text", "")))
            elif item.get("kind") == "welcome":
                chat_list.controls.append(bot_bubble(item.get("text", "")))
            elif item.get("kind") == "prompt":
                chat_list.controls.append(bot_bubble(ft.Column([
                    ft.Text(item.get("title", ""), size=ui(12.5), color=TEXT_DARK, weight="bold"),
                    ft.Text(item.get("subtitle", ""), size=ui(11), color=TEXT_MUTED),
                    ft.Container(height=ui(4)),
                    chips_row
                ], spacing=2)))
            elif item.get("kind") == "greeting_reply":
                chat_list.controls.append(
                    bot_bubble(
                        ft.Column([
                            ft.Text("Welcome to Barangay DSS.", size=ui(12.5), color=TEXT_DARK, weight="bold"),
                            ft.Text("This portal accepts complaints, service concerns, and community feedback for this barangay.", size=ui(11.5), color=TEXT_DARK),
                            ft.Divider(color=BORDER_COLOR, height=ui(8)),
                            ft.Text("You may submit complaints or community concerns regarding:", size=ui(11), color=TEXT_MUTED, weight="bold"),
                            ft.Text("• Infrastructure: Damaged roads, drainage, clogged canals/esteros, streetlights\n• Safety & Peace/Order: Excessive noise, disturbances, brawls, public intoxication\n• Health & Sanitation: Uncollected garbage, dengue prevention, medical supplies, health center concerns", size=ui(10.5), color=TEXT_MUTED),
                            ft.Container(height=ui(4)),
                            ft.Text("Please enter your concern below or choose a service category above.", size=ui(11), color=PRIMARY_BLUE, italic=True)
                        ], spacing=3)
                    )
                )
            elif item.get("kind") == "gratitude_reply":
                chat_list.controls.append(
                    bot_bubble(
                        ft.Column([
                            ft.Text("Thank you for using the Resident Feedback Portal.", size=ui(12.5), color=TEXT_DARK, weight="bold"),
                            ft.Text("The barangay is always dedicated to serving our community. Please let us know if you have any additional concerns or feedback.", size=ui(11.5), color=TEXT_DARK)
                        ], spacing=3)
                    )
                )
            elif item.get("kind") == "inquiry_reply":
                payload = {
                    "title": item.get("title"),
                    "intro": item.get("intro"),
                    "details": item.get("details"),
                    "footer": item.get("footer"),
                }
                if not any(payload.values()):
                    payload = build_inquiry_reply("")
                chat_list.controls.append(
                    bot_bubble(
                        make_inquiry_reply_column(
                            payload,
                            text_dark=TEXT_DARK,
                            text_muted=TEXT_MUTED,
                            border=BORDER_COLOR,
                            accent=PRIMARY_BLUE,
                        ),
                    )
                )
            elif item.get("kind") == "clarification_reply":
                chat_list.controls.append(
                    bot_bubble(
                        ft.Column([
                            ft.Text("Please provide a few more details about your concern.", size=ui(12.5), color=TEXT_DARK, weight="bold"),
                            ft.Text("Please include what happened, where it happened, and how urgent the situation is.", size=ui(11.5), color=TEXT_DARK),
                            ft.Container(height=ui(3)),
                            ft.Text("You may type in Bikol-Naga, Filipino, English, or mixed languages.", size=ui(10.5), color=TEXT_MUTED, italic=True)
                        ], spacing=3, tight=True)
                    )
                )
            elif item.get("kind") == "analysis":
                c_data = item.get("data", {})
                code = item.get("case_code", "")
                tracking_pin = item.get("tracking_pin")
                inquiry = item.get("inquiry")
                sent_col = "#DC2626" if c_data.get("sentiment") == "Negative" else ("#10B981" if c_data.get("sentiment") == "Positive" else TEXT_MUTED)
                prio = c_data.get("priority") or "Low"
                if inquiry:
                    header = make_inquiry_reply_column(
                        {**inquiry, "footer": "Logged below for barangay review with sector, priority, and RAGAS validation."},
                        text_dark=TEXT_DARK,
                        text_muted=TEXT_MUTED,
                        border=BORDER_COLOR,
                        accent=PRIMARY_BLUE,
                    )
                else:
                    header = ft.Text(
                        item.get("reply") or "Your complaint has been received and classified for barangay review.",
                        size=ui(12.5), color=TEXT_DARK, weight="bold",
                    )
                chat_list.controls.append(
                    bot_bubble(
                        ft.Column([
                            header,
                            ft.Divider(color=BORDER_COLOR, height=ui(8)),
                            ft.Row([
                                ft.Text(f"• Sector: {c_data.get('sector', 'General')}", size=ui(11.5), color=PRIMARY_BLUE, weight="bold"),
                                ft.Text(f"• Sentiment: {c_data.get('sentiment', 'Neutral')} ({c_data.get('confidence', '92%')})", size=ui(11.5), color=sent_col, weight="bold"),
                                ft.Text(f"• Priority: {prio}", size=ui(11.5), color="#DC2626" if prio in ("Urgent", "High") else PRIMARY_BLUE, weight="bold"),
                            ], spacing=10, wrap=True),
                            ft.Text(f"• Detected Language: {c_data.get('language', 'Bikol-Naga')}", size=ui(11), color=TEXT_MUTED),
                            make_action_plan_ui(c_data.get("action_plan"), c_data.get("triplet"), code, dark=dark_mode),
                            ft.Text(f"This issue has been logged under Case {code} and escalated to the Barangay Admin Triage Queue.", size=ui(11), color=TEXT_DARK, italic=True),
                            ft.Text(
                                f"Tracking PIN: {tracking_pin}" if tracking_pin else "Use Track Case with your saved tracking PIN.",
                                size=ui(10.5), weight="bold", color=SUCCESS_TEXT
                            ),
                            ft.Container(height=ui(4)),
                            ft.OutlinedButton(
                                content=ft.Row([
                                    ico("star_rate", size=ui(14), color="#D97706"),
                                    ft.Text("Give Feedback", size=ui(11), color=PRIMARY_BLUE, weight="bold")
                                ], spacing=4),
                                on_click=lambda e, c=code: open_intervenor_rating_dialog(c, resident_feedback=True)
                            )
                        ], spacing=4, tight=True)
                    )
                )

        chat_list.visible = bool(chat_list.controls)

        input_field = ft.TextField(
            hint_text="Write your complaint here in Bikol-Naga, Filipino, or English...",
            border_radius=12,
            multiline=True,
            shift_enter=True,
            min_lines=2,
            max_lines=2,
            expand=True,
            max_length=1000,
            filled=True,
            fill_color="#101820" if dark_mode else "#F7F4EE",
            border_color=BORDER_COLOR,
            focused_border_color=PRIMARY_BLUE,
            color=TEXT_DARK,
            cursor_color=PRIMARY_BLUE,
            hint_style=ft.TextStyle(color=TEXT_MUTED, size=ui(12)),
            text_size=ui(13),
            counter=ft.Container(height=0, width=0),
            on_submit=lambda e: handle_user_send(e),
        )
        char_count = ft.Text("0 / 1,000", size=ui(10), color=TEXT_MUTED)

        def sync_char_count(e=None):
            char_count.value = f"{len(input_field.value or '')} / 1,000"
            if char_count.page:
                char_count.update()

        input_field.on_change = sync_char_count

        has_case = bool(current_session_case["code"])
        case_chip_text = ft.Text(
            f"Case {current_session_case['code']}" if has_case else "No Active Case",
            size=ui(11), color=PRIMARY_BLUE if has_case else TEXT_MUTED, weight="bold"
        )
        ov_id = ft.Text(
            current_session_case["code"] or "—",
            size=ui(11), weight="bold", color=TEXT_DARK if has_case else TEXT_MUTED
        )
        ov_status = ft.Text(
            f"{current_session_case['status']}" if has_case else "Ready",
            size=ui(10), color="#D97706" if has_case else "#10B981", weight="bold"
        )
        ov_status_container = ft.Container(
            content=ov_status,
            bgcolor="#FEF3C7" if has_case else "#ECFDF5",
            padding=ft.Padding.only(left=6, right=6, top=2, bottom=2), border_radius=4
        )
        ov_sector = ft.Text(
            current_session_case["sector"],
            size=ui(10), color=PRIMARY_BLUE if has_case else TEXT_MUTED, weight="bold"
        )
        ov_sector_container = ft.Container(
            content=ov_sector,
            bgcolor=CHIP_BG if has_case else NEUTRAL_BG,
            padding=ft.Padding.only(left=6, right=6, top=2, bottom=2), border_radius=4
        )
        ov_sentiment = ft.Text(
            current_session_case["sentiment"], size=ui(10),
            color=("#DC2626" if current_session_case["sentiment"] == "Negative" else "#10B981") if has_case else TEXT_MUTED,
            weight="bold"
        )
        ov_sentiment_container = ft.Container(
            content=ov_sentiment,
            bgcolor=(DANGER_BG if current_session_case["sentiment"] == "Negative" else SUCCESS_BG) if has_case else NEUTRAL_BG,
            padding=ft.Padding.only(left=6, right=6, top=2, bottom=2), border_radius=4
        )
        ov_lang = ft.Text(
            current_session_case["language"],
            size=ui(11), weight="bold", color=TEXT_DARK if has_case else TEXT_MUTED
        )
        ov_conf = ft.Text(
            current_session_case["confidence"],
            size=ui(11), weight="bold", color=TEXT_DARK if has_case else TEXT_MUTED
        )
        ov_tracking_pin = ft.Text(
            current_session_case.get("tracking_pin") or "—",
            size=ui(13), weight="bold",
            color=PRIMARY_BLUE_DARK if current_session_case.get("tracking_pin") else TEXT_MUTED,
        )

        recent_cases_column = ft.Column(spacing=6)

        def refresh_recent_cases():
            recent_cases_column.controls.clear()
            recent_list = _resident_cases_for_session()[:4]
            if not recent_list:
                recent_cases_column.controls.append(
                    ft.Container(
                        padding=12,
                        content=ft.Text("No tracked cases in this session yet.", size=ui(10), color=TEXT_MUTED, italic=True)
                    )
                )
            else:
                for rc in recent_list:
                    snippet = rc["raw_text"][:26] + "..." if len(rc["raw_text"]) > 26 else rc["raw_text"]
                    prio_color = "#DC2626" if rc["priority"] == "Urgent" else ("#F59E0B" if rc["priority"] == "High" else PRIMARY_BLUE)
                    recent_cases_column.controls.append(
                        ft.Container(
                            padding=8, bgcolor=SURFACE_ALT, border=make_border(BORDER_COLOR), border_radius=6,
                            content=ft.Column([
                                ft.Row([
                                    ft.Text(rc["case_code"], size=ui(10), weight="bold", color=TEXT_DARK),
                                    ft.Text(rc["priority"], size=ui(9), weight="bold", color=prio_color)
                                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                                ft.Text(snippet, size=ui(9), color=TEXT_DARK, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                ft.Text(f"{rc['sector']} · {rc['sentiment']} · {rc['status']}", size=ui(8), color=TEXT_MUTED)
                            ], spacing=2)
                        )
                    )

        refresh_recent_cases()

        def handle_escalate(e):
            if not current_session_case["code"]:
                show_toast("No active report to escalate. Please submit your concern first.")
            else:
                update_complaint_status(current_session_case["code"], "Escalated", "Resident", "Resident requested escalation")
                show_toast(f"Case {current_session_case['code']} escalated to Barangay Captain.")
                current_session_case["status"] = "Escalated"
                ov_status.value = "Escalated"
                ov_status.color = "#DC2626"
                ov_status_container.bgcolor = "#FEE2E2"
                refresh_recent_cases()
                page.update()

        def handle_user_send(e):
            val = (input_field.value or "").strip()
            if not val:
                return
            chat_list.visible = True

            # 1. Add user bubble to state and UI
            resident_chat_history.append({"role": "user", "text": val})
            chat_list.controls.append(user_bubble(val))

            # 2. Analyze message intent (Conversational vs Complaint)
            intent_res = analyze_message_intent(val)
            intent = intent_res.get("intent")

            if intent == "greeting":
                resident_chat_history.append({"role": "bot", "kind": "greeting_reply"})
                chat_list.controls.append(
                    bot_bubble(
                        ft.Column([
                            ft.Text("Welcome to Barangay DSS.", size=ui(12.5), color=TEXT_DARK, weight="bold"),
                            ft.Text("This portal accepts complaints, service concerns, and community feedback for this barangay.", size=ui(11.5), color=TEXT_DARK),
                            ft.Divider(color=BORDER_COLOR, height=ui(8)),
                            ft.Text("You may submit complaints or community concerns regarding:", size=ui(11), color=TEXT_MUTED, weight="bold"),
                            ft.Text("• Infrastructure: Damaged roads, drainage, clogged canals/esteros, streetlights\n• Safety & Peace/Order: Excessive noise, disturbances, brawls, public intoxication\n• Health & Sanitation: Uncollected garbage, dengue prevention, medical supplies, health center concerns", size=ui(10.5), color=TEXT_MUTED),
                            ft.Container(height=ui(4)),
                            ft.Text("Please enter your concern below or choose a service category above.", size=ui(11), color=PRIMARY_BLUE, italic=True)
                        ], spacing=3)
                    )
                )
                input_field.value = ""
                sync_char_count()
                page.update()
                return

            elif intent == "gratitude":
                resident_chat_history.append({"role": "bot", "kind": "gratitude_reply"})
                chat_list.controls.append(
                    bot_bubble(
                        ft.Column([
                            ft.Text("Thank you for using the Resident Feedback Portal.", size=ui(12.5), color=TEXT_DARK, weight="bold"),
                            ft.Text("The barangay is always dedicated to serving our community. Please let us know if you have any additional concerns or feedback.", size=ui(11.5), color=TEXT_DARK)
                        ], spacing=3)
                    )
                )
                input_field.value = ""
                sync_char_count()
                page.update()
                return

            inquiry_payload = None
            if intent == "inquiry":
                inquiry_payload = build_inquiry_reply(val)

            elif intent == "clarification":
                resident_chat_history.append({"role": "bot", "kind": "clarification_reply"})
                chat_list.controls.append(
                    bot_bubble(
                        ft.Column([
                            ft.Text("Please provide a few more details about your concern.", size=ui(12.5), color=TEXT_DARK, weight="bold"),
                            ft.Text("To accurately analyze and route your complaint, please include specific details such as:", size=ui(11.5), color=TEXT_DARK),
                            ft.Container(height=ui(3)),
                            ft.Text("• What happened? (e.g., broken streetlight, clogged canal, noise disturbance, unpaid debt dispute)\n• Where did it happen? (e.g., Zone 4, near the chapel, along the main road)\n• How urgent is the situation?", size=ui(11), color=TEXT_MUTED),
                            ft.Divider(color=BORDER_COLOR, height=ui(8)),
                            ft.Text("Examples you can type:", size=ui(10.5), color=TEXT_MUTED, weight="bold"),
                            ft.Text("• \"Pundido na an poste sa Zone 4, napakadilim na sa gabi.\"\n• \"Barado na an kanal sa may kanto, baho na an tubig.\"\n• \"Gusto ko magpatawag sa Lupon, dai nagbabayad nin utang.\"\n• \"May dengue outbreak sa purok namin, kailangan fogging.\"\n• \"Delikado, may lasing na may patalim sa kalsada.\"", size=ui(10.5), color=PRIMARY_BLUE, italic=True),
                            ft.Container(height=ui(3)),
                            ft.Text("You may type in Bikol-Naga, Filipino, English, or mixed languages.", size=ui(10.5), color=TEXT_MUTED, italic=True)
                        ], spacing=3)
                    )
                )
                input_field.value = ""
                sync_char_count()
                page.update()
                return

            # 3. Dynamic classification and database insertion
            classified = classify_complaint(val)
            active_resident = resident_user.get("user") or {}
            submitter_name = (
                active_resident.get("display_name")
                or active_resident.get("email")
                or ("Guest Resident" if resident_is_guest() else "Resident User")
            )
            code, tracking_pin = insert_complaint(
                val,
                submitter_name,
                classification=classified,
                resident_user_id=active_resident.get("id"),
            )
            resident_session_credentials[code] = tracking_pin

            # 3. Update session case state
            current_session_case["code"] = code
            current_session_case["sector"] = classified["sector"]
            current_session_case["sentiment"] = classified["sentiment"]
            current_session_case["language"] = classified.get("language", "Bikol-Naga")
            current_session_case["confidence"] = classified["confidence"]
            current_session_case["status"] = "Pending"
            current_session_case["precedent"] = classified["precedent"]
            current_session_case["tracking_pin"] = tracking_pin

            def generate_conversational_response(user_text: str, triage: dict) -> str:
                return resident_status_reply(user_text, triage)

            conversational_reply = generate_conversational_response(val, classified)

            # 4. Add dynamic bot analysis reply
            sent_col = "#DC2626" if classified["sentiment"] == "Negative" else ("#10B981" if classified["sentiment"] == "Positive" else TEXT_MUTED)
            bot_analysis_item = {
                "role": "bot", "kind": "analysis", "data": classified,
                "case_code": code, "tracking_pin": tracking_pin,
                "inquiry": inquiry_payload,
                "reply": conversational_reply,
            }
            resident_chat_history.append(bot_analysis_item)

            if inquiry_payload:
                header_controls = [
                    make_inquiry_reply_column(
                        {**inquiry_payload, "footer": "Logged below for barangay review with sector, priority, and RAGAS validation."},
                        text_dark=TEXT_DARK,
                        text_muted=TEXT_MUTED,
                        border=BORDER_COLOR,
                        accent=PRIMARY_BLUE,
                    )
                ]
            else:
                header_controls = [
                    ft.Text(conversational_reply, size=ui(12), color=TEXT_DARK, weight="bold"),
                ]

            chat_list.controls.append(
                bot_bubble(
                    ft.Column([
                        *header_controls,
                        ft.Divider(color=BORDER_COLOR, height=ui(8)),
                        ft.Row([
                            ft.Text(f"• Sector: {classified['sector']}", size=ui(11), color=PRIMARY_BLUE, weight="bold"),
                            ft.Text(f"• Sentiment: {classified['sentiment']} ({classified['confidence']})", size=ui(11), color=sent_col, weight="bold"),
                            ft.Text(f"• Priority: {classified['priority']}", size=ui(11), color="#DC2626" if classified['priority'] in ("Urgent", "High") else PRIMARY_BLUE, weight="bold")
                        ], spacing=8, wrap=True),
                        ft.Text(f"• Detected Language: {classified['language']}", size=ui(10.5), color=TEXT_MUTED),
                        make_action_plan_ui(classified.get("action_plan"), classified.get("triplet"), code, dark=dark_mode),
                        ft.Text(f"Official report logged under Case {code} and dispatched to the Barangay Admin Triage Queue.", size=ui(10.5), color=TEXT_MUTED, italic=True),
                        ft.Container(
                            bgcolor="#17352E" if dark_mode else "#ECFDF5",
                            border=ft.Border.all(1, "#2F6B58" if dark_mode else "#A7F3D0"),
                            border_radius=6,
                            padding=8,
                            content=ft.Column([
                                ft.Text("PRIVATE TRACKING CREDENTIALS", size=ui(9), weight="bold", color="#8FD3B9" if dark_mode else "#047857"),
                                ft.Text(f"Case ID: {code}", size=ui(10.5), weight="bold", color=TEXT_DARK),
                                ft.Text(f"Tracking PIN: {tracking_pin}", size=ui(12), weight="bold", color="#8FD3B9" if dark_mode else "#047857"),
                                ft.Text("Save this PIN. It is required to track the case after the app is restarted.", size=ui(9), color=TEXT_MUTED),
                            ], spacing=2),
                        ),
                        *([
                            ft.Container(
                                bgcolor=SOFT_BLUE,
                                border=ft.Border.all(1, BORDER_COLOR),
                                border_radius=6,
                                padding=8,
                                content=ft.Column([
                                    ft.Text("Want automatic complaint history?", size=ui(9.5), weight="bold", color=PRIMARY_BLUE_DARK),
                                    ft.Text("Creating an account is optional. Your guest complaint remains valid even if you skip registration.", size=ui(9), color=TEXT_MUTED),
                                    ft.TextButton(content=ft.Text("Create an account", size=ui(13.5)), on_click=lambda e: go_to_resident_auth("register")),
                                ], spacing=2),
                            )
                        ] if resident_is_guest() else []),
                        ft.Container(height=ui(4)),
                        ft.OutlinedButton(
                            content=ft.Row([
                                ico("star_rate", size=ui(14), color="#D97706"),
                                ft.Text("Give Feedback", size=ui(11), color=PRIMARY_BLUE, weight="bold")
                            ], spacing=4),
                            on_click=lambda e, c=code: open_intervenor_rating_dialog(c, resident_feedback=True)
                        )
                    ], spacing=4, tight=True)
                )
            )

            # 5. Update right panel Session Overview live
            case_chip_text.value = f"Case {code}"
            case_chip_text.color = PRIMARY_BLUE
            ov_id.value = code
            ov_id.color = TEXT_DARK
            ov_status.value = "Pending"
            ov_status.color = "#D97706"
            ov_status_container.bgcolor = "#FEF3C7"
            ov_sector.value = classified["sector"]
            ov_sector.color = PRIMARY_BLUE
            ov_sector_container.bgcolor = CHIP_BG
            ov_sentiment.value = classified["sentiment"]
            ov_sentiment.color = sent_col
            ov_sentiment_container.bgcolor = DANGER_BG if classified["sentiment"] == "Negative" else (SUCCESS_BG if classified["sentiment"] == "Positive" else NEUTRAL_BG)
            ov_lang.value = classified["language"]
            ov_lang.color = TEXT_DARK
            ov_conf.value = classified["confidence"]
            ov_conf.color = TEXT_DARK
            ov_tracking_pin.value = tracking_pin
            ov_tracking_pin.color = PRIMARY_BLUE_DARK

            input_field.value = ""
            sync_char_count()
            refresh_recent_cases()
            page.update()

        send_button = ft.Button(
            content=ft.Row([ft.Text("Send", color="white"), ico("send", size=ui(14), color="white")], spacing=4),
            bgcolor=PRIMARY_BLUE, on_click=handle_user_send
        )

        if resident_is_registered():
            _dash = database.get_resident_dashboard_stats(resident_user["user"]["id"])
            active_count = str(_dash.get("active", 0))
            resolved_count = str(_dash.get("resolved", 0))
        else:
            _session_cases = _resident_cases_for_session()
            active_count = str(sum(1 for c in _session_cases if c.get("status") != "Resolved"))
            resolved_count = str(sum(1 for c in _session_cases if c.get("status") == "Resolved"))

        sector_choice = {"name": "Health & Sanitation"}
        sector_cards = {}
        sector_icons = {}
        sector_labels = {}
        sector_specs = [
            ("Health & Sanitation", "medical_services_outlined", "Paki-schedule po nin fogging ta dakol na an lamok asin dengue sa samong purok."),
            ("Public Safety", "shield_outlined", "May nakatambay na naghahamon nin away asin may dalang patalim sa may kanto, delikado an sitwasyon!"),
            ("Public Infrastructure", "construction", "Dae na naililimpyo an estero saamo. Puro basura na, nakakaabot na saamong harong an baho. Pundido man an poste!"),
            ("Peace & Order", "balance", "Gusto ko magpatawag sa Lupon para sa KP Form 7 ta dai nagbabayad nin utang na 20,000 pesos an sakong kataid."),
            ("Others / General", "groups_outlined", "Ano po an mga rekisitos para sa pagkuha nin Barangay Clearance asin Indigency Certificate?"),
        ]

        def paint_sectors():
            chosen = sector_choice["name"]
            for name, card in sector_cards.items():
                on = name == chosen
                card.border = ft.Border.all(2 if on else 1, PRIMARY_BLUE if on else BORDER_COLOR)
                card.bgcolor = SOFT_BLUE if on else CARD_BG
                if name in sector_icons:
                    sector_icons[name].color = PRIMARY_BLUE if on else TEXT_SECONDARY
                if name in sector_labels:
                    sector_labels[name].weight = "bold" if on else "w500"

        def select_sector(name, sample):
            sector_choice["name"] = name
            input_field.value = sample
            sync_char_count()
            paint_sectors()
            page.update()

        for _name, _icon_name, _sample in sector_specs:
            _on = _name == sector_choice["name"]
            _icon = ico(_icon_name, size=ui(22), color=PRIMARY_BLUE if _on else TEXT_SECONDARY)
            _label = ft.Text(
                _name, size=ui(11), weight="bold" if _on else "w500",
                color=TEXT_DARK, text_align=ft.TextAlign.CENTER,
            )
            _card = ft.Container(
                width=ui(156),
                height=ui(96),
                border_radius=14,
                padding=10,
                bgcolor=SOFT_BLUE if _on else CARD_BG,
                border=ft.Border.all(2 if _on else 1, PRIMARY_BLUE if _on else BORDER_COLOR),
                content=ft.Column(
                    [_icon, _label],
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=6,
                ),
                on_click=lambda e, n=_name, s=_sample: select_sector(n, s),
            )
            sector_icons[_name] = _icon
            sector_labels[_name] = _label
            sector_cards[_name] = _card

        submit_button = ft.Button(
            content=ft.Row([
                ft.Text("Submit Complaint", size=ui(13.5), weight="bold", color="white"),
                ico("send", size=ui(15), color="white"),
            ], spacing=8, tight=True),
            bgcolor=PRIMARY_BLUE,
            height=ui(56),
            on_click=handle_user_send,
        )

        def rail_link(icon_name, label, handler, active=False, badge=False):
            bits = [
                ico(icon_name, size=ui(16), color="white" if active else TEXT_SECONDARY),
                ft.Text(label, size=ui(12.5), weight="w600" if active else "w500", color="white" if active else TEXT_DARK),
            ]
            if badge:
                bits.append(ft.Container(width=8, height=8, bgcolor=PRIMARY_BLUE, border_radius=8))
            return ft.Container(
                border_radius=12,
                bgcolor=PRIMARY_BLUE if active else None,
                padding=ft.Padding.symmetric(horizontal=12, vertical=10),
                content=ft.Row(bits, spacing=10),
                on_click=handler,
            )

        def stay_here(e):
            return

        rail_links = [
            rail_link("dashboard_outlined", "Dashboard", stay_here, active=True),
            rail_link("edit_note_outlined", "Submit a Complaint", stay_here),
            rail_link("assignment_outlined", "My Complaints", lambda e: show_my_complaints()),
            rail_link("search", "Track Case", lambda e: show_track_case_dialog()),
            rail_link("notifications_none", "Notifications", lambda e: show_notifications(), badge=notification_count > 0),
            rail_link(
                "person_outline",
                "My Profile",
                (lambda e: open_profile_dialog("resident")) if resident_is_registered() else (lambda e: show_guest_account_prompt()),
            ),
            rail_link("privacy_tip_outlined", "Privacy & Security", lambda e: show_privacy_dialog()),
            rail_link(
                "person_add_alt_1" if resident_is_guest() else "manage_accounts_outlined",
                "Create Account" if resident_is_guest() else "Account",
                (lambda e: go_to_resident_auth("register")) if resident_is_guest() else (lambda e: open_profile_dialog("resident")),
            ),
            rail_link("logout", "Exit Guest" if resident_is_guest() else "Sign Out", lambda e: sign_out_resident()),
        ]

        top_bar = ft.Container(
            padding=ft.Padding.symmetric(horizontal=8, vertical=8),
            content=ft.Row([
                ft.Container(expand=True),
                ft.IconButton(
                    icon=ft.Icons.NOTIFICATIONS_NONE,
                    icon_color=TEXT_SECONDARY,
                    icon_size=ui(20),
                    tooltip="Notifications",
                    on_click=lambda e: show_notifications(),
                ),
                ft.IconButton(
                    icon=ft.Icons.LIGHT_MODE_OUTLINED if dark_mode else ft.Icons.DARK_MODE_OUTLINED,
                    icon_color=TEXT_SECONDARY,
                    icon_size=ui(20),
                    tooltip="Switch to light mode" if dark_mode else "Switch to dark mode",
                    on_click=lambda e: toggle_portal_theme("resident"),
                ),
                ft.Container(
                    on_click=(
                        (lambda e: open_profile_dialog("resident"))
                        if resident_is_registered()
                        else (lambda e: show_guest_account_prompt())
                    ),
                    content=ft.Row([
                        _profile_avatar("resident", radius=ui(16), accent=PRIMARY_BLUE, bg=SOFT_BLUE),
                        ft.Column([
                            ft.Text(resident_display_name(), size=ui(11.5), weight="bold", color=TEXT_DARK, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                            ft.Text(resident_email() or "Resident Services", size=ui(9), color=TEXT_MUTED, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                        ], spacing=0),
                    ], spacing=8),
                ),
            ], spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER),
        )

        def metric_card(icon_name, icon_bg, title, subtitle, on_click=None):
            return ft.Container(
                col={"xs": 12, "sm": 6, "lg": 3},
                bgcolor=CARD_BG,
                border=ft.Border.all(1, BORDER_COLOR),
                border_radius=14,
                padding=14,
                on_click=on_click,
                content=ft.Row([
                    ft.Container(
                        width=ui(38), height=ui(38), border_radius=10, bgcolor=icon_bg,
                        alignment=ft.Alignment.CENTER,
                        content=ico(icon_name, size=ui(18), color="white"),
                    ),
                    ft.Column([
                        ft.Text(title, size=ui(15), weight="bold", color=TEXT_DARK, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                        ft.Text(subtitle, size=ui(10.5), color=TEXT_MUTED, max_lines=2),
                    ], spacing=1, expand=True),
                ], spacing=10),
            )

        form_header = [
            ft.Row([
                ft.Row([
                    ico("edit_note", size=ui(18), color=PRIMARY_BLUE),
                    ft.Text("Submit a Complaint", size=ui(16), weight="bold", color=TEXT_DARK),
                ], spacing=8),
                ft.Container(
                    content=case_chip_text,
                    bgcolor=CHIP_BG,
                    border=ft.Border.all(1, BORDER_COLOR),
                    padding=ft.Padding.symmetric(horizontal=10, vertical=5),
                    border_radius=20,
                ),
            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ft.Text(
                "Describe the concern in Bikol-Naga, Filipino, English, or mixed language.",
                size=ui(11), color=TEXT_MUTED,
            ),
            ft.Container(
                bgcolor=SOFT_BLUE,
                border_radius=12,
                padding=14,
                content=ft.Row([
                    ico("info_outline", size=ui(18), color=PRIMARY_BLUE),
                    ft.Column([
                        ft.Text(
                            "Welcome to the Barangay Decision Support System Resident Feedback Portal.",
                            size=ui(12.5), weight="bold", color=TEXT_DARK,
                        ),
                        ft.Text(
                            "You may submit a complaint, concern, or service inquiry in Bikol, Filipino, or English.",
                            size=ui(11), color=TEXT_MUTED,
                        ),
                    ], spacing=2, expand=True),
                    ico("fact_check_outlined", size=ui(28), color=PRIMARY_BLUE),
                ], spacing=10),
            ),
            ft.Text("What type of concern would you like to report?", size=ui(13.5), weight="bold", color=TEXT_DARK),
            ft.Text(
                "Select a category to load an example, or type your own concern in the field below.",
                size=ui(11), color=TEXT_MUTED,
            ),
            ft.Row(list(sector_cards.values()), spacing=8, wrap=True, run_spacing=8),
            chat_list,
        ]

        composer = ft.Column([
            ft.Row(
                [input_field, submit_button],
                spacing=12,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            ft.Row([ft.Container(expand=True), char_count]),
        ], spacing=4, tight=True)

        side_cards = ft.Container(
            col={"xs": 12, "lg": 4},
            content=ft.Column([
                ft.Container(
                    bgcolor=CARD_BG,
                    border=ft.Border.all(1, "#33406A" if dark_mode else BORDER_COLOR),
                    border_radius=16,
                    padding=15,
                    content=ft.Column([
                        ft.Row([
                            ico("assignment_outlined", size=ui(17), color=PRIMARY_BLUE),
                            ft.Text("Case Overview", size=ui(13.5), weight="bold", color=TEXT_DARK),
                        ], spacing=6),
                        ft.Divider(color=BORDER_COLOR, height=ui(12)),
                        ft.Row([ft.Text("Case ID", size=ui(11), color=TEXT_MUTED), ov_id], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Row([ft.Text("Status", size=ui(11), color=TEXT_MUTED), ov_status_container], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Row([ft.Text("Sector", size=ui(11), color=TEXT_MUTED), ov_sector_container], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Row([ft.Text("Sentiment", size=ui(11), color=TEXT_MUTED), ov_sentiment_container], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Row([ft.Text("Language", size=ui(11), color=TEXT_MUTED), ov_lang], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Row([ft.Text("Confidence", size=ui(11), color=TEXT_MUTED), ov_conf], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ], spacing=8),
                ),
                ft.Container(
                    bgcolor=CARD_BG,
                    border=ft.Border.all(1, "#33406A" if dark_mode else BORDER_COLOR),
                    border_radius=16,
                    padding=15,
                    content=ft.Column([
                        ft.Row([
                            ico("key_outlined", size=ui(17), color=PRIMARY_BLUE),
                            ft.Text("Private Tracking", size=ui(13.5), weight="bold", color=TEXT_DARK),
                        ], spacing=6),
                        ft.Text("Tracking PIN", size=ui(10), color=TEXT_MUTED),
                        ov_tracking_pin,
                        ft.Text(
                            (
                                "This complaint is linked to your resident account. Keep the PIN as a backup."
                                if resident_is_registered()
                                else "Guest access: save both the Case ID and the private PIN to track the complaint later."
                            ),
                            size=ui(10), color=TEXT_MUTED,
                        ),
                        ft.Button(
                            content=ft.Row([
                                ico("search", size=ui(15), color="white"),
                                ft.Text("Track a Case", size=ui(13), weight="bold", color="white"),
                            ], spacing=6, alignment=ft.MainAxisAlignment.CENTER),
                            bgcolor=PRIMARY_BLUE,
                            on_click=lambda e: show_track_case_dialog(),
                        ),
                    ], spacing=6),
                ),
                ft.Container(
                    bgcolor=CARD_BG,
                    border=ft.Border.all(1, "#33406A" if dark_mode else BORDER_COLOR),
                    border_radius=16,
                    padding=15,
                    content=ft.Column([
                        ft.Row([
                            ico("history", size=ui(17), color=PRIMARY_BLUE),
                            ft.Text("Recent Cases", size=ui(13.5), weight="bold", color=TEXT_DARK),
                        ], spacing=6),
                        recent_cases_column,
                    ], spacing=8),
                ),
                ft.Container(
                    bgcolor=SURFACE_ALT,
                    border=ft.Border.all(1, BORDER_COLOR),
                    border_radius=12,
                    padding=10,
                    content=ft.Row([
                        ico("privacy_tip_outlined", size=ui(15), color=PRIMARY_BLUE),
                        ft.Text(
                            (
                                "Your account keeps a private history of complaints and status updates."
                                if resident_is_registered()
                                else "Guest complaints remain private. Save the Case ID and tracking PIN for future access."
                            ),
                            size=ui(10), color=TEXT_MUTED, expand=True,
                        ),
                    ], spacing=7),
                ),
            ], spacing=10, tight=True),
        )

        metrics = ft.ResponsiveRow([
            metric_card("description_outlined", PRIMARY_BLUE, active_count, "Active Cases"),
            metric_card("check_circle", PRIMARY_BLUE, resolved_count, "Resolved"),
            metric_card("schedule", PRIMARY_BLUE, "Track Case", "Use your Case ID & PIN", on_click=lambda e: show_track_case_dialog()),
            metric_card("shield_outlined", PRIMARY_BLUE, "Your Privacy", "Your report is private & secure", on_click=lambda e: show_privacy_dialog()),
        ], spacing=10, run_spacing=10)

        if phone_layout():
            workspace = ft.Column([
                ft.Column(
                    [metrics, ft.Container(height=8), *form_header, side_cards],
                    spacing=10,
                    tight=True,
                    scroll=ft.ScrollMode.AUTO,
                    expand=True,
                ),
                ft.Container(
                    bgcolor=CARD_BG,
                    border=ft.Border.all(1, BORDER_COLOR),
                    border_radius=16,
                    padding=12,
                    content=composer,
                ),
            ], expand=True, spacing=8)
        else:
            view_w = float(getattr(page, "width", 0) or 0)
            if view_w < 900:
                view_w = 1440
            form_w = max(ui(560), view_w - ui(236) - ui(330) - ui(72))
            reply_scroll = ft.Column(
                form_header,
                spacing=10,
                tight=True,
                scroll=ft.ScrollMode.AUTO,
                expand=True,
                width=form_w - 36,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            )
            form_card = ft.Container(
                width=form_w,
                expand=True,
                bgcolor=CARD_BG,
                border=ft.Border.all(1, BORDER_COLOR),
                border_radius=16,
                padding=18,
                content=ft.Column(
                    [reply_scroll, composer],
                    spacing=10,
                    expand=True,
                    width=form_w - 36,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            )
            side_cards.width = ui(330)
            workspace = ft.Column([
                metrics,
                ft.Container(height=12),
                ft.Row(
                    [form_card, side_cards],
                    expand=True,
                    spacing=12,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            ], expand=True, spacing=0)

        page_body = ft.Container(
            expand=True,
            padding=ft.Padding.only(left=12 if phone_layout() else 16, right=12 if phone_layout() else 16, top=6, bottom=16),
            content=workspace,
        )

        if phone_layout():
            return ft.Column([
                top_bar,
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=8, vertical=4),
                    content=ft.Row(rail_links, scroll=ft.ScrollMode.AUTO, spacing=6),
                ),
                page_body,
            ], expand=True, spacing=0)

        sidebar = ft.Container(
            width=ui(236),
            bgcolor=HEADER_BG,
            border=ft.Border.only(right=ft.BorderSide(1, BORDER_COLOR)),
            padding=ft.Padding.only(left=12, right=12, top=16, bottom=12),
            content=ft.Column([
                ft.Row([
                    ft.Container(
                        width=ui(40), height=ui(40), border_radius=12, bgcolor=PRIMARY_BLUE,
                        alignment=ft.Alignment.CENTER,
                        content=ico("account_balance", size=ui(20), color="white"),
                    ),
                    ft.Column([
                        ft.Text("Barangay Decision Support System", size=ui(12.5), weight="bold", color=TEXT_DARK, max_lines=2),
                        ft.Text("Resident Feedback & Case Tracking Portal", size=ui(9.5), color=TEXT_MUTED, max_lines=2),
                    ], spacing=1, expand=True),
                ], spacing=10),
                ft.Container(height=14),
                rail_links[0],
                rail_links[1],
                rail_links[2],
                rail_links[3],
                rail_links[4],
                ft.Container(height=12),
                ft.Text("ACCOUNT", size=ui(10), weight="bold", color=TEXT_MUTED),
                rail_links[5],
                rail_links[6],
                rail_links[7],
                rail_links[8],
            ], spacing=4, scroll=ft.ScrollMode.AUTO),
        )
        return ft.Row([
            sidebar,
            ft.Column([top_bar, page_body], expand=True, spacing=0),
        ], expand=True, spacing=0)

    # ------------------------------------------------------------
    # FIGURE 2: ADMIN TRIAGE DASHBOARD (SSS-INSPIRED LIGHT THEME)
    # ------------------------------------------------------------
    def build_admin_dashboard():
        dark_mode = bool(ui_preferences.get("admin_dark", False))
        page.theme_mode = ft.ThemeMode.DARK if dark_mode else ft.ThemeMode.LIGHT

        PAGE_BG = "#0E141C" if dark_mode else "#F3F0E8"
        CARD_BG = "#17202B" if dark_mode else "#FFFCF7"
        HEADER_BG = "#0C1218" if dark_mode else "#F7F4EE"
        CARD_BORDER = "#2A3544" if dark_mode else "#E4DDD2"
        TEXT_DARK = "#F4F7FB" if dark_mode else "#1C2430"
        TEXT_MUTED = "#8B97A8" if dark_mode else "#8A8175"
        TEXT_SECONDARY = "#A8B3C2" if dark_mode else "#5C6570"
        SURFACE_ALT = "#121A24" if dark_mode else "#F7F4EE"
        SOFT_BLUE = "#243044" if dark_mode else "#EFEAE2"
        ACCENT_RED = "#E06B6B" if dark_mode else "#B42318"
        ACCENT_ORANGE = "#E0A15A" if dark_mode else "#B45309"
        ACCENT_BLUE = "#3D7AEE" if dark_mode else "#17304E"
        ACCENT_GREEN = "#3DDC97" if dark_mode else "#1C7C45"
        page.bgcolor = PAGE_BG

        all_cases = fetch_all_complaints()

        if not admin_notification_state["initialized"]:
            admin_notification_state["last_seen_id"] = max(
                (int(case.get("id") or 0) for case in all_cases),
                default=0,
            )
            admin_notification_state["initialized"] = True

        kpis = compute_kpis()
        sector_breakdown_data = compute_sector_breakdown()

        # Workflow buckets: only new/unprocessed reports stay in the Active Case Queue.
        ACTIVE_STATUSES = {"", "Pending", "New", "Under Review"}
        ASSIGNED_STATUSES = {"Assigned", "Assigned to Committee", "Approved"}
        ESCALATED_STATUSES = {"Escalated", "Overridden"}
        RESOLVED_STATUSES = {"Resolved", "Closed"}

        def _case_status(case):
            return str(case.get("status") or "Pending").strip()

        def _cases_for_statuses(cases, statuses):
            return [case for case in cases if _case_status(case) in statuses]

        # Admin complaint queue defaults to grouped/sorted by sector.
        admin_sort_state = {"value": admin_queue_state.get("sort", "Sector (A-Z)")}

        def _case_id(case):
            try:
                return int(case.get("id") or 0)
            except (TypeError, ValueError):
                return 0

        def _sort_admin_cases(cases):
            items = list(cases)
            mode = admin_sort_state["value"]

            if mode == "Oldest to Newest":
                return sorted(items, key=_case_id)

            if mode == "Newest to Oldest":
                return sorted(items, key=_case_id, reverse=True)

            if mode == "Priority: Urgent First":
                priority_rank = {
                    "Urgent": 0,
                    "High": 1,
                    "Medium": 2,
                    "Low": 3,
                }
                return sorted(
                    items,
                    key=lambda case: (
                        priority_rank.get(
                            str(case.get("priority") or "Medium"),
                            4,
                        ),
                        -_case_id(case),
                    ),
                )

            # Stable two-pass sort keeps newest cases first inside each sector.
            items = sorted(items, key=_case_id, reverse=True)
            return sorted(
                items,
                key=lambda case: str(case.get("sector") or "Others / General").lower(),
                reverse=(mode == "Sector (Z-A)"),
            )

        def _filter_active_cases(cases):
            search = str(admin_queue_state.get("search") or "").strip().lower()
            sector_filter = str(admin_queue_state.get("sector") or "All Sectors")

            filtered = []
            for case in cases:
                if sector_filter != "All Sectors" and str(case.get("sector") or "") != sector_filter:
                    continue

                if search:
                    haystack = " ".join([
                        str(case.get("case_code") or ""),
                        str(case.get("raw_text") or ""),
                        str(case.get("sector") or ""),
                        str(case.get("sentiment") or ""),
                        str(case.get("priority") or ""),
                        str(case.get("submitted_by") or ""),
                    ]).lower()
                    if search not in haystack:
                        continue

                filtered.append(case)

            return _sort_admin_cases(filtered)

        active_cases = _sort_admin_cases(
            _cases_for_statuses(all_cases, ACTIVE_STATUSES)
        )
        assigned_cases = _sort_admin_cases(
            _cases_for_statuses(all_cases, ASSIGNED_STATUSES)
        )
        escalated_cases = _sort_admin_cases(
            _cases_for_statuses(all_cases, ESCALATED_STATUSES)
        )
        resolved_cases = _sort_admin_cases(
            _cases_for_statuses(all_cases, RESOLVED_STATUSES)
        )
        selected_case = None
        selected_code = admin_tab_state.get("selected_case_code")
        if selected_code:
            selected_case = next(
                (case for case in active_cases if case.get("case_code") == selected_code),
                None,
            )
        if selected_case is None:
            selected_case = active_cases[0] if active_cases else None

        trend_days, spike_warning_text = compute_sentiment_trends()

        def handle_export_csv():
            ok, cnt, path = export_complaints_to_csv()
            if ok:
                show_toast(f"Exported {cnt} records to {os.path.basename(path)}")
            else:
                show_toast(f"Export error: {path}")

        def open_case_queue_dialog():
            queue_cases = _sort_admin_cases(_cases_for_statuses(fetch_all_complaints(), ACTIVE_STATUSES))
            case_items = []
            for c in queue_cases[:25]:
                prio_bg = ACCENT_RED if c.get("priority") == "Urgent" else (ACCENT_ORANGE if c.get("priority") == "High" else ACCENT_BLUE)
                case_items.append(
                    ft.Container(
                        padding=10, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=6,
                        content=ft.Row([
                            ft.Column([
                                ft.Row([
                                    ft.Text(c["case_code"], size=ui(12.5), weight="bold", color=TEXT_DARK),
                                    ft.Container(
                                        width=ui(84),
                                        height=ui(30),
                                        alignment=ft.Alignment.CENTER,
                                        content=ft.Text(
                                            c.get("priority", "Medium"),
                                            size=ui(10.5),
                                            color="white",
                                            weight="bold",
                                            text_align=ft.TextAlign.CENTER,
                                        ),
                                        bgcolor=prio_bg,
                                        border_radius=ui(6),
                                    ),
                                    ft.Text(c.get("sector", "General"), size=ui(11.5), color=ACCENT_BLUE),
                                ], spacing=6),
                                ft.Text(c["raw_text"][:75] + ("..." if len(c["raw_text"]) > 75 else ""), size=ui(12), color=TEXT_MUTED),
                            ], expand=True, spacing=2),
                            ft.Button(
                        content=ft.Text("Inspect", size=ui(14.5)), height=ui(26),
                                on_click=lambda e, sc=c: (close_dialog(q_dlg), render_case_inspector(sc))
                            )
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)
                    )
                )
            q_dlg = ft.AlertDialog(
                title=ft.Row([
                    ico("queue", size=ui(23), color=ACCENT_BLUE),
                    ft.Text("Priority Case Queue (Urgent & High Triage)", size=ui(17), weight="bold", color=TEXT_DARK)
                ], spacing=8),
                content=ft.Container(
                    width=fit_width(540), height=fit_height(400),
                    content=ft.Column([
                        ft.Row([
                            ft.Text(f"Showing top {len(case_items)} prioritized incidents", size=ui(12.5), color=TEXT_MUTED),
                            ft.Button(content=ft.Text("📥 Export to CSV", size=ui(14.5)), height=ui(26), bgcolor=ACCENT_BLUE, color="white", on_click=lambda e: handle_export_csv())
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Divider(color=CARD_BORDER, height=ui(8)),
                        ft.Column(case_items, scroll=ft.ScrollMode.AUTO, expand=True, spacing=6)
                    ], spacing=6)
                ),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(q_dlg))]
            )
            open_dialog(q_dlg)

        def open_workflow_task_dialog(bucket_name):
            bucket_map = {
                "Assigned": ASSIGNED_STATUSES,
                "Escalated": ESCALATED_STATUSES,
                "Resolved": RESOLVED_STATUSES,
            }
            statuses = bucket_map.get(bucket_name, set())
            cases = _sort_admin_cases(_cases_for_statuses(fetch_all_complaints(), statuses))
            items = []
            for case in cases[:50]:
                priority = case.get("priority", "Medium")
                p_color = ACCENT_RED if priority == "Urgent" else (ACCENT_ORANGE if priority == "High" else ACCENT_BLUE)
                items.append(
                    ft.Container(
                        padding=10, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=7,
                        content=ft.Row([
                            ft.Column([
                                ft.Row([
                                    ft.Text(case.get("case_code", "—"), size=ui(12), weight="bold", color=ACCENT_BLUE),
                                    ft.Text(_case_status(case), size=ui(11), weight="bold", color=TEXT_DARK),
                                ], spacing=8),
                                ft.Text(case.get("raw_text", "")[:85] + ("..." if len(case.get("raw_text", "")) > 85 else ""), size=ui(11.5), color=TEXT_MUTED),
                                ft.Text(f"{case.get('sector', 'General')} · {priority}", size=ui(10.5), color=p_color),
                            ], spacing=2, expand=True),
                            ft.Button(
                        content=ft.Text("Review", size=ui(14.5)), height=ui(28),
                                on_click=lambda e, selected=case: (close_dialog(task_dlg), open_case_review_dialog(selected)),
                            ),
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    )
                )
            if not items:
                items = [ft.Container(
                    padding=25, alignment=ft.Alignment.CENTER,
                    content=ft.Text(f"No {bucket_name.lower()} cases.", color=TEXT_MUTED),
                )]

            title = "Assigned Tasks" if bucket_name == "Assigned" else ("Escalated Cases" if bucket_name == "Escalated" else "Resolved Cases")
            task_dlg = ft.AlertDialog(
                title=ft.Text(title, size=ui(17), weight="bold", color=TEXT_DARK),
                content=ft.Container(
                    width=fit_width(610), height=fit_height(430),
                    content=ft.Column([
                        ft.Text(f"{len(cases)} case(s) currently in this workflow stage.", size=ui(11.5), color=TEXT_MUTED),
                        ft.Divider(color=CARD_BORDER, height=ui(8)),
                        ft.Column(items, spacing=6, scroll=ft.ScrollMode.AUTO, expand=True),
                    ], spacing=5),
                ),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(task_dlg))],
            )
            open_dialog(task_dlg)

        def _build_feedback_log_items(limit=100):
            feedback_entries = database.list_feedback_entries(limit=limit)
            items = []

            for entry in feedback_entries:
                comment = (entry.get("feedback_notes") or "").strip()
                if not comment:
                    comment = "No written comment."

                submitted = str(entry.get("created_at") or "").replace("T", " ")
                case_code = entry.get("case_code") or "Unlinked"
                evaluator = entry.get("evaluator_group") or "Resident / Evaluator"

                avg_rating = (
                    int(entry.get("sentiment_accuracy") or 0)
                    + int(entry.get("sector_correctness") or 0)
                    + int(entry.get("recommendation_relevance") or 0)
                    + int(entry.get("system_usability") or 0)
                ) / 4.0

                items.append(
                    ft.Container(
                        padding=11,
                        bgcolor=SURFACE_ALT,
                        border=make_border(CARD_BORDER),
                        border_radius=7,
                        content=ft.Column([
                            ft.ResponsiveRow([
                                ft.Container(
                                    col={"xs": 12, "sm": 8},
                                    content=ft.Column([
                                        ft.Text(
                                            case_code,
                                            size=ui(12),
                                            weight="bold",
                                            color=ACCENT_BLUE,
                                        ),
                                        ft.Text(
                                            evaluator,
                                            size=ui(10.5),
                                            color=TEXT_MUTED,
                                        ),
                                    ], spacing=1),
                                ),
                                ft.Container(
                                    col={"xs": 12, "sm": 4},
                                    alignment=ft.Alignment.CENTER_RIGHT,
                                    content=ft.Text(
                                        submitted[:19],
                                        size=ui(10.5),
                                        color=TEXT_MUTED,
                                    ),
                                ),
                            ], spacing=6, run_spacing=4),
                            ft.Container(
                                padding=9,
                                bgcolor=CARD_BG,
                                border=make_border(CARD_BORDER),
                                border_radius=6,
                                content=ft.Text(
                                    f'“{comment}”',
                                    size=ui(12),
                                    color=TEXT_DARK,
                                ),
                            ),
                            ft.Row([
                                ft.Text(
                                    f"Average rating: {avg_rating:.1f}/5",
                                    size=ui(11),
                                    weight="bold",
                                    color=ACCENT_GREEN,
                                ),
                                ft.Text(
                                    f"Sector: {entry.get('sector') or '—'}",
                                    size=ui(10.8),
                                    color=TEXT_SECONDARY,
                                ),
                                ft.Text(
                                    f"Sentiment: {entry.get('sentiment') or '—'}",
                                    size=ui(10.8),
                                    color=TEXT_SECONDARY,
                                ),
                            ], spacing=10, wrap=True),
                            ft.Text(
                                (
                                    "Related complaint: "
                                    + str(entry.get("complaint_text") or "")[:130]
                                    + ("..." if len(str(entry.get("complaint_text") or "")) > 130 else "")
                                ),
                                size=ui(10.5),
                                color=TEXT_MUTED,
                                italic=True,
                            ),
                        ], spacing=5),
                    )
                )

            if not items:
                items = [
                    ft.Container(
                        padding=28,
                        alignment=ft.Alignment.CENTER,
                        content=ft.Column([
                            ico("forum_outlined", size=ui(28), color=TEXT_MUTED),
                            ft.Text(
                                "No resident feedback has been submitted yet.",
                                size=ui(12.5),
                                weight="bold",
                                color=TEXT_DARK,
                            ),
                            ft.Text(
                                'Feedback appears here after a resident uses "Give Feedback" and submits the rating/comment form.',
                                size=ui(12.5),
                                color=TEXT_MUTED,
                                text_align=ft.TextAlign.CENTER,
                            ),
                        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=5),
                    )
                ]

            return feedback_entries, items

        def open_feedback_logs_dialog():
            feedback_entries, log_items = _build_feedback_log_items(limit=100)
            f_dlg = ft.AlertDialog(
                title=ft.Row([
                    ico("forum_outlined", size=ui(23), color=ACCENT_BLUE),
                    ft.Text("Resident Feedback Logs", size=ui(17), weight="bold", color=TEXT_DARK)
                ], spacing=8),
                content=ft.Container(
                    width=fit_width(620),
                    height=fit_height(450),
                    content=ft.Column([
                        ft.Text(
                            f"Feedback submissions: {len(feedback_entries)}",
                            size=ui(12.5),
                            color=TEXT_MUTED,
                        ),
                        ft.Divider(color=CARD_BORDER, height=ui(8)),
                        ft.Column(log_items, scroll=ft.ScrollMode.AUTO, expand=True, spacing=6),
                    ], spacing=6),
                ),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(f_dlg))],
            )
            open_dialog(f_dlg)

        def open_sentiment_trends_dialog():
            s_dlg = ft.AlertDialog(
                title=ft.Row([
                    ico("show_chart", size=ui(23), color=ACCENT_BLUE),
                    ft.Text("7-Day Longitudinal Sentiment Analytics", size=ui(17), weight="bold", color=TEXT_DARK)
                ], spacing=8),
                content=ft.Container(
                    width=fit_width(500), height=fit_height(350),
                    content=ft.Column([
                        ft.Text("Longitudinal Sentiment Shifts & Anomaly Detection", size=ui(12.5), weight="bold", color="white"),
                        ft.Text("Monitors citizen sentiment fluctuations across Bikol-Naga, Filipino, and English submissions to identify localized service disruptions.", size=ui(12), color=TEXT_MUTED),
                        ft.Divider(color=CARD_BORDER, height=ui(8)),
                        ft.Container(
                            bgcolor="#1E1419", border=make_border("#5A1A24"), border_radius=6, padding=10,
                            content=ft.Column([
                                ft.Text("CURRENT ANOMALY / SPIKE ALERT", size=ui(11), weight="bold", color=ACCENT_RED),
                                ft.Text(spike_warning_text, size=ui(12.5), weight="bold", color="white"),
                                ft.Text("Anomaly trigger: 25 or more negative complaints in one day, or the busiest day has more than 15 negatives and an average score below -0.60.", size=ui(11), color=TEXT_MUTED)
                            ], spacing=3)
                        ),
                        ft.Divider(color=CARD_BORDER, height=ui(8)),
                        ft.Text("SENTIMENT SHARE OF STORED COMPLAINTS:", size=ui(11.5), weight="bold", color=TEXT_MUTED),
                        *([
                            ft.Text(
                                f"• {row['sentiment']}: {row['count']} ({row['pct']}%)",
                                size=ui(11.5),
                                color={"Negative": ACCENT_RED, "Neutral": ACCENT_ORANGE, "Positive": ACCENT_GREEN}.get(row["sentiment"], TEXT_MUTED),
                            )
                            for row in database.get_sentiment_distribution()
                        ] or [ft.Text("• No stored complaints yet.", size=ui(11.5), color=TEXT_MUTED)]),
                    ], spacing=6, scroll=ft.ScrollMode.AUTO)
                ),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(s_dlg))]
            )
            open_dialog(s_dlg)

        def open_sector_reports_dialog():
            sec_items = []
            for s in sector_breakdown_data:
                sec_items.append(
                    ft.Container(
                        padding=8, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=6,
                        content=ft.Row([
                            ft.Column([
                                ft.Text(s["sector"], size=ui(12.5), weight="bold", color=TEXT_DARK),
                                ft.Text(f"Precedent: {PRECEDENT_MAP.get(s['sector'], 'Naga City Citizen Charter')[:45]}...", size=ui(11), color=TEXT_MUTED),
                            ], expand=True, spacing=2),
                            ft.Text(f"{s['count']} cases ({s['pct']}%)", size=ui(12.5), weight="bold", color=ACCENT_BLUE)
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)
                    )
                )
            sec_dlg = ft.AlertDialog(
                title=ft.Row([
                    ico("pie_chart_outline", size=ui(23), color=ACCENT_BLUE),
                    ft.Text("Sectoral Resource Allocation & Governance Report", size=ui(17), weight="bold", color=TEXT_DARK)
                ], spacing=8),
                content=ft.Container(
                    width=fit_width(520), height=fit_height(360),
                    content=ft.Column([
                        ft.Text("Municipal Sector Breakdown across active registered cases:", size=ui(12), color=TEXT_MUTED),
                        ft.Divider(color=CARD_BORDER, height=ui(8)),
                        ft.Column(sec_items, spacing=6, scroll=ft.ScrollMode.AUTO, expand=True)
                    ], spacing=6)
                ),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(sec_dlg))]
            )
            open_dialog(sec_dlg)

        def open_precedent_library_dialog():
            prec_items = []
            for sec, law in PRECEDENT_MAP.items():
                prec_items.append(
                    ft.Container(
                        padding=10, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=6,
                        content=ft.Column([
                            ft.Row([
                                ico("gavel", size=ui(17), color=ACCENT_BLUE),
                                ft.Text(sec, size=ui(12.5), weight="bold", color=TEXT_DARK)
                            ], spacing=6),
                            ft.Text(law, size=ui(12), color=ACCENT_BLUE),
                            ft.Text("Governs SLA, mediation summons, inter-agency endorsements, and administrative action.", size=ui(11), color=TEXT_MUTED)
                        ], spacing=3)
                    )
                )
            p_dlg = ft.AlertDialog(
                title=ft.Row([
                    ico("menu_book", size=ui(23), color=ACCENT_BLUE),
                    ft.Text("Precedent & Legal Governance Library (RAG Knowledgebase)", size=ui(17), weight="bold", color=TEXT_DARK)
                ], spacing=8),
                content=ft.Container(
                    width=fit_width(520), height=fit_height(380),
                    content=ft.Column([
                        ft.Text("All AI triage recommendations are grounded in indexed local ordinances and national laws:", size=ui(12), color=TEXT_MUTED),
                        ft.Divider(color=CARD_BORDER, height=ui(8)),
                        ft.Column(prec_items, spacing=8, scroll=ft.ScrollMode.AUTO, expand=True)
                    ], spacing=6)
                ),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(p_dlg))]
            )
            open_dialog(p_dlg)

        def open_audit_log_dialog():
            logs = database.get_audit_logs(50)
            items = []
            for log in logs:
                items.append(
                    ft.Container(
                        padding=8, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=6,
                        content=ft.Column([
                            ft.Row([
                                ft.Text(log.get("action", "event"), size=ui(12), weight="bold", color=TEXT_DARK),
                                ft.Text(str(log.get("created_at", "")).replace("T", " "), size=ui(10.5), color=TEXT_MUTED),
                            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                            ft.Text(
                                f"Actor: {log.get('actor') or 'system'} · {log.get('entity_type')} #{log.get('entity_id') or '—'}",
                                size=ui(11), color=ACCENT_BLUE,
                            ),
                        ], spacing=2),
                    )
                )
            if not items:
                items = [ft.Text("No audit records yet.", color=TEXT_MUTED)]
            audit_dlg = ft.AlertDialog(
                title=ft.Row([ico("history", size=ui(23), color=ACCENT_BLUE), ft.Text("Audit Log", size=ui(17), weight="bold", color=TEXT_DARK)], spacing=8),
                content=ft.Container(width=fit_width(560), height=fit_height(420), content=ft.Column(items, scroll=ft.ScrollMode.AUTO, spacing=6)),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(audit_dlg))],
            )
            open_dialog(audit_dlg)

        def open_user_management_dialog():
            if not is_current_super_admin():
                show_toast("Super Admin access is required to manage staff accounts.")
                return

            users = database.list_users()
            user_items = []

            def toggle_user(user_id, currently_active):
                current_id = int((session_user.get("user") or {}).get("id") or 0)
                if int(user_id) == current_id and currently_active:
                    show_toast("You cannot disable your own signed-in account.")
                    return
                try:
                    database.set_user_active(
                        int(user_id),
                        not bool(currently_active),
                        actor=current_admin_name(),
                    )
                    close_dialog(users_dlg)
                    show_toast("Staff account status updated.")
                    open_user_management_dialog()
                except Exception as exc:
                    show_toast(str(exc))

            for u in users:
                status_text = "Active" if u.get("is_active") else "Disabled"
                super_badge = (
                    ft.Container(
                        content=ft.Text("SUPER ADMIN", size=ui(8), weight="bold", color="white"),
                        bgcolor=ACCENT_BLUE,
                        padding=ft.Padding.symmetric(horizontal=6, vertical=2),
                        border_radius=5,
                    )
                    if u.get("is_super_admin")
                    else ft.Container()
                )

                user_items.append(
                    ft.Container(
                        padding=8,
                        bgcolor=SURFACE_ALT,
                        border=make_border(CARD_BORDER),
                        border_radius=6,
                        content=ft.ResponsiveRow(
                            controls=[
                                ft.Container(
                                    col={"xs": 12, "sm": 7},
                                    content=ft.Column([
                                        ft.Row([
                                            ft.Text(
                                                u.get("display_name") or u.get("username"),
                                                size=ui(12),
                                                weight="bold",
                                                color=TEXT_DARK,
                                            ),
                                            super_badge,
                                        ], spacing=6),
                                        ft.Text(
                                            f"@{u.get('username')} · {str(u.get('role') or '').title()}",
                                            size=ui(10.5),
                                            color=TEXT_MUTED,
                                        ),
                                    ], spacing=1),
                                ),
                                ft.Container(
                                    col={"xs": 12, "sm": 5},
                                    content=ft.Row([
                                        ft.Text(
                                            status_text,
                                            size=ui(10.5),
                                            weight="bold",
                                            color=ACCENT_GREEN if u.get("is_active") else ACCENT_RED,
                                        ),
                                        ft.Button(
                                            "Disable" if u.get("is_active") else "Enable",
                                            on_click=lambda e, uid=u["id"], active=bool(u.get("is_active")): toggle_user(uid, active),
                                            disabled=int(u["id"]) == int((session_user.get("user") or {}).get("id") or 0),
                                        ),
                                    ], spacing=6, alignment=ft.MainAxisAlignment.END),
                                ),
                            ],
                            spacing=6,
                            run_spacing=6,
                        ),
                    )
                )

            username = ft.TextField(label="Username", width=fit_width(250))
            display_name = ft.TextField(label="Display name", width=fit_width(250))
            role = ft.Dropdown(
                label="Role",
                value="officer",
                width=fit_width(250),
                options=[
                    ft.dropdown.Option("admin"),
                    ft.dropdown.Option("officer"),
                    ft.dropdown.Option("evaluator"),
                ],
            )
            password = ft.TextField(
                label="Password (8+ characters)",
                password=True,
                can_reveal_password=True,
                width=fit_width(250),
            )
            grant_super = ft.Checkbox(
                label="Grant Super Admin privileges",
                value=False,
            )
            error_text = ft.Text("", color=ACCENT_RED, size=ui(11))

            def sync_super_role(e):
                if grant_super.value:
                    role.value = "admin"
                    page.update()

            grant_super.on_change = sync_super_role

            def save_user(e):
                try:
                    database.create_or_update_user(
                        (username.value or "").strip(),
                        password.value or "",
                        role=role.value or "officer",
                        display_name=(display_name.value or username.value or "").strip(),
                        actor=current_admin_name(),
                        is_super_admin=bool(grant_super.value),
                    )
                    close_dialog(users_dlg)
                    show_toast("Staff account saved.")
                    open_user_management_dialog()
                except Exception as exc:
                    error_text.value = str(exc)
                    page.update()

            users_dlg = ft.AlertDialog(
                title=ft.Row([
                    ico("admin_panel_settings", size=ui(23), color=ACCENT_BLUE),
                    ft.Text("Super Admin · Staff & Access Control", size=ui(17), weight="bold", color=TEXT_DARK),
                ], spacing=8),
                content=ft.Container(
                    width=fit_width(680),
                    height=fit_height(520),
                    content=ft.Column([
                        ft.Text(
                            "Only a Super Admin can create, reset, promote, or disable staff accounts.",
                            size=ui(11.5),
                            color=TEXT_MUTED,
                        ),
                        ft.Text("ACTIVE / REGISTERED USERS", size=ui(11), weight="bold", color=TEXT_MUTED),
                        ft.Column(
                            user_items or [ft.Text("No users yet.", color=TEXT_MUTED)],
                            spacing=5,
                            scroll=ft.ScrollMode.AUTO,
                            height=fit_height(220),
                        ),
                        ft.Divider(color=CARD_BORDER, height=ui(10)),
                        ft.Text("CREATE / RESET STAFF ACCOUNT", size=ui(11), weight="bold", color=TEXT_MUTED),
                        ft.ResponsiveRow(
                            controls=[
                                ft.Container(col={"xs": 12, "sm": 6}, content=username),
                                ft.Container(col={"xs": 12, "sm": 6}, content=display_name),
                                ft.Container(col={"xs": 12, "sm": 6}, content=role),
                                ft.Container(col={"xs": 12, "sm": 6}, content=password),
                                ft.Container(col={"xs": 12}, content=grant_super),
                            ],
                            spacing=8,
                            run_spacing=8,
                        ),
                        error_text,
                    ], spacing=7, scroll=ft.ScrollMode.AUTO),
                ),
                actions=[
                    ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(users_dlg)),
                    ft.Button(content=ft.Text("Save Account", size=ui(14.5)), bgcolor=ACCENT_BLUE, color="white", on_click=save_user),
                ],
            )
            open_dialog(users_dlg)


        def open_super_admin_console():
            if not is_current_super_admin():
                show_toast("Super Admin access is required.")
                return

            staff = database.list_users()
            active_staff = [
                u for u in staff
                if u.get("is_active") and u.get("role") in ("admin", "officer", "evaluator")
            ]
            super_admins = [
                u for u in staff
                if u.get("is_active") and u.get("is_super_admin")
            ]

            console_dlg = ft.AlertDialog(
                title=ft.Row([
                    ico("admin_panel_settings", size=ui(24), color=ACCENT_BLUE),
                    ft.Text("Super Admin Console", size=ui(18), weight="bold", color=TEXT_DARK),
                ], spacing=8),
                content=ft.Container(
                    width=fit_width(520),
                    content=ft.Column([
                        ft.Text(
                            "Security, staff access, and system oversight.",
                            size=ui(12),
                            color=TEXT_MUTED,
                        ),
                        ft.Divider(color=CARD_BORDER),
                        ft.ListTile(
                            leading=ico("verified_user", color=ACCENT_BLUE),
                            title=ft.Text("Active Super Admins"),
                            subtitle=ft.Text(str(len(super_admins))),
                        ),
                        ft.ListTile(
                            leading=ico("groups", color=ACCENT_BLUE),
                            title=ft.Text("Active Staff Accounts"),
                            subtitle=ft.Text(str(len(active_staff))),
                        ),
                        ft.ListTile(
                            leading=ico("history", color=ACCENT_BLUE),
                            title=ft.Text("Audit Trail"),
                            subtitle=ft.Text("Review privileged and workflow actions"),
                        ),
                        ft.Container(
                            padding=10,
                            bgcolor=SOFT_BLUE,
                            border_radius=8,
                            content=ft.Text(
                                "Super Admin privileges are reserved for account/security administration. "
                                "Complaint workflow remains available to normal Admin and Officer accounts.",
                                size=ui(11),
                                color=TEXT_MUTED,
                            ),
                        ),
                    ], spacing=4, tight=True),
                ),
                actions=[
                    ft.TextButton(
                        content=ft.Text("Audit Log", size=ui(13.5)),
                        on_click=lambda e: (
                            close_dialog(console_dlg),
                            open_audit_log_dialog(),
                        ),
                    ),
                    ft.TextButton(
                        content=ft.Text("Manage Staff", size=ui(13.5)),
                        on_click=lambda e: (
                            close_dialog(console_dlg),
                            open_user_management_dialog(),
                        ),
                    ),
                    ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(console_dlg)),
                ],
            )
            open_dialog(console_dlg)

        def open_admin_settings_dialog():
            conn = get_db()
            try:
                complaint_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
                user_count = conn.execute("SELECT COUNT(*) FROM users WHERE is_active=1").fetchone()[0]
                audit_count = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            finally:
                conn.close()

            transformer_state = (
                f"Loaded ({ir.transformer_name})" if ir.transformer_multitask or ir.transformer_sector_model is not None
                else ("Loading in background" if LOAD_DEEP_TRANSFORMER else "Disabled")
            )
            edge_models = ", ".join([
                name for name, model in [
                    ("Sector", ir.sector_model), ("Priority", ir.priority_model),
                    ("Sentiment", ir.sentiment_model), ("Language", ir.language_model),
                ] if model is not None
            ]) or "Rule-based fallback active"

            settings_dlg = ft.AlertDialog(
                title=ft.Row([ico("settings", size=ui(23), color=ACCENT_BLUE), ft.Text("Barangay Decision Support System Settings", size=ui(17), weight="bold", color=TEXT_DARK)], spacing=8),
                content=ft.Container(
                    width=fit_width(560), height=fit_height(430),
                    content=ft.Column([
                        ft.Text("SYSTEM STATUS", size=ui(11), weight="bold", color=TEXT_MUTED),
                        ft.ListTile(leading=ico("storage", color=ACCENT_BLUE), title=ft.Text("Database"), subtitle=ft.Text(f"SQLite · {complaint_count} complaints · integrity: {integrity}")),
                        ft.ListTile(leading=ico("people", color=ACCENT_BLUE), title=ft.Text("Active staff users"), subtitle=ft.Text(str(user_count))),
                        ft.ListTile(leading=ico("history", color=ACCENT_BLUE), title=ft.Text("Audit records"), subtitle=ft.Text(str(audit_count))),
                        ft.Divider(color=CARD_BORDER),
                        ft.Text("AI & RAG", size=ui(11), weight="bold", color=TEXT_MUTED),
                        ft.ListTile(leading=ico("psychology", color=ACCENT_BLUE), title=ft.Text("Production classifiers"), subtitle=ft.Text(edge_models)),
                        ft.ListTile(leading=ico("memory", color=ACCENT_BLUE), title=ft.Text("Deep transformer runtime"), subtitle=ft.Text(transformer_state)),
                        ft.ListTile(
                            leading=ico("menu_book", color=ACCENT_BLUE),
                            title=ft.Text("RAG service"),
                            subtitle=ft.Text(
                                "LlamaIndex + local Llama 3"
                                if query_engine is not None
                                else "Chroma/BGE-M3 retrieval + template SOP (Llama 3 not connected)"
                            ),
                        ),
                        ft.Divider(color=CARD_BORDER),
                        ft.Text(f"Signed in as: {current_admin_name()}", size=ui(11.5), color=ACCENT_BLUE, weight="bold"),
                    ], scroll=ft.ScrollMode.AUTO, spacing=3),
                ),
                actions=(
                    [
                        ft.TextButton(
                        content=ft.Text("Audit Log", size=ui(13.5)),
                            on_click=lambda e: (
                                close_dialog(settings_dlg),
                                open_audit_log_dialog(),
                            ),
                        ),
                        ft.TextButton(
                        content=ft.Text("Manage Staff", size=ui(13.5)),
                            on_click=lambda e: (
                                close_dialog(settings_dlg),
                                open_user_management_dialog(),
                            ),
                        ),
                    ]
                    if is_current_super_admin()
                    else []
                ) + [
                    ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(settings_dlg)),
                ],
            )
            open_dialog(settings_dlg)

        def logout_admin():
            session_user["user"] = None
            admin_notification_state.update(
                {
                    "initialized": False,
                    "last_seen_id": 0,
                    "popup_open": False,
                    "unread": 0,
                }
            )
            admin_tab_state.update(
                {"value": "dashboard", "selected_case_code": None}
            )
            admin_queue_state.update(
                {
                    "search": "",
                    "sector": "All Sectors",
                    "sort": "Sector (A-Z)",
                }
            )
            show_toast("Signed out of the Admin Dashboard.")
            set_active_view("gateway")

        # ------------------------------------------------------------------
        # SSS-inspired administrative portal shell
        # ------------------------------------------------------------------
        def go_admin_tab(tab_name, case=None):
            admin_tab_state["value"] = tab_name
            if case is not None:
                admin_tab_state["selected_case_code"] = case.get("case_code")
            set_active_view("admin")

        def admin_nav_item(icon_name, label, handler, active=False, badge=None):
            short = {
                "Case Queue": "Queue",
                "Case Review": "Review",
                "Sentiment Trend": "Trend",
                "Feedback Logs": "Logs",
                "Sector Reports": "Sectors",
                "Super Admin": "Admin",
                "Resident Portal": "Resident",
                "Sign Out": "Exit",
            }
            shown = short.get(label, label) if phone_layout() else label
            parts = [
                ico(icon_name, size=ui(16 if phone_layout() else 18), color="white" if active else TEXT_SECONDARY),
                ft.Text(
                    shown,
                    size=ui(12 if phone_layout() else 13.5),
                    weight="bold" if active else "w500",
                    color="white" if active else TEXT_DARK,
                ),
            ]
            if badge is not None:
                parts.append(
                    ft.Container(
                        content=ft.Text(str(badge), size=ui(10.5), color="white", weight="bold"),
                        bgcolor=ACCENT_RED,
                        padding=ft.Padding.symmetric(horizontal=6, vertical=2),
                        border_radius=10,
                    )
                )
            return ft.Container(
                padding=ft.Padding.symmetric(horizontal=12, vertical=10),
                bgcolor=ACCENT_BLUE if active else None,
                border_radius=12,
                ink=True,
                content=ft.Row(parts, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                on_click=handler,
            )

        admin_top_header = ft.Container(
            bgcolor=HEADER_BG,
            border=ft.Border.only(bottom=ft.BorderSide(1, CARD_BORDER)),
            padding=ft.Padding.symmetric(horizontal=12 if phone_layout() else 22, vertical=10 if phone_layout() else 14),
            content=ft.ResponsiveRow(
                controls=[
                    ft.Container(
                        col={"xs": 12, "sm": 7},
                        content=ft.Row([
                            ft.Container(
                                width=ui(50), height=ui(50), bgcolor=ACCENT_BLUE, border_radius=10,
                                alignment=ft.Alignment.CENTER,
                                content=ico("account_balance", size=ui(24), color="white"),
                            ),
                            ft.Column([
                                ft.Text(
                                    "Barangay DSS" if phone_layout() else "Barangay Decision Support System",
                                    size=ui(16 if phone_layout() else 22),
                                    weight="bold",
                                    color=ACCENT_BLUE,
                                    max_lines=1,
                                    overflow=ft.TextOverflow.ELLIPSIS,
                                ),
                                ft.Text(
                                    "Admin Portal" if phone_layout() else "Barangay Administrative Decision Support Portal",
                                    size=ui(11 if phone_layout() else 13),
                                    color=TEXT_MUTED,
                                    max_lines=1,
                                    overflow=ft.TextOverflow.ELLIPSIS,
                                ),
                            ], spacing=1, expand=True),
                        ], spacing=13),
                    ),
                    ft.Container(
                        col={"xs": 12, "sm": 5},
                        content=ft.Row([
                            ft.IconButton(
                                icon_size=ui(23),
                                icon=ft.Icons.LIGHT_MODE_OUTLINED if dark_mode else ft.Icons.DARK_MODE_OUTLINED,
                                icon_color=ACCENT_BLUE,
                                tooltip="Switch to light mode" if dark_mode else "Switch to dark mode",
                                on_click=lambda e: toggle_portal_theme("admin"),
                            ),
                            ft.Container(
                                border_radius=8, padding=ft.Padding.symmetric(horizontal=6, vertical=4),
                                on_click=lambda e: open_profile_dialog("admin"),
                                content=ft.Row([
                                    ft.Column([
                                        ft.Text(current_admin_name(), size=ui(14), weight="bold", color=TEXT_DARK, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                        ft.Text(current_admin_role_label(), size=ui(12), color=TEXT_MUTED, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                    ], spacing=0, horizontal_alignment=ft.CrossAxisAlignment.END),
                                    _profile_avatar("admin", radius=ui(18), accent=ACCENT_BLUE, bg=SOFT_BLUE),
                                ], spacing=9),
                            ),
                        ], spacing=6, alignment=ft.MainAxisAlignment.END),
                    ),
                ],
                spacing=8, run_spacing=6,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        )

        active_admin_tab = admin_tab_state.get("value", "dashboard")

        admin_nav_controls = [
            admin_nav_item(
                "dashboard_outlined",
                "Dashboard",
                lambda e: go_admin_tab("dashboard"),
                active=active_admin_tab == "dashboard",
            ),
            admin_nav_item(
                "queue_outlined",
                "Case Queue",
                lambda e: go_admin_tab("case_queue"),
                active=active_admin_tab == "case_queue",
                badge=len(active_cases),
            ),
            admin_nav_item(
                "fact_check_outlined",
                "Case Review",
                lambda e: go_admin_tab("case_review"),
                active=active_admin_tab == "case_review",
            ),
            admin_nav_item(
                "show_chart",
                "Sentiment Trend",
                lambda e: go_admin_tab("sentiment"),
                active=active_admin_tab == "sentiment",
            ),
            admin_nav_item(
                "forum_outlined",
                "Feedback Logs",
                lambda e: go_admin_tab("feedback_logs"),
                active=active_admin_tab == "feedback_logs",
            ),
            admin_nav_item(
                "pie_chart_outline",
                "Sector Reports",
                lambda e: go_admin_tab("sector_reports"),
                active=active_admin_tab == "sector_reports",
            ),
            admin_nav_item(
                "menu_book_outlined",
                "Precedents",
                lambda e: go_admin_tab("precedents"),
                active=active_admin_tab == "precedents",
            ),
            admin_nav_item(
                "verified_outlined",
                "Validation",
                lambda e: go_admin_tab("validation"),
                active=active_admin_tab == "validation",
            ),
        ]

        if is_current_super_admin():
            admin_nav_controls.append(
                admin_nav_item(
                    "admin_panel_settings_outlined",
                    "Super Admin",
                    lambda e: go_admin_tab("super_admin"),
                    active=active_admin_tab == "super_admin",
                )
            )

        admin_nav_controls.extend([
            admin_nav_item(
                "settings_outlined",
                "Settings",
                lambda e: go_admin_tab("settings"),
                active=active_admin_tab == "settings",
            ),
            admin_nav_item("public", "Resident Portal", lambda e: set_active_view("resident")),
            admin_nav_item("logout", "Sign Out", lambda e: logout_admin()),
        ])

        def create_kpi_card(title, value, subtext, icon_name):
            return ft.Container(
                col={"xs": 12, "sm": 6, "lg": 3},
                bgcolor=CARD_BG,
                border=make_border(CARD_BORDER),
                border_radius=12,
                padding=14 if phone_layout() else 24,
                content=ft.Row([
                    ft.Container(
                        width=ui(50), height=ui(50),
                        bgcolor=ACCENT_BLUE, border_radius=10,
                        alignment=ft.Alignment.CENTER,
                        content=ico(icon_name, size=ui(24), color="white"),
                    ),
                    ft.Column([
                        ft.Text(title, size=ui(12.5), weight="bold", color=TEXT_MUTED),
                        ft.Text(value, size=ui(31), weight="bold", color=TEXT_DARK),
                        ft.Text(subtext, size=ui(11.5), color=TEXT_MUTED),
                    ], spacing=2, expand=True),
                ], spacing=12),
            )

        kpi_row = ft.ResponsiveRow([
            create_kpi_card("TOTAL COMPLAINTS", str(kpis["total"]), "All-time submissions", "assignment_outlined"),
            create_kpi_card("URGENT / HIGH", str(kpis["urgent_high"]), "Require priority review", "priority_high"),
            create_kpi_card("AVG. SENTIMENT", f"{kpis['avg_score']:.2f}", "Across recorded cases", "insights_outlined"),
            create_kpi_card("MODEL CONFIDENCE", kpis.get("avg_conf", "—"), "Average triage confidence", "verified_outlined"),
        ], spacing=16, run_spacing=16)

        workflow_count_controls = {}

        def workflow_card(title, count, subtitle, icon_name, handler):
            count_text = ft.Text(str(count), size=ui(22), weight="bold", color=ACCENT_BLUE)
            workflow_count_controls[title] = count_text
            return ft.Container(
                col={"xs": 12, "sm": 6, "lg": 3}, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=12, padding=16, on_click=handler,
                animate=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
                content=ft.Row([
                    ft.Container(
                        width=ui(44), height=ui(44), bgcolor=ACCENT_BLUE, border_radius=9, alignment=ft.Alignment.CENTER,
                        content=ico(icon_name, size=ui(20), color="white"),
                    ),
                    ft.Column([
                        ft.Text(title, size=ui(11), weight="bold", color=TEXT_DARK),
                        count_text,
                        ft.Text(subtitle, size=ui(10), color=TEXT_MUTED),
                    ], spacing=0, expand=True),
                ], spacing=8),
            )

        workflow_row = ft.ResponsiveRow([
            workflow_card("ACTIVE", len(active_cases), "Awaiting action", "inbox_outlined", lambda e: go_admin_tab("case_queue")),
            workflow_card("ASSIGNED", len(assigned_cases), "Approved / assigned work", "assignment_ind_outlined", lambda e: open_workflow_task_dialog("Assigned")),
            workflow_card("ESCALATED", len(escalated_cases), "Priority review", "north_east", lambda e: open_workflow_task_dialog("Escalated")),
            workflow_card("RESOLVED", len(resolved_cases), "Completed cases", "task_alt", lambda e: open_workflow_task_dialog("Resolved")),
        ], spacing=14, run_spacing=14)

        live_refresh_text = ft.Text(
            f"Live · {datetime.now().strftime('%I:%M:%S %p')}",
            size=ui(11), color=ACCENT_BLUE,
        )
        admin_clock = ft.Text(
            f"Live · {datetime.now().strftime('%I:%M:%S %p')}",
            size=ui(12), weight="w600", color=TEXT_SECONDARY,
        )

        def build_sentiment_graph_content():
            fresh_days, fresh_warning = compute_sentiment_trends()
            day_columns = []
            for d in fresh_days:
                is_spike = d["spike"]
                bar_color = ACCENT_RED if is_spike else ACCENT_BLUE
                day_columns.append(
                    ft.Container(
                        width=ui(108), bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=9, padding=10,
                        content=ft.Column([
                            ft.Text(d["score"], size=ui(10), weight="bold", color=ACCENT_RED if is_spike else TEXT_MUTED),
                            ft.Container(
                                height=92, alignment=ft.Alignment.BOTTOM_CENTER,
                                content=ft.Container(
                                    width=ui(18), height=max(8, d["neg_h"] * 0.65), bgcolor=bar_color,
                                    border_radius=ft.BorderRadius.only(top_left=4, top_right=4),
                                ),
                            ),
                            ft.Text(d["day"], size=ui(11), color=TEXT_DARK, text_align=ft.TextAlign.CENTER),
                        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=2),
                    )
                )
            stamp = f"Live · {datetime.now().strftime('%I:%M:%S %p')}"
            live_refresh_text.value = stamp
            admin_clock.value = stamp
            return ft.Column([
                ft.Column([
                    ft.Text("Sentiment Trend", size=ui(16), weight="bold", color=TEXT_DARK),
                    ft.Text("Past 7 reporting days · automatically refreshes", size=ui(11), color=TEXT_MUTED),
                ], spacing=1),
                ft.Divider(color=CARD_BORDER, height=ui(12)),
                ft.Row(day_columns, spacing=6, scroll=ft.ScrollMode.AUTO),
                ft.Container(height=ui(4)),
                ft.Container(
                    bgcolor=("#3A2F1D" if dark_mode else "#FBF6EA") if ("Spike" in fresh_warning or "⚠" in fresh_warning) else ("#17352E" if dark_mode else "#EEF7F4"),
                    border=ft.Border.all(1, ("#6B5430" if dark_mode else "#E8D9B9") if ("Spike" in fresh_warning or "⚠" in fresh_warning) else ("#2F6B58" if dark_mode else "#CCE3DB")),
                    border_radius=6, padding=8,
                    content=ft.Text(
                        fresh_warning.replace("⚠️ ", "").replace("✓ ", ""), size=ui(11),
                        color=ACCENT_ORANGE if "Spike" in fresh_warning or "⚠" in fresh_warning else ACCENT_GREEN, weight="bold",
                    ),
                ),
            ], spacing=6)

        sentiment_graph = ft.Container(
            col={"xs": 12}, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=10, padding=15,
            content=build_sentiment_graph_content(),
        )

        sector_rows = []
        for sector in sector_breakdown_data:
            sector_rows.append(
                ft.Column([
                    ft.Row([
                        ft.Text(sector["sector"], size=ui(11.5), color=TEXT_DARK),
                        ft.Text(f"{sector['count']} ({sector['pct']}%)", size=ui(11), weight="bold", color=ACCENT_BLUE),
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.ProgressBar(
                        value=sector["pct"] / 100.0 if sector["count"] else 0,
                        color=ACCENT_BLUE, bgcolor=CARD_BORDER, height=ui(7),
                    ),
                ], spacing=5)
            )

        sector_breakdown = ft.Container(
            col={"xs": 12}, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=12, padding=20,
            content=ft.Column([
                ft.Text("Complaints by Sector", size=ui(16), weight="bold", color=TEXT_DARK),
                ft.Text(f"{kpis['total']} total recorded cases", size=ui(11), color=TEXT_MUTED),
                ft.Divider(color=CARD_BORDER, height=ui(12)),
                *sector_rows,
            ], spacing=10),
        )

        heatmap_rows = database.get_priority_heatmap()
        max_heat = max([row[p] for row in heatmap_rows for p in ("Urgent", "High", "Medium", "Low")] or [1]) or 1
        heat_colors = {"Urgent": "#DC2626", "High": "#F59E0B", "Medium": ACCENT_BLUE, "Low": "#059669"}

        def _heat_cell(count, priority):
            intensity = 0.18 + 0.82 * (count / max_heat) if count else 0.08
            return ft.Container(
                expand=True,
                height=ui(42),
                bgcolor=heat_colors[priority] if count else "#F1F5F9",
                opacity=min(1.0, intensity) if count else 1,
                border_radius=6,
                alignment=ft.Alignment.CENTER,
                content=ft.Text(str(count), size=ui(12), weight="bold", color="white" if count else TEXT_MUTED),
            )

        heat_header = ft.Row(
            [ft.Container(width=ui(160), content=ft.Text("Sector / Priority", size=ui(11), weight="bold", color=TEXT_MUTED))]
            + [ft.Container(expand=True, content=ft.Text(p, size=ui(11), weight="bold", color=heat_colors[p], text_align=ft.TextAlign.CENTER)) for p in ("Urgent", "High", "Medium", "Low")],
        )
        heat_body = []
        for row in heatmap_rows:
            heat_body.append(
                ft.Row(
                    [ft.Container(width=ui(160), content=ft.Text(row["sector"], size=ui(11), color=TEXT_DARK))]
                    + [_heat_cell(row[p], p) for p in ("Urgent", "High", "Medium", "Low")],
                    spacing=6,
                )
            )
        priority_heatmap = ft.Container(
            col={"xs": 12}, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=12, padding=20,
            content=ft.Column([
                ft.Text("Priority Heat Map", size=ui(16), weight="bold", color=TEXT_DARK),
                ft.Text("Cell counts are live complaint volume by sector and urgency.", size=ui(11), color=TEXT_MUTED),
                ft.Divider(color=CARD_BORDER, height=ui(12)),
                heat_header,
                *heat_body,
            ], spacing=8),
        )

        middle_row = ft.ResponsiveRow([sentiment_graph, sector_breakdown], spacing=12, run_spacing=12)

        inspector_panel = ft.Container(
            col={"xs": 12}, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=12, padding=20,
            animate=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
        )
        review_queue_body = ft.Column(
            spacing=6,
            scroll=ft.ScrollMode.AUTO,
            height=ui(280),
        )
        review_queue_count = ft.Text(
            f"Cases Awaiting Review ({len(_filter_active_cases(active_cases))})",
            size=ui(14),
            weight="bold",
            color=TEXT_DARK,
        )

        def _refresh_after_case_action(clear_inspector=True):
            if clear_inspector:
                render_case_inspector(None)
            try:
                refresh_live_admin_panels()
            except Exception:
                page.update()

        def _apply_workflow_status(case, status, note, dialog=None):
            update_complaint_status(
                case.get("case_code", case.get("id")),
                status,
                current_admin_name(),
                note,
            )
            if dialog is not None:
                close_dialog(dialog)
            show_toast(f"Case {case.get('case_code')} updated to {status}.")
            _refresh_after_case_action()

        def open_case_history_popup(case):
            history = database.get_case_history(case.get("case_code", case.get("id")))
            items = []
            for h in history:
                items.append(ft.Container(
                    padding=9, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=7,
                    content=ft.Column([
                        ft.Row([
                            ft.Text(f"{h.get('old_status') or 'Submitted'} → {h.get('new_status')}", size=ui(12), weight="bold", color=TEXT_DARK),
                            ft.Text(str(h.get("changed_at", "")).replace("T", " "), size=ui(10.5), color=TEXT_MUTED),
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN, wrap=True, run_spacing=2),
                        ft.Text(f"By: {h.get('changed_by') or 'system'}", size=ui(10.8), color=ACCENT_BLUE),
                        ft.Text(h.get("notes") or "No note", size=ui(10.8), color=TEXT_MUTED),
                    ], spacing=2),
                ))
            if not items:
                items = [ft.Text("No status history yet.", color=TEXT_MUTED)]
            dlg = ft.AlertDialog(
                title=ft.Text(f"Case History — {case.get('case_code')}", weight="bold"),
                content=ft.Container(width=fit_width(540), height=fit_height(390), content=ft.Column(items, scroll=ft.ScrollMode.AUTO, spacing=6)),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(dlg))],
            )
            open_dialog(dlg)

        def open_override_dialog(case, parent_dialog=None):
            sector_field = ft.Dropdown(
                label="Correct sector", value=case.get("sector") or "Others / General",
                options=[ft.dropdown.Option(x) for x in [
                    "Health & Sanitation", "Public Safety", "Public Infrastructure",
                    "Peace & Order", "Others / General"
                ]], width=fit_width(430),
            )
            sentiment_field = ft.Dropdown(
                label="Correct sentiment", value=case.get("sentiment") or "Neutral",
                options=[ft.dropdown.Option(x) for x in ["Negative", "Neutral", "Positive"]], width=fit_width(430),
            )
            priority_field = ft.Dropdown(
                label="Correct priority", value=case.get("priority") or "Medium",
                options=[ft.dropdown.Option(x) for x in ["Low", "Medium", "High", "Urgent"]], width=fit_width(430),
            )
            note_field = ft.TextField(
                label="Reason for override", multiline=True, min_lines=2, max_lines=4, width=fit_width(430),
                hint_text="Explain why the automated classification is being corrected.",
            )
            error_text = ft.Text("", size=ui(11), color=ACCENT_RED)

            def save_override(e):
                reason = (note_field.value or "").strip()
                if not reason:
                    error_text.value = "Please enter the reason for the manual override."
                    page.update()
                    return
                corrected = {
                    "sector": sector_field.value,
                    "sentiment": sentiment_field.value,
                    "priority": priority_field.value,
                    "score": case.get("score"),
                    "confidence": case.get("confidence"),
                    "model": "Manual Administrative Override",
                    "language": case.get("language"),
                    "tags": [],
                }
                try:
                    if hasattr(database, "add_classification"):
                        database.add_classification(case.get("case_code"), corrected, make_primary=True)
                    else:
                        conn = get_db()
                        conn.execute(
                            "UPDATE complaints SET sector=?, sentiment=?, priority=?, model=?, admin_notes=?, updated_at=? WHERE case_code=?",
                            (sector_field.value, sentiment_field.value, priority_field.value,
                             "Manual Administrative Override", reason, datetime.now().isoformat(timespec="seconds"), case.get("case_code")),
                        )
                        conn.commit()
                        conn.close()
                    try:
                        if hasattr(database, "transaction") and hasattr(database, "log_audit"):
                            with database.transaction() as conn:
                                row = conn.execute("SELECT id FROM complaints WHERE case_code=?", (case.get("case_code"),)).fetchone()
                                database.log_audit(
                                    conn, actor=current_admin_name(), action="manual_override",
                                    entity_type="complaint", entity_id=row["id"] if row else case.get("case_code"),
                                    details={
                                        "sector": sector_field.value,
                                        "sentiment": sentiment_field.value,
                                        "priority": priority_field.value,
                                        "reason": reason,
                                    },
                                )
                    except Exception:
                        pass
                    close_dialog(override_dlg)
                    if parent_dialog is not None:
                        close_dialog(parent_dialog)
                    show_toast(f"Manual classification override saved for {case.get('case_code')}.")
                    _refresh_after_case_action()
                except Exception as exc:
                    error_text.value = str(exc)
                    page.update()

            override_dlg = ft.AlertDialog(
                title=ft.Text(f"Manual Override — {case.get('case_code')}", weight="bold"),
                content=ft.Container(width=fit_width(460, 96), content=ft.Column([
                    ft.Text("Correct the automated classification. The case remains in its current workflow stage.", size=ui(11.5), color=TEXT_MUTED),
                    sector_field, sentiment_field, priority_field, note_field, error_text,
                ], spacing=7, tight=True)),
                actions=[
                    ft.TextButton(content=ft.Text("Cancel", size=ui(13.5)), on_click=lambda e: close_dialog(override_dlg)),
                    ft.Button(content=ft.Text("Save Override", size=ui(14.5)), bgcolor=ACCENT_BLUE, color="white", on_click=save_override),
                ],
            )
            open_dialog(override_dlg)

        def open_case_review_dialog(case):
            priority = case.get("priority", "Medium")
            current_status = _case_status(case)
            p_color = ACCENT_RED if priority == "Urgent" else (ACCENT_ORANGE if priority == "High" else ACCENT_BLUE)

            review_dlg = ft.AlertDialog(
                title=ft.Row([
                    ft.Column([
                        ft.Text("Case Review", size=ui(17), weight="bold", color=TEXT_DARK),
                        ft.Text(case.get("case_code", "—"), size=ui(11.5), color=ACCENT_BLUE, weight="bold"),
                    ], spacing=1),
                    ft.Container(
                        content=ft.Text(current_status, size=ui(10.5), weight="bold", color="white"),
                        bgcolor=p_color, padding=ft.Padding.symmetric(horizontal=8, vertical=3), border_radius=5,
                    ),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                content=ft.Container(
                    width=fit_width(650), height=fit_height(430),
                    content=ft.Column([
                        ft.Text("Resident Feedback", size=ui(10.5), weight="bold", color=TEXT_MUTED),
                        ft.Container(
                            padding=11, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=7,
                            content=ft.Text(case.get("raw_text", ""), size=ui(12), color=TEXT_DARK),
                        ),
                        ft.Row([
                            ft.Text(f"Sector: {case.get('sector', 'General')}", size=ui(11.5), color=ACCENT_BLUE, weight="bold"),
                            ft.Text(f"Sentiment: {case.get('sentiment', 'Neutral')}", size=ui(11.5), color=TEXT_DARK, weight="bold"),
                            ft.Text(f"Priority: {priority}", size=ui(11.5), color=p_color, weight="bold"),
                        ], spacing=12, wrap=True),
                        make_model_votes_ui(database.list_classifications_for_case(case.get("case_code", case.get("id")))),
                        ft.Text("Policy / Precedent", size=ui(10.5), weight="bold", color=TEXT_MUTED),
                        ft.Container(
                            padding=9, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=7,
                            content=ft.Text(case.get("precedent") or "No precedent attached.", size=ui(11), color=TEXT_DARK),
                        ),
                        make_ragas_metrics_ui(load_ragas_metrics(case.get("case_code")), dark=dark_mode),
                        ft.Divider(color=CARD_BORDER, height=ui(8)),
                        ft.Text("Administrative Action", size=ui(10.5), weight="bold", color=TEXT_MUTED),
                        ft.Row([
                            ft.Button(content=ft.Text("Approve & Assign", size=ui(14.5)), bgcolor=ACCENT_BLUE, color="white", expand=True,
                                      on_click=lambda e: _apply_workflow_status(case, "Assigned", "Approved and assigned to the responsible committee / office", review_dlg)),
                            ft.OutlinedButton(content=ft.Text("Escalate", size=ui(14)), expand=True,
                                      on_click=lambda e: _apply_workflow_status(case, "Escalated", "Escalated for priority review", review_dlg)),
                            ft.OutlinedButton(content=ft.Text("Resolve", size=ui(14)), expand=True,
                                      on_click=lambda e: _apply_workflow_status(case, "Resolved", "Case marked resolved by authorized staff", review_dlg)),
                        ], spacing=6),
                        ft.Row([
                            ft.OutlinedButton(content=ft.Text("Override Classification", size=ui(14)), expand=True, on_click=lambda e: open_override_dialog(case, review_dlg)),
                            ft.OutlinedButton(content=ft.Text("View History", size=ui(14)), expand=True, on_click=lambda e: open_case_history_popup(case)),
                        ], spacing=6),
                    ], spacing=7, scroll=ft.ScrollMode.AUTO),
                ),
                actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda e: close_dialog(review_dlg))],
            )
            open_dialog(review_dlg)

        def render_case_inspector(c):
            if not c:
                inspector_panel.content = ft.Container(
                    alignment=ft.Alignment.CENTER, padding=30,
                    content=ft.Column([
                        ico("inbox_outlined", size=ui(30), color="#8DA0B6"),
                        ft.Text("No Case Selected", size=ui(16), weight="bold", color=TEXT_DARK),
                        ft.Text("Select a complaint from the queue to review its details.", size=ui(11.5), color=TEXT_MUTED, text_align=ft.TextAlign.CENTER),
                    ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=5),
                )
                return

            try:
                tags_list = json.loads(c["tags"]) if isinstance(c.get("tags"), str) else (c.get("tags") or [])
            except Exception:
                tags_list = [c["tags"]] if c.get("tags") else []

            priority = c.get("priority", "Medium")
            p_color = ACCENT_RED if priority == "Urgent" else (ACCENT_ORANGE if priority == "High" else ACCENT_BLUE)

            def _set_case_status(status, note):
                update_complaint_status(c.get("case_code", c.get("id")), status, current_admin_name(), note)
                show_toast(f"Case {c.get('case_code')} updated to {status}.")
                _refresh_after_case_action()

            def handle_approve(e):
                _set_case_status("Assigned", "Approved and assigned to the responsible committee / office")

            def handle_escalate_admin(e):
                _set_case_status("Escalated", "Escalated for priority review")

            def handle_resolve(e):
                _set_case_status("Resolved", "Case marked resolved by authorized staff")

            def handle_override(e):
                open_override_dialog(c)

            def open_note_dialog(e=None):
                note_field = ft.TextField(
                    label="Administrative note", multiline=True, min_lines=3, max_lines=6, width=fit_width(430),
                    hint_text="Add follow-up instructions, referral details, or review notes...",
                )
                error_text = ft.Text("", color=ACCENT_RED, size=ui(11))

                def save_note(ev):
                    try:
                        database.add_case_note(c.get("case_code", c.get("id")), note_field.value or "", actor=current_admin_name())
                        close_dialog(note_dlg)
                        show_toast("Administrative note saved.")
                    except Exception as exc:
                        error_text.value = str(exc)
                        page.update()

                note_dlg = ft.AlertDialog(
                    title=ft.Text(f"Add Note — {c.get('case_code')}", weight="bold"),
                    content=ft.Container(width=fit_width(460, 96), content=ft.Column([note_field, error_text], spacing=6, tight=True)),
                    actions=[
                        ft.TextButton(content=ft.Text("Cancel", size=ui(13.5)), on_click=lambda ev: close_dialog(note_dlg)),
                        ft.Button(content=ft.Text("Save Note", size=ui(14.5)), bgcolor=ACCENT_BLUE, color="white", on_click=save_note),
                    ],
                )
                open_dialog(note_dlg)

            def open_history_dialog(e=None):
                history = database.get_case_history(c.get("case_code", c.get("id")))
                items = []
                for h in history:
                    items.append(
                        ft.Container(
                            padding=9, bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), border_radius=7,
                            content=ft.Column([
                                ft.Row([
                                    ft.Text(f"{h.get('old_status') or 'Submitted'} → {h.get('new_status')}", size=ui(12), weight="bold", color=TEXT_DARK),
                                    ft.Text(str(h.get("changed_at", "")).replace("T", " "), size=ui(10.5), color=TEXT_MUTED),
                                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                                ft.Text(f"By: {h.get('changed_by') or 'system'}", size=ui(10.8), color=ACCENT_BLUE),
                                ft.Text(h.get("notes") or "No note", size=ui(10.8), color=TEXT_MUTED),
                            ], spacing=2),
                        )
                    )
                if not items:
                    items = [ft.Text("No status history yet.", color=TEXT_MUTED)]
                history_dlg = ft.AlertDialog(
                    title=ft.Text(f"Case History — {c.get('case_code')}", weight="bold"),
                    content=ft.Container(width=fit_width(540), height=fit_height(390), content=ft.Column(items, scroll=ft.ScrollMode.AUTO, spacing=6)),
                    actions=[ft.TextButton(content=ft.Text("Close", size=ui(13.5)), on_click=lambda ev: close_dialog(history_dlg))],
                )
                open_dialog(history_dlg)

            inspector_panel.content = ft.Column([
                ft.Row([
                    ft.Column([
                        ft.Text("Case Review", size=ui(12.5), weight="bold", color=TEXT_DARK),
                        ft.Text(c.get("case_code", "—"), size=ui(11.5), color=ACCENT_BLUE, weight="bold"),
                    ], spacing=1),
                    ft.Container(
                        content=ft.Text(priority, size=ui(10.5), color="white", weight="bold"),
                        bgcolor=p_color, padding=ft.Padding.symmetric(horizontal=8, vertical=3), border_radius=5,
                    ),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Divider(color=CARD_BORDER, height=ui(10)),
                ft.Text("Resident Feedback", size=ui(10.5), weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Text(c.get("raw_text", ""), size=ui(12), color=TEXT_DARK),
                    bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), padding=10, border_radius=7,
                ),
                ft.Text("Classification Summary", size=ui(10.5), weight="bold", color=TEXT_MUTED),
                ft.Row([
                    ft.Text(f"Sector: {c.get('sector', 'General')}", size=ui(11.5), color=ACCENT_BLUE, weight="bold"),
                    ft.Text(f"Sentiment: {c.get('sentiment', 'Neutral')}", size=ui(11.5), color=ACCENT_RED if float(c.get('score', 0) or 0) < -0.5 else TEXT_DARK, weight="bold"),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Text(f"Confidence: {c.get('confidence', '—')} · Model: {c.get('model', 'Production classifier')}", size=ui(10.8), color=TEXT_MUTED),
                make_model_votes_ui(database.list_classifications_for_case(c.get("case_code", c.get("id")))),
                ft.Row([
                    ft.Container(content=ft.Text(tag, size=ui(10), color=TEXT_SECONDARY), bgcolor=SOFT_BLUE, padding=ft.Padding.symmetric(horizontal=5, vertical=2), border_radius=4)
                    for tag in tags_list[:4]
                ], spacing=4, wrap=True),
                ft.Text("Policy / Precedent", size=ui(10.5), weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Text(c.get("precedent", "No precedent attached."), size=ui(11), color=TEXT_DARK),
                    bgcolor=SURFACE_ALT, border=make_border(CARD_BORDER), padding=9, border_radius=7,
                ),
                make_ragas_metrics_ui(load_ragas_metrics(c.get("case_code")), dark=dark_mode),
                ft.Row([
                    ft.Button(content=ft.Text("Approve & Assign", size=ui(14.5)), bgcolor=ACCENT_BLUE, color="white", expand=True, on_click=handle_approve),
                    ft.OutlinedButton(content=ft.Text("Escalate", size=ui(14)), expand=True, on_click=handle_escalate_admin),
                ], spacing=6),
                ft.Row([
                    ft.OutlinedButton(content=ft.Text("Resolve", size=ui(14)), expand=True, on_click=handle_resolve),
                    ft.OutlinedButton(content=ft.Text("Override", size=ui(14)), expand=True, on_click=handle_override),
                ], spacing=6),
                ft.Row([
                    ft.TextButton(content=ft.Text("Add Note", size=ui(13.5)), on_click=open_note_dialog),
                    ft.TextButton(content=ft.Text("View History", size=ui(13.5)), on_click=open_history_dialog),
                    ft.TextButton(content=ft.Text("Evaluate", size=ui(13.5)), on_click=lambda e, code=c.get("case_code"): open_intervenor_rating_dialog(code)),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ], spacing=6, scroll=ft.ScrollMode.AUTO)
            page.update()

        render_case_inspector(selected_case)

        def select_case_for_review(case):
            admin_tab_state["selected_case_code"] = case.get("case_code")
            render_case_inspector(case)

        def rebuild_case_review_queue(cases=None):
            if cases is None:
                cases = _filter_active_cases(
                    _cases_for_statuses(fetch_all_complaints(), ACTIVE_STATUSES)
                )
            review_queue_count.value = f"Cases Awaiting Review ({len(cases)})"
            items = []
            for case in cases:
                items.append(
                    ft.Container(
                        padding=9,
                        bgcolor=SURFACE_ALT,
                        border=make_border(CARD_BORDER),
                        border_radius=7,
                        content=ft.Row([
                            ft.Column([
                                ft.Text(
                                    case.get("case_code", "—"),
                                    size=ui(11.5),
                                    weight="bold",
                                    color=ACCENT_BLUE,
                                ),
                                ft.Text(
                                    f"{_case_status(case)} · {case.get('sector') or 'Others / General'} · "
                                    f"{case.get('priority') or 'Medium'} priority",
                                    size=ui(10.5),
                                    color=TEXT_MUTED,
                                ),
                                ft.Text(
                                    str(case.get("raw_text") or ""),
                                    size=ui(11),
                                    color=TEXT_DARK,
                                    max_lines=2,
                                    overflow=ft.TextOverflow.ELLIPSIS,
                                ),
                            ], spacing=2, expand=True),
                            ft.OutlinedButton(
                                "Review",
                                on_click=lambda e, selected=case: select_case_for_review(selected),
                            ),
                        ], spacing=8),
                    )
                )
            review_queue_body.controls = items or [
                ft.Container(
                    alignment=ft.Alignment.CENTER,
                    padding=20,
                    content=ft.Text(
                        "No cases awaiting review.",
                        size=ui(12),
                        color=TEXT_MUTED,
                    ),
                )
            ]

        rebuild_case_review_queue(_filter_active_cases(active_cases))

        def render_active_queue(cases):
            shown = list(cases[:50])
            if not shown:
                return ft.Container(
                    alignment=ft.Alignment.CENTER, padding=30,
                    content=ft.Text("No active cases in the queue.", size=ui(12), color=TEXT_MUTED),
                )
            if phone_layout():
                cards = []
                for case in shown:
                    priority = case.get("priority", "Medium")
                    p_color = ACCENT_RED if priority == "Urgent" else (ACCENT_ORANGE if priority == "High" else ACCENT_BLUE)
                    cards.append(
                        ft.Container(
                            bgcolor=SURFACE_ALT,
                            border=make_border(CARD_BORDER),
                            border_radius=8,
                            padding=10,
                            on_click=lambda e, selected=case: go_admin_tab("case_review", selected),
                            content=ft.Column([
                                ft.Row([
                                    ft.Text(case["case_code"], size=ui(12), color=ACCENT_BLUE, weight="bold"),
                                    ft.Container(
                                        bgcolor=p_color,
                                        border_radius=6,
                                        padding=ft.Padding.symmetric(horizontal=8, vertical=3),
                                        content=ft.Text(priority, size=ui(10), color="white", weight="bold"),
                                    ),
                                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                                ft.Text(
                                    case.get("raw_text") or "",
                                    size=ui(11),
                                    color=TEXT_DARK,
                                    max_lines=2,
                                    overflow=ft.TextOverflow.ELLIPSIS,
                                ),
                                ft.Text(
                                    f"{case.get('sector', 'General')} · {case.get('sentiment', 'Neutral')}",
                                    size=ui(10),
                                    color=TEXT_MUTED,
                                ),
                            ], spacing=4),
                        )
                    )
                return ft.Column(cards, spacing=8, scroll=ft.ScrollMode.AUTO, expand=True)

            table_rows = []
            for case in shown:
                snippet = case["raw_text"][:34] + "..." if len(case["raw_text"]) > 34 else case["raw_text"]
                priority = case.get("priority", "Medium")
                p_color = ACCENT_RED if priority == "Urgent" else (ACCENT_ORANGE if priority == "High" else ACCENT_BLUE)
                table_rows.append(
                    ft.DataRow(
                        cells=[
                            ft.DataCell(ft.Text(case["case_code"], size=ui(12), color=ACCENT_BLUE, weight="bold")),
                            ft.DataCell(ft.Text(str(case.get("submitted_at") or "—")[:16].replace("T", " "), size=ui(10.8), color=TEXT_MUTED)),
                            ft.DataCell(ft.Text(snippet, size=ui(12), color=TEXT_DARK)),
                            ft.DataCell(ft.Text(case.get("sector", "General"), size=ui(11), color=TEXT_SECONDARY)),
                            ft.DataCell(ft.Text(case.get("sentiment", "Neutral"), size=ui(11), color=TEXT_DARK)),
                            ft.DataCell(
                                ft.Container(
                                    width=ui(84),
                                    height=ui(30),
                                    alignment=ft.Alignment.CENTER,
                                    content=ft.Text(priority, size=ui(10), color="white", weight="bold", text_align=ft.TextAlign.CENTER),
                                    bgcolor=p_color,
                                    border_radius=ui(6),
                                )
                            ),
                        ],
                        on_select_change=lambda e, selected=case: go_admin_tab("case_review", selected),
                    )
                )
            table = ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("CASE ID", size=ui(10.5), weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SUBMITTED", size=ui(10.5), weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("COMPLAINT", size=ui(10.5), weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SECTOR", size=ui(10.5), weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SENTIMENT", size=ui(10.5), weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("PRIORITY", size=ui(10.5), weight="bold", color=TEXT_MUTED)),
                ],
                rows=table_rows,
                show_checkbox_column=False,
                heading_row_height=42,
                data_row_min_height=48,
            )
            return ft.Row([table], scroll=ft.ScrollMode.AUTO)

        queue_body = ft.Container(
            content=render_active_queue(_filter_active_cases(active_cases)),
            expand=True,
        )

        def handle_case_sort(e):
            value = getattr(e.control, "value", None) or "Sector (A-Z)"
            admin_sort_state["value"] = value
            admin_queue_state["sort"] = value
            rebuild_active_queue()
            page.update()

        def handle_queue_search(e):
            admin_queue_state["search"] = getattr(e.control, "value", "") or ""
            rebuild_active_queue()
            page.update()

        def handle_sector_filter(e):
            admin_queue_state["sector"] = (
                getattr(e.control, "value", None) or "All Sectors"
            )
            rebuild_active_queue()
            page.update()

        queue_search = ft.TextField(
            label="Search active cases",
            hint_text="Case ID, complaint text, priority...",
            value=admin_queue_state.get("search", ""),
            prefix_icon=ft.Icons.SEARCH,
            on_change=handle_queue_search,
            dense=True,
            col={"xs": 12, "md": 4},
        )

        sector_filter = ft.Dropdown(
            label="Filter by sector",
            value=admin_queue_state.get("sector", "All Sectors"),
            options=[
                ft.dropdown.Option("All Sectors"),
                ft.dropdown.Option("Health & Sanitation"),
                ft.dropdown.Option("Public Safety"),
                ft.dropdown.Option("Public Infrastructure"),
                ft.dropdown.Option("Peace & Order"),
                ft.dropdown.Option("Others / General"),
            ],
            on_select=handle_sector_filter,
            dense=True,
            col={"xs": 12, "sm": 6, "md": 4},
        )

        sort_dropdown = ft.Dropdown(
            label="Sort active cases",
            value=admin_sort_state["value"],
            options=[
                ft.dropdown.Option("Sector (A-Z)"),
                ft.dropdown.Option("Sector (Z-A)"),
                ft.dropdown.Option("Newest to Oldest"),
                ft.dropdown.Option("Oldest to Newest"),
                ft.dropdown.Option("Priority: Urgent First"),
            ],
            on_select=handle_case_sort,
            dense=True,
            col={"xs": 12, "sm": 6, "md": 4},
        )

        queue_table = ft.Container(
            col={"xs": 12}, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=12, padding=20,
            content=ft.Column([
                ft.ResponsiveRow([
                    ft.Container(
                        col={"xs": 12, "md": 9},
                        content=ft.Column([
                            ft.Text("Active Case Queue", size=ui(16), weight="bold", color=TEXT_DARK),
                            ft.Text(
                                "Only Pending / Under Review cases appear here. "
                                "Use search, sector filtering, and sector-first sorting.",
                                size=ui(11),
                                color=TEXT_MUTED,
                            ),
                        ], spacing=1),
                    ),
                    ft.Button(
                        content=ft.Text("Export", size=ui(14.5)),
                        bgcolor=ACCENT_BLUE,
                        color="white",
                        on_click=lambda e: handle_export_csv(),
                        col={"xs": 12, "md": 3},
                    ),
                ], spacing=8, run_spacing=8),
                ft.Container(height=ui(4)),
                ft.ResponsiveRow(
                    [queue_search, sector_filter, sort_dropdown],
                    spacing=8,
                    run_spacing=8,
                ),
                ft.Divider(color=CARD_BORDER, height=ui(10)),
                queue_body,
            ], spacing=5),
        )

        def rebuild_active_queue():
            fresh_cases = _filter_active_cases(_cases_for_statuses(fetch_all_complaints(), ACTIVE_STATUSES))
            rebuild_case_review_queue(fresh_cases)
            queue_body.content = render_active_queue(fresh_cases)

        feedback_tab_body = ft.Container(expand=True)

        def rebuild_feedback_tab():
            entries, items = _build_feedback_log_items(limit=100)
            feedback_tab_body.content = ft.Column(
                [
                    ft.ResponsiveRow([
                        ft.Container(
                            col={"xs": 12, "sm": 8},
                            content=ft.Column([
                                ft.Text(
                                    "Resident Feedback Logs",
                                    size=ui(17),
                                    weight="bold",
                                    color=TEXT_DARK,
                                ),
                                ft.Text(
                                    "Shows actual submitted ratings/comments — not the complaint queue.",
                                    size=ui(11),
                                    color=TEXT_MUTED,
                                ),
                            ], spacing=1),
                        ),
                        ft.Container(
                            col={"xs": 12, "sm": 4},
                            alignment=ft.Alignment.CENTER_RIGHT,
                            content=ft.Button(
                        content=ft.Text("Refresh", size=ui(14.5)),
                                icon=ft.Icons.REFRESH,
                                on_click=lambda e: (
                                    rebuild_feedback_tab(),
                                    page.update(),
                                ),
                            ),
                        ),
                    ], spacing=8, run_spacing=8),
                    ft.Divider(color=CARD_BORDER, height=ui(10)),
                    ft.Text(
                        f"{len(entries)} feedback submission(s)",
                        size=ui(11.5),
                        color=TEXT_MUTED,
                    ),
                    ft.Column(
                        items,
                        spacing=7,
                        scroll=ft.ScrollMode.AUTO,
                        expand=True,
                    ),
                ],
                spacing=6,
                expand=True,
            )

        rebuild_feedback_tab()

        feedback_logs_panel = ft.Container(
            content=feedback_tab_body,
            expand=True,
        )

        live_signature = {"value": None}

        def _dismiss_new_complaint_popup(dlg):
            admin_notification_state["popup_open"] = False
            close_dialog(dlg)

        def _review_new_complaint(dlg, case):
            admin_notification_state["popup_open"] = False
            close_dialog(dlg)
            show_toast(f"Opened {case.get('case_code', 'new complaint')} for review.")
            go_admin_tab("case_review", case)

        def show_new_complaint_popup(new_cases):
            if not new_cases or admin_notification_state["popup_open"]:
                return

            ordered = sorted(
                new_cases,
                key=lambda case: int(case.get("id") or 0),
                reverse=True,
            )
            newest = ordered[0]
            admin_notification_state["popup_open"] = True
            admin_notification_state["unread"] += len(ordered)

            case_code = newest.get("case_code") or "New Case"
            sector = newest.get("sector") or "Others / General"
            priority = newest.get("priority") or "Medium"
            submitted = str(newest.get("submitted_at") or "").replace("T", " ")
            complaint_text = str(newest.get("raw_text") or "").strip()
            if len(complaint_text) > 180:
                complaint_text = complaint_text[:177] + "..."

            heading = (
                "New Resident Complaint"
                if len(ordered) == 1
                else f"{len(ordered)} New Resident Complaints"
            )

            popup = ft.AlertDialog(
                modal=False,
                title=ft.Row(
                    [
                        ico("notifications_active", size=ui(28), color=ACCENT_RED),
                        ft.Text(heading, size=ui(18), weight="bold", color=TEXT_DARK),
                    ],
                    spacing=8,
                ),
                content=ft.Container(
                    width=fit_width(430),
                    content=ft.Column(
                        [
                            ft.Text(
                                "A new complaint was submitted from the Resident Portal.",
                                size=ui(12),
                                color=TEXT_MUTED,
                            ),
                            ft.Container(
                                padding=12,
                                bgcolor=SURFACE_ALT,
                                border=make_border(CARD_BORDER),
                                border_radius=8,
                                content=ft.Column(
                                    [
                                        ft.Text(
                                            case_code,
                                            size=ui(16),
                                            weight="bold",
                                            color=ACCENT_BLUE,
                                        ),
                                        ft.Text(
                                            complaint_text or "No complaint text available.",
                                            size=ui(12),
                                            color=TEXT_DARK,
                                        ),
                                        ft.Text(
                                            f"Sector: {sector}  ·  Priority: {priority}",
                                            size=ui(11),
                                            color=TEXT_SECONDARY,
                                        ),
                                        ft.Text(
                                            f"Submitted: {submitted or 'Just now'}",
                                            size=ui(10.5),
                                            color=TEXT_MUTED,
                                        ),
                                    ],
                                    spacing=4,
                                ),
                            ),
                            (
                                ft.Text(
                                    f"+ {len(ordered) - 1} more new complaint(s) are now in the queue.",
                                    size=ui(11),
                                    color=ACCENT_ORANGE,
                                    weight="bold",
                                )
                                if len(ordered) > 1
                                else ft.Container()
                            ),
                        ],
                        spacing=8,
                        tight=True,
                    ),
                ),
                actions=[
                    ft.TextButton(
                        content=ft.Text("Dismiss", size=ui(13.5)),
                        on_click=lambda e: _dismiss_new_complaint_popup(popup),
                    ),
                    ft.Button(
                        content=ft.Text("Review Case", size=ui(14.5)),
                        bgcolor=ACCENT_BLUE,
                        color="white",
                        on_click=lambda e, case=newest: _review_new_complaint(
                            popup, case
                        ),
                    ),
                ],
            )
            open_dialog(popup)

        def check_for_new_resident_complaints(fresh_all):
            # If a notification dialog is already visible, leave newer cases
            # queued so they can trigger the next popup after it is dismissed.
            if admin_notification_state["popup_open"]:
                return

            last_seen = int(admin_notification_state["last_seen_id"] or 0)
            new_cases = [
                case
                for case in fresh_all
                if int(case.get("id") or 0) > last_seen
                and str(case.get("source") or "Resident_Portal") == "Resident_Portal"
                and not bool(case.get("is_demo"))
            ]

            if not new_cases:
                return

            admin_notification_state["last_seen_id"] = max(
                int(case.get("id") or 0) for case in new_cases
            )
            show_new_complaint_popup(new_cases)

        def refresh_workflow_counts():
            fresh_all = fetch_all_complaints()
            fresh_active = _cases_for_statuses(fresh_all, ACTIVE_STATUSES)
            fresh_assigned = _cases_for_statuses(fresh_all, ASSIGNED_STATUSES)
            fresh_escalated = _cases_for_statuses(fresh_all, ESCALATED_STATUSES)
            fresh_resolved = _cases_for_statuses(fresh_all, RESOLVED_STATUSES)
            counts = {
                "ACTIVE": len(fresh_active),
                "ASSIGNED": len(fresh_assigned),
                "ESCALATED": len(fresh_escalated),
                "RESOLVED": len(fresh_resolved),
            }
            for title, count in counts.items():
                ctl = workflow_count_controls.get(title)
                if ctl is not None:
                    ctl.value = str(count)
            return fresh_all, counts

        def refresh_live_admin_panels():
            fresh_all, counts = refresh_workflow_counts()
            check_for_new_resident_complaints(fresh_all)

            signature = (
                len(fresh_all),
                tuple((c.get("id"), c.get("status"), c.get("sector"), c.get("sentiment")) for c in fresh_all[:40]),
                tuple(counts.items()),
            )
            stamp = f"Live · {datetime.now().strftime('%I:%M:%S %p')}"
            live_refresh_text.value = stamp
            admin_clock.value = stamp
            if signature != live_signature["value"]:
                live_signature["value"] = signature
                sentiment_graph.content = build_sentiment_graph_content()
                rebuild_active_queue()
                if admin_tab_state.get("value") == "feedback_logs":
                    rebuild_feedback_tab()
            try:
                page.update()
            except Exception:
                pass

        def admin_page_container(content, *, padding=None):
            if padding is None:
                padding = 12 if phone_layout() else 22
            """Wrap every Admin tab inside one consistent full-width card."""
            return ft.Container(
                expand=True,
                bgcolor=CARD_BG,
                border=make_border(CARD_BORDER),
                border_radius=14,
                padding=padding,
                shadow=ft.BoxShadow(
                    blur_radius=8,
                    spread_radius=0,
                    color="#12000000",
                    offset=ft.Offset(0, 2),
                ),
                content=content,
            )

        recent_rows = []
        for case in list(all_cases)[:4]:
            stamp = str(case.get("submitted_at") or "").replace("T", " ")[:16]
            recent_rows.append(
                ft.Row([
                    ft.Column([
                        ft.Text(case.get("case_code") or "Case", size=ui(12), weight="bold", color=TEXT_DARK),
                        ft.Text(
                            f"{case.get('sector') or '—'} · {case.get('priority') or '—'} · {stamp}",
                            size=ui(10.5), color=TEXT_MUTED, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                    ], spacing=1, expand=True),
                    ft.Text(str(case.get("status") or "Pending"), size=ui(11), weight="bold", color=ACCENT_BLUE),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)
            )
        if not recent_rows:
            recent_rows.append(ft.Text("No recorded complaints yet.", size=ui(12), color=TEXT_MUTED))
        recent_activity = ft.Container(
            bgcolor=CARD_BG,
            border=make_border(CARD_BORDER),
            border_radius=12,
            padding=16,
            content=ft.Column([
                ft.Text("Recent Activity", size=ui(16), weight="bold", color=TEXT_DARK),
                ft.Text("Latest recorded complaints in this database.", size=ui(11), color=TEXT_MUTED),
                ft.Divider(color=CARD_BORDER, height=ui(10)),
                *recent_rows,
            ], spacing=8),
        )

        dashboard_statistics = ft.Column(
            [
                ft.ResponsiveRow([
                    ft.Container(
                        col={"xs": 12, "sm": 8},
                        content=ft.Column([
                            ft.Text(
                                "Dashboard",
                                size=ui(22),
                                weight="bold",
                                color=TEXT_DARK,
                            ),
                            ft.Text(
                                "Administrative statistics overview. Counts come from recorded complaints.",
                                size=ui(11),
                                color=TEXT_MUTED,
                            ),
                        ], spacing=1),
                    ),
                ], spacing=8, run_spacing=6),
                ft.Container(height=ui(4)),
                kpi_row,
                ft.Container(height=ui(8)),
                workflow_row,
                ft.Container(height=ui(8)),
                sector_breakdown,
                ft.Container(height=ui(8)),
                recent_activity,
                ft.Container(height=ui(8)),
                priority_heatmap,
            ],
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

        language_rows = database.get_language_breakdown()
        language_lines = [
            ft.Text(
                f"{row['language']}: {row['count']} ({row['pct']}%)",
                size=ui(12),
                color=TEXT_MUTED,
            )
            for row in language_rows
        ] or [ft.Text("Language-wise scores: Not evaluated (no stored language labels yet).", size=ui(12), color=TEXT_MUTED)]
        sentiment_tab_panel = ft.Column(
            [
                ft.Text(
                    "Sentiment Trend",
                    size=ui(18),
                    weight="bold",
                    color=TEXT_DARK,
                ),
                ft.Text(
                    "7-day resident sentiment movement and anomaly monitoring.",
                    size=ui(11),
                    color=TEXT_MUTED,
                ),
                ft.Container(height=ui(4)),
                sentiment_graph,
                ft.Container(
                    bgcolor=CARD_BG,
                    border=make_border(CARD_BORDER),
                    border_radius=12,
                    padding=16,
                    content=ft.Column([
                        ft.Text("Language mix (stored classifications)", size=ui(14), weight="bold", color=TEXT_DARK),
                        *language_lines,
                    ], spacing=4),
                ),
            ],
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

        case_review_panel = ft.Column(
            [
                ft.Text(
                    "Case Review",
                    size=ui(20),
                    weight="bold",
                    color=TEXT_DARK,
                ),
                ft.Text(
                    "All cases awaiting action are listed here. Resolved and approved/assigned cases are excluded.",
                    size=ui(12.5),
                    color=TEXT_MUTED,
                ),
                ft.Container(height=ui(4)),
                ft.Container(
                    padding=12,
                    bgcolor=CARD_BG,
                    border=make_border(CARD_BORDER),
                    border_radius=10,
                    content=ft.Column([
                        review_queue_count,
                        review_queue_body,
                    ], spacing=7),
                ),
                ft.Text("Selected Case Details", size=ui(14), weight="bold", color=TEXT_DARK),
                inspector_panel,
            ],
            spacing=6,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

        sector_report_cards = []
        for s in sector_breakdown_data:
            sector_report_cards.append(
                ft.Container(
                    bgcolor=CARD_BG,
                    border=make_border(CARD_BORDER),
                    border_radius=12,
                    padding=16,
                    content=ft.Row(
                        [
                            ft.Column(
                                [
                                    ft.Text(s["sector"], size=ui(16), weight="bold", color=TEXT_DARK),
                                    ft.Text(
                                        f"Precedent: {PRECEDENT_MAP.get(s['sector'], 'Naga City Citizen Charter')}",
                                        size=ui(12),
                                        color=TEXT_MUTED,
                                    ),
                                ],
                                spacing=4,
                                expand=True,
                            ),
                            ft.Text(
                                f"{s['count']} cases ({s['pct']}%)",
                                size=ui(16),
                                weight="bold",
                                color=ACCENT_BLUE,
                            ),
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )
            )
        sector_reports_panel = ft.Column(
            [
                ft.Text("Sector Reports", size=ui(20), weight="bold", color=TEXT_DARK),
                ft.Text(
                    "View the distribution of complaints by sector and the linked policy basis used by the portal.",
                    size=ui(12.5),
                    color=TEXT_MUTED,
                ),
                ft.Container(height=ui(6)),
                ft.Column(sector_report_cards, spacing=10, scroll=ft.ScrollMode.AUTO, expand=True),
            ],
            spacing=6,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

        precedent_cards = []
        for sec, law in PRECEDENT_MAP.items():
            precedent_cards.append(
                ft.Container(
                    bgcolor=CARD_BG,
                    border=make_border(CARD_BORDER),
                    border_radius=12,
                    padding=16,
                    content=ft.Column(
                        [
                            ft.Row([
                                ico("gavel", size=ui(18), color=ACCENT_BLUE),
                                ft.Text(sec, size=ui(16), weight="bold", color=TEXT_DARK),
                            ], spacing=8),
                            ft.Text(law, size=ui(13), color=ACCENT_BLUE),
                            ft.Text(
                                "Reference used for SLA guidance, mediation summons, inter-agency endorsements, and administrative actions.",
                                size=ui(12),
                                color=TEXT_MUTED,
                            ),
                        ],
                        spacing=5,
                    ),
                )
            )
        precedents_panel = ft.Column(
            [
                ft.Text("Precedents & Legal References", size=ui(20), weight="bold", color=TEXT_DARK),
                ft.Text(
                    "These are the governance references used when the system generates recommendations.",
                    size=ui(12.5),
                    color=TEXT_MUTED,
                ),
                ft.Container(height=ui(6)),
                ft.Column(precedent_cards, spacing=10, scroll=ft.ScrollMode.AUTO, expand=True),
            ],
            spacing=6,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

        eval_stats = database.get_evaluation_stats()
        rag_stats = database.get_rag_evaluation_stats()
        kappa_lines = _kappa_lines(eval_stats)
        pii_status = pii_engine_status()
        bench_rows = database.get_model_benchmark_summary()

        validation_panel = ft.Column(
            [
                ft.Text("Validation & Compliance", size=ui(20), weight="bold", color=TEXT_DARK),
                ft.Text(
                    "Live rubric, RAGAS, and privacy status. Summary values appear only when stored evidence exists.",
                    size=ui(12.5),
                    color=TEXT_MUTED,
                ),
                ft.Container(
                    bgcolor="#17352E" if dark_mode else "#ECFDF5",
                    border=ft.Border.all(1, "#2F6B58" if dark_mode else "#A7F3D0"),
                    border_radius=12,
                    padding=16,
                    content=ft.Column([
                        ft.Text("RECORDED HUMAN EVALUATION", size=ui(12), weight="bold", color="#8FD3B9" if dark_mode else "#065F46"),
                        ft.Text(
                            f"Rubric average: {eval_stats['overall_avg']:.2f} / 5.0 ({eval_stats['total']} ratings)"
                            if eval_stats.get("total") else "Rubric average: Not evaluated",
                            size=ui(14), weight="bold", color="#C9E7DB" if dark_mode else "#047857",
                        ),
                        ft.Text(kappa_lines[0], size=ui(12), color="#8FD3B9" if dark_mode else "#065F46"),
                        ft.Text(kappa_lines[1], size=ui(12), color="#8FD3B9" if dark_mode else "#065F46"),
                        ft.Text(
                            f"RAGAS: Faithfulness {rag_stats['faithfulness']:.0%}, Relevance {rag_stats['answer_relevance']:.0%}, Context {rag_stats['context_precision']:.0%} ({rag_stats['n']} stored rows)"
                            if rag_stats.get("n") else "RAGAS: Not evaluated",
                            size=ui(12), color="#8FD3B9" if dark_mode else "#065F46",
                        ),
                        ft.Text(
                            "Model metrics: " + "; ".join(
                                f"{row.get('model_name')} {row.get('task')} acc="
                                + (f"{row['accuracy']:.0%}" if row.get("accuracy") is not None else "n/a")
                                for row in bench_rows[:6]
                            ) if bench_rows else "Model metrics: Not evaluated",
                            size=ui(11), color="#8FD3B9" if dark_mode else "#065F46",
                        ),
                    ], spacing=4),
                ),
                ft.Container(
                    bgcolor=CARD_BG,
                    border=make_border(CARD_BORDER),
                    border_radius=12,
                    padding=16,
                    content=ft.Column([
                        ft.Text("DATA PRIVACY ACT OF 2012 (RA 10173)", size=ui(13), weight="bold", color=TEXT_DARK),
                        ft.Text("• Resident intake is anonymized before storage.", size=ui(12), color=TEXT_MUTED),
                        ft.Text(f"• Live PII engine: {pii_status['label']}.", size=ui(12), color=TEXT_MUTED),
                        ft.Divider(color=CARD_BORDER),
                        ft.Text("TRAINING CORPUS USED BY THIS SYSTEM", size=ui(13), weight="bold", color=TEXT_DARK),
                        *[ft.Text("• " + line, size=ui(12), color=TEXT_MUTED) for line in training_corpus_lines()],
                    ], spacing=5),
                ),
            ],
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

        staff = database.list_users() if is_current_super_admin() else []
        active_staff = [u for u in staff if u.get("is_active") and u.get("role") in ("admin", "officer", "evaluator")]
        super_admins = [u for u in staff if u.get("is_active") and u.get("is_super_admin")]
        super_admin_panel = ft.Column(
            [
                ft.Text("Super Admin", size=ui(20), weight="bold", color=TEXT_DARK),
                ft.Text(
                    "Manage staff access and review privileged administrative activity.",
                    size=ui(12.5),
                    color=TEXT_MUTED,
                ),
                ft.ResponsiveRow(
                    [
                        ft.Container(
                            col={"xs": 12, "sm": 6},
                            bgcolor=CARD_BG,
                            border=make_border(CARD_BORDER),
                            border_radius=12,
                            padding=16,
                            content=ft.Column([
                                ft.Text("Active Super Admins", size=ui(12), weight="bold", color=TEXT_MUTED),
                                ft.Text(str(len(super_admins)), size=ui(30), weight="bold", color=TEXT_DARK),
                            ], spacing=4),
                        ),
                        ft.Container(
                            col={"xs": 12, "sm": 6},
                            bgcolor=CARD_BG,
                            border=make_border(CARD_BORDER),
                            border_radius=12,
                            padding=16,
                            content=ft.Column([
                                ft.Text("Active Staff Accounts", size=ui(12), weight="bold", color=TEXT_MUTED),
                                ft.Text(str(len(active_staff)), size=ui(30), weight="bold", color=TEXT_DARK),
                            ], spacing=4),
                        ),
                    ],
                    spacing=12,
                    run_spacing=12,
                ),
                ft.Container(
                    bgcolor=CARD_BG,
                    border=make_border(CARD_BORDER),
                    border_radius=12,
                    padding=16,
                    content=ft.Column([
                        ft.Text("Only the Super Admin can manage staff accounts and audit privileged activity.", size=ui(12.5), color=TEXT_MUTED),
                        ft.Row([
                            ft.Button(content=ft.Text("Manage Staff", size=ui(14.5)), bgcolor=ACCENT_BLUE, color="white", on_click=lambda e: open_user_management_dialog()),
                            ft.OutlinedButton(content=ft.Text("Audit Log", size=ui(14)), on_click=lambda e: open_audit_log_dialog()),
                        ], spacing=10, wrap=True),
                    ], spacing=10),
                ),
            ] if is_current_super_admin() else [
                ft.Text("Super Admin", size=ui(20), weight="bold", color=TEXT_DARK),
                ft.Text("Super Admin access is required to view this section.", size=ui(12.5), color=TEXT_MUTED),
            ],
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

        conn = get_db()
        try:
            complaint_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
            user_count = conn.execute("SELECT COUNT(*) FROM users WHERE is_active=1").fetchone()[0]
            audit_count = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            conn.close()

        transformer_state = (
            f"Loaded ({ir.transformer_name})" if ir.transformer_multitask or ir.transformer_sector_model is not None
            else ("Loading in background" if LOAD_DEEP_TRANSFORMER else "Disabled")
        )
        edge_models = ", ".join([
            name for name, model in [
                ("Sector", ir.sector_model), ("Priority", ir.priority_model),
                ("Sentiment", ir.sentiment_model), ("Language", ir.language_model),
            ] if model is not None
        ]) or "Rule-based fallback active"

        settings_panel = ft.Column(
            [
                ft.Text("System Settings", size=ui(20), weight="bold", color=TEXT_DARK),
                ft.Text(
                    "Review system health, database status, and runtime model configuration.",
                    size=ui(12.5),
                    color=TEXT_MUTED,
                ),
                ft.ResponsiveRow([
                    ft.Container(
                        col={"xs": 12, "sm": 6},
                        bgcolor=CARD_BG,
                        border=make_border(CARD_BORDER),
                        border_radius=12,
                        padding=16,
                        content=ft.Column([
                            ft.Text("Database", size=ui(12.5), weight="bold", color=TEXT_MUTED),
                            ft.Text(f"SQLite · {complaint_count} complaints", size=ui(16), weight="bold", color=TEXT_DARK),
                            ft.Text(f"Integrity: {integrity}", size=ui(12), color=TEXT_MUTED),
                        ], spacing=4),
                    ),
                    ft.Container(
                        col={"xs": 12, "sm": 6},
                        bgcolor=CARD_BG,
                        border=make_border(CARD_BORDER),
                        border_radius=12,
                        padding=16,
                        content=ft.Column([
                            ft.Text("Staff & Audit", size=ui(12.5), weight="bold", color=TEXT_MUTED),
                            ft.Text(f"{user_count} active staff users", size=ui(16), weight="bold", color=TEXT_DARK),
                            ft.Text(f"{audit_count} audit records", size=ui(12), color=TEXT_MUTED),
                        ], spacing=4),
                    ),
                ], spacing=12, run_spacing=12),
                ft.Container(
                    bgcolor=CARD_BG,
                    border=make_border(CARD_BORDER),
                    border_radius=12,
                    padding=16,
                    content=ft.Column([
                        ft.Text("AI & RAG Runtime", size=ui(13), weight="bold", color=TEXT_DARK),
                        ft.Text(f"Production classifiers: {edge_models}", size=ui(12), color=TEXT_MUTED),
                        ft.Text(f"Deep transformer runtime: {transformer_state}", size=ui(12), color=TEXT_MUTED),
                        ft.Text(
                            "RAG service: LlamaIndex + local Llama 3"
                            if query_engine is not None
                            else "RAG service: Chroma/BGE-M3 retrieval + template SOP (Llama 3 not connected)",
                            size=ui(12), color=TEXT_MUTED,
                        ),
                        ft.Text(f"Signed in as: {current_admin_name()}", size=ui(12.5), color=ACCENT_BLUE, weight="bold"),
                    ], spacing=5),
                ),
            ],
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

        admin_tab_content = {
            "dashboard": admin_page_container(dashboard_statistics),
            "case_queue": admin_page_container(
                ft.Column(
                    [queue_table],
                    scroll=ft.ScrollMode.AUTO,
                    expand=True,
                )
            ),
            "case_review": admin_page_container(case_review_panel),
            "sentiment": admin_page_container(sentiment_tab_panel),
            "feedback_logs": admin_page_container(feedback_logs_panel),
            "sector_reports": admin_page_container(sector_reports_panel),
            "precedents": admin_page_container(precedents_panel),
            "validation": admin_page_container(validation_panel),
            "super_admin": admin_page_container(super_admin_panel),
            "settings": admin_page_container(settings_panel),
        }.get(active_admin_tab, admin_page_container(dashboard_statistics))

        main_admin_content = ft.Container(
            expand=True,
            bgcolor=PAGE_BG,
            padding=ft.Padding.only(
                left=12 if phone_layout() else 22,
                right=12 if phone_layout() else 22,
                top=12 if phone_layout() else 18,
                bottom=12 if phone_layout() else 22,
            ),
            animate=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
            content=admin_tab_content,
        )

        refresh_generation = admin_refresh_generation["value"]

        async def _live_admin_refresh_loop():
            # Poll SQLite every two seconds; controls redraw only when data changes while this Admin page remains active.
            while current_view.get("name") == "admin" and admin_refresh_generation["value"] == refresh_generation:
                await asyncio.sleep(2)
                if current_view.get("name") != "admin" or admin_refresh_generation["value"] != refresh_generation:
                    break
                refresh_live_admin_panels()

        try:
            run_task = getattr(page, "run_task", None)
            if callable(run_task):
                run_task(_live_admin_refresh_loop)
        except Exception as exc:
            print(f"[LIVE REFRESH WARNING] {exc}", flush=True)

        if phone_layout():
            return ft.Column([
                admin_top_header,
                ft.Container(
                    bgcolor=HEADER_BG,
                    padding=ft.Padding.symmetric(horizontal=8, vertical=6),
                    content=ft.Row(admin_nav_controls, spacing=6, scroll=ft.ScrollMode.AUTO),
                ),
                main_admin_content,
            ], expand=True, spacing=0)

        admin_sidebar = ft.Container(
            width=ui(248),
            bgcolor=HEADER_BG,
            border=ft.Border.only(right=ft.BorderSide(1, CARD_BORDER)),
            padding=ft.Padding.only(left=12, right=12, top=16, bottom=12),
            content=ft.Column([
                ft.Row([
                    ft.Container(
                        width=ui(40), height=ui(40), border_radius=12, bgcolor=ACCENT_BLUE,
                        alignment=ft.Alignment.CENTER,
                        content=ico("account_balance", size=ui(20), color="white"),
                    ),
                    ft.Column([
                        ft.Text("Barangay Decision Support System", size=ui(12.5), weight="bold", color=TEXT_DARK, max_lines=2),
                        ft.Text("Barangay Administrative Decision Support Portal", size=ui(9.5), color=TEXT_MUTED, max_lines=2),
                    ], spacing=1, expand=True),
                ], spacing=10),
                ft.Container(height=14),
                *admin_nav_controls,
                ft.Container(expand=True),
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=8, vertical=8),
                    border=ft.Border.only(top=ft.BorderSide(1, CARD_BORDER)),
                    content=ft.Row([
                        _profile_avatar("admin", radius=ui(16), accent=ACCENT_BLUE, bg=SOFT_BLUE),
                        ft.Column([
                            ft.Text(current_admin_name(), size=ui(12), weight="bold", color=TEXT_DARK, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                            ft.Text(current_admin_role_label(), size=ui(10), color=TEXT_MUTED, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                        ], spacing=0, expand=True),
                    ], spacing=8),
                    on_click=lambda e: open_profile_dialog("admin"),
                ),
            ], spacing=4, scroll=ft.ScrollMode.AUTO),
        )
        admin_content_bar = ft.Container(
            padding=ft.Padding.symmetric(horizontal=8, vertical=6),
            content=ft.Row([
                ft.Container(expand=True),
                ft.IconButton(
                    icon=ft.Icons.LIGHT_MODE_OUTLINED if dark_mode else ft.Icons.DARK_MODE_OUTLINED,
                    icon_color=TEXT_SECONDARY,
                    icon_size=ui(20),
                    tooltip="Switch to light mode" if dark_mode else "Switch to dark mode",
                    on_click=lambda e: toggle_portal_theme("admin"),
                ),
            ], vertical_alignment=ft.CrossAxisAlignment.CENTER),
        )
        return ft.Row([
            admin_sidebar,
            ft.Column([admin_content_bar, main_admin_content], expand=True, spacing=0),
        ], expand=True, spacing=0)

    def sign_out_resident():
        was_guest = resident_access.get("mode") == "guest" and not resident_user.get("user")
        resident_user["user"] = None
        resident_access["mode"] = None
        resident_session_credentials.clear()
        current_session_case.update({
            "code": None, "sector": "—", "sentiment": "—", "language": "—",
            "confidence": "—", "status": "Ready", "precedent": None, "tracking_pin": None,
        })
        gateway_mode["value"] = "resident"
        show_toast("Guest session ended." if was_guest else "Signed out of resident account.")
        set_active_view("gateway")

    def build_gateway_view():
        dark = bool(ui_preferences.get("resident_dark") or ui_preferences.get("admin_dark"))
        page.theme_mode = ft.ThemeMode.DARK if dark else ft.ThemeMode.LIGHT

        if dark:
            BG = "#0E141C"
            CARD = "#17202B"
            BORDER = "#2A3544"
            NAVY = "#3D7AEE"
            TITLE = "#F4F7FB"
            TEXT = "#F4F7FB"
            MUTED = "#8B97A8"
            FIELD_BG = "#121A24"
            TAB_IDLE = "#243044"
        else:
            BG = "#F3F0E8"
            CARD = "#FFFCF7"
            BORDER = "#E4DDD2"
            NAVY = "#17304E"
            TITLE = "#1C2430"
            TEXT = "#1C2430"
            MUTED = "#8A8175"
            FIELD_BG = "#F7F4EE"
            TAB_IDLE = "#EFEAE2"
        page.bgcolor = BG

        def toggle_gateway_theme(e=None):
            ui_preferences["resident_dark"] = not dark
            ui_preferences["admin_dark"] = not dark
            save_ui_preferences()
            set_active_view("gateway")

        auth_mode = gateway_mode
        narrow = phone_layout()
        card_pad = 16 if narrow else 28
        outer_pad = 12 if narrow else 24
        card_w = fit_width(520, outer_pad * 2 + 8)
        inner_w = max(220, card_w - card_pad * 2)

        def gate_field(label, **kwargs):
            return ft.TextField(
                label=label,
                width=inner_w,
                text_size=ui(14),
                filled=True,
                bgcolor=FIELD_BG,
                color=TEXT,
                cursor_color=NAVY,
                border_color=BORDER,
                focused_border_color=NAVY,
                border_radius=12,
                border=ft.OutlineInputBorder(border_radius=12, side=ft.BorderSide(1, BORDER)),
                label_style=ft.TextStyle(color=MUTED, size=ui(12)),
                **kwargs,
            )

        def gate_button(label, on_click, icon=None):
            return ft.Button(
                content=ft.Text(label, size=ui(14.5), weight="bold", color="white"),
                icon=icon,
                bgcolor=NAVY,
                color="white",
                height=ui(48),
                width=inner_w,
                style=ft.ButtonStyle(
                    bgcolor=NAVY,
                    color="white",
                    shape=ft.RoundedRectangleBorder(radius=12),
                ),
                on_click=on_click,
            )

        body_holder = ft.Container(width=inner_w)
        tabs_holder = ft.Container(width=inner_w)

        def tab_button(label, mode):
            active = (
                auth_mode["value"] == mode
                or (mode == "resident" and auth_mode["value"] == "register")
            )
            return ft.Container(
                expand=True,
                height=ui(40),
                alignment=ft.Alignment.CENTER,
                bgcolor=NAVY if active else "transparent",
                border_radius=10,
                content=ft.Text(label, size=ui(12.5), weight="bold" if active else "w500", color="white" if active else MUTED),
                on_click=lambda e: switch_tab(mode),
            )

        def switch_tab(mode):
            auth_mode["value"] = mode
            tabs_holder.content = build_tabs()
            body_holder.content = build_auth_body()
            page.update()

        def build_tabs():
            return ft.Container(
                width=inner_w,
                bgcolor=TAB_IDLE,
                border_radius=14,
                padding=4,
                content=ft.Row([
                    tab_button("Resident Access", "resident"),
                    tab_button("Official Login", "official"),
                ], spacing=4),
            )

        def link_guest_session_cases_to_account(user_id):
            if not user_id:
                return
            linked = 0
            for code, pin in list(resident_session_credentials.items()):
                try:
                    if database.link_case_to_resident(code, pin, user_id):
                        linked += 1
                except Exception as exc:
                    print(f"[RESIDENT LINK WARNING] {code}: {exc}", flush=True)
            if linked:
                show_toast(f"{linked} guest case(s) added to your account history.")

        def continue_as_guest(e=None):
            resident_user["user"] = None
            resident_access["mode"] = "guest"
            resident_session_credentials.clear()
            current_session_case.update({
                "code": None, "sector": "—", "sentiment": "—", "language": "—",
                "confidence": "—", "status": "Ready", "precedent": None, "tracking_pin": None,
            })
            set_active_view("resident")

        def sign_in_resident(e, email_field, password_field, error_text):
            authenticate_resident = getattr(database, "authenticate_resident", None)
            if not callable(authenticate_resident):
                error_text.value = "Resident account backend is not installed. Replace database.py with the account-enabled version, then restart the app."
                page.update()
                return
            user = authenticate_resident(email_field.value or "", password_field.value or "")
            if not user:
                error_text.value = "Email or password is incorrect."
                page.update()
                return
            resident_user["user"] = user
            resident_access["mode"] = "account"
            link_guest_session_cases_to_account(user.get("id"))
            ui_preferences["resident_name"] = user.get("display_name") or "Resident"
            save_ui_preferences()
            set_active_view("resident")

        def register_resident(e, name_field, email_field, password_field, confirm_field, error_text):
            if (password_field.value or "") != (confirm_field.value or ""):
                error_text.value = "Passwords do not match."
                page.update()
                return
            register_account = getattr(database, "register_resident", None)
            if not callable(register_account):
                error_text.value = "Resident account backend is not installed. Replace database.py with the account-enabled version, run the migration, then restart the app."
                page.update()
                return
            try:
                user = register_account(
                    email_field.value or "",
                    password_field.value or "",
                    display_name=name_field.value or "",
                )
            except Exception as exc:
                error_text.value = str(exc)
                page.update()
                return
            resident_user["user"] = user
            resident_access["mode"] = "account"
            link_guest_session_cases_to_account(user.get("id"))
            ui_preferences["resident_name"] = user.get("display_name") or "Resident"
            save_ui_preferences()
            show_toast("Resident account created.")
            set_active_view("resident")

        def sign_in_official(e, username_field, password_field, error_text):
            user = database.authenticate_user(username_field.value or "", password_field.value or "")
            if not user:
                error_text.value = "Invalid staff username or password."
                page.update()
                return
            session_user["user"] = user
            set_active_view("admin")

        def common_header(title, subtitle):
            return ft.Column([
                ft.Container(
                    width=ui(62), height=ui(62), bgcolor=TAB_IDLE, border_radius=31,
                    alignment=ft.Alignment.CENTER,
                    content=ft.Container(
                        width=ui(44), height=ui(44), bgcolor=NAVY, border_radius=22,
                        alignment=ft.Alignment.CENTER,
                        content=ico("account_balance", size=ui(22), color="white"),
                    ),
                ),
                ft.Text(
                    "Barangay Decision Support System",
                    size=ui(16 if narrow else 21),
                    weight="bold",
                    color=TITLE,
                    text_align=ft.TextAlign.CENTER,
                    width=inner_w,
                ),
                ft.Text(
                    "Resident feedback, case tracking, and official review",
                    size=ui(11),
                    color=MUTED,
                    text_align=ft.TextAlign.CENTER,
                    width=inner_w,
                ),
                ft.Container(height=ui(6)),
                ft.Text(title, size=ui(16 if narrow else 18), weight="bold", color=TEXT, text_align=ft.TextAlign.CENTER, width=inner_w),
                ft.Text(subtitle, size=ui(12), color=MUTED, text_align=ft.TextAlign.CENTER, width=inner_w),
            ], spacing=3, horizontal_alignment=ft.CrossAxisAlignment.CENTER)

        def build_auth_body():
            mode = auth_mode["value"]
            error_text = ft.Text("", size=ui(11.5), color="#B45353", text_align=ft.TextAlign.CENTER)

            if mode == "resident":
                email = gate_field(
                    "Email",
                    hint_text="resident@example.com",
                    on_submit=lambda e: sign_in_resident(e, email, password, error_text),
                )
                password = gate_field(
                    "Password",
                    password=True,
                    can_reveal_password=True,
                    on_submit=lambda e: sign_in_resident(e, email, password, error_text),
                )
                return ft.Column([
                    common_header(
                        "Welcome to Barangay DSS",
                        "Report and track barangay concerns. Creating an account is optional.",
                    ),
                    ft.Container(height=ui(8)),
                    gate_button("Continue as Guest", continue_as_guest, icon=ft.Icons.ARROW_FORWARD_ROUNDED),
                    ft.Text(
                        "No registration required. You will receive a Case ID and private tracking PIN.",
                        size=ui(10.5), color=MUTED, text_align=ft.TextAlign.CENTER, width=inner_w,
                    ),
                    ft.Row([
                        ft.Divider(expand=True, color=BORDER),
                        ft.Text("or use your resident account", size=ui(10.5), color=MUTED),
                        ft.Divider(expand=True, color=BORDER),
                    ], spacing=8),
                    email, password,
                    gate_button("Sign In", lambda e: sign_in_resident(e, email, password, error_text)),
                    error_text,
                    ft.TextButton(
                        content=ft.Text("Create an account for complaint history", size=ui(13), color=NAVY, weight="w600"),
                        on_click=lambda e: switch_tab("register"),
                    ),
                ], spacing=ui(8), horizontal_alignment=ft.CrossAxisAlignment.CENTER)

            if mode == "official":
                username = gate_field(
                    "Staff username",
                    on_submit=lambda e: sign_in_official(e, username, password, error_text),
                )
                password = gate_field(
                    "Password",
                    password=True,
                    can_reveal_password=True,
                    on_submit=lambda e: sign_in_official(e, username, password, error_text),
                )
                return ft.Column([
                    common_header("Official access", "Authorized barangay officials and staff only."),
                    ft.Container(height=ui(8)),
                    username, password,
                    gate_button("Sign In as Official", lambda e: sign_in_official(e, username, password, error_text)),
                    error_text,
                ], spacing=ui(10), horizontal_alignment=ft.CrossAxisAlignment.CENTER)

            name = gate_field("Full name")
            email = gate_field("Email", hint_text="resident@example.com")
            password = gate_field("Password", password=True, can_reveal_password=True)
            confirm = gate_field(
                "Confirm password",
                password=True,
                can_reveal_password=True,
                on_submit=lambda e: register_resident(e, name, email, password, confirm, error_text),
            )
            return ft.Column([
                common_header("Create resident account", "Optional: create an account to keep your complaint history available whenever you sign in."),
                ft.Container(height=ui(6)), name, email, password, confirm,
                gate_button("Create Account", lambda e: register_resident(e, name, email, password, confirm, error_text)),
                error_text,
                ft.TextButton(
                    content=ft.Text("Back to Resident Access", size=ui(13), color=NAVY, weight="w600"),
                    on_click=lambda e: switch_tab("resident"),
                ),
            ], spacing=ui(9), horizontal_alignment=ft.CrossAxisAlignment.CENTER)

        tabs_holder.content = build_tabs()
        body_holder.content = build_auth_body()

        auth_card = ft.Container(
            width=card_w,
            bgcolor=CARD,
            border=ft.Border.all(1, BORDER),
            border_radius=18,
            padding=card_pad,
            shadow=ft.BoxShadow(
                blur_radius=28,
                spread_radius=0,
                color="#22000000" if not dark else "#66000000",
                offset=ft.Offset(0, 10),
            ),
            content=ft.Column(
                [
                    ft.Row([
                        ft.Container(expand=True),
                        ft.IconButton(
                            icon=ft.Icons.LIGHT_MODE_OUTLINED if dark else ft.Icons.DARK_MODE_OUTLINED,
                            icon_color=NAVY,
                            tooltip="Switch to light mode" if dark else "Switch to dark mode",
                            on_click=toggle_gateway_theme,
                        ),
                    ]),
                    tabs_holder,
                    ft.Container(height=ui(10)),
                    ft.Container(content=body_holder),
                    ft.Container(height=ui(12)),
                    ft.Divider(color=BORDER, height=ui(12)),
                    ft.Container(
                        padding=ft.Padding.only(top=4, bottom=2),
                        content=ft.Text(
                            "RA 10173 · Private case access",
                            size=ui(9.5),
                            color=MUTED,
                            text_align=ft.TextAlign.CENTER,
                        ),
                    ),
                ],
                spacing=0,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        )

        if narrow:
            gateway_body = ft.Column(
                [ft.Container(height=8), auth_card, ft.Container(height=20)],
                scroll=ft.ScrollMode.AUTO,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                expand=True,
            )
        else:
            gateway_body = auth_card

        return ft.Container(
            expand=True,
            bgcolor=BG,
            padding=outer_pad,
            alignment=ft.Alignment.CENTER,
            content=gateway_body,
        )

    def set_active_view(view_name):
        sync_viewport(getattr(page, "width", None), getattr(page, "height", None))
        current_view["name"] = view_name
        admin_refresh_generation["value"] += 1
        if view_name == "admin" and not session_user.get("user"):
            gateway_mode["value"] = "official"
            content_area.content = build_gateway_view()
            page.update()
            return
        if view_name == "resident" and not resident_user.get("user") and resident_access.get("mode") != "guest":
            content_area.content = build_gateway_view()
            page.update()
            return
        if view_name == "admin":
            content_area.content = build_admin_dashboard()
        elif view_name == "resident":
            content_area.content = build_resident_portal()
        else:
            content_area.content = build_gateway_view()
        page.update()

    page.add(content_area)
    layout_state = {"bucket": None}

    def on_page_resize(e):
        sync_viewport(getattr(page, "width", None), getattr(page, "height", None))
        bucket = layout_bucket()
        if bucket == layout_state["bucket"]:
            return
        layout_state["bucket"] = bucket
        set_active_view(current_view["name"])

    page.on_resized = on_page_resize
    init_view = os.environ.get("BRGY_INITIAL_VIEW", "gateway").lower()
    if len(sys.argv) > 1 and sys.argv[1].lower() in ("resident", "admin", "gateway"):
        init_view = sys.argv[1].lower()
    if os.environ.get("BRGY_FORCE_GUEST") == "1":
        resident_user["user"] = None
        resident_access["mode"] = "guest"
        if init_view == "gateway":
            init_view = "resident"

    set_active_view(init_view)


def choose_dashboard_port(preferred_port=8550):
    """Return (host, port) for the Flet server, or None if no port is free."""
    import socket

    env_port = os.environ.get("PORT") or os.environ.get("FLET_SERVER_PORT")
    try:
        requested_port = int(env_port) if env_port else int(preferred_port)
    except (TypeError, ValueError):
        requested_port = int(preferred_port)

    is_cloud = bool(
        os.environ.get("PORT")
        or os.environ.get("RENDER")
        or os.environ.get("RAILWAY_ENVIRONMENT")
        or os.environ.get("FLY_APP_NAME")
    )

    if is_cloud:
        host = os.environ.get("HOST") or os.environ.get("FLET_SERVER_IP") or "0.0.0.0"
        return host, requested_port

    host = os.environ.get("HOST") or os.environ.get("FLET_SERVER_IP") or "127.0.0.1"
    candidate_ports = [
        requested_port,
        requested_port + 1,
        requested_port + 2,
        requested_port + 3,
        requested_port + 4,
        8560,
        8565,
    ]

    chosen_port = None
    for candidate in candidate_ports:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # Windows SO_REUSEADDR can make a busy port look free during the
            # probe even though Uvicorn cannot bind it afterwards. On Linux it
            # only skips TIME_WAIT, so a restart can reclaim the preferred port.
            if sys.platform != "win32":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, candidate))
            chosen_port = candidate
            break
        except OSError:
            continue
        finally:
            probe.close()

    if chosen_port is None:
        print(
            "\n[PORT ERROR] Could not find a free local port.\n"
            "Close old Barangay Decision Support System/Python terminals and try again.\n",
            flush=True,
        )
        return None

    if chosen_port != requested_port:
        print(
            f"\n[PORT NOTICE] Port {requested_port} is already in use. "
            f"Using port {chosen_port} instead.",
            flush=True,
        )
    return host, chosen_port


def launch_flet_dashboard(target_main, app_title="Barangay Decision Support System", preferred_port=8550):
    """Run Barangay Decision Support System locally and avoid crashing when the preferred port is busy."""
    chosen = choose_dashboard_port(preferred_port)
    if chosen is None:
        return
    host, chosen_port = chosen

    local_display_host = "127.0.0.1" if host == "0.0.0.0" else host
    print(
        f"\n[FLET] {app_title}\n"
        f"[FLET] Open: http://{local_display_host}:{chosen_port}\n",
        flush=True,
    )

    ft.run(
        target_main,
        view=ft.AppView.WEB_BROWSER,
        port=chosen_port,
        host=host,
    )


if __name__ == "__main__":
    launch_flet_dashboard(
        main,
        app_title="Barangay Decision Support System - Responsive Web Prototype",
        preferred_port=8550,
    )
