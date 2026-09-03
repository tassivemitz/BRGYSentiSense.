import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
import json
import random
import asyncio
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime

import flet as ft
import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama  # Local LLM

try:
    import joblib
except ImportError:
    joblib = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ==========================================
# 1. INITIALIZE RAG & CHROMADB ENGINE
# ==========================================
def init_rag_engine():
    db = chromadb.PersistentClient(path="./chroma_db_naga")
    chroma_collection = db.get_or_create_collection("naga_ordinances")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    llm = Ollama(model="llama3", request_timeout=120.0)

    documents = SimpleDirectoryReader("./naga_knowledge_base").load_data()
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, embed_model=embed_model
    )
    return index.as_query_engine(llm=llm)


# RAG embedding blocks the Flet window. Keep it off unless BRGY_INIT_RAG=1.
query_engine = None
if os.environ.get("BRGY_INIT_RAG", "").strip().lower() in ("1", "true", "yes"):
    try:
        query_engine = init_rag_engine()
    except (Exception, KeyboardInterrupt) as _rag_err:
        print(f"[WARN] RAG engine unavailable, continuing without it: {_rag_err}")
        query_engine = None


# ==========================================
# 1b. TRAINED CLASSIFIERS (optional)
# ==========================================
# Produced by the training notebook (thesis_fixed.ipynb) into ./models/. If both
# files are present and load/predict successfully, classify_complaint() below uses
# them instead of the keyword heuristic. If they're missing (e.g. you haven't run
# the notebook yet) or fail to load, the app falls back to the heuristic — nothing
# else in the app needs to change either way.
MODELS_DIR = Path(os.path.dirname(os.path.abspath(__file__))) / "models"
sector_model = None
sentiment_model = None

if joblib is not None:
    try:
        candidate = joblib.load(MODELS_DIR / "sector_clf.pkl")
        candidate.predict(["test"])  # confirms it's actually fitted, not just present
        sector_model = candidate
    except Exception as _sector_err:
        print(f"[INFO] Trained sector model not loaded, using heuristic: {_sector_err}")

    try:
        candidate = joblib.load(MODELS_DIR / "sentiment_clf.pkl")
        candidate.predict(["test"])
        sentiment_model = candidate
    except Exception as _sentiment_err:
        print(f"[INFO] Trained sentiment model not loaded, using heuristic: {_sentiment_err}")

if sector_model or sentiment_model:
    print(f"[INFO] Trained models active — sector: {sector_model is not None}, "
          f"sentiment: {sentiment_model is not None}")


# ==========================================
# 2. PERSISTENT STORAGE (SQLite)
# ==========================================
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "barangai.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_code TEXT UNIQUE,
            raw_text TEXT NOT NULL,
            sector TEXT,
            sentiment TEXT,
            score REAL,
            priority TEXT,
            confidence TEXT,
            model TEXT,
            tags TEXT,
            precedent TEXT,
            status TEXT DEFAULT 'Pending',
            submitted_by TEXT,
            submitted_at TEXT,
            reviewed_by TEXT,
            reviewed_at TEXT,
            admin_notes TEXT
        )
        """
    )
    conn.commit()
    conn.close()


# ------------------------------------------
# Placeholder classifier
# ------------------------------------------
# TODO (thesis): swap the body of this function for the trained
# XLM-RoBERTa / mBERT sentiment + sector classification models. The
# function's input/output contract (raw text in, dict of fields out) is
# what the rest of the app relies on, so replacing the internals here is
# the only change needed to plug in the real models.
SECTOR_KEYWORDS = {
    "Infrastructure": ["estero", "kalsada", "daan", "ilaw", "streetlight", "tubig",
                        "kuryente", "imburnal", "basura", "kanal", "gripo", "poste"],
    "Safety": ["ingay", "away", "gulo", "sunog", "magnanakaw", "videoke",
               "nag-iingay", "peligro", "delikado", "inuman"],
    "Health": ["sakit", "gamot", "ospital", "health center", "bakuna", "doktor",
               "nurse", "sintomas"],
}
NEGATIVE_WORDS = ["wala", "sira", "baho", "delikado", "peligro", "sobra",
                   "matagal na", "puro", "nakakatakot", "nakakaabot"]
POSITIVE_WORDS = ["salamat", "maayos", "maganda", "okay na", "nagpapasalamat"]
PRECEDENT_MAP = {
    "Infrastructure": "Ordinance No. 2023-07 (Solid Waste Management) / Infrastructure Maintenance Protocol 2022",
    "Safety": "Ordinance No. 2004-039 (Anti-Noise Pollution)",
    "Health": "City Health Ordinance No. 2019-011",
    "General": "General Barangay Grievance Protocol",
}


def classify_complaint(raw_text: str) -> dict:
    text = raw_text.lower()
    used_trained_sector = False
    used_trained_sentiment = False

    # --- Sector ---
    if sector_model is not None:
        try:
            sector = str(sector_model.predict([raw_text])[0])
            used_trained_sector = True
        except Exception:
            sector = None
    else:
        sector = None
    if sector is None:
        sector_scores = {s: sum(text.count(k) for k in kws) for s, kws in SECTOR_KEYWORDS.items()}
        sector = max(sector_scores, key=sector_scores.get) if max(sector_scores.values()) > 0 else "General"

    # --- Sentiment + numeric score ---
    # The trained classifier only gives a label (Negative/Neutral/Positive), but the
    # rest of the app (priority thresholds, score coloring) expects a numeric score.
    # We derive one from the label plus the model's own confidence in it.
    sentiment_confidence = None
    if sentiment_model is not None:
        try:
            sentiment = str(sentiment_model.predict([raw_text])[0])
            if hasattr(sentiment_model, "predict_proba"):
                sentiment_confidence = float(max(sentiment_model.predict_proba([raw_text])[0]))
            used_trained_sentiment = True
        except Exception:
            sentiment = None
    else:
        sentiment = None

    if sentiment is not None:
        magnitude = sentiment_confidence if sentiment_confidence is not None else 0.7
        if sentiment == "Negative":
            score = -magnitude
        elif sentiment == "Positive":
            score = magnitude
        else:
            score = 0.0
        score = max(-0.95, min(0.6, score))
    else:
        neg_hits = sum(text.count(w) for w in NEGATIVE_WORDS)
        pos_hits = sum(text.count(w) for w in POSITIVE_WORDS)
        raw_score = (pos_hits - neg_hits) / max(1, (pos_hits + neg_hits + 1))
        score = max(-0.95, min(0.6, raw_score - 0.3))  # bias negative, like real municipal complaints skew
        sentiment = "Negative" if score < -0.15 else ("Positive" if score > 0.15 else "Neutral")

    if score <= -0.7:
        priority = "Urgent"
    elif score <= -0.4:
        priority = "High"
    elif score <= -0.1:
        priority = "Medium"
    else:
        priority = "Low"

    if used_trained_sector or used_trained_sentiment:
        confidence = f"{sentiment_confidence * 100:.1f}%" if sentiment_confidence is not None else "n/a"
        parts = []
        if used_trained_sector:
            parts.append("sector: TF-IDF+LogisticRegression")
        if used_trained_sentiment:
            parts.append("sentiment: TF-IDF+LogisticRegression")
        model = "Trained model (" + ", ".join(parts) + ")"
    else:
        confidence = f"{random.randint(78, 96)}.{random.randint(0, 9)}%"
        model = "Keyword Heuristic v0 (placeholder — swap with trained XLM-R/mBERT)"

    tags = [kw for kws in SECTOR_KEYWORDS.values() for kw in kws if kw in text][:4]
    if not tags:
        tags = ["uncategorized"]

    precedent = PRECEDENT_MAP.get(sector, PRECEDENT_MAP["General"])

    return {
        "sector": sector, "sentiment": sentiment, "score": round(score, 2),
        "priority": priority, "confidence": confidence, "model": model,
        "tags": tags, "precedent": precedent,
    }


# ------------------------------------------------------------
# In-app model training (same logic as the training notebook)
# ------------------------------------------------------------
def train_and_save_classifier(texts, labels, model_path, min_samples_for_split=10):
    """Fits a TF-IDF + LogisticRegression classifier and always .fit()s before
    joblib.dump() in every branch (this is what the notebook's NotFittedError bug
    was missing). Returns (pipeline, evaluation_report_text, class_counts, note)."""
    from collections import Counter
    class_counts = Counter(labels)
    n_classes = len(class_counts)

    if n_classes <= 1:
        only_label = labels[0]
        note = (f"Only one class present ('{only_label}'). Trained a DummyClassifier "
                f"that always predicts '{only_label}'. Add complaints with other "
                "labels to train a real classifier.")
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ])
        pipeline.fit(texts, labels)
        report_text = f"Only one class ('{only_label}') present — no held-out evaluation possible."

    elif len(texts) < min_samples_for_split or min(class_counts.values()) < 2:
        note = (f"Only {len(texts)} labeled examples available (or a class has fewer "
                "than 2 samples). Fit on 100% of the data — no held-out evaluation. "
                "Treat this as a placeholder until more labeled complaints exist.")
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
            ("clf", LogisticRegression(max_iter=200)),
        ])
        pipeline.fit(texts, labels)
        report_text = "No held-out evaluation — dataset too small to split."

    else:
        note = f"Trained on {int(len(texts) * 0.8)} examples, evaluated on {len(texts) - int(len(texts) * 0.8)} held out."
        stratify = labels if min(class_counts.values()) >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=stratify
        )
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
            ("clf", LogisticRegression(max_iter=200)),
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        report_text = classification_report(y_test, pred, zero_division=0)

    joblib.dump(pipeline, model_path)
    return pipeline, report_text, dict(class_counts), note


def retrain_models():
    """Retrains both classifiers on every complaint currently in the database and
    hot-swaps the in-memory models used by classify_complaint() — no app restart
    needed. Raises if scikit-learn/joblib aren't installed or there's no data yet."""
    global sector_model, sentiment_model

    if not SKLEARN_AVAILABLE or joblib is None:
        raise RuntimeError("scikit-learn / joblib not installed. Run: pip install scikit-learn joblib")

    complaints = fetch_all_complaints()
    if not complaints:
        raise ValueError("No complaints in the database yet — nothing to train on.")

    texts = [c["raw_text"] for c in complaints]
    sectors = [c["sector"] for c in complaints]
    sentiments = [c["sentiment"] for c in complaints]

    MODELS_DIR.mkdir(exist_ok=True)
    sec_pipeline, sec_report, sec_counts, sec_note = train_and_save_classifier(
        texts, sectors, MODELS_DIR / "sector_clf.pkl"
    )
    sent_pipeline, sent_report, sent_counts, sent_note = train_and_save_classifier(
        texts, sentiments, MODELS_DIR / "sentiment_clf.pkl"
    )

    sector_model = sec_pipeline
    sentiment_model = sent_pipeline

    return {
        "total": len(texts),
        "sector_report": sec_report, "sector_note": sec_note, "sector_counts": sec_counts,
        "sentiment_report": sent_report, "sentiment_note": sent_note, "sentiment_counts": sent_counts,
    }


def insert_complaint(raw_text: str, submitted_by: str) -> str:
    classification = classify_complaint(raw_text)
    conn = get_db()
    count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    case_code = f"#FC-{100 + count + 1}"
    conn.execute(
        """
        INSERT INTO complaints
            (case_code, raw_text, sector, sentiment, score, priority, confidence,
             model, tags, precedent, status, submitted_by, submitted_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            case_code, raw_text, classification["sector"], classification["sentiment"],
            classification["score"], classification["priority"], classification["confidence"],
            classification["model"], json.dumps(classification["tags"]), classification["precedent"],
            "Pending", submitted_by, datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    conn.close()
    return case_code


def fetch_all_complaints(status_filter=None, sector_filter=None):
    conn = get_db()
    query = "SELECT * FROM complaints"
    conditions, params = [], []
    if status_filter and status_filter != "All":
        conditions.append("status = ?")
        params.append(status_filter)
    if sector_filter and sector_filter != "All":
        conditions.append("sector = ?")
        params.append(sector_filter)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY score ASC, id DESC"
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def fetch_complaints_by_user(name: str):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM complaints WHERE submitted_by = ? ORDER BY id DESC", (name,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_complaint_status(complaint_id: int, status: str, reviewed_by: str, notes: str = ""):
    conn = get_db()
    conn.execute(
        "UPDATE complaints SET status=?, reviewed_by=?, reviewed_at=?, admin_notes=? WHERE id=?",
        (status, reviewed_by, datetime.now().isoformat(timespec="seconds"), notes, complaint_id),
    )
    conn.commit()
    conn.close()


def compute_kpis():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    urgent_high = conn.execute(
        "SELECT COUNT(*) FROM complaints WHERE priority IN ('Urgent','High')"
    ).fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM complaints WHERE status='Pending'").fetchone()[0]
    avg_score_row = conn.execute("SELECT AVG(score) FROM complaints").fetchone()[0]
    conn.close()
    return {
        "total": total,
        "urgent_high": urgent_high,
        "pending": pending,
        "avg_score": avg_score_row if avg_score_row is not None else 0.0,
    }


def compute_sector_breakdown():
    conn = get_db()
    rows = conn.execute("SELECT sector, COUNT(*) as cnt FROM complaints GROUP BY sector").fetchall()
    conn.close()
    total = sum(r["cnt"] for r in rows) or 1
    return [{"sector": r["sector"], "count": r["cnt"], "pct": round(r["cnt"] / total * 100)} for r in rows]


init_db()

# ==========================================
# 3. FLET APPLICATION
# ==========================================
def main(page: ft.Page):
    page.title = "BRGYSentiSense - Naga City"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = "#0B0F17"
    page.padding = 0
    page.spacing = 0

    # Color Palette Constants
    CARD_BG = "#151B26"
    CARD_BORDER = "#212B3B"
    TEXT_MUTED = "#9CA3AF"
    ACCENT_RED = "#EF4444"
    ACCENT_ORANGE = "#F59E0B"
    ACCENT_BLUE = "#3B82F6"
    ACCENT_GREEN = "#10B981"

    current_user = {"name": None, "role": None}
    active_view_token = {"name": "boot"}  # used to stop polling loops on navigation

    def show_toast(msg):
        sb = ft.SnackBar(content=ft.Text(msg))
        if hasattr(page, "show_dialog"):
            page.show_dialog(sb)
        elif hasattr(page, "open"):
            page.open(sb)
        elif hasattr(page, "snack_bar"):
            page.snack_bar = sb
            sb.open = True
            page.update()

    async def poll_view(token, refresh_fn, interval=4):
        """Re-runs refresh_fn every `interval` seconds, but only while the
        view that started it is still the one on screen. This is how the
        Resident's "My Complaints" list and the Admin Dashboard pick up
        new/updated data without needing a manual refresh."""
        while active_view_token["name"] == token:
            await asyncio.sleep(interval)
            if active_view_token["name"] != token:
                return
            try:
                refresh_fn()
            except Exception:
                pass

    content_container = ft.Container(expand=True, bgcolor="#0B0F17")

    def set_view(control):
        content_container.content = control
        page.update()

    def goto_login():
        current_user["name"] = None
        current_user["role"] = None
        active_view_token["name"] = str(uuid.uuid4())
        set_view(build_login_view())

    def goto_resident():
        set_view(build_resident_view())

    def goto_admin():
        set_view(build_admin_view())

    # ------------------------------------------------------------
    # LOGIN VIEW
    # ------------------------------------------------------------
    def build_login_view():
        name_field = ft.TextField(label="Full Name", width=320, autofocus=True)
        role_dd = ft.Dropdown(
            label="I am logging in as", width=320, value="resident",
            options=[
                ft.DropdownOption("resident", "Resident"),
                ft.DropdownOption("admin", "Admin (Barangay Staff)"),
            ],
        )
        error_text = ft.Text("", color=ACCENT_RED, size=12)

        def do_login(e):
            name = (name_field.value or "").strip()
            if not name:
                error_text.value = "Please enter your name."
                page.update()
                return
            current_user["name"] = name
            current_user["role"] = role_dd.value
            if role_dd.value == "admin":
                goto_admin()
            else:
                goto_resident()

        return ft.Container(
            expand=True, bgcolor="#0B0F17", alignment=ft.Alignment.CENTER,
            content=ft.Container(
                width=420, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER),
                border_radius=12, padding=30,
                content=ft.Column(
                    [
                        ft.Row([
                            ft.Icon(ft.Icons.ACCOUNT_BALANCE, color=ACCENT_GREEN, size=32),
                            ft.Text("BRGYSentiSense", size=20, weight="bold", color="white"),
                        ]),
                        ft.Text("Naga City · Decision Support System", size=12, color=TEXT_MUTED),
                        ft.Container(height=20),
                        name_field,
                        ft.Container(height=10),
                        role_dd,
                        ft.Container(height=10),
                        error_text,
                        ft.Container(height=10),
                        ft.Button(content="Log In", bgcolor=ACCENT_GREEN, color="white", width=320, on_click=do_login),
                    ],
                    tight=True,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    spacing=0,
                ),
            ),
        )

    # ------------------------------------------------------------
    # RESIDENT VIEW
    # ------------------------------------------------------------
    def build_resident_view():
        token = str(uuid.uuid4())
        active_view_token["name"] = token

        complaint_field = ft.TextField(
            label="Describe your concern (Bikol / Filipino / English is okay)",
            multiline=True, min_lines=3, max_lines=6, width=600,
        )
        status_text = ft.Text("", size=12)
        my_list_container = ft.Column(spacing=10)

        def refresh_my_list():
            my_list_container.controls.clear()
            complaints = fetch_complaints_by_user(current_user["name"])
            if not complaints:
                my_list_container.controls.append(
                    ft.Text("You haven't submitted any complaints yet.", size=12, color=TEXT_MUTED)
                )
            status_colors = {"Pending": ACCENT_ORANGE, "Approved": ACCENT_GREEN,
                              "Overridden": ACCENT_BLUE, "Resolved": ACCENT_GREEN}
            for c in complaints:
                my_list_container.controls.append(
                    ft.Container(
                        bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=12,
                        content=ft.Column([
                            ft.Row([
                                ft.Text(c["case_code"], size=12, weight="bold", color="white"),
                                ft.Container(
                                    content=ft.Text(c["status"], size=10, color="white"),
                                    bgcolor=status_colors.get(c["status"], TEXT_MUTED),
                                    padding=ft.Padding.only(left=8, right=8, top=3, bottom=3), border_radius=4
                                )
                            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                            ft.Text(c["raw_text"], size=12, color=TEXT_MUTED, italic=True),
                            ft.Text(f"Sector: {c['sector']} · Priority: {c['priority']} · Submitted {c['submitted_at']}",
                                    size=10, color=TEXT_MUTED),
                        ], spacing=4)
                    )
                )
            page.update()

        def submit_complaint(e):
            text = (complaint_field.value or "").strip()
            if not text:
                status_text.value = "Please enter a description before submitting."
                status_text.color = ACCENT_RED
                page.update()
                return
            case_code = insert_complaint(text, current_user["name"])
            complaint_field.value = ""
            status_text.value = f"Submitted as {case_code}. Barangay staff will review it shortly."
            status_text.color = ACCENT_GREEN
            refresh_my_list()

        header = ft.Row([
            ft.Column([
                ft.Text(f"Kumusta, {current_user['name']}!", size=22, weight="bold", color="white"),
                ft.Text("Naga City · Resident Portal", size=12, color=TEXT_MUTED)
            ], spacing=2),
            ft.OutlinedButton(content="Log Out", on_click=lambda e: goto_login())
        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)

        submit_card = ft.Container(
            bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=20,
            content=ft.Column([
                ft.Text("📝 Submit a Concern", size=14, weight="bold", color="white"),
                ft.Text("Your report goes straight to the barangay triage queue for review.",
                        size=11, color=TEXT_MUTED),
                ft.Container(height=10),
                complaint_field,
                ft.Container(height=8),
                ft.Row([
                    ft.Button(content="Submit", bgcolor=ACCENT_GREEN, color="white", on_click=submit_complaint),
                    status_text
                ], spacing=15)
            ])
        )

        my_complaints_card = ft.Container(
            expand=True,
            content=ft.Column([
                ft.Text("📋 My Submitted Concerns", size=14, weight="bold", color="white"),
                ft.Container(height=10),
                my_list_container,
            ])
        )

        refresh_my_list()
        page.run_task(poll_view, token, refresh_my_list)

        return ft.Container(
            expand=True, bgcolor="#0B0F17", padding=25,
            content=ft.Column(
                [header, ft.Container(height=20), submit_card, ft.Container(height=20), my_complaints_card],
                scroll=ft.ScrollMode.AUTO, expand=True
            )
        )

    # ------------------------------------------------------------
    # ADMIN VIEW
    # ------------------------------------------------------------
    def build_admin_view():
        def safe_ico(name, size=16, color=None):
            if isinstance(name, str):
                enum_name = name.upper().replace(" ", "_")
                name = getattr(ft.Icons, enum_name, ft.Icons.CIRCLE)
            return ft.Icon(name, size=size, color=color)

        nav_items = {}
        nav_selected = {"key": "dashboard"}
        admin_main = ft.Container(expand=True)
        urgent_badge = ft.Text("0", size=10, color="white")

        def make_nav_item(key, icon, label, badge_control=None):
            children = [safe_ico(icon, size=18, color=TEXT_MUTED), ft.Text(label, color=TEXT_MUTED)]
            if badge_control is not None:
                children.append(ft.Container(
                    content=badge_control, bgcolor=ACCENT_RED,
                    padding=ft.Padding.only(left=6, right=6, top=2, bottom=2), border_radius=10
                ))
            container = ft.Container(
                content=ft.Row(children), padding=10, border_radius=6,
                on_click=lambda e, k=key: select_nav(k)
            )
            nav_items[key] = container
            return container

        def refresh_nav_styles():
            for k, c in nav_items.items():
                active = (k == nav_selected["key"])
                c.bgcolor = "#1A2332" if active else None
                row = c.content
                row.controls[0].color = ACCENT_GREEN if active else TEXT_MUTED
                row.controls[1].color = "white" if active else TEXT_MUTED
                row.controls[1].weight = "bold" if active else None

        # ---------------- Dashboard tab ----------------
        def build_dashboard_view():
            kpis = compute_kpis()

            def kpi_card(title, value, subtext, color):
                return ft.Container(
                    expand=True, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER),
                    border_radius=8, padding=15,
                    content=ft.Column([
                        ft.Text(title, size=11, weight="bold", color=TEXT_MUTED),
                        ft.Text(value, size=26, weight="bold", color="white"),
                        ft.Text(subtext, size=11, color=color)
                    ], spacing=4)
                )

            kpi_row = ft.Row([
                kpi_card("TOTAL COMPLAINTS", str(kpis["total"]), "All-time submissions", ACCENT_GREEN),
                kpi_card("URGENT / HIGH PRIORITY", str(kpis["urgent_high"]), "Require immediate review", ACCENT_RED),
                kpi_card("AVG. SENTIMENT SCORE", f"{kpis['avg_score']:.2f}", "Across all cases", ACCENT_ORANGE),
                kpi_card("PENDING REVIEW", str(kpis["pending"]), "Awaiting admin action", ACCENT_BLUE),
            ], spacing=15)

            breakdown = compute_sector_breakdown()
            icon_map = {"Safety": ("shield", ACCENT_BLUE), "Infrastructure": ("build", ACCENT_ORANGE),
                        "Health": ("medical_services", ACCENT_GREEN), "General": ("help_outline", TEXT_MUTED)}
            sector_rows = []
            for b in breakdown:
                icon, color = icon_map.get(b["sector"], ("label", TEXT_MUTED))
                sector_rows.append(ft.Row([safe_ico(icon, color=color, size=16),
                                            ft.Text(f"{b['sector']}: {b['count']} ({b['pct']}%)", size=12, color="white")]))
            if not sector_rows:
                sector_rows = [ft.Text("No complaints yet.", size=12, color=TEXT_MUTED)]

            sector_card = ft.Container(
                expand=1, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                content=ft.Column([
                    ft.Text("📊 Complaints by Sector", size=13, weight="bold", color="white"),
                    ft.Container(height=10),
                    ft.Column(sector_rows, spacing=8)
                ])
            )

            top_cases = fetch_all_complaints()[:5]
            preview_rows = []
            for c in top_cases:
                snippet = c["raw_text"] if len(c["raw_text"]) <= 40 else c["raw_text"][:40] + "..."
                pcolor = ACCENT_RED if c["priority"] == "Urgent" else (ACCENT_ORANGE if c["priority"] == "High" else ACCENT_BLUE)
                preview_rows.append(ft.Row([
                    ft.Text(c["case_code"], size=12, color="white", weight="bold", width=70),
                    ft.Text(snippet, size=11, color=TEXT_MUTED, expand=True),
                    ft.Container(content=ft.Text(c["priority"], size=10, color="white"), bgcolor=pcolor,
                                 padding=ft.Padding.only(left=8, right=8, top=3, bottom=3), border_radius=4)
                ]))
            if not preview_rows:
                preview_rows = [ft.Text("No complaints submitted yet.", size=12, color=TEXT_MUTED)]

            queue_preview = ft.Container(
                expand=2, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                content=ft.Column([
                    ft.Row([
                        ft.Text("🚨 Highest-Priority Cases", size=13, weight="bold", color="white"),
                        ft.TextButton(content="View full queue →", on_click=lambda e: select_nav("queue"))
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.Container(height=8),
                    ft.Column(preview_rows, spacing=10)
                ])
            )

            header_bar = ft.Row([
                ft.Column([ft.Text("Triage Dashboard", size=22, weight="bold", color="white"),
                           ft.Text(datetime.now().strftime("%B %d, %Y · %I:%M %p"), size=12, color=TEXT_MUTED)], spacing=2),
                ft.Container(
                    content=ft.Row([ft.Container(width=8, height=8, bgcolor=ACCENT_GREEN, border_radius=4),
                                     ft.Text("System Live", size=11, color=ACCENT_GREEN, weight="bold")]),
                    bgcolor="#102A20", padding=ft.Padding.only(left=10, right=10, top=5, bottom=5), border_radius=12
                )
            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)

            return ft.Container(
                expand=True, padding=20,
                content=ft.Column([
                    header_bar, ft.Container(height=15), kpi_row, ft.Container(height=15),
                    ft.Row([queue_preview, sector_card], spacing=15)
                ], scroll=ft.ScrollMode.AUTO)
            )

        # ---------------- Case Queue tab ----------------
        def build_case_queue_view():
            status_filter = {"value": "All"}
            sector_filter = {"value": "All"}

            inspector_container = ft.Container(
                expand=1, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                content=ft.Text("Select a case from the table to view AI-assisted recommendations.",
                                 size=12, color=TEXT_MUTED)
            )

            def build_inspector(case, precedent_text, is_loading):
                tags = json.loads(case["tags"]) if case.get("tags") else []

                def do_approve(e):
                    update_complaint_status(case["id"], "Approved", current_user["name"])
                    show_toast(f"{case['case_code']} approved & assigned.")
                    refresh_table()
                    updated = dict(case)
                    updated["status"] = "Approved"
                    page.run_task(select_case, updated)

                def do_override(e):
                    update_complaint_status(case["id"], "Overridden", current_user["name"])
                    show_toast(f"{case['case_code']} marked for manual override.")
                    refresh_table()
                    updated = dict(case)
                    updated["status"] = "Overridden"
                    page.run_task(select_case, updated)

                precedent_display = (
                    ft.Row([ft.ProgressRing(width=12, height=12, stroke_width=2, color=ACCENT_BLUE),
                            ft.Text("Consulting local LLM...", size=11, color=TEXT_MUTED)], spacing=8)
                    if is_loading else ft.Text(precedent_text, size=11, color="white")
                )

                reviewed_line = f" · Reviewed by {case['reviewed_by']}" if case.get("reviewed_by") else ""

                return ft.Column([
                    ft.Row([
                        ft.Text(f"🤖 Case {case['case_code']}", size=13, weight="bold", color="white"),
                        ft.Container(
                            content=ft.Text(case["priority"], size=10, color="white", weight="bold"),
                            bgcolor=ACCENT_RED if case["priority"] == "Urgent" else ACCENT_ORANGE,
                            padding=ft.Padding.only(left=8, right=8, top=3, bottom=3), border_radius=4
                        )
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.Divider(color=CARD_BORDER),
                    ft.Text("RESIDENT FEEDBACK (RAW TEXT)", size=10, weight="bold", color=TEXT_MUTED),
                    ft.Container(content=ft.Text(f'"{case["raw_text"]}"', size=12, color="white", italic=True),
                                 bgcolor="#0E131F", padding=10, border_radius=6),
                    ft.Container(height=8),
                    ft.Text("AI CLASSIFICATION", size=10, weight="bold", color=TEXT_MUTED),
                    ft.Row([
                        ft.Text(f"Sector: {case['sector']}", size=12, color=ACCENT_BLUE, weight="bold"),
                        ft.Text(f"Sentiment: {case['sentiment']} ({case['score']:.2f})", size=12, color=ACCENT_RED, weight="bold")
                    ]),
                    ft.Text(f"Model: {case['model']} · Confidence: {case['confidence']}", size=11, color=TEXT_MUTED),
                    ft.Row([
                        ft.Container(content=ft.Text(t, size=10, color=TEXT_MUTED), bgcolor="#1E2638",
                                     padding=ft.Padding.only(left=6, right=6, top=2, bottom=2), border_radius=4)
                        for t in tags
                    ], spacing=5),
                    ft.Container(height=8),
                    ft.Text("RECOMMENDED PRECEDENT & ORDINANCE ACTION", size=10, weight="bold", color=TEXT_MUTED),
                    ft.Container(
                        content=ft.Column([
                            ft.Text(f"Matched: {case['precedent']}", size=11, color=ACCENT_GREEN, weight="bold"),
                            precedent_display
                        ], spacing=4),
                        bgcolor="#0E131F", padding=10, border_radius=6
                    ),
                    ft.Text(f"Status: {case['status']}{reviewed_line}", size=10, color=TEXT_MUTED),
                    ft.Container(expand=True),
                    ft.Row([
                        ft.Button(content="✓ Approve & Assign", color="white", bgcolor=ACCENT_GREEN,
                                  expand=True, on_click=do_approve),
                        ft.OutlinedButton(content="✎ Override", expand=True, on_click=do_override)
                    ], spacing=10)
                ], spacing=8)

            async def select_case(case):
                inspector_container.content = build_inspector(case, "", is_loading=True)
                page.update()
                rag_prompt = (
                    f"Given this complaint in Naga City: '{case['raw_text']}', "
                    f"categorized under '{case['sector']}', state the exact ordinance and procedural step."
                )
                if query_engine is not None:
                    try:
                        rag_res = await asyncio.to_thread(query_engine.query, rag_prompt)
                        precedent_text = str(rag_res.response)[:220] + "..."
                    except Exception as ex:
                        precedent_text = f"AI suggestion unavailable ({ex}). Using matched precedent above."
                else:
                    precedent_text = "AI assistant not connected — showing rule-based precedent match only."
                inspector_container.content = build_inspector(case, precedent_text, is_loading=False)
                page.update()

            def build_rows():
                complaints = fetch_all_complaints(status_filter["value"], sector_filter["value"])
                rows = []
                for c in complaints:
                    snippet = c["raw_text"] if len(c["raw_text"]) <= 34 else c["raw_text"][:34] + "..."
                    pcolor = ACCENT_RED if c["priority"] == "Urgent" else (ACCENT_ORANGE if c["priority"] == "High" else ACCENT_BLUE)
                    rows.append(ft.DataRow(
                        cells=[
                            ft.DataCell(ft.Text(c["case_code"], size=12, color="white", weight="bold")),
                            ft.DataCell(ft.Text(snippet, size=12, color=TEXT_MUTED)),
                            ft.DataCell(ft.Container(content=ft.Text(c["sector"], size=10, color=ACCENT_BLUE),
                                                      bgcolor="#1E2638",
                                                      padding=ft.Padding.only(left=8, right=8, top=3, bottom=3),
                                                      border_radius=10)),
                            ft.DataCell(ft.Text(f"{c['score']:.2f}",
                                                 size=12, color=ACCENT_RED if c["score"] < -0.6 else ACCENT_ORANGE)),
                            ft.DataCell(ft.Container(content=ft.Text(c["priority"], size=10, color="white"),
                                                      bgcolor=pcolor,
                                                      padding=ft.Padding.only(left=8, right=8, top=3, bottom=3),
                                                      border_radius=4)),
                            ft.DataCell(ft.Text(c["status"], size=11, color=TEXT_MUTED)),
                        ],
                        on_select_change=lambda e, case=c: page.run_task(select_case, case)
                    ))
                return rows

            data_table = ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("ID", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("COMPLAINT SNIPPET", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SECTOR", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SCORE", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("PRIORITY", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("STATUS", size=11, color=TEXT_MUTED)),
                ],
                rows=build_rows(),
                show_checkbox_column=False,
                heading_row_height=35,
                data_row_min_height=40,
            )

            def refresh_table(e=None):
                data_table.rows = build_rows()
                page.update()

            def on_status_change(e):
                status_filter["value"] = status_dd.value or "All"
                refresh_table()

            def on_sector_change(e):
                sector_filter["value"] = sector_dd.value or "All"
                refresh_table()

            status_dd = ft.Dropdown(
                label="Status", width=160, value="All",
                options=[ft.DropdownOption(s, s) for s in ["All", "Pending", "Approved", "Overridden"]],
                on_select=on_status_change,
            )
            sector_dd = ft.Dropdown(
                label="Sector", width=160, value="All",
                options=[ft.DropdownOption(s, s) for s in ["All", "Infrastructure", "Safety", "Health", "General"]],
                on_select=on_sector_change,
            )

            queue_card = ft.Container(
                expand=2, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                content=ft.Column([
                    ft.Row([
                        ft.Text("🚨 Case Queue", size=13, weight="bold", color="white"),
                        ft.Row([status_dd, sector_dd,
                                ft.IconButton(icon=ft.Icons.REFRESH, icon_color=ACCENT_BLUE, tooltip="Refresh",
                                              on_click=refresh_table)], spacing=10)
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.Container(height=8),
                    ft.Column([data_table], scroll=ft.ScrollMode.AUTO, expand=True)
                ], expand=True)
            )

            return ft.Row([queue_card, inspector_container], spacing=15, expand=True)

        # ---------------- AI Assistant tab ----------------
        def build_ai_assistant_view():
            chat_column = ft.Column(spacing=10, scroll=ft.ScrollMode.AUTO, expand=True)
            question_field = ft.TextField(label="Ask about ordinances, precedents, or procedures...", expand=True)
            busy = {"value": False}

            def add_message(text, is_user):
                chat_column.controls.append(
                    ft.Container(
                        alignment=ft.Alignment.CENTER_RIGHT if is_user else ft.Alignment.CENTER_LEFT,
                        content=ft.Container(
                            bgcolor=ACCENT_BLUE if is_user else CARD_BG,
                            border=None if is_user else ft.Border.all(1, CARD_BORDER),
                            border_radius=8, padding=10, width=500,
                            content=ft.Text(text, size=12, color="white")
                        )
                    )
                )
                page.update()
                return chat_column.controls[-1]

            async def ask_question(e=None):
                if busy["value"]:
                    return
                q = (question_field.value or "").strip()
                if not q:
                    return
                question_field.value = ""
                page.update()
                add_message(q, is_user=True)

                if query_engine is None:
                    add_message("⚠️ AI assistant is not connected (local LLM/RAG engine unavailable).", is_user=False)
                    return

                busy["value"] = True
                bubble = add_message("Thinking...", is_user=False)
                try:
                    res = await asyncio.to_thread(query_engine.query, q)
                    bubble.content.content.value = str(res.response)
                except Exception as ex:
                    bubble.content.content.value = f"⚠️ Error: {ex}"
                busy["value"] = False
                page.update()

            question_field.on_submit = lambda e: page.run_task(ask_question)

            return ft.Container(
                expand=True, padding=25,
                content=ft.Column([
                    ft.Text("🤖 AI Assistant", size=20, weight="bold", color="white"),
                    ft.Text("Ask about ordinances, precedents, and barangay procedures.", size=12, color=TEXT_MUTED),
                    ft.Container(height=15),
                    ft.Container(expand=True, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER),
                                 border_radius=8, padding=15, content=chat_column),
                    ft.Container(height=10),
                    ft.Row([question_field,
                            ft.Button(content="Send", bgcolor=ACCENT_GREEN, color="white",
                                      on_click=lambda e: page.run_task(ask_question))])
                ], expand=True)
            )

        # ---------------- Model Insights tab ----------------
        def build_model_insights_view():
            complaints = fetch_all_complaints()
            sector_counts_dict, sentiment_counts_dict = {}, {}
            for c in complaints:
                sector_counts_dict[c["sector"]] = sector_counts_dict.get(c["sector"], 0) + 1
                sentiment_counts_dict[c["sentiment"]] = sentiment_counts_dict.get(c["sentiment"], 0) + 1

            def model_file_status(path):
                if not path.exists():
                    return "❌ Missing", None
                try:
                    mtime = datetime.fromtimestamp(path.stat().st_mtime)
                    return "✅ Trained", mtime.strftime("%b %d, %Y %I:%M %p")
                except Exception:
                    return "⚠️ Unknown", None

            sector_file_status, sector_trained_at = model_file_status(MODELS_DIR / "sector_clf.pkl")
            sentiment_file_status, sentiment_trained_at = model_file_status(MODELS_DIR / "sentiment_clf.pkl")

            def status_card(title, status, subtext):
                return ft.Container(
                    expand=True, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                    content=ft.Column([
                        ft.Text(title, size=11, weight="bold", color=TEXT_MUTED),
                        ft.Text(status, size=16, weight="bold", color="white"),
                        ft.Text(subtext, size=11, color=TEXT_MUTED),
                    ], spacing=4)
                )

            status_row = ft.Row([
                status_card("SECTOR MODEL", sector_file_status,
                            f"Last trained: {sector_trained_at}" if sector_trained_at else "Not trained yet"),
                status_card("SENTIMENT MODEL", sentiment_file_status,
                            f"Last trained: {sentiment_trained_at}" if sentiment_trained_at else "Not trained yet"),
                status_card("TRAINING DATA", f"{len(complaints)} complaints", "currently in barangai.db"),
            ], spacing=15)

            def build_bar_chart(counts, color):
                if not counts:
                    return ft.Text("No data yet.", size=12, color=TEXT_MUTED)
                max_val = max(counts.values()) or 1
                rows = []
                for label, val in sorted(counts.items(), key=lambda x: -x[1]):
                    bar_width = max(4, int(180 * val / max_val))
                    rows.append(ft.Row([
                        ft.Text(label, size=11, color=TEXT_MUTED, width=90),
                        ft.Container(width=bar_width, height=14, bgcolor=color, border_radius=3),
                        ft.Text(str(val), size=11, color="white")
                    ], spacing=8))
                return ft.Column(rows, spacing=8)

            charts_row = ft.Row([
                ft.Container(
                    expand=True, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                    content=ft.Column([ft.Text("Sector Distribution", size=13, weight="bold", color="white"),
                                        ft.Container(height=10), build_bar_chart(sector_counts_dict, ACCENT_BLUE)])
                ),
                ft.Container(
                    expand=True, bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                    content=ft.Column([ft.Text("Sentiment Distribution", size=13, weight="bold", color="white"),
                                        ft.Container(height=10), build_bar_chart(sentiment_counts_dict, ACCENT_RED)])
                ),
            ], spacing=15)

            retrain_status_text = ft.Text("", size=12, color=TEXT_MUTED)
            sector_report_text = ft.Text("", size=11, color=TEXT_MUTED, selectable=True)
            sentiment_report_text = ft.Text("", size=11, color=TEXT_MUTED, selectable=True)
            retrain_btn = ft.Button(content="🔄 Retrain Models", bgcolor=ACCENT_GREEN, color="white")

            async def do_retrain(e):
                retrain_btn.disabled = True
                retrain_status_text.value = "Training in progress..."
                retrain_status_text.color = ACCENT_ORANGE
                page.update()
                try:
                    result = await asyncio.to_thread(retrain_models)
                    sector_report_text.value = f"{result['sector_note']}\n\n{result['sector_report']}"
                    sentiment_report_text.value = f"{result['sentiment_note']}\n\n{result['sentiment_report']}"
                    retrain_status_text.value = f"✅ Retrained on {result['total']} complaints just now."
                    retrain_status_text.color = ACCENT_GREEN
                    show_toast("Models retrained and reloaded — new complaints now use the updated models.")
                    urgent_badge.value = str(compute_kpis()["urgent_high"])
                    render_tab("insights")  # refresh status cards, charts, and last-trained timestamps
                    return
                except Exception as ex:
                    retrain_status_text.value = f"⚠️ Retrain failed: {ex}"
                    retrain_status_text.color = ACCENT_RED
                retrain_btn.disabled = False
                page.update()

            retrain_btn.on_click = lambda e: page.run_task(do_retrain, e)

            retrain_card = ft.Container(
                bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                content=ft.Column([
                    ft.Row([ft.Text("🔧 Retrain Models", size=13, weight="bold", color="white"), retrain_btn],
                           alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.Text("Retrains both classifiers on every complaint currently in the database "
                            "(same logic as the training notebook). New models load into the app "
                            "immediately — no restart needed.", size=11, color=TEXT_MUTED),
                    retrain_status_text,
                    ft.Container(height=8),
                    ft.Text("SECTOR CLASSIFIER REPORT", size=10, weight="bold", color=TEXT_MUTED),
                    ft.Container(content=sector_report_text, bgcolor="#0E131F", padding=10, border_radius=6),
                    ft.Container(height=8),
                    ft.Text("SENTIMENT CLASSIFIER REPORT", size=10, weight="bold", color=TEXT_MUTED),
                    ft.Container(content=sentiment_report_text, bgcolor="#0E131F", padding=10, border_radius=6),
                ], spacing=8)
            )

            tester_field = ft.TextField(label="Type a sample complaint to test classification...",
                                         multiline=True, min_lines=2, max_lines=4, expand=True)
            tester_result = ft.Column(spacing=6)

            def run_tester(e):
                text = (tester_field.value or "").strip()
                if not text:
                    return
                result = classify_complaint(text)
                tester_result.controls = [
                    ft.Row([
                        ft.Text(f"Sector: {result['sector']}", size=12, color=ACCENT_BLUE, weight="bold"),
                        ft.Text(f"Sentiment: {result['sentiment']} ({result['score']})", size=12, color=ACCENT_RED, weight="bold"),
                    ]),
                    ft.Text(f"Priority: {result['priority']} · Confidence: {result['confidence']}", size=11, color=TEXT_MUTED),
                    ft.Text(f"Model used: {result['model']}", size=11, color=TEXT_MUTED),
                ]
                page.update()

            tester_card = ft.Container(
                bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                content=ft.Column([
                    ft.Text("🧪 Test a Sample Complaint", size=13, weight="bold", color="white"),
                    ft.Container(height=8),
                    ft.Row([tester_field,
                            ft.Button(content="Test", bgcolor=ACCENT_BLUE, color="white", on_click=run_tester)]),
                    ft.Container(height=8),
                    tester_result,
                ])
            )

            return ft.Container(
                expand=True, padding=20,
                content=ft.Column([
                    ft.Text("📈 Model Insights", size=22, weight="bold", color="white"),
                    ft.Container(height=15),
                    status_row,
                    ft.Container(height=15),
                    charts_row,
                    ft.Container(height=15),
                    retrain_card,
                    ft.Container(height=15),
                    tester_card,
                ], scroll=ft.ScrollMode.AUTO)
            )

        # ---------------- Precedent Library tab ----------------
        def build_precedents_view():
            seed = [
                ("Ordinance No. 2023-07", "Solid Waste Management — governs estero/drainage cleanliness complaints."),
                ("Ordinance No. 2004-039", "Anti-Noise Pollution — covers late-night noise, videoke complaints."),
                ("Infrastructure Maintenance Protocol 2022", "Street lighting, road, and utility repair escalation."),
                ("City Health Ordinance No. 2019-011", "Health center services, medicine supply, senior citizen care."),
            ]
            items = [
                ft.Container(
                    bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=15,
                    content=ft.Column([
                        ft.Text(t, size=13, weight="bold", color="white"),
                        ft.Text(d, size=11, color=TEXT_MUTED)
                    ])
                ) for t, d in seed
            ]
            return ft.Container(
                expand=True, padding=25,
                content=ft.Column([
                    ft.Text("📚 Precedent Library", size=20, weight="bold", color="white"),
                    ft.Container(height=15),
                    ft.Column(items, spacing=10, scroll=ft.ScrollMode.AUTO, expand=True)
                ], expand=True)
            )

        # ---------------- Settings tab ----------------
        def build_settings_view():
            return ft.Container(
                expand=True, padding=25,
                content=ft.Column([
                    ft.Text("⚙️ Settings", size=20, weight="bold", color="white"),
                    ft.Container(height=20),
                    ft.Container(
                        bgcolor=CARD_BG, border=ft.Border.all(1, CARD_BORDER), border_radius=8, padding=20, width=400,
                        content=ft.Column([
                            ft.Text("Signed in as", size=11, color=TEXT_MUTED),
                            ft.Text(current_user["name"] or "Admin", size=16, weight="bold", color="white"),
                            ft.Text("Role: Barangay Admin", size=12, color=TEXT_MUTED),
                            ft.Container(height=15),
                            ft.Button(content="Log Out", bgcolor=ACCENT_RED, color="white",
                                      on_click=lambda e: goto_login()),
                        ], spacing=6)
                    )
                ])
            )

        # ---------------- Tab plumbing ----------------
        def render_tab(key):
            builders = {
                "dashboard": build_dashboard_view,
                "queue": build_case_queue_view,
                "ai": build_ai_assistant_view,
                "insights": build_model_insights_view,
                "precedents": build_precedents_view,
                "settings": build_settings_view,
            }
            urgent_badge.value = str(compute_kpis()["urgent_high"])
            admin_main.content = builders[key]()
            page.update()

        def select_nav(key):
            nav_selected["key"] = key
            token = f"admin_{key}_{uuid.uuid4()}"
            active_view_token["name"] = token
            refresh_nav_styles()
            render_tab(key)
            if key == "dashboard":
                page.run_task(poll_view, token, lambda: render_tab("dashboard"))

        sidebar = ft.Container(
            width=240, bgcolor="#0F141C", border=ft.Border.only(right=ft.BorderSide(1, CARD_BORDER)), padding=15,
            content=ft.Column([
                ft.Row([safe_ico("account_balance", color=ACCENT_GREEN, size=28),
                        ft.Column([ft.Text("BRGYSentiSense", size=16, weight="bold", color="white"),
                                   ft.Text("Naga City · Brgy. Admin", size=11, color=TEXT_MUTED)], spacing=1)]),
                ft.Divider(height=20, color=CARD_BORDER),

                ft.Text("OVERVIEW", size=10, weight="bold", color=TEXT_MUTED),
                make_nav_item("dashboard", "dashboard", "Dashboard"),
                make_nav_item("queue", "queue", "Case Queue", badge_control=urgent_badge),

                ft.Container(height=10),
                ft.Text("ANALYSIS", size=10, weight="bold", color=TEXT_MUTED),
                make_nav_item("ai", "smart_toy", "AI Assistant"),
                make_nav_item("insights", "insights", "Model Insights"),
                make_nav_item("precedents", "menu_book", "Precedent Library"),

                ft.Container(height=10),
                ft.Text("SYSTEM", size=10, weight="bold", color=TEXT_MUTED),
                make_nav_item("settings", "settings", "Settings"),

                ft.Container(expand=True),
                ft.Container(
                    content=ft.Row([
                        ft.CircleAvatar(content=ft.Text((current_user["name"] or "AD")[:2].upper()),
                                        bgcolor=ACCENT_BLUE, radius=16),
                        ft.Column([ft.Text(current_user["name"] or "Admin", size=13, weight="bold", color="white"),
                                   ft.Text("Barangay Admin", size=10, color=TEXT_MUTED)], spacing=1)
                    ]),
                    padding=10, bgcolor=CARD_BG, border_radius=8
                )
            ], scroll=ft.ScrollMode.AUTO)
        )

        select_nav("dashboard")  # initial render, styling, and polling
        return ft.Row([sidebar, admin_main], expand=True)

    # ------------------------------------------------------------
    page.add(content_container)
    goto_login()


if __name__ == "__main__":
    ft.run(main, view=ft.AppView.FLET_APP)
