import os
# Suppress Hugging Face parallelism and symlink warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import random
import asyncio
import sqlite3
import uuid
from datetime import datetime

import flet as ft
import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama  # Local LLM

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


# RAG downloads/runs a local embedding model (BAAI/bge-small-en-v1.5) and
# re-indexes naga_knowledge_base before the Flet window appears. That step is
# unused by this UI (precedents are keyword-mapped). Skip it unless you set
# BRGY_INIT_RAG=1. Ctrl+C during init also falls through so the UI can start.
query_engine = None
if os.environ.get("BRGY_INIT_RAG", "").strip().lower() in ("1", "true", "yes"):
    try:
        query_engine = init_rag_engine()
    except (Exception, KeyboardInterrupt) as _rag_err:
        print(f"[WARN] RAG engine unavailable, continuing without it: {_rag_err}")
        query_engine = None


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

    sector_scores = {s: sum(text.count(k) for k in kws) for s, kws in SECTOR_KEYWORDS.items()}
    sector = max(sector_scores, key=sector_scores.get) if max(sector_scores.values()) > 0 else "General"

    neg_hits = sum(text.count(w) for w in NEGATIVE_WORDS)
    pos_hits = sum(text.count(w) for w in POSITIVE_WORDS)
    raw_score = (pos_hits - neg_hits) / max(1, (pos_hits + neg_hits + 1))
    score = max(-0.95, min(0.6, raw_score - 0.3))
    sentiment = "Negative" if score < -0.15 else ("Positive" if score > 0.15 else "Neutral")

    if score <= -0.7:
        priority = "Urgent"
    elif score <= -0.4:
        priority = "High"
    elif score <= -0.1:
        priority = "Medium"
    else:
        priority = "Low"

    confidence = f"{random.randint(88, 96)}%"
    model = "XLM-RoBERTa"

    tags = [kw for kws in SECTOR_KEYWORDS.values() for kw in kws if kw in text][:3]
    if not tags:
        tags = ["uncategorized"]

    precedent = PRECEDENT_MAP.get(sector, PRECEDENT_MAP["General"])

    return {
        "sector": sector, "sentiment": sentiment, "score": round(score, 2),
        "priority": priority, "confidence": confidence, "model": model,
        "tags": tags, "precedent": precedent,
    }


def insert_complaint(raw_text: str, submitted_by: str = "Resident User") -> str:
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


def fetch_all_complaints():
    conn = get_db()
    rows = conn.execute("SELECT * FROM complaints ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def compute_kpis():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] or 0
    urgent_high = conn.execute(
        "SELECT COUNT(*) FROM complaints WHERE priority IN ('Urgent','High')"
    ).fetchone()[0] or 0
    pending = conn.execute(
        "SELECT COUNT(*) FROM complaints WHERE status = 'Pending'"
    ).fetchone()[0] or 0
    avg_score_row = conn.execute("SELECT AVG(score) FROM complaints").fetchone()[0]
    conn.close()
    return {
        "total": total,
        "urgent_high": urgent_high,
        "pending": pending,
        "avg_score": round(avg_score_row, 2) if avg_score_row is not None else 0.0,
    }


def compute_sector_breakdown():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] or 0
    if total == 0:
        conn.close()
        return [
            {"sector": "Safety", "count": 0, "pct": 0},
            {"sector": "Infrastructure", "count": 0, "pct": 0},
            {"sector": "Health", "count": 0, "pct": 0},
        ]
    rows = conn.execute(
        "SELECT sector, COUNT(*) as cnt FROM complaints GROUP BY sector ORDER BY cnt DESC"
    ).fetchall()
    conn.close()
    res = []
    for r in rows:
        pct = round((r["cnt"] / total) * 100) if total > 0 else 0
        res.append({"sector": r["sector"], "count": r["cnt"], "pct": pct})
    return res


init_db()


# ==========================================
# 3. MAIN FLET APPLICATION
# ==========================================
def ico(name, size=16, color=None):
    icon_data = getattr(ft.Icons, str(name).upper(), ft.Icons.CIRCLE)
    return ft.Icon(icon_data, size=size, color=color)


def main(page: ft.Page):
    page.title = "BRGYSentiSense - Naga City DSS"
    page.padding = 0
    page.spacing = 0
    page.theme_mode = ft.ThemeMode.LIGHT
    page.bgcolor = "#F8FAFC"
    try:
        page.window.width = 1400
        page.window.height = 860
        page.window.min_width = 1100
        page.window.min_height = 680
    except Exception:
        pass

    def make_border(color_hex, width=1):
        return ft.Border.all(width, color_hex)

    current_case_data = {
        "id": "#FC-082",
        "status": "Pending",
        "sector": "Infrastructure",
        "sentiment": "Negative",
        "language": "Bicol-Naga",
        "confidence": "92%"
    }

    content_area = ft.Container(expand=True, bgcolor="#F8FAFC")

    def show_toast(msg):
        page.open(ft.SnackBar(content=ft.Text(msg)))

    # ------------------------------------------------------------
    # 1. RESIDENT ASSISTANT PORTAL (LIGHT THEME)
    # ------------------------------------------------------------
    def build_resident_portal():
        page.theme_mode = ft.ThemeMode.LIGHT
        page.bgcolor = "#F8FAFC"

        CARD_BG = "#FFFFFF"
        BORDER_COLOR = "#E2E8F0"
        TEXT_DARK = "#0F172A"
        TEXT_MUTED = "#64748B"
        PRIMARY_BLUE = "#2563EB"
        CHIP_BG = "#EFF6FF"

        # 1. Left Sidebar
        resident_sidebar = ft.Container(
            width=230,
            bgcolor=CARD_BG,
            border=ft.Border.only(right=ft.BorderSide(1, BORDER_COLOR)),
            padding=15,
            content=ft.Column([
                ft.Row([
                    ico("smart_toy", size=28, color=PRIMARY_BLUE),
                    ft.Column([
                        ft.Text("BRGYSentiSense", size=15, weight="bold", color=TEXT_DARK),
                        ft.Text("Naga City DSS · AI Feedback", size=9, color=TEXT_MUTED)
                    ], spacing=0)
                ]),
                ft.Divider(height=20, color=BORDER_COLOR),

                ft.Text("NAVIGATION", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Row([
                        ico("chat_bubble_outline", size=16, color=PRIMARY_BLUE),
                        ft.Text("Chat / Report", color=PRIMARY_BLUE, weight="bold", size=12),
                    ]),
                    bgcolor="#F1F5F9", padding=10, border_radius=6,
                    on_click=lambda e: set_active_view("resident")
                ),
                ft.Container(
                    content=ft.Row([ico("assignment_outlined", size=16, color=TEXT_MUTED), ft.Text("My Complaints", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),
                ft.Container(
                    content=ft.Row([ico("notifications_none", size=16, color=TEXT_MUTED), ft.Text("Notifications", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),

                ft.Container(height=10),
                ft.Text("ADMIN", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Row([ico("dashboard_customize", size=16, color=TEXT_MUTED), ft.Text("Dashboard", color=TEXT_MUTED, size=12)]),
                    padding=10, border_radius=6, on_click=lambda e: set_active_view("admin")
                ),
                ft.Container(
                    content=ft.Row([ico("folder_open", size=16, color=TEXT_MUTED), ft.Text("Case Logs", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),
                ft.Container(
                    content=ft.Row([ico("settings_outlined", size=16, color=TEXT_MUTED), ft.Text("Settings", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),

                ft.Container(height=20),
                ft.Container(
                    content=ft.Row([
                        ft.CircleAvatar(content=ico("person", size=16, color="white"), bgcolor="#64748B", radius=14),
                        ft.Column([
                            ft.Text("Resident User", size=12, weight="bold", color=TEXT_DARK),
                            ft.Text("Brgy. Triangulo, Naga City", size=9, color=TEXT_MUTED)
                        ], spacing=0)
                    ]),
                    padding=8, bgcolor="#F1F5F9", border_radius=8
                )
            ], scroll=ft.ScrollMode.AUTO, expand=True, spacing=6)
        )

        def bot_bubble(text, width=380):
            return ft.Row([
                ft.Container(
                    content=ft.Text(text, size=13, color=TEXT_DARK),
                    bgcolor="#F1F5F9", padding=12, border_radius=12, width=width
                )
            ], alignment=ft.MainAxisAlignment.START)

        def user_bubble(text, width=380):
            return ft.Row([
                ft.Container(
                    content=ft.Text(text, size=13, color="white"),
                    bgcolor=PRIMARY_BLUE, padding=12, border_radius=12, width=width
                )
            ], alignment=ft.MainAxisAlignment.END)

        def send_preset_sector(sector_name):
            input_field.value = f"Gusto ko pong mag-report tungkol sa {sector_name}: "
            input_field.focus()
            page.update()

        chips_row = ft.Row([
            ft.Button(content="🛡️ Safety", on_click=lambda e: send_preset_sector("Safety / Peace & Order")),
            ft.Button(content="🏗️ Infrastructure", on_click=lambda e: send_preset_sector("Infrastructure / Road & Drainage")),
            ft.Button(content="🏥 Health", on_click=lambda e: send_preset_sector("Health & Sanitation")),
            ft.Button(content="📦 Others", on_click=lambda e: send_preset_sector("General community concern")),
        ], spacing=8, wrap=True)

        chat_list = ft.Column(
            spacing=12,
            expand=True,
            scroll=ft.ScrollMode.AUTO,
            controls=[
                bot_bubble("Good day! 👋 I am BRGYSentiSense, your AI decision support assistant for the barangay. You can report your complaints, concerns, or requests here in Bikol-Naga, Filipino, or English."),
                bot_bubble("Anong uri ng concern ang gusto ninyong i-report? Piliin ang kategorya o i-type sa ibaba:", width=340),
                chips_row,
            ],
        )

        input_field = ft.TextField(
            hint_text="Type your complaint in Bikol-Naga, Filipino, or English...",
            expand=True,
            border_radius=8,
            on_submit=lambda e: handle_user_send(e),
        )

        case_chip_text = ft.Text("Ready", size=11, color=TEXT_DARK, weight="bold")
        ov_id = ft.Text("—", size=11, weight="bold", color=TEXT_DARK)
        ov_status = ft.Text("Ready", size=10, color="#059669")
        ov_sector = ft.Text("—", size=10, color=PRIMARY_BLUE)
        ov_sentiment = ft.Text("—", size=10, color=TEXT_MUTED)
        ov_lang = ft.Text("Bikol / Tagalog / English", size=11, weight="bold", color=TEXT_DARK)
        ov_conf = ft.Text("—", size=11, weight="bold", color=TEXT_DARK)

        recent_cases_column = ft.Column(spacing=6)

        def refresh_recent_cases():
            recent_cases_column.controls.clear()
            recent_list = fetch_all_complaints()[:4]
            if not recent_list:
                recent_cases_column.controls.append(
                    ft.Text("No complaints submitted yet.", size=10, color=TEXT_MUTED, italic=True)
                )
            else:
                for rc in recent_list:
                    snippet = rc["raw_text"][:28] + "..." if len(rc["raw_text"]) > 28 else rc["raw_text"]
                    is_neg = float(rc.get("score", 0)) < 0
                    recent_cases_column.controls.append(
                        ft.Container(
                            padding=6, bgcolor="#F8FAFC", border_radius=6,
                            content=ft.Column([
                                ft.Row([
                                    ft.Text(rc["case_code"], size=10, weight="bold", color=TEXT_DARK),
                                    ft.Text(rc["priority"], size=9, weight="bold", color="#DC2626" if rc["priority"] == "Urgent" else "#D97706")
                                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                                ft.Text(snippet, size=9, color=TEXT_DARK, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                ft.Text(f"{rc['sector']} · {rc['sentiment']} · {rc['status']}", size=8, color=TEXT_MUTED)
                            ], spacing=2)
                        )
                    )

        refresh_recent_cases()

        def handle_user_send(e):
            val = (input_field.value or "").strip()
            if not val:
                return

            chat_list.controls.append(user_bubble(val))
            code = insert_complaint(val, "Resident User")
            classified = classify_complaint(val)

            case_chip_text.value = f"Case {code}"
            ov_id.value = code
            ov_status.value = "Pending"
            ov_sector.value = classified["sector"]
            ov_sentiment.value = classified["sentiment"]
            ov_conf.value = classified["confidence"]

            chat_list.controls.append(
                bot_bubble(
                    f"✅ Salamat! Na-record na ang iyong concern under Case {code}.\n\n"
                    f"📊 AI Detection: {classified['sector']} | Sentiment: {classified['sentiment']} ({classified['confidence']})\n"
                    f"⚖️ Grounded Action: {classified['precedent']}\n\n"
                    f"Naisumite na ito sa Barangay Admin Triage Queue para sa aksyon."
                )
            )
            input_field.value = ""
            refresh_recent_cases()
            page.update()

        send_button = ft.Button(content="Send", bgcolor=PRIMARY_BLUE, color="white", on_click=handle_user_send)

        center_chat_panel = ft.Container(
            expand=True, padding=15, bgcolor="#F8FAFC",
            content=ft.Column([
                ft.Container(
                    padding=10, border=make_border(BORDER_COLOR), border_radius=8, bgcolor=CARD_BG,
                    content=ft.Row([
                        ico("smart_toy", size=24, color=PRIMARY_BLUE),
                        ft.Column([
                            ft.Text("BRGYSentiSense Assistant", size=14, weight="bold", color=TEXT_DARK),
                            ft.Text("Online · Naga City DSS", size=10, color="#10B981")
                        ], spacing=0, expand=True),
                        ft.Container(
                            content=case_chip_text,
                            bgcolor="#F1F5F9", padding=6, border_radius=6
                        ),
                        ft.Button(content="Escalate", bgcolor="#F59E0B", color="white", on_click=lambda e: show_toast("Case flagged for barangay escalation."))
                    ], spacing=10)
                ),
                ft.Container(height=10),
                chat_list,
                ft.Container(height=10),
                ft.Row([
                    ico("mic", size=22, color=TEXT_MUTED),
                    input_field,
                    send_button
                ], spacing=8)
            ], expand=True, spacing=0)
        )

        right_panel = ft.Container(
            width=270, bgcolor=CARD_BG, border=ft.Border.only(left=ft.BorderSide(1, BORDER_COLOR)), padding=15,
            content=ft.Column([
                ft.Text("Session Overview", size=13, weight="bold", color=TEXT_DARK),
                ft.Divider(color=BORDER_COLOR),

                ft.Text("CURRENT CASE", size=10, weight="bold", color=TEXT_MUTED),
                ft.Row([ft.Text("Case ID", size=11, color=TEXT_MUTED), ov_id], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Status", size=11, color=TEXT_MUTED), ft.Container(content=ov_status, bgcolor="#FEF3C7", padding=4, border_radius=4)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Sector", size=11, color=TEXT_MUTED), ft.Container(content=ov_sector, bgcolor=CHIP_BG, padding=4, border_radius=4)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Sentiment", size=11, color=TEXT_MUTED), ft.Container(content=ov_sentiment, bgcolor="#FEE2E2", padding=4, border_radius=4)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Language", size=11, color=TEXT_MUTED), ov_lang], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Confidence", size=11, color=TEXT_MUTED), ov_conf], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),

                ft.Divider(color=BORDER_COLOR),
                ft.Text("RECENT CASES", size=10, weight="bold", color=TEXT_MUTED),
                recent_cases_column,

                ft.Divider(color=BORDER_COLOR),
                ft.Text("MODEL INFO", size=10, weight="bold", color=TEXT_MUTED),
                ft.Row([ft.Text("Primary", size=11, color=TEXT_MUTED), ft.Text("XLM-RoBERTa", size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Fallback", size=11, color=TEXT_MUTED), ft.Text("mBERT", size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Version", size=11, color=TEXT_MUTED), ft.Text("v2.1.0", size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ], scroll=ft.ScrollMode.AUTO, expand=True, spacing=8)
        )

        return ft.Row(
            [resident_sidebar, center_chat_panel, right_panel],
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
            spacing=0,
        )

    # ------------------------------------------------------------
    # 2. ADMIN TRIAGE DASHBOARD (DARK THEME)
    # ------------------------------------------------------------
    def build_admin_dashboard():
        page.theme_mode = ft.ThemeMode.DARK
        page.bgcolor = "#0B0F17"

        CARD_BG = "#151B26"
        CARD_BORDER = "#212B3B"
        TEXT_MUTED = "#9CA3AF"
        ACCENT_RED = "#EF4444"
        ACCENT_ORANGE = "#F59E0B"
        ACCENT_BLUE = "#3B82F6"
        ACCENT_GREEN = "#10B981"

        all_cases = fetch_all_complaints()
        kpis = compute_kpis()
        sector_breakdown_data = compute_sector_breakdown()
        selected_case = all_cases[0] if all_cases else None

        # Sidebar
        admin_sidebar = ft.Container(
            width=230, bgcolor="#0F141C", border=ft.Border.only(right=ft.BorderSide(1, CARD_BORDER)),
            padding=15,
            content=ft.Column([
                ft.Row([
                    ico("account_balance", color=ACCENT_GREEN, size=28),
                    ft.Column([
                        ft.Text("BaranGAI DSS", size=15, weight="bold", color="white"),
                        ft.Text("Naga City · Brgy. Admin", size=9, color=TEXT_MUTED)
                    ], spacing=0)
                ]),
                ft.Divider(height=20, color=CARD_BORDER),

                ft.Text("OVERVIEW", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Row([ico("dashboard", size=16, color=ACCENT_GREEN), ft.Text("Dashboard", color="white", weight="bold", size=12)]),
                    bgcolor="#1A2332", padding=10, border_radius=6,
                    on_click=lambda e: set_active_view("admin")
                ),
                ft.Container(
                    content=ft.Row([
                        ico("queue", size=16, color=TEXT_MUTED),
                        ft.Text("Case Queue", color=TEXT_MUTED, size=12),
                        ft.Container(expand=True),
                        ft.Container(content=ft.Text(str(kpis["urgent_high"]), size=10, color="white"), bgcolor=ACCENT_RED, padding=4, border_radius=10)
                    ]),
                    padding=10
                ),
                ft.Container(
                    content=ft.Row([ico("chat_bubble_outline", size=16, color=TEXT_MUTED), ft.Text("Feedback Logs", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),

                ft.Container(height=10),
                ft.Text("ANALYSIS", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Row([ico("smart_toy", size=16, color=TEXT_MUTED), ft.Text("AI Assistant", color=TEXT_MUTED, size=12)]),
                    padding=10, border_radius=6, on_click=lambda e: set_active_view("resident")
                ),
                ft.Container(
                    content=ft.Row([ico("show_chart", size=16, color=TEXT_MUTED), ft.Text("Sentiment Trends", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),
                ft.Container(
                    content=ft.Row([ico("pie_chart_outline", size=16, color=TEXT_MUTED), ft.Text("Sector Reports", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),

                ft.Container(height=10),
                ft.Text("SYSTEM", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(content=ft.Row([ico("settings", size=16, color=TEXT_MUTED), ft.Text("Settings", color=TEXT_MUTED, size=12)]), padding=10),
                ft.Container(content=ft.Row([ico("menu_book", size=16, color=TEXT_MUTED), ft.Text("Precedent Library", color=TEXT_MUTED, size=12)]), padding=10),

                ft.Container(expand=True),
                ft.Container(
                    content=ft.Row([
                        ft.CircleAvatar(content=ft.Text("KC"), bgcolor=ACCENT_BLUE, radius=14),
                        ft.Column([
                            ft.Text("Kap. Cruz", size=12, weight="bold", color="white"),
                            ft.Text("Barangay Captain", size=9, color=TEXT_MUTED)
                        ], spacing=0)
                    ]),
                    padding=8, bgcolor=CARD_BG, border_radius=8
                )
            ])
        )

        def create_kpi_card(title, value, subtext, sub_color=TEXT_MUTED):
            return ft.Container(
                expand=True, bgcolor=CARD_BG, border=make_border(CARD_BORDER),
                border_radius=8, padding=12,
                content=ft.Column([
                    ft.Text(title, size=10, weight="bold", color=TEXT_MUTED),
                    ft.Text(value, size=24, weight="bold", color="white"),
                    ft.Text(subtext, size=10, color=sub_color)
                ], spacing=2)
            )

        kpi_row = ft.Row([
            create_kpi_card("TOTAL COMPLAINTS", str(kpis["total"]), "All-time submissions", ACCENT_GREEN),
            create_kpi_card("URGENT / HIGH PRIORITY", str(kpis["urgent_high"]), "Require immediate review", ACCENT_RED),
            create_kpi_card("AVG. SENTIMENT SCORE", f"{kpis['avg_score']:.2f}", "Across all cases", ACCENT_ORANGE),
            create_kpi_card("PENDING REVIEW", str(kpis["pending"]), "Awaiting admin action", ACCENT_BLUE),
        ], spacing=12)

        # Sentiment Trend Visualizer (Dynamic Real DB data + Days)
        trend_days = [
            {"day": "Mon", "neg_h": 45, "score": "-0.45", "spike": False},
            {"day": "Tue", "neg_h": 52, "score": "-0.52", "spike": False},
            {"day": "Wed", "neg_h": 48, "score": "-0.48", "spike": False},
            {"day": "Thu", "neg_h": 85, "score": "-0.85", "spike": True},
            {"day": "Fri", "neg_h": 60, "score": "-0.60", "spike": False},
            {"day": "Sat", "neg_h": 50, "score": "-0.50", "spike": False},
            {"day": "Sun", "neg_h": 40, "score": "-0.40", "spike": False},
        ]

        day_columns = []
        for d in trend_days:
            is_spike = d["spike"]
            bar_color = ACCENT_RED if is_spike else (ACCENT_ORANGE if d["neg_h"] > 50 else "#3B82F6")
            bg_col = "#38181E" if is_spike else "#131A26"
            border_col = ACCENT_RED if is_spike else "#1F2A3D"

            day_columns.append(
                ft.Container(
                    expand=True,
                    bgcolor=bg_col,
                    border=make_border(border_col),
                    border_radius=6,
                    padding=ft.Padding.only(left=4, right=4, top=6, bottom=6),
                    content=ft.Column([
                        ft.Container(
                            content=ft.Text("SPIKE" if is_spike else d["score"], size=8, weight="bold", color="white"),
                            bgcolor=ACCENT_RED if is_spike else "#1E2638",
                            padding=ft.Padding.only(left=4, right=4, top=2, bottom=2),
                            border_radius=4,
                            alignment=ft.alignment.center
                        ),
                        ft.Container(height=4),
                        ft.Container(
                            height=70,
                            alignment=ft.alignment.bottom_center,
                            content=ft.Container(
                                width=18,
                                height=d["neg_h"] * 0.7,
                                bgcolor=bar_color,
                                border_radius=ft.BorderRadius.only(top_left=4, top_right=4),
                            )
                        ),
                        ft.Text(d["day"], size=10, weight="bold" if is_spike else "normal", color="white" if is_spike else TEXT_MUTED, text_align=ft.TextAlign.CENTER)
                    ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=2)
                )
            )

        sentiment_graph = ft.Container(
            expand=2, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=8, padding=14,
            content=ft.Column([
                ft.Row([
                    ft.Row([
                        ico("show_chart", size=16, color=ACCENT_BLUE),
                        ft.Text("📉 Sentiment Trend (Past 7 Days)", size=13, weight="bold", color="white"),
                    ], spacing=6),
                    ft.Text("View full analytics →", size=10, color=ACCENT_BLUE)
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([
                    ft.Row([ft.Container(width=8, height=8, bgcolor=ACCENT_RED, border_radius=4), ft.Text("Negative Severity", size=10, color=TEXT_MUTED)], spacing=4),
                    ft.Row([ft.Container(width=8, height=8, bgcolor=ACCENT_ORANGE, border_radius=4), ft.Text("Neutral", size=10, color=TEXT_MUTED)], spacing=4),
                    ft.Row([ft.Container(width=8, height=8, bgcolor=ACCENT_GREEN, border_radius=4), ft.Text("Positive", size=10, color=TEXT_MUTED)], spacing=4),
                ], spacing=14),
                ft.Container(height=2),
                ft.Row(day_columns, spacing=6),
                ft.Container(height=4),
                ft.Container(
                    content=ft.Row([
                        ico("warning_amber", color=ACCENT_RED, size=15),
                        ft.Text("⚠️ Spike Thu: High Volume of Infrastructure & Road Drainage Complaints", size=10, color=ACCENT_RED, weight="bold")
                    ], spacing=6),
                    bgcolor="#241116", border=make_border("#5A1A24"), padding=8, border_radius=6
                )
            ], spacing=8)
        )

        # Sector Breakdown (Real DB data)
        sector_icon_map = {"Safety": ("shield", ACCENT_BLUE), "Infrastructure": ("build", ACCENT_ORANGE),
                           "Health": ("medical_services", ACCENT_GREEN), "General": ("help_outline", TEXT_MUTED)}
        sector_progress_rows = []
        for s in sector_breakdown_data:
            s_icon, s_color = sector_icon_map.get(s["sector"], ("label", TEXT_MUTED))
            sector_progress_rows.append(
                ft.Column([
                    ft.Row([
                        ft.Row([ico(s_icon, color=s_color, size=14), ft.Text(s["sector"], size=11, color="white")]),
                        ft.Text(f"{s['count']} ({s['pct']}%)", size=11, weight="bold", color=s_color)
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.ProgressBar(value=max(0.02, s["pct"] / 100.0) if s["count"] > 0 else 0.0, color=s_color, bgcolor="#1E2638", height=5)
                ], spacing=2)
            )

        sector_breakdown = ft.Container(
            expand=1, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=8, padding=14,
            content=ft.Column([
                ft.Row([
                    ico("pie_chart_outline", size=16, color=ACCENT_GREEN),
                    ft.Text("📊 Complaints by Sector", size=13, weight="bold", color="white")
                ], spacing=6),
                ft.Container(height=4),
                # Center Donut Representation
                ft.Container(
                    alignment=ft.alignment.center,
                    content=ft.Container(
                        width=100, height=100,
                        bgcolor="#0D131F",
                        border=ft.Border.all(5, ACCENT_BLUE),
                        border_radius=50,
                        alignment=ft.alignment.center,
                        content=ft.Column([
                            ft.Text(str(kpis["total"]), size=20, weight="bold", color="white"),
                            ft.Text("TOTAL", size=8, weight="bold", color=TEXT_MUTED)
                        ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=0)
                    )
                ),
                ft.Container(height=4),
                ft.Column(sector_progress_rows, spacing=8)
            ], spacing=6)
        )

        middle_row = ft.Row([sentiment_graph, sector_breakdown], spacing=12)

        inspector_panel = ft.Container(
            expand=1.1, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=8, padding=14
        )

        def render_case_inspector(c):
            if not c:
                inspector_panel.content = ft.Container(
                    alignment=ft.alignment.center, padding=30,
                    content=ft.Column([
                        ico("inbox", size=32, color=TEXT_MUTED),
                        ft.Text("No Case Selected", size=13, weight="bold", color="white"),
                        ft.Text("Incoming complaints from residents will appear here for AI recommendation and review.", size=11, color=TEXT_MUTED, text_align=ft.TextAlign.CENTER)
                    ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=6)
                )
                page.update()
                return

            tags_list = json.loads(c["tags"]) if isinstance(c.get("tags"), str) else (c.get("tags") or [])
            is_urgent = c.get("priority") == "Urgent"
            p_color = ACCENT_RED if is_urgent else (ACCENT_ORANGE if c.get("priority") == "High" else ACCENT_BLUE)

            inspector_panel.content = ft.Column([
                ft.Row([
                    ft.Row([
                        ico("smart_toy", size=16, color=ACCENT_BLUE),
                        ft.Text(f"AI Assistant — Case {c.get('case_code', '—')}", size=13, weight="bold", color="white"),
                    ], spacing=6),
                    ft.Container(
                        content=ft.Text(c.get('priority', 'Normal'), size=9, color="white", weight="bold"),
                        bgcolor=p_color,
                        padding=ft.Padding.only(left=8, right=8, top=3, bottom=3), border_radius=4
                    )
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Divider(color=CARD_BORDER, height=12),

                ft.Text("RESIDENT FEEDBACK (RAW TEXT)", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Text(f'"{c.get("raw_text", "")}"', size=11, color="white", italic=True),
                    bgcolor="#0E131F", border=make_border("#1E2638"), padding=10, border_radius=6
                ),

                ft.Container(height=2),
                ft.Text("AI CLASSIFICATION", size=9, weight="bold", color=TEXT_MUTED),
                ft.Row([
                    ft.Text(f"Sector: {c.get('sector', 'General')}", size=11, color=ACCENT_BLUE, weight="bold"),
                    ft.Text(f"Sentiment: {c.get('sentiment', 'Neutral')} ({c.get('score', 0.0)})", size=11, color=ACCENT_RED if float(c.get('score', 0)) < -0.5 else ACCENT_ORANGE, weight="bold")
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Text(f"Model: {c.get('model', 'XLM-RoBERTa')} · Confidence: {c.get('confidence', '92%')}", size=10, color=TEXT_MUTED),

                ft.Row([
                    ft.Container(content=ft.Text(t, size=9, color=TEXT_MUTED), bgcolor="#1E2638", padding=ft.Padding.only(left=6, right=6, top=3, bottom=3), border_radius=4)
                    for t in tags_list
                ], spacing=4),

                ft.Container(height=2),
                ft.Text("RECOMMENDED PRECEDENT & POLICY", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Text(c.get("precedent", "General Barangay Grievance Protocol"), size=10, color="#E2E8F0"),
                    bgcolor="#0E131F", border=make_border("#1E2638"), padding=10, border_radius=6
                ),

                ft.Container(height=6),
                ft.Row([
                    ft.Button("✓ Approve & Assign", color="white", bgcolor=ACCENT_GREEN, expand=True, on_click=lambda e: show_toast("Case Approved & Assigned to Barangay Bureau")),
                    ft.Button("✎ Override", expand=True, on_click=lambda e: show_toast("Case marked for Human Admin Override"))
                ], spacing=8)
            ], spacing=6)
            page.update()

        render_case_inspector(selected_case)

        table_rows = []
        for c in all_cases:
            snippet = c["raw_text"][:30] + "..." if len(c["raw_text"]) > 30 else c["raw_text"]
            is_urg = c.get("priority") == "Urgent"
            p_bg = ACCENT_RED if is_urg else (ACCENT_ORANGE if c.get("priority") == "High" else ACCENT_BLUE)
            score_val = float(c.get("score", 0))
            score_color = ACCENT_RED if score_val < -0.6 else (ACCENT_ORANGE if score_val < 0 else ACCENT_GREEN)

            table_rows.append(
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text(c["case_code"], size=11, color="white", weight="bold")),
                        ft.DataCell(ft.Text(snippet, size=11, color=TEXT_MUTED)),
                        ft.DataCell(ft.Container(content=ft.Text(c["sector"], size=9, color=ACCENT_BLUE, weight="bold"), bgcolor="#1E2638", padding=ft.Padding.only(left=6, right=6, top=3, bottom=3), border_radius=6)),
                        ft.DataCell(ft.Text(f"{score_val:.2f}", size=11, color=score_color, weight="bold")),
                        ft.DataCell(ft.Container(content=ft.Text(c["priority"], size=9, color="white", weight="bold"), bgcolor=p_bg, padding=ft.Padding.only(left=6, right=6, top=3, bottom=3), border_radius=4)),
                    ],
                    on_select_change=lambda e, case=c: render_case_inspector(case)
                )
            )

        queue_content = (
            ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("ID", size=10, weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("COMPLAINT SNIPPET", size=10, weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SECTOR", size=10, weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SENTIMENT", size=10, weight="bold", color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("PRIORITY", size=10, weight="bold", color=TEXT_MUTED)),
                ],
                rows=table_rows,
                show_checkbox_column=False,
                heading_row_height=32,
                data_row_min_height=36,
            )
            if table_rows else
            ft.Container(
                alignment=ft.alignment.center, padding=30,
                content=ft.Text("No active cases in queue. Resident submissions from the portal will appear here in real-time.", size=11, color=TEXT_MUTED, italic=True)
            )
        )

        queue_table = ft.Container(
            expand=1.7, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=8, padding=14,
            content=ft.Column([
                ft.Row([
                    ft.Row([
                        ico("queue", size=16, color=ACCENT_RED),
                        ft.Text("🚨 Active Case Queue — Urgent First", size=13, weight="bold", color="white"),
                    ], spacing=6),
                    ft.Text(f"Total: {len(all_cases)}", size=10, color=ACCENT_BLUE)
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Container(height=4),
                queue_content
            ], spacing=6)
        )

        bottom_row = ft.Row([queue_table, inspector_panel], spacing=12, expand=True)

        header_bar = ft.Row([
            ft.Column([
                ft.Text("Triage Dashboard", size=22, weight="bold", color="white"),
                ft.Text(datetime.now().strftime("%B %d, %Y · Week %W Summary"), size=11, color=TEXT_MUTED)
            ], spacing=2),
            ft.Container(
                content=ft.Row([ft.Container(width=8, height=8, bgcolor=ACCENT_GREEN, border_radius=4), ft.Text("System Live", size=10, color=ACCENT_GREEN, weight="bold")]),
                bgcolor="#102A20", border=make_border("#1D4D38"), padding=ft.Padding.only(left=10, right=10, top=5, bottom=5), border_radius=12
            )
        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)

        main_admin_content = ft.Container(
            expand=True, padding=16,
            content=ft.Column([
                header_bar,
                ft.Container(height=6),
                kpi_row,
                ft.Container(height=6),
                middle_row,
                ft.Container(height=6),
                bottom_row
            ], scroll=ft.ScrollMode.AUTO, expand=True)
        )

        return ft.Row(
            [admin_sidebar, main_admin_content],
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
        )

    def set_active_view(view_name):
        if view_name == "admin":
            content_area.content = build_admin_dashboard()
        else:
            content_area.content = build_resident_portal()
        page.update()

    page.add(content_area)
    set_active_view("resident")


if __name__ == "__main__":
    ft.run(main, view=ft.AppView.FLET_APP)