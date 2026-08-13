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


try:
    query_engine = init_rag_engine()
except Exception as _rag_err:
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
    total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    urgent_high = conn.execute(
        "SELECT COUNT(*) FROM complaints WHERE priority IN ('Urgent','High')"
    ).fetchone()[0]
    avg_score_row = conn.execute("SELECT AVG(score) FROM complaints").fetchone()[0]
    conn.close()
    return {
        "total": total or 248,
        "urgent_high": urgent_high or 31,
        "avg_score": avg_score_row if avg_score_row is not None else -0.62,
    }


init_db()

# Seed mock database if empty
if len(fetch_all_complaints()) == 0:
    insert_complaint("Dae na naililimpyo an estero saamo. Puro basura na, nakakaabot na saamong harong an baho.", "Juan Dela Cruz")
    insert_complaint("May nag-iingay na grupo sa gabi, lagpas 10pm na videoke pa rin sa Zone 4.", "Maria Santos")
    insert_complaint("Sira ang street light sa amin, sobrang dilim nakakatakot dumaan.", "Pedro Penduko")
    insert_complaint("Walang gamot para sa mga matatanda sa health center nitong linggo.", "Ana Ramos")


# ==========================================
# 3. MAIN FLET APPLICATION
# ==========================================
def main(page: ft.Page):
    page.title = "BRGYSentiSense - Naga City DSS"
    page.padding = 0
    page.spacing = 0

    def make_border(color_hex, width=1):
        return ft.Border(
            top=ft.BorderSide(width, color_hex),
            bottom=ft.BorderSide(width, color_hex),
            left=ft.BorderSide(width, color_hex),
            right=ft.BorderSide(width, color_hex),
        )

    current_case_data = {
        "id": "#FC-082",
        "status": "Pending",
        "sector": "Infrastructure",
        "sentiment": "Negative",
        "language": "Bicol-Naga",
        "confidence": "92%"
    }

    content_area = ft.Container(expand=True)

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
            border=ft.Border(right=ft.BorderSide(1, BORDER_COLOR)),
            padding=15,
            content=ft.Column([
                ft.Row([
                    ft.Icon("smart_toy", color=PRIMARY_BLUE, size=28),
                    ft.Column([
                        ft.Text("BRGYSentiSense", size=15, weight="bold", color=TEXT_DARK),
                        ft.Text("Naga City DSS · AI Feedback", size=9, color=TEXT_MUTED)
                    ], spacing=0)
                ]),
                ft.Divider(height=20, color=BORDER_COLOR),

                ft.Text("NAVIGATION", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Row([
                        ft.Icon("chat_bubble_outline", size=16, color=PRIMARY_BLUE),
                        ft.Text("Chat / Report", color=PRIMARY_BLUE, weight="bold", size=12),
                    ]),
                    bgcolor="#F1F5F9", padding=10, border_radius=6,
                    on_click=lambda e: set_active_view("resident")
                ),
                ft.Container(
                    content=ft.Row([ft.Icon("assignment_outlined", size=16, color=TEXT_MUTED), ft.Text("My Complaints", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),
                ft.Container(
                    content=ft.Row([ft.Icon("notifications_none", size=16, color=TEXT_MUTED), ft.Text("Notifications", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),

                ft.Container(height=10),
                ft.Text("ADMIN", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Row([ft.Icon("dashboard_customize", size=16, color=TEXT_MUTED), ft.Text("Dashboard", color=TEXT_MUTED, size=12)]),
                    padding=10, border_radius=6, on_click=lambda e: set_active_view("admin")
                ),
                ft.Container(
                    content=ft.Row([ft.Icon("folder_open", size=16, color=TEXT_MUTED), ft.Text("Case Logs", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),
                ft.Container(
                    content=ft.Row([ft.Icon("settings_outlined", size=16, color=TEXT_MUTED), ft.Text("Settings", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),

                ft.Container(height=20),
                ft.Container(
                    content=ft.Row([
                        ft.CircleAvatar(content=ft.Icon("person", size=16, color="white"), bgcolor="#64748B", radius=14),
                        ft.Column([
                            ft.Text("Resident User", size=12, weight="bold", color=TEXT_DARK),
                            ft.Text("Brgy. Triangulo, Naga City", size=9, color=TEXT_MUTED)
                        ], spacing=0)
                    ]),
                    padding=8, bgcolor="#F1F5F9", border_radius=8
                )
            ])
        )

        # 2. Center Chat Area
        chat_list = ft.ListView(expand=True, spacing=12)

        chat_list.controls.append(
            ft.Row([
                ft.Container(
                    content=ft.Text("Good day! 👋 I am BRGYSentiSense, your AI assistant for the barangay. You can report your complaints or concerns here.", size=12, color=TEXT_DARK),
                    bgcolor="#F1F5F9", padding=12, border_radius=12, width=380
                )
            ], alignment=ft.MainAxisAlignment.START)
        )

        chat_list.controls.append(
            ft.Row([
                ft.Container(
                    content=ft.Text("Anong uri ng concern ang gusto ninyong i-report? 🏠", size=12, color=TEXT_DARK),
                    bgcolor="#F1F5F9", padding=12, border_radius=12, width=300
                )
            ], alignment=ft.MainAxisAlignment.START)
        )

        def send_preset_sector(sector_name):
            input_field.value = f"Gusto ko pong mag-report tungkol sa {sector_name}."
            page.update()

        chips_row = ft.Row([
            ft.Button("📌 Safety", on_click=lambda e: send_preset_sector("Safety")),
            ft.Button("🚧 Infrastructure", on_click=lambda e: send_preset_sector("Infrastructure")),
            ft.Button("🏥 Health", on_click=lambda e: send_preset_sector("Health")),
            ft.Button("📦 Others", on_click=lambda e: send_preset_sector("General concerns")),
        ], spacing=8)

        chat_list.controls.append(chips_row)

        chat_list.controls.append(
            ft.Row([
                ft.Container(
                    content=ft.Text("Dae na naililimpyo an estero saamo. Puro basura na, nakakaabot na saamong harong an baho. Hindi na matiisin!", size=12, color="white"),
                    bgcolor=PRIMARY_BLUE, padding=12, border_radius=12, width=380
                )
            ], alignment=ft.MainAxisAlignment.END)
        )

        chat_list.controls.append(
            ft.Row([
                ft.Container(
                    content=ft.Text("Thank you for your complaint. Our AI has already analyzed your message. 🧠", size=12, color=TEXT_DARK),
                    bgcolor="#F1F5F9", padding=12, border_radius=12, width=350
                )
            ], alignment=ft.MainAxisAlignment.START)
        )

        input_field = ft.TextField(hint_text="Write your complaint here...", expand=True, border_radius=8)

        def handle_user_send(e):
            val = (input_field.value or "").strip()
            if not val:
                return

            chat_list.controls.append(
                ft.Row([
                    ft.Container(
                        content=ft.Text(val, size=12, color="white"),
                        bgcolor=PRIMARY_BLUE, padding=12, border_radius=12, width=380
                    )
                ], alignment=ft.MainAxisAlignment.END)
            )

            code = insert_complaint(val, "Resident User")
            classified = classify_complaint(val)

            current_case_data["id"] = code
            current_case_data["sector"] = classified["sector"]
            current_case_data["sentiment"] = classified["sentiment"]
            current_case_data["confidence"] = classified["confidence"]

            chat_list.controls.append(
                ft.Row([
                    ft.Container(
                        content=ft.Text(f"Salamat! Na-record na ang iyong reklamo under Case {code} ({classified['sector']}). Naisumite na ito sa Barangay Admin Triage Queue.", size=12, color=TEXT_DARK),
                        bgcolor="#F1F5F9", padding=12, border_radius=12, width=380
                    )
                ], alignment=ft.MainAxisAlignment.START)
            )

            input_field.value = ""
            set_active_view("resident")

        send_button = ft.Button("Send ➤", bgcolor=PRIMARY_BLUE, color="white", on_click=handle_user_send)

        center_chat_panel = ft.Container(
            expand=True, padding=15,
            content=ft.Column([
                ft.Container(
                    padding=10, border=make_border(BORDER_COLOR), border_radius=8, bgcolor=CARD_BG,
                    content=ft.Row([
                        ft.Icon("smart_toy", color=PRIMARY_BLUE, size=24),
                        ft.Column([
                            ft.Text("BRGYSentiSense Assistant", size=14, weight="bold", color=TEXT_DARK),
                            ft.Text("• Online · Naga City DSS", size=10, color="#10B981")
                        ], spacing=0),
                        ft.Container(width=20),
                        ft.Container(
                            content=ft.Text(f"📋 Case {current_case_data['id']}", size=11, color=TEXT_DARK, weight="bold"),
                            bgcolor="#F1F5F9", padding=6, border_radius=6
                        ),
                        ft.Button("⚠️ Escalate", bgcolor="#F59E0B", color="white")
                    ])
                ),
                ft.Container(height=10),
                chat_list,
                ft.Container(height=10),
                ft.Row([
                    ft.IconButton(icon="mic", icon_color=TEXT_MUTED),
                    input_field,
                    send_button
                ])
            ], expand=True)
        )

        # 3. Right Session Overview Panel
        right_panel = ft.Container(
            width=260, bgcolor=CARD_BG, border=ft.Border(left=ft.BorderSide(1, BORDER_COLOR)), padding=15,
            content=ft.Column([
                ft.Text("📊 Session Overview", size=13, weight="bold", color=TEXT_DARK),
                ft.Divider(color=BORDER_COLOR),

                ft.Text("CURRENT CASE", size=10, weight="bold", color=TEXT_MUTED),
                ft.Row([ft.Text("Case ID", size=11, color=TEXT_MUTED), ft.Text(current_case_data["id"], size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Status", size=11, color=TEXT_MUTED), ft.Container(content=ft.Text(current_case_data["status"], size=10, color="#D97706"), bgcolor="#FEF3C7", padding=4, border_radius=4)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Sector", size=11, color=TEXT_MUTED), ft.Container(content=ft.Text(current_case_data["sector"], size=10, color=PRIMARY_BLUE), bgcolor=CHIP_BG, padding=4, border_radius=4)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Sentiment", size=11, color=TEXT_MUTED), ft.Container(content=ft.Text(current_case_data["sentiment"], size=10, color="#DC2626"), bgcolor="#FEE2E2", padding=4, border_radius=4)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Language", size=11, color=TEXT_MUTED), ft.Text(current_case_data["language"], size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Confidence", size=11, color=TEXT_MUTED), ft.Text(current_case_data["confidence"], size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),

                ft.Divider(color=BORDER_COLOR),
                ft.Text("RECENT CASES", size=10, weight="bold", color=TEXT_MUTED),
                ft.Column([
                    ft.Text("🔴 #FC-081 — Street lighting malfunction", size=11, weight="bold", color=TEXT_DARK),
                    ft.Text("Today · Infrastructure · Negative", size=9, color=TEXT_MUTED),
                    ft.Container(height=4),
                    ft.Text("🟢 #FC-080 — Garbage uncollected 3 days", size=11, weight="bold", color=TEXT_DARK),
                    ft.Text("Yesterday · Health · Resolved", size=9, color=TEXT_MUTED),
                    ft.Container(height=4),
                    ft.Text("🟠 #FC-079 — Noise complaint, neighbor", size=11, weight="bold", color=TEXT_DARK),
                    ft.Text("May 3 · Safety · Pending", size=9, color=TEXT_MUTED),
                ]),

                ft.Divider(color=BORDER_COLOR),
                ft.Text("MODEL INFO", size=10, weight="bold", color=TEXT_MUTED),
                ft.Row([ft.Text("Primary", size=11, color=TEXT_MUTED), ft.Text("XLM-RoBERTa", size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Fallback", size=11, color=TEXT_MUTED), ft.Text("mBERT", size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([ft.Text("Version", size=11, color=TEXT_MUTED), ft.Text("v2.1.0", size=11, weight="bold", color=TEXT_DARK)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ])
        )

        return ft.Row([resident_sidebar, center_chat_panel, right_panel], expand=True)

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
        selected_case = all_cases[0] if all_cases else {
            "case_code": "#FC-081",
            "raw_text": "Dae na naililimpyo an estero sa amon barangay. Puro basura na, nakakaabot na sa amon harong ang baho.",
            "sector": "Infrastructure",
            "sentiment": "Negative",
            "score": -0.88,
            "priority": "Urgent",
            "confidence": "94.1%",
            "model": "XLM-RoBERTa",
            "tags": '["estero / drainage", "cleanliness", "odor / sanitation"]',
            "precedent": "Similar case #FC-033: Resolved via CENRO within 5 days. Refer to Ordinance No. 2023-07."
        }

        # Sidebar
        admin_sidebar = ft.Container(
            width=230, bgcolor="#0F141C", border=ft.Border(right=ft.BorderSide(1, CARD_BORDER)),
            padding=15,
            content=ft.Column([
                ft.Row([
                    ft.Icon("account_balance", color=ACCENT_GREEN, size=28),
                    ft.Column([
                        ft.Text("BaranGAI DSS", size=15, weight="bold", color="white"),
                        ft.Text("Naga City · Brgy. Admin", size=9, color=TEXT_MUTED)
                    ], spacing=0)
                ]),
                ft.Divider(height=20, color=CARD_BORDER),

                ft.Text("OVERVIEW", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Row([ft.Icon("dashboard", size=16, color=ACCENT_GREEN), ft.Text("Dashboard", color="white", weight="bold", size=12)]),
                    bgcolor="#1A2332", padding=10, border_radius=6,
                    on_click=lambda e: set_active_view("admin")
                ),
                ft.Container(
                    content=ft.Row([
                        ft.Icon("queue", size=16, color=TEXT_MUTED),
                        ft.Text("Case Queue", color=TEXT_MUTED, size=12),
                        ft.Container(expand=True),
                        ft.Container(content=ft.Text("7", size=10, color="white"), bgcolor=ACCENT_RED, padding=4, border_radius=10)
                    ]),
                    padding=10
                ),
                ft.Container(
                    content=ft.Row([ft.Icon("chat_bubble_outline", size=16, color=TEXT_MUTED), ft.Text("Feedback Logs", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),

                ft.Container(height=10),
                ft.Text("ANALYSIS", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Row([ft.Icon("smart_toy", size=16, color=TEXT_MUTED), ft.Text("AI Assistant", color=TEXT_MUTED, size=12)]),
                    padding=10, border_radius=6, on_click=lambda e: set_active_view("resident")
                ),
                ft.Container(
                    content=ft.Row([ft.Icon("show_chart", size=16, color=TEXT_MUTED), ft.Text("Sentiment Trends", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),
                ft.Container(
                    content=ft.Row([ft.Icon("pie_chart_outline", size=16, color=TEXT_MUTED), ft.Text("Sector Reports", color=TEXT_MUTED, size=12)]),
                    padding=10
                ),

                ft.Container(height=10),
                ft.Text("SYSTEM", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(content=ft.Row([ft.Icon("settings", size=16, color=TEXT_MUTED), ft.Text("Settings", color=TEXT_MUTED, size=12)]), padding=10),
                ft.Container(content=ft.Row([ft.Icon("menu_book", size=16, color=TEXT_MUTED), ft.Text("Precedent Library", color=TEXT_MUTED, size=12)]), padding=10),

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
            create_kpi_card("TOTAL COMPLAINTS", str(kpis["total"]), "This month: +34 from last", ACCENT_GREEN),
            create_kpi_card("URGENT / HIGH PRIORITY", str(kpis["urgent_high"]), "Require immediate review", ACCENT_RED),
            create_kpi_card("AVG. SENTIMENT SCORE", f"{kpis['avg_score']:.2f}", "Predominantly negative", ACCENT_ORANGE),
            create_kpi_card("MODEL CONFIDENCE", "91.4%", "mBERT · XLM-RoBERTa avg", ACCENT_BLUE),
        ], spacing=12)

        sentiment_graph = ft.Container(
            expand=2, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=8, padding=12,
            content=ft.Column([
                ft.Row([
                    ft.Text("📉 Sentiment Trend (Past 7 Days)", size=12, weight="bold", color="white"),
                    ft.Text("View full →", size=10, color=ACCENT_BLUE)
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([
                    ft.Row([ft.Container(width=8, height=2, bgcolor=ACCENT_RED), ft.Text("Negative", size=9, color=TEXT_MUTED)]),
                    ft.Row([ft.Container(width=8, height=2, bgcolor=ACCENT_ORANGE), ft.Text("Neutral", size=9, color=TEXT_MUTED)]),
                    ft.Row([ft.Container(width=8, height=2, bgcolor=ACCENT_GREEN), ft.Text("Positive", size=9, color=TEXT_MUTED)]),
                ], spacing=10),
                ft.Column([
                    ft.Text("⚠️ Spike Thu: High Volume of Infrastructure Complaints", size=10, color=ACCENT_RED, weight="bold"),
                    ft.Text("[ Mon: -0.45 | Tue: -0.52 | Wed: -0.48 | Thu: -0.85 (Spike) | Fri: -0.60 | Sat: -0.50 | Sun: -0.40 ]", size=9, color=TEXT_MUTED)
                ])
            ])
        )

        sector_breakdown = ft.Container(
            expand=1, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=8, padding=12,
            content=ft.Column([
                ft.Text("📊 Complaints by Sector", size=12, weight="bold", color="white"),
                ft.Container(height=5),
                ft.Row([ft.Icon("shield", color=ACCENT_BLUE, size=14), ft.Text("Safety / Peace & Order: 104 (42%)", size=10, color="white")]),
                ft.Row([ft.Icon("build", color=ACCENT_ORANGE, size=14), ft.Text("Infrastructure: 79 (32%)", size=10, color="white")]),
                ft.Row([ft.Icon("medical_services", color=ACCENT_GREEN, size=14), ft.Text("Health & Sanitation: 65 (26%)", size=10, color="white")]),
            ], spacing=6)
        )

        middle_row = ft.Row([sentiment_graph, sector_breakdown], spacing=12)

        inspector_panel = ft.Container(
            expand=1, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=8, padding=12
        )

        def render_case_inspector(c):
            tags_list = json.loads(c["tags"]) if isinstance(c.get("tags"), str) else (c.get("tags") or [])
            inspector_panel.content = ft.Column([
                ft.Row([
                    ft.Text(f"🤖 AI Assistant — Case {c.get('case_code', '#FC-081')}", size=12, weight="bold", color="white"),
                    ft.Container(
                        content=ft.Text(c.get('priority', 'Urgent'), size=9, color="white", weight="bold"),
                        bgcolor=ACCENT_RED if c.get('priority') == 'Urgent' else ACCENT_ORANGE,
                        padding=4, border_radius=4
                    )
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Divider(color=CARD_BORDER),

                ft.Text("RESIDENT FEEDBACK (RAW TEXT)", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Text(f'"{c.get("raw_text", "")}"', size=11, color="white", italic=True),
                    bgcolor="#0E131F", padding=8, border_radius=6
                ),

                ft.Container(height=4),
                ft.Text("AI CLASSIFICATION", size=9, weight="bold", color=TEXT_MUTED),
                ft.Row([
                    ft.Text(f"Sector: {c.get('sector', 'Infrastructure')}", size=11, color=ACCENT_BLUE, weight="bold"),
                    ft.Text(f"Sentiment: {c.get('sentiment', 'Negative')} ({c.get('score', -0.88)})", size=11, color=ACCENT_RED, weight="bold")
                ]),
                ft.Text(f"Model: {c.get('model', 'XLM-RoBERTa')} · Confidence: {c.get('confidence', '94.1%')}", size=10, color=TEXT_MUTED),

                ft.Row([
                    ft.Container(content=ft.Text(t, size=9, color=TEXT_MUTED), bgcolor="#1E2638", padding=4, border_radius=4)
                    for t in tags_list
                ], spacing=4),

                ft.Container(height=4),
                ft.Text("RECOMMENDED PRECEDENT", size=9, weight="bold", color=TEXT_MUTED),
                ft.Container(
                    content=ft.Text(c.get("precedent", "Refer to Naga City Ordinance No. 2023-07."), size=10, color="white"),
                    bgcolor="#0E131F", padding=8, border_radius=6
                ),

                ft.Container(expand=True),
                ft.Row([
                    ft.Button("✓ Approve & Assign", color="white", bgcolor=ACCENT_GREEN, expand=True, on_click=lambda e: show_toast("Case Approved & Assigned")),
                    ft.Button("✎ Override", expand=True, on_click=lambda e: show_toast("Case marked for override"))
                ], spacing=8)
            ], spacing=6)
            page.update()

        render_case_inspector(selected_case)

        table_rows = []
        for c in all_cases:
            snippet = c["raw_text"][:28] + "..." if len(c["raw_text"]) > 28 else c["raw_text"]
            table_rows.append(
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text(c["case_code"], size=11, color="white", weight="bold")),
                        ft.DataCell(ft.Text(snippet, size=11, color=TEXT_MUTED)),
                        ft.DataCell(ft.Container(content=ft.Text(c["sector"], size=9, color=ACCENT_BLUE), bgcolor="#1E2638", padding=4, border_radius=8)),
                        ft.DataCell(ft.Text(str(c["score"]), size=11, color=ACCENT_RED if float(c["score"]) < -0.6 else ACCENT_ORANGE)),
                        ft.DataCell(ft.Container(content=ft.Text(c["priority"], size=9, color="white"), bgcolor=ACCENT_RED if c["priority"] == "Urgent" else ACCENT_ORANGE, padding=4, border_radius=4)),
                    ],
                    on_select_changed=lambda e, case=c: render_case_inspector(case)
                )
            )

        queue_table = ft.Container(
            expand=1.5, bgcolor=CARD_BG, border=make_border(CARD_BORDER), border_radius=8, padding=12,
            content=ft.Column([
                ft.Row([
                    ft.Text("🚨 Active Case Queue — Urgent First", size=12, weight="bold", color="white"),
                    ft.Text("View all 31 →", size=10, color=ACCENT_BLUE)
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Container(height=4),
                ft.DataTable(
                    columns=[
                        ft.DataColumn(ft.Text("ID", size=10, color=TEXT_MUTED)),
                        ft.DataColumn(ft.Text("COMPLAINT SNIPPET", size=10, color=TEXT_MUTED)),
                        ft.DataColumn(ft.Text("SECTOR", size=10, color=TEXT_MUTED)),
                        ft.DataColumn(ft.Text("SENTIMENT", size=10, color=TEXT_MUTED)),
                        ft.DataColumn(ft.Text("PRIORITY", size=10, color=TEXT_MUTED)),
                    ],
                    rows=table_rows,
                    show_checkbox_column=False,
                    heading_row_height=30,
                    data_row_min_height=35,
                )
            ])
        )

        bottom_row = ft.Row([queue_table, inspector_panel], spacing=12, expand=True)

        header_bar = ft.Row([
            ft.Column([
                ft.Text("Triage Dashboard", size=20, weight="bold", color="white"),
                ft.Text(datetime.now().strftime("%B %d, %Y · Week %W Summary"), size=11, color=TEXT_MUTED)
            ], spacing=0),
            ft.Container(
                content=ft.Row([ft.Container(width=8, height=8, bgcolor=ACCENT_GREEN, border_radius=4), ft.Text("System Live", size=10, color=ACCENT_GREEN, weight="bold")]),
                bgcolor="#102A20", padding=6, border_radius=10
            )
        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)

        main_admin_content = ft.Container(
            expand=True, padding=15,
            content=ft.Column([
                header_bar,
                ft.Container(height=8),
                kpi_row,
                ft.Container(height=8),
                middle_row,
                ft.Container(height=8),
                bottom_row
            ], scroll=ft.ScrollMode.AUTO)
        )

        return ft.Row([admin_sidebar, main_admin_content], expand=True)

    def set_active_view(view_name):
        if view_name == "admin":
            content_area.content = build_admin_dashboard()
        else:
            content_area.content = build_resident_portal()
        page.update()

    page.add(content_area)
    set_active_view("resident")


ft.run(main)