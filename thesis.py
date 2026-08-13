import os
import asyncio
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

query_engine = init_rag_engine()

# Mock dataset for initial dashboard load
MOCK_CASES = [
    {
        "id": "#FC-081",
        "raw_text": "Dae na naililimpyo an estero sa amon barangay. Puro basura na, nakakaabot na sa amon harong ang baho.",
        "sector": "Infrastructure",
        "sentiment": "Negative",
        "score": "-0.88",
        "priority": "Urgent",
        "confidence": "94.1%",
        "model": "XLM-RoBERTa",
        "tags": ["estero / drainage", "cleanliness", "odor / sanitation"],
        "precedent": "Ordinance No. 2023-07 (Solid Waste Management)"
    },
    {
        "id": "#FC-079",
        "raw_text": "May nag-iingay na grupo sa gabi, lagpas 10pm na videoke pa rin sa Zone 4.",
        "sector": "Safety",
        "sentiment": "Negative",
        "score": "-0.75",
        "priority": "Urgent",
        "confidence": "91.8%",
        "model": "mBERT",
        "tags": ["noise pollution", "late night", "summons"],
        "precedent": "Ordinance No. 2004-039 (Anti-Noise Pollution)"
    },
    {
        "id": "#FC-075",
        "raw_text": "Sira ang street light sa amin, sobrang dilim nakakatakot dumaan.",
        "sector": "Infrastructure",
        "sentiment": "Negative",
        "score": "-0.62",
        "priority": "High",
        "confidence": "89.5%",
        "model": "XLM-RoBERTa",
        "tags": ["streetlights", "safety", "darkness"],
        "precedent": "Infrastructure Maintenance Protocol 2022"
    },
    {
        "id": "#FC-072",
        "raw_text": "Walang gamot para sa mga matatanda sa health center nitong linggo.",
        "sector": "Health",
        "sentiment": "Negative",
        "score": "-0.55",
        "priority": "High",
        "confidence": "92.0%",
        "model": "mBERT",
        "tags": ["medicine supply", "senior citizens", "health center"],
        "precedent": "City Health Ordinance No. 2019-011"
    }
]

# ==========================================
# 2. FLET DASHBOARD IMPLEMENTATION
# ==========================================
def main(page: ft.Page):
    page.title = "BaranGAI DSS - Triage Dashboard"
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

    selected_case = MOCK_CASES[0]

    # Helper function for notifications
    def show_toast(msg):
        page.open(ft.SnackBar(content=ft.Text(msg)))

    # --- UI COMPONENTS ---

    # 1. Left Sidebar
    sidebar = ft.Container(
        width=240,
        bgcolor="#0F141C",
        border=ft.Border.only(right=ft.BorderSide(1, CARD_BORDER)),
        padding=15,
        content=ft.Column([
            # Branding
            ft.Row([
                ft.Icon("account_balance", color=ACCENT_GREEN, size=28),
                ft.Column([
                    ft.Text("BaranGAI DSS", size=16, weight="bold", color="white"),
                    ft.Text("Naga City · Brgy. Admin", size=11, color=TEXT_MUTED)
                ], spacing=1)
            ]),
            ft.Divider(height=20, color=CARD_BORDER),

            # Nav Section: Overview
            ft.Text("OVERVIEW", size=10, weight="bold", color=TEXT_MUTED),
            ft.Container(
                content=ft.Row([ft.Icon("dashboard", size=18, color=ACCENT_GREEN), ft.Text("Dashboard", color="white", weight="bold")]),
                bgcolor="#1A2332", padding=10, border_radius=6
            ),
            ft.Container(
                content=ft.Row([
                    ft.Icon("queue", size=18, color=TEXT_MUTED),
                    ft.Text("Case Queue", color=TEXT_MUTED),
                    ft.Container(
                        content=ft.Text("7", size=10, color="white"),
                        bgcolor=ACCENT_RED,
                        padding=ft.Padding.only(left=6, right=6, top=2, bottom=2),
                        border_radius=10
                    )
                ]),
                padding=10
            ),
            ft.Container(
                content=ft.Row([ft.Icon("chat_bubble_outline", size=18, color=TEXT_MUTED), ft.Text("Feedback Logs", color=TEXT_MUTED)]),
                padding=10
            ),

            ft.Container(height=10),
            # Nav Section: Analysis
            ft.Text("ANALYSIS", size=10, weight="bold", color=TEXT_MUTED),
            ft.Container(content=ft.Row([ft.Icon("smart_toy", size=18, color=TEXT_MUTED), ft.Text("AI Assistant", color=TEXT_MUTED)]), padding=10),
            ft.Container(content=ft.Row([ft.Icon("show_chart", size=18, color=TEXT_MUTED), ft.Text("Sentiment Trends", color=TEXT_MUTED)]), padding=10),
            ft.Container(content=ft.Row([ft.Icon("pie_chart_outline", size=18, color=TEXT_MUTED), ft.Text("Sector Reports", color=TEXT_MUTED)]), padding=10),

            ft.Container(height=10),
            # Nav Section: System
            ft.Text("SYSTEM", size=10, weight="bold", color=TEXT_MUTED),
            ft.Container(content=ft.Row([ft.Icon("settings", size=18, color=TEXT_MUTED), ft.Text("Settings", color=TEXT_MUTED)]), padding=10),
            ft.Container(content=ft.Row([ft.Icon("menu_book", size=18, color=TEXT_MUTED), ft.Text("Precedent Library", color=TEXT_MUTED)]), padding=10),

            ft.Container(expand=True),  # Spacer

            # Bottom User Card
            ft.Container(
                content=ft.Row([
                    ft.CircleAvatar(content=ft.Text("KC"), bgcolor=ACCENT_BLUE, radius=16),
                    ft.Column([
                        ft.Text("Kap. Cruz", size=13, weight="bold", color="white"),
                        ft.Text("Barangay Captain", size=10, color=TEXT_MUTED)
                    ], spacing=1)
                ]),
                padding=10, bgcolor=CARD_BG, border_radius=8
            )
        ])
    )

    # 2. KPI Cards Helper
    def create_kpi_card(title, value, subtext, sub_color=TEXT_MUTED):
        return ft.Container(
            expand=True,
            bgcolor=CARD_BG,
            border=ft.Border.all(1, CARD_BORDER),
            border_radius=8,
            padding=15,
            content=ft.Column([
                ft.Text(title, size=11, weight="bold", color=TEXT_MUTED),
                ft.Text(value, size=26, weight="bold", color="white"),
                ft.Text(subtext, size=11, color=sub_color)
            ], spacing=4)
        )

    kpi_row = ft.Row([
        create_kpi_card("TOTAL COMPLAINTS", "248", "This month: +34 from last", ACCENT_GREEN),
        create_kpi_card("URGENT / HIGH PRIORITY", "31", "Require immediate review", ACCENT_RED),
        create_kpi_card("AVG. SENTIMENT SCORE", "-0.62", "Predominantly negative", ACCENT_ORANGE),
        create_kpi_card("MODEL CONFIDENCE", "91.4%", "mBERT · XLM-RoBERTa avg", ACCENT_BLUE),
    ], spacing=15)

    # 3. Middle Section: Analytics Graphs
    sentiment_graph_card = ft.Container(
        expand=2,
        bgcolor=CARD_BG,
        border=ft.Border.all(1, CARD_BORDER),
        border_radius=8,
        padding=15,
        content=ft.Column([
            ft.Row([
                ft.Text("📈 Sentiment Trend (Past 7 Days)", size=13, weight="bold", color="white"),
                ft.Text("View full →", size=11, color=ACCENT_BLUE)
            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ft.Row([
                ft.Row([ft.Container(width=8, height=2, bgcolor=ACCENT_RED), ft.Text("Negative", size=10, color=TEXT_MUTED)]),
                ft.Row([ft.Container(width=8, height=2, bgcolor=ACCENT_ORANGE), ft.Text("Neutral", size=10, color=TEXT_MUTED)]),
                ft.Row([ft.Container(width=8, height=2, bgcolor=ACCENT_GREEN), ft.Text("Positive", size=10, color=TEXT_MUTED)]),
            ], spacing=15),
            ft.Container(height=10),
            ft.Container(
                height=110,
                alignment=ft.Alignment.CENTER,
                content=ft.Column([
                    ft.Text("⚠️ Spike Thu: High Volume of Infrastructure Complaints", size=11, color=ACCENT_RED, weight="bold"),
                    ft.Text("[ Mon: -0.45 | Tue: -0.52 | Wed: -0.48 | Thu: -0.85 (Spike) | Fri: -0.60 | Sat: -0.50 | Sun: -0.40 ]", size=10, color=TEXT_MUTED)
                ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER)
            )
        ])
    )

    sector_card = ft.Container(
        expand=1,
        bgcolor=CARD_BG,
        border=ft.Border.all(1, CARD_BORDER),
        border_radius=8,
        padding=15,
        content=ft.Column([
            ft.Text("📊 Complaints by Sector", size=13, weight="bold", color="white"),
            ft.Container(height=10),
            ft.Column([
                ft.Row([ft.Icon("shield", color=ACCENT_BLUE, size=16), ft.Text("Safety / Peace & Order: 104 (42%)", size=12, color="white")]),
                ft.Row([ft.Icon("build", color=ACCENT_ORANGE, size=16), ft.Text("Infrastructure: 79 (32%)", size=12, color="white")]),
                ft.Row([ft.Icon("medical_services", color=ACCENT_GREEN, size=16), ft.Text("Health & Sanitation: 65 (26%)", size=12, color="white")]),
            ], spacing=8)
        ])
    )

    middle_row = ft.Row([sentiment_graph_card, sector_card], spacing=15)

    # 4. Right Detail Inspector Panel (AI Assistant Case Detail)
    ai_inspector_container = ft.Container(
        expand=1,
        bgcolor=CARD_BG,
        border=ft.Border.all(1, CARD_BORDER),
        border_radius=8,
        padding=15
    )

    def build_inspector_column(case, precedent_text, is_loading):
        return ft.Column([
            ft.Row([
                ft.Text(f"🤖 AI Assistant — Case {case['id']}", size=13, weight="bold", color="white"),
                ft.Container(
                    content=ft.Text(case['priority'], size=10, color="white", weight="bold"),
                    bgcolor=ACCENT_RED if case['priority'] == "Urgent" else ACCENT_ORANGE,
                    padding=ft.Padding.only(left=8, right=8, top=3, bottom=3),
                    border_radius=4
                )
            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ft.Divider(color=CARD_BORDER),

            # Resident Raw Text Box
            ft.Text("RESIDENT FEEDBACK (RAW TEXT)", size=10, weight="bold", color=TEXT_MUTED),
            ft.Container(
                content=ft.Text(f'"{case["raw_text"]}"', size=12, color="white", italic=True),
                bgcolor="#0E131F", padding=10, border_radius=6
            ),

            # AI Classification Results
            ft.Container(height=8),
            ft.Text("AI CLASSIFICATION", size=10, weight="bold", color=TEXT_MUTED),
            ft.Row([
                ft.Text(f"Sector: {case['sector']}", size=12, color=ACCENT_BLUE, weight="bold"),
                ft.Text(f"Sentiment: {case['sentiment']} ({case['score']})", size=12, color=ACCENT_RED, weight="bold")
            ]),
            ft.Text(f"Model: {case['model']} · Confidence: {case['confidence']}", size=11, color=TEXT_MUTED),

            # Tags
            ft.Row([
                ft.Container(
                    content=ft.Text(tag, size=10, color=TEXT_MUTED),
                    bgcolor="#1E2638",
                    padding=ft.Padding.only(left=6, right=6, top=2, bottom=2),
                    border_radius=4
                )
                for tag in case['tags']
            ], spacing=5),

            # RAG Recommended Precedent & Guidance
            ft.Container(height=8),
            ft.Text("RECOMMENDED PRECEDENT & ORDINANCE ACTION", size=10, weight="bold", color=TEXT_MUTED),
            ft.Container(
                content=ft.Column([
                    ft.Text(f"Matched: {case['precedent']}", size=11, color=ACCENT_GREEN, weight="bold"),
                    ft.Row(
                        [ft.ProgressRing(width=12, height=12, stroke_width=2, color=ACCENT_BLUE),
                         ft.Text("Consulting local LLM...", size=11, color=TEXT_MUTED)],
                        spacing=8
                    ) if is_loading else ft.Text(precedent_text, size=11, color="white")
                ], spacing=4),
                bgcolor="#0E131F", padding=10, border_radius=6
            ),

            ft.Container(expand=True),  # Spacer

            # Action Buttons (Human-in-the-Loop)
            ft.Row([
                ft.Button(content="✓ Approve & Assign", color="white", bgcolor=ACCENT_GREEN, expand=True, on_click=lambda _: show_toast("Case Approved & Assigned to Barangay Committee!")),
                ft.OutlinedButton("✎ Override", expand=True, on_click=lambda _: show_toast("Case marked for manual override."))
            ], spacing=10)
        ], spacing=8)

    async def update_ai_inspector(case):
        # Render immediately with a loading state so the UI never freezes
        ai_inspector_container.content = build_inspector_column(case, "", is_loading=True)
        page.update()

        # Run the blocking local-LLM call in a background thread
        rag_prompt = f"Given this complaint in Naga City: '{case['raw_text']}', categorized under '{case['sector']}', state the exact ordinance and procedural step."
        try:
            rag_res = await asyncio.to_thread(query_engine.query, rag_prompt)
            precedent_text = str(rag_res.response)[:220] + "..."
        except Exception as ex:
            precedent_text = f"⚠️ Could not reach local LLM: {ex}"

        ai_inspector_container.content = build_inspector_column(case, precedent_text, is_loading=False)
        page.update()

    # 5. Active Case Queue Table
    async def on_case_select(e, case):
        await update_ai_inspector(case)

    case_rows = []
    for c in MOCK_CASES:
        case_rows.append(
            ft.DataRow(
                cells=[
                    ft.DataCell(ft.Text(c['id'], size=12, color="white", weight="bold")),
                    ft.DataCell(ft.Text(c['raw_text'][:32] + "...", size=12, color=TEXT_MUTED)),
                    ft.DataCell(ft.Container(
                        content=ft.Text(c['sector'], size=10, color=ACCENT_BLUE),
                        bgcolor="#1E2638",
                        padding=ft.Padding.only(left=8, right=8, top=3, bottom=3),
                        border_radius=10
                    )),
                    ft.DataCell(ft.Text(c['score'], size=12, color=ACCENT_RED if float(c['score']) < -0.6 else ACCENT_ORANGE)),
                    ft.DataCell(ft.Container(
                        content=ft.Text(c['priority'], size=10, color="white"),
                        bgcolor=ACCENT_RED if c['priority'] == "Urgent" else ACCENT_ORANGE,
                        padding=ft.Padding.only(left=8, right=8, top=3, bottom=3),
                        border_radius=4
                    )),
                ],
                on_select_change=lambda e, case=c: page.run_task(on_case_select, e, case)
            )
        )

    queue_table_card = ft.Container(
        expand=2,
        bgcolor=CARD_BG,
        border=ft.Border.all(1, CARD_BORDER),
        border_radius=8,
        padding=15,
        content=ft.Column([
            ft.Row([
                ft.Text("🚨 Active Case Queue — Urgent First", size=13, weight="bold", color="white"),
                ft.Text("View all 31 →", size=11, color=ACCENT_BLUE)
            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ft.Container(height=5),
            ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("ID", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("COMPLAINT SNIPPET", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SECTOR", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("SENTIMENT", size=11, color=TEXT_MUTED)),
                    ft.DataColumn(ft.Text("PRIORITY", size=11, color=TEXT_MUTED)),
                ],
                rows=case_rows,
                show_checkbox_column=False,
                heading_row_height=35,
                data_row_min_height=40,
            )
        ])
    )

    bottom_row = ft.Row([queue_table_card, ai_inspector_container], spacing=15, expand=True)

    # 6. Main Dashboard Layout Assembly
    header_bar = ft.Row([
        ft.Column([
            ft.Text("Triage Dashboard", size=22, weight="bold", color="white"),
            ft.Text("May 4, 2026 · Week 18 Summary", size=12, color=TEXT_MUTED)
        ], spacing=2),
        ft.Container(
            content=ft.Row([
                ft.Container(width=8, height=8, bgcolor=ACCENT_GREEN, border_radius=4),
                ft.Text("System Live", size=11, color=ACCENT_GREEN, weight="bold")
            ]),
            bgcolor="#102A20",
            padding=ft.Padding.only(left=10, right=10, top=5, bottom=5),
            border_radius=12
        )
    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)

    main_content = ft.Container(
        expand=True,
        padding=20,
        content=ft.Column([
            header_bar,
            ft.Container(height=15),
            kpi_row,
            ft.Container(height=15),
            middle_row,
            ft.Container(height=15),
            bottom_row
        ], scroll=ft.ScrollMode.AUTO)
    )

    # Render App Structure
    page.add(ft.Row([sidebar, main_content], expand=True))

    # Initial inspector load
    page.run_task(update_ai_inspector, selected_case)

ft.run(main)