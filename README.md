# 🏛️ BRGYSentiSense (BaranGAI DSS)
> **Multilingual Sentiment Analysis, Sector Classification, and RAG Legal Reasoning for Local Governance Decision Support in Naga City**

---

## 📌 Project Overview
**BRGYSentiSense** is a decision support system (DSS) designed to automate the triage, classification, and procedural resolution of resident feedback and complaints in Naga City. 

The system leverages fine-tuned multilingual transformer models (**mBERT** & **XLM-RoBERTa**) to handle code-switched inputs in **Bikol-Naga, Tagalog/Filipino, and English**. It pairs NLP triage with a local **Retrieval-Augmented Generation (RAG)** engine to match complaints against actual **Naga City City Ordinances** and DILG governance protocols.

---

## ✨ Key Features

### 1. 🤖 Resident Assistant Portal
- **Multilingual Support:** Accepts feedback in Bikol-Naga, Filipino, and English.
- **Interactive Chat Interface:** Provides immediate AI confirmation and logs session feedback.
- **Real-Time Session Overview:** Displays current case tracking details, detected sentiment score, language, and confidence metrics.

### 2. 🚨 Barangay Admin Triage Dashboard
- **Executive Analytics:** Live KPI summary cards (Total Complaints, Urgent/High Priority, Avg. Sentiment Score, Model Confidence).
- **Sectoral Distribution:** Automated breakdown across key sectors (*Safety & Peace/Order, Infrastructure, Health & Sanitation*).
- **Active Case Queue:** Sorts complaints by priority and sentiment severity.
- **AI Decision Support Inspector:** Recommends relevant Naga City Ordinances and actionable steps with Human-in-the-Loop approval/override capabilities.

---

## 🛠️ Tech Stack

- **UI Framework:** [Flet](https://flet.dev/) (Python & Flutter Engine)
- **Local RAG & Orchestration:** [LlamaIndex](https://www.llamaindex.ai/)
- **Vector Database:** [ChromaDB](https://www.trychroma.com/) (RA 10173 / Data Privacy Act Compliant, Local-First)
- **Local LLM Engine:** [Ollama](https://ollama.com/) (`llama3`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` via HuggingFace
- **Database:** SQLite3 (Local Persistent Storage)

---

## 📁 Repository Structure

```text
BRGYSentiSense/
├── thesis.py                 # Main Flet application (UI & Logic)
├── barangai.db               # Local SQLite database for persistent case logs
├── chroma_db_naga/           # Vector embeddings store for Naga City Ordinances
├── naga_knowledge_base/      # Text files containing local ordinances & legal rules
│   └── ordinance_sample.txt  # Municipal ordinance text dataset
└── README.md                 # Project documentation
