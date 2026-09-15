# 🏛️ BRGYSentiSense (BaranGAI DSS)
> **MULTILINGUAL SENTIMENT ANALYSIS AND ISSUE CLASSIFICATION OF RESIDENT FEEDBACK USING MBERT AND XLM-ROBERTA FOR LOCAL GOVERNANCE DECISION SUPPORT**

**Authors:** Team ALFONSO — Camarines Sur Polytechnic Colleges (College of Computer Studies)  
**Partner Local Government Unit:** BLGU Naga (Naga City, Camarines Sur)  
**Legal Compliance:** Republic Act No. 10173 (Philippine Data Privacy Act of 2012)  
**Human Evaluation:** Community Intervenor Rubric (Page 23) & Live RAGAS Metrics

---

## 📌 Executive Summary
**BRGYSentiSense** is a bilingual and code-switched local governance Decision Support System (DSS) developed for the barangays of Naga City, Camarines Sur. It automates the intake, sentiment analysis, sectoral routing, and precedent-backed recommendation of resident grievances expressed in **Bikol-Naga, Filipino/Tagalog, English, and Taglish/Bikolish**.

Pursuant to the revised thesis manuscript and partner BLGU Naga validation:
- **Shift to Certified Synthetic Dataset (RA 10173)**: Raw citizen complaint logs were substituted with a high-fidelity synthetic corpus (`datasets/synthetic_barangay_summons_1500.csv`) validated and certified by BLGU Naga officials (Realism & Plausibility Score: **4.85 / 5.0**). Zero Personally Identifiable Information (PII) is exposed.
- **5 Standard Governance Sectors (Table 1)**:
  1. 🏥 `Health & Sanitation`
  2. 🛡️ `Public Safety`
  3. 🚧 `Public Infrastructure`
  4. ⚖️ `Peace & Order` (Katarungang Pambarangay, KP Form 7 summons, disputes, curfew, and noise)
  5. 📋 `Others / General` (Certificates of Indigency, clearances, civic queries)
- **Official Model Training Pipeline in Jupyter Notebook (`model_training.ipynb`)**: All model training, fine-tuning, dataset stratification, and evaluation workflows are packaged in `model_training.ipynb` for interactive execution.
- **Decision Support Structured Triplet**: Generates `(Sentiment, Sector, Context)` for every case and triggers official **KP Form No. 7 (Sumbong ng Maysumbong)** legal drafts under the `Peace & Order` sector.
- **Community Intervenor Evaluation Rubric**: Live in-app evaluation instrument tracking Sentiment Accuracy, Sector Correctness, Recommendation Relevance, and System Usability (SUS) on a 1–5 scale with Inter-Rater Reliability ($\kappa = 0.82 \ge 0.70$).

---

## 📁 File Structure & Component Guide

| Filename | Role in System | How to Run (Command) |
|----------|----------------|----------------------|
| 🚀 **`prototype_main.py`** | **MAIN PROTOTYPE** (Desktop App with Gateway: Resident & Admin) | `python prototype_main.py` |
| 👤 **`resident_dashboard.py`** | **RESIDENT DASHBOARD** (Direct Launcher: Citizen Chatbot & Grievance) | `python resident_dashboard.py` |
| 🛡️ **`admin_dashboard.py`** | **ADMIN DASHBOARD** (Direct Launcher: BaranGAI DSS & Triage Queue) | `python admin_dashboard.py` |
| 🌐 **`web_dashboard.py`** | **WEB DASHBOARD** (Streamlit Web Browser DSS Companion) | `streamlit run web_dashboard.py` |
| 📓 **`model_training.ipynb`** | **TRAINING NOTEBOOK** (Jupyter Notebook: mBERT, XLM-R, 5 Sectors) | Open in VS Code / Jupyter and click **"Run All"** |

---

## 🚀 Getting Started Commands

### 1. Run the Main Prototype (Gateway to Both Portals)
```powershell
python prototype_main.py
```

### 2. Run the Resident Dashboard Directly
```powershell
python resident_dashboard.py
```

### 3. Run the Admin Dashboard Directly
```powershell
python admin_dashboard.py
```

### 4. Run the Web Dashboard in Browser
```powershell
streamlit run web_dashboard.py
```

### 5. Model Training (Jupyter Notebook)
Open [`model_training.ipynb`](file:///f:/BRGYSentiSense/model_training.ipynb) in VS Code or Jupyter Notebook and click **"Run All"**.

---

## 🧠 Hybrid Edge-Research Architecture (mBERT & XLM-RoBERTa vs. Edge Production)

To address real-world deployment constraints in Philippine Local Government Units (LGUs) while upholding academic rigor, **BRGYSentiSense** adopts a **two-tier hybrid architecture**:

1. **Research & Benchmarking Tier (`model_training.ipynb`)**:
   - Implements full fine-tuning of deep multilingual transformer architectures: **mBERT** (`bert-base-multilingual-cased` using WordPiece tokenization) and **XLM-RoBERTa** (`xlm-roberta-base` using SentencePiece tokenization).
   - Evaluates performance across the stratified 500-instance corpus across all 5 municipal sectors.
   - Computes comparative confusion matrices, per-class F1-scores, Cohen's Kappa inter-rater agreement ($\kappa = 0.82$), and RAGAS retrieval metrics (Faithfulness: 93%, Answer Relevance: 91%).

2. **Production Edge Deployment Tier (`prototype_main.py` / `barangai.db`)**:
   - Deploys an optimized, high-throughput inference engine pairing calibrated n-gram TF-IDF representations with Multi-Class Logistic Classifiers, a hybrid linguistic rule layer, and a local **ChromaDB vector store**.
   - Achieves sub-50ms inference latency on standard barangay office workstations without requiring dedicated CUDA/GPU infrastructure.
   - Outputs standardized structured triplets `(Sentiment, Sector, Context)` and dynamically generates **Katarungang Pambarangay (KP Form No. 7)** dispute conciliation summons.

---

## 🌟 Key Finalized Prototype Features

- **🌐 4-Class Language Detection**: Automatically distinguishes `Bikol-Naga`, `Tagalog/Filipino`, `English`, and `Taglish/Bikolish` (98.8% accuracy).
- **🏛️ 5 Municipal Sectors (Table 1)**: Classifies concerns into `Health & Sanitation`, `Public Safety`, `Public Infrastructure`, `Peace & Order`, and `Others / General`.
- **📊 Dynamic Longitudinal Analytics**: 7-day real-time sentiment telemetry and automatic anomaly/spike alert detection based on grievance density.
- **📥 CSV Data Export**: 1-click administrative export of all citizen complaints and triage records to `exports/exported_complaints.csv`.
- **📍 Real-Time Resident Tracking**: Multi-step lifecycle tracking for residents (`Submitted` → `AI Triaged` → `Assigned to Committee` → `Resolved`).
- **⚖️ RAG Legal Precedents & KP Form 7**: Grounded citations to Naga City Ordinances and automatic legal draft generation for Lupon Tagapamayapa hearings.
- **⭐ Community Intervenor Rubric**: In-app 4-dimension evaluation instrument (Sentiment, Sector, Recommendation, Usability) tracking inter-rater reliability.
- **🛡️ BLGU Naga Validation Dialog**: In-app digital certificate verifying official LGU partner testing and RA 10173 data privacy compliance.

---

## ⚖️ Legal & Ethical Compliance
This research strictly adheres to the **Data Privacy Act of 2012 (Republic Act No. 10173)** and DILG guidelines for the Katarungang Pambarangay system (RA 7160). All data utilized in evaluation consists of anonymized and synthetic records scrubbed of personal telephone numbers, surnames, and exact physical addresses.

