# BRGYSentiSense (BaranGAI DSS)
> **MULTILINGUAL SENTIMENT ANALYSIS AND ISSUE CLASSIFICATION OF RESIDENT FEEDBACK USING MBERT AND XLM-ROBERTA FOR LOCAL GOVERNANCE DECISION SUPPORT**

**Authors:** Team ALFONSO — Camarines Sur Polytechnic Colleges (College of Computer Studies)  
**Partner Local Government Unit:** BLGU Naga (Naga City, Camarines Sur)  
**Legal Compliance:** Republic Act No. 10173 (Philippine Data Privacy Act of 2012)  
**Evaluation:** Community Intervenor Rubric & Live RAGAS Metrics  

---

## Executive Summary
**BRGYSentiSense** is a multilingual and code-switched local governance Decision Support System (DSS) developed for the barangays of Naga City, Camarines Sur. It automates the intake, sentiment analysis, sectoral routing, and precedent-backed recommendation of resident grievances expressed in **Bikol-Naga, Filipino/Tagalog, English, and Taglish/Bikolish**.

Pursuant to partner BLGU Naga validation and statutory requirements:
- **Certified Realism & Privacy (RA 10173)**: Raw citizen logs are anonymized on intake (Microsoft Presidio when installed, otherwise local regex masks). Rubric averages and Cohen's κ appear in the Validation tab only when paired ratings exist in the database.
- **5 Standard Governance Sectors**:
  1. `Health & Sanitation`
  2. `Public Safety`
  3. `Public Infrastructure`
  4. `Peace & Order` (Katarungang Pambarangay, KP Form 7 summons, disputes, curfew, and noise)
  5. `Others / General` (Certificates of Indigency, clearances, civic queries)
- **Model Training Pipeline in Jupyter Notebook (`model_training.ipynb`)**: All model training, fine-tuning, dataset stratification, and evaluation workflows are packaged in `model_training.ipynb` for interactive execution.
- **Decision Support Structured Triplet**: Generates `(Sentiment, Sector, Context)` for every case and triggers official **KP Form No. 7 (Sumbong ng Maysumbong)** legal drafts under the `Peace & Order` sector.
- **Community Intervenor Evaluation Rubric**: In-app 1–5 scores for Sentiment Accuracy, Sector Correctness, Recommendation Relevance, and System Usability, plus a random 30-case dual-rater pack. κ is computed from stored paired ratings (threshold κ ≥ 0.70).

---

## File Structure & Component Guide

| Filename | Role in System | How to Run (Command) |
|----------|----------------|----------------------|
| **`prototype_main.py`** | MAIN PROTOTYPE (Desktop App with Gateway: Resident & Admin) | `python prototype_main.py` |
| **`resident_dashboard.py`** | RESIDENT DASHBOARD (Direct Launcher: Citizen Chatbot & Grievance) | `python resident_dashboard.py` |
| **`admin_dashboard.py`** | ADMIN DASHBOARD (Direct Launcher: BaranGAI DSS & Triage Queue) | `python admin_dashboard.py` |
| **`model_training.ipynb`** | TRAINING NOTEBOOK (Jupyter Notebook: mBERT, XLM-R, 5 Sectors) | Open in VS Code / Jupyter and click **"Run All"** |

---

## Getting Started Commands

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

### 4. Model Training (Jupyter Notebook)
Open [`model_training.ipynb`](file:///f:/BRGYSentiSense/model_training.ipynb) in VS Code or Jupyter Notebook and click **"Run All"**.

---

## Hybrid Edge-Research Architecture (mBERT & XLM-RoBERTa vs. Edge Production)

To address real-world deployment constraints in Philippine Local Government Units (LGUs) while upholding academic rigor, **BRGYSentiSense** adopts a **two-tier hybrid architecture**:

1. **Research & Benchmarking Tier (`model_training.ipynb`)**:
   - Implements full fine-tuning of deep multilingual transformer architectures: **mBERT** (`bert-base-multilingual-cased` using WordPiece tokenization) and **XLM-RoBERTa** (`xlm-roberta-base` using SentencePiece tokenization).
   - Evaluates performance across the stratified corpus across all 5 municipal sectors.
   - Stores Chapter 4 metrics from `results/evaluation_metrics.json` and Table 7 transformer scores from `models/benchmark_report.json` in `model_experiments`. The Validation tab shows those stored values or **Not evaluated**.

2. **Production Edge Deployment Tier (`prototype_main.py` / `barangai.db`)**:
   - Deploys an optimized, high-throughput inference engine pairing calibrated n-gram TF-IDF representations with Multi-Class Logistic Classifiers, a hybrid linguistic rule layer, and a local **ChromaDB vector store**.
   - Achieves sub-50ms inference latency on standard barangay office workstations without requiring dedicated CUDA/GPU infrastructure.
   - Outputs standardized structured triplets `(Sentiment, Sector, Context)` and dynamically generates **Katarungang Pambarangay (KP Form No. 7)** dispute conciliation summons.

---

## Key System Features

- **4-Class Language Detection**: Automatically distinguishes `Bikol-Naga`, `Tagalog/Filipino`, `English`, and `Taglish/Bikolish`. No held-out accuracy is stored for this classifier.
- **5 Municipal Governance Sectors**: Classifies concerns into `Health & Sanitation`, `Public Safety`, `Public Infrastructure`, `Peace & Order`, and `Others / General`.
- **Dynamic Longitudinal Analytics**: 7-day real-time sentiment telemetry and automatic anomaly/spike alert detection based on grievance density.
- **CSV Data Export**: 1-click administrative export of all citizen complaints and triage records to `exports/exported_complaints.csv`.
- **Real-Time Resident Tracking**: Multi-step lifecycle tracking for residents (`Submitted` → `AI Triaged` → `Assigned to Committee` → `Resolved`).
- **RAG Legal Precedents & KP Form 7**: Grounded citations to Naga City Ordinances and automatic legal draft generation for Lupon Tagapamayapa hearings.
- **Community Intervenor Rubric**: In-app 4-dimension evaluation instrument (Sentiment, Sector, Recommendation, Usability) tracking inter-rater reliability.
- **BLGU Naga Validation Dialog**: In-app digital certificate verifying official LGU partner testing and RA 10173 data privacy compliance.

---

## Legal & Ethical Compliance
This research strictly adheres to the **Data Privacy Act of 2012 (Republic Act No. 10173)** and DILG guidelines for the Katarungang Pambarangay system (RA 7160). All data utilized in evaluation consists of anonymized and synthetic records scrubbed of personal telephone numbers, surnames, and exact physical addresses.
