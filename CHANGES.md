# BRGYSentiSense Database Upgrade

This upgrade keeps SQLite for the thesis prototype, but reorganizes the database so research results, AI predictions, RAG evidence, case history, and human evaluation are traceable instead of being mixed into one row.

## What changed

- **No destructive startup seeding.** `init_db()` never deletes complaints.
- **Automatic backup before first schema upgrade.** Existing `barangai.db` is copied to `db_backups/`.
- **One shared database layer.** Both Flet (`prototype_main.py`) and Streamlit (`web_dashboard.py`) use `database.py`.
- **Standard new case IDs:** `BRGY-YYYY-000001`.
- **Normalized AI predictions:** multiple mBERT/XLM-R/TF-IDF predictions can be stored for the same complaint in `classifications`.
- **Case audit trail:** every status change is stored in `case_status_history`.
- **RAG traceability:** recommendations are stored in `rag_recommendations`; real evaluation scores belong in `rag_evaluations`.
- **Human evaluation:** ratings are stored in `human_evaluations` while the legacy `accuracy_ratings` table remains compatible.
- **Model experiment evidence:** `model_experiments` + `model_metrics` can hold the exact Chapter 4 metrics instead of hard-coded dashboard values.
- **Audit logging:** database mutations can be traced in `audit_logs`.
- **SQLite safety/performance:** foreign keys, WAL mode, busy timeout, and indexes are enabled.

## Tables

| Table | Purpose |
|---|---|
| `complaints` | Resident submission and current-case snapshot used by existing UI |
| `classifications` | Per-model sector/sentiment/priority/language predictions |
| `case_status_history` | Full case workflow history |
| `rag_recommendations` | RAG/retrieval output and action plan |
| `rag_recommendation_sources` | Evidence/source links per recommendation |
| `rag_evaluations` | Actual RAGAS/evaluation results |
| `human_evaluations` | Stakeholder rubric results |
| `knowledge_sources` | Ordinances, SOPs, memoranda, source metadata |
| `model_experiments` | Reproducible mBERT/XLM-R/TF-IDF runs |
| `model_metrics` | Accuracy, Macro-F1, per-class metrics, etc. |
| `audit_logs` | Who changed what and when |
| `users` | Optional role/account metadata; password hashes only |

## How to use

1. Put `database.py` beside your existing Python files.
2. Replace `prototype_main.py`, `web_dashboard.py`, and `rag_service.py` with the upgraded copies in this folder.
3. Run:

```bash
python migrate_database.py
```

4. Start the apps as usual.

If your DB is somewhere else:

```bash
python migrate_database.py --db "C:\\path\\to\\barangai.db"
```

## Demo corpus

Demo data is now explicit and safe:

```bash
python seed_demo_database.py datasets/manuscript_target_corpus_500.csv
```

To replace only existing demo rows:

```bash
python seed_demo_database.py datasets/manuscript_target_corpus_500.csv --replace-demo
```

This **never deletes rows where `is_demo=0`**.

## Important for Chapter 4

Do not write RAGAS, Kappa, mBERT, or XLM-R metrics directly into the UI. Store the actual experiment/evaluation results in the database. The upgraded Streamlit telemetry tab already shows `Not evaluated` when no real evidence has been recorded.

`rag_service.py` no longer returns fabricated `0.93 / 0.91 / 0.94` RAGAS constants. Runtime inference and research evaluation are now separate.
