"""Centralized SQLite data layer for BRGYSentiSense.

Goals
-----
* Preserve existing ``barangai.db`` data (no destructive reseeding on startup).
* Keep the legacy ``complaints`` / ``accuracy_ratings`` tables compatible with
  the Flet prototype (``prototype_main.py``).
* Add normalized tables for model predictions, RAG evidence/evaluations,
  case-status history, users, model experiments, and audit events.
* Provide one shared API to ``prototype_main.py`` and the training notebook.

The schema intentionally remains SQLite-friendly for the thesis prototype.  The
same logical model can later be moved to PostgreSQL with only the repository /
connection layer changed.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import secrets
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("BRGY_DB_PATH", BASE_DIR / "barangai.db"))
CURRENT_SCHEMA_VERSION = 3

SECTORS = (
    "Health & Sanitation",
    "Public Safety",
    "Public Infrastructure",
    "Peace & Order",
    "Others / General",
)
SENTIMENTS = ("Positive", "Neutral", "Negative")
PRIORITIES = ("Urgent", "High", "Medium", "Low")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _canonical_sector(value: Any) -> str:
    s = str(value or "").strip()
    mapping = {
        "Health": "Health & Sanitation",
        "Health & Sanitation": "Health & Sanitation",
        "Sanitation": "Health & Sanitation",
        "Safety": "Public Safety",
        "Public Safety": "Public Safety",
        "Infrastructure": "Public Infrastructure",
        "Public Infrastructure": "Public Infrastructure",
        "Dispute": "Peace & Order",
        "Peace and Order": "Peace & Order",
        "Peace & Order": "Peace & Order",
        "General": "Others / General",
        "Others": "Others / General",
        "Others/General": "Others / General",
        "General / Others": "Others / General",
        "Others / General": "Others / General",
    }
    return mapping.get(s, "Others / General")


def _confidence_to_real(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, str):
            value = value.strip().replace("%", "")
            num = float(value)
            return num / 100.0 if num > 1 else num
        num = float(value)
        return num / 100.0 if num > 1 else num
    except (TypeError, ValueError):
        return None


def _confidence_to_text(value: Any) -> str:
    real = _confidence_to_real(value)
    return f"{real * 100:.1f}%" if real is not None else ""


def _json_dumps(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        # Keep already-serialized JSON where possible.
        try:
            json.loads(value)
            return value
        except Exception:
            return json.dumps(value, ensure_ascii=False)
    return json.dumps(value, ensure_ascii=False, default=str)


def get_connection() -> sqlite3.Connection:
    """Open a configured SQLite connection with integrity/safety pragmas."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError:
        try:
            conn.execute("PRAGMA journal_mode = DELETE")
        except sqlite3.OperationalError:
            pass
    try:
        conn.execute("PRAGMA synchronous = NORMAL")
    except sqlite3.OperationalError:
        pass
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    conn = get_connection()
    try:
        conn.execute("BEGIN")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    if not _table_exists(conn, table):
        return set()
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _add_column_if_missing(conn: sqlite3.Connection, table: str, definition: str) -> None:
    name = definition.split()[0]
    if name not in _columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {definition}")


def _backup_before_upgrade(conn: sqlite3.Connection, old_version: int) -> Path | None:
    """Create a one-time backup before upgrading an existing database."""
    if old_version >= CURRENT_SCHEMA_VERSION or not DB_PATH.exists() or DB_PATH.stat().st_size == 0:
        return None
    # Only back up databases that already contain user-facing tables/data.
    if not _table_exists(conn, "complaints"):
        return None
    backup_dir = DB_PATH.parent / "db_backups"
    backup_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"barangai_pre_schema_v{CURRENT_SCHEMA_VERSION}_{stamp}.db"
    shutil.copy2(DB_PATH, backup_path)
    return backup_path


def init_db() -> None:
    """Create/upgrade the database non-destructively.

    Important: this function never deletes or reseeds resident complaints.
    Demo data is intentionally moved to ``seed_demo_database.py``.
    """
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        row = conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
        old_version = int(row[0]) if row and str(row[0]).isdigit() else 0
        _backup_before_upgrade(conn, old_version)

        # ------------------------------------------------------------------
        # Legacy-compatible complaint table. New normalized tables below are
        # the source for research/audit detail, while these columns keep the
        # existing UI working without losing data.
        # ------------------------------------------------------------------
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
                status TEXT NOT NULL DEFAULT 'Pending',
                submitted_by TEXT,
                submitted_at TEXT NOT NULL,
                reviewed_by TEXT,
                reviewed_at TEXT,
                admin_notes TEXT,
                resident_token TEXT,
                source TEXT NOT NULL DEFAULT 'Resident_Portal',
                is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0,1)),
                updated_at TEXT
            )
            """
        )
        # Non-destructive ALTERs for databases created by the older code.
        _add_column_if_missing(conn, "complaints", "resident_token TEXT")
        _add_column_if_missing(conn, "complaints", "resident_user_id INTEGER")
        _add_column_if_missing(conn, "complaints", "source TEXT NOT NULL DEFAULT 'Resident_Portal'")
        _add_column_if_missing(conn, "complaints", "is_demo INTEGER NOT NULL DEFAULT 0")
        _add_column_if_missing(conn, "complaints", "updated_at TEXT")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS accuracy_ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_code TEXT NOT NULL,
                evaluator_group TEXT NOT NULL,
                sentiment_accuracy INTEGER NOT NULL CHECK(sentiment_accuracy BETWEEN 1 AND 5),
                sector_correctness INTEGER NOT NULL CHECK(sector_correctness BETWEEN 1 AND 5),
                recommendation_relevance INTEGER NOT NULL CHECK(recommendation_relevance BETWEEN 1 AND 5),
                system_usability INTEGER NOT NULL CHECK(system_usability BETWEEN 1 AND 5),
                feedback_notes TEXT,
                created_at TEXT NOT NULL
            )
            """
        )

        # Optional identities / roles. Password hashes are stored, never plaintext.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE,
                hashed_password TEXT,
                role TEXT,
                full_name TEXT,
                designation TEXT,
                profile_picture TEXT,  -- Stores filename or path to profile picture
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # Non-destructive ALTERs if an older users table is missing columns.
        _add_column_if_missing(conn, "users", "hashed_password TEXT")
        _add_column_if_missing(conn, "users", "role TEXT")
        _add_column_if_missing(conn, "users", "full_name TEXT")
        _add_column_if_missing(conn, "users", "display_name TEXT")
        _add_column_if_missing(conn, "users", "email TEXT")
        _add_column_if_missing(conn, "users", "designation TEXT")
        _add_column_if_missing(conn, "users", "profile_picture TEXT")
        _add_column_if_missing(conn, "users", "profile_image TEXT")
        _add_column_if_missing(conn, "users", "is_active INTEGER NOT NULL DEFAULT 1")
        _add_column_if_missing(conn, "users", "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS classifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT,
                task_set TEXT NOT NULL DEFAULT 'sector+sentiment+priority+language',
                sector TEXT NOT NULL CHECK(sector IN (
                    'Health & Sanitation','Public Safety','Public Infrastructure',
                    'Peace & Order','Others / General'
                )),
                sector_confidence REAL CHECK(sector_confidence IS NULL OR (sector_confidence BETWEEN 0 AND 1)),
                sentiment TEXT NOT NULL CHECK(sentiment IN ('Positive','Neutral','Negative')),
                sentiment_confidence REAL CHECK(sentiment_confidence IS NULL OR (sentiment_confidence BETWEEN 0 AND 1)),
                sentiment_score REAL,
                priority TEXT NOT NULL CHECK(priority IN ('Urgent','High','Medium','Low')),
                priority_confidence REAL CHECK(priority_confidence IS NULL OR (priority_confidence BETWEEN 0 AND 1)),
                language TEXT,
                tags_json TEXT,
                is_primary INTEGER NOT NULL DEFAULT 1 CHECK(is_primary IN (0,1)),
                created_at TEXT NOT NULL,
                FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE CASCADE
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS case_status_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id INTEGER NOT NULL,
                old_status TEXT,
                new_status TEXT NOT NULL,
                changed_by TEXT,
                notes TEXT,
                changed_at TEXT NOT NULL,
                FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE CASCADE
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                document_type TEXT,
                reference_code TEXT,
                jurisdiction TEXT NOT NULL DEFAULT 'Naga City, Camarines Sur',
                source_path TEXT,
                version_label TEXT,
                content_hash TEXT,
                is_verified INTEGER NOT NULL DEFAULT 0 CHECK(is_verified IN (0,1)),
                verified_by TEXT,
                verified_at TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(reference_code, version_label)
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id INTEGER NOT NULL,
                classification_id INTEGER,
                retriever TEXT,
                generator_model TEXT,
                ordinance TEXT,
                precedent TEXT,
                department TEXT,
                sla TEXT,
                retrieved_excerpt TEXT,
                action_plan_json TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE CASCADE,
                FOREIGN KEY (classification_id) REFERENCES classifications(id) ON DELETE SET NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_recommendation_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recommendation_id INTEGER NOT NULL,
                knowledge_source_id INTEGER,
                rank INTEGER,
                retrieval_score REAL,
                excerpt TEXT,
                FOREIGN KEY (recommendation_id) REFERENCES rag_recommendations(id) ON DELETE CASCADE,
                FOREIGN KEY (knowledge_source_id) REFERENCES knowledge_sources(id) ON DELETE SET NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recommendation_id INTEGER NOT NULL,
                faithfulness REAL CHECK(faithfulness IS NULL OR (faithfulness BETWEEN 0 AND 1)),
                answer_relevance REAL CHECK(answer_relevance IS NULL OR (answer_relevance BETWEEN 0 AND 1)),
                context_precision REAL CHECK(context_precision IS NULL OR (context_precision BETWEEN 0 AND 1)),
                evaluator_method TEXT NOT NULL DEFAULT 'RAGAS',
                evaluator_version TEXT,
                notes TEXT,
                evaluated_at TEXT NOT NULL,
                FOREIGN KEY (recommendation_id) REFERENCES rag_recommendations(id) ON DELETE CASCADE
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS human_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id INTEGER,
                case_code TEXT NOT NULL,
                evaluator_group TEXT NOT NULL,
                evaluator_token TEXT,
                sentiment_accuracy INTEGER NOT NULL CHECK(sentiment_accuracy BETWEEN 1 AND 5),
                sector_correctness INTEGER NOT NULL CHECK(sector_correctness BETWEEN 1 AND 5),
                recommendation_relevance INTEGER NOT NULL CHECK(recommendation_relevance BETWEEN 1 AND 5),
                system_usability INTEGER NOT NULL CHECK(system_usability BETWEEN 1 AND 5),
                feedback_notes TEXT,
                legacy_rating_id INTEGER UNIQUE,
                created_at TEXT NOT NULL,
                FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE SET NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT,
                task TEXT NOT NULL,
                dataset_name TEXT,
                dataset_size INTEGER,
                train_size INTEGER,
                validation_size INTEGER,
                test_size INTEGER,
                random_seed INTEGER,
                split_strategy TEXT,
                hyperparameters_json TEXT,
                artifact_path TEXT,
                started_at TEXT,
                completed_at TEXT,
                notes TEXT
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                split TEXT NOT NULL DEFAULT 'test',
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                class_label TEXT,
                recorded_at TEXT NOT NULL,
                FOREIGN KEY (experiment_id) REFERENCES model_experiments(id) ON DELETE CASCADE
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT,
                action TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT,
                details_json TEXT,
                created_at TEXT NOT NULL
            )
            """
        )

        # Useful indexes for the dashboard and audit/research queries.
        index_statements = [
            "CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status)",
            "CREATE INDEX IF NOT EXISTS idx_complaints_submitted_at ON complaints(submitted_at)",
            "CREATE INDEX IF NOT EXISTS idx_complaints_priority ON complaints(priority)",
            "CREATE INDEX IF NOT EXISTS idx_complaints_sector ON complaints(sector)",
            "CREATE INDEX IF NOT EXISTS idx_classifications_complaint ON classifications(complaint_id, created_at)",
            "CREATE INDEX IF NOT EXISTS idx_classifications_sector ON classifications(sector)",
            "CREATE INDEX IF NOT EXISTS idx_classifications_priority ON classifications(priority)",
            "CREATE INDEX IF NOT EXISTS idx_classifications_sentiment ON classifications(sentiment)",
            "CREATE INDEX IF NOT EXISTS idx_status_history_complaint ON case_status_history(complaint_id, changed_at)",
            "CREATE INDEX IF NOT EXISTS idx_human_eval_case ON human_evaluations(case_code)",
            "CREATE INDEX IF NOT EXISTS idx_rag_eval_recommendation ON rag_evaluations(recommendation_id)",
            "CREATE INDEX IF NOT EXISTS idx_model_metrics_experiment ON model_metrics(experiment_id)",
            "CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_logs(entity_type, entity_id)",
        ]
        for sql in index_statements:
            conn.execute(sql)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pack_id TEXT NOT NULL,
                case_code TEXT NOT NULL,
                evaluator_group TEXT NOT NULL,
                assigned_at TEXT NOT NULL,
                completed_at TEXT,
                UNIQUE(pack_id, case_code, evaluator_group)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_eval_assign_pack ON evaluation_assignments(pack_id)")

        _migrate_legacy_rows(conn)

        conn.execute(
            """
            INSERT INTO schema_meta(key, value, updated_at)
            VALUES ('schema_version', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """,
            (str(CURRENT_SCHEMA_VERSION), _now()),
        )
        conn.commit()
    finally:
        conn.close()
    seed_chapter4_experiments()
    register_default_knowledge_sources()


def _migrate_legacy_rows(conn: sqlite3.Connection) -> None:
    """Mirror existing legacy rows into normalized tables without changing them."""
    if not _table_exists(conn, "complaints"):
        return

    complaints = conn.execute("SELECT * FROM complaints ORDER BY id").fetchall()
    for row in complaints:
        cid = row["id"]
        case_code = row["case_code"] or f"LEGACY-{cid}"
        submitted_at = row["submitted_at"] or _now()
        # Backfill timestamps only when missing; do not alter actual report text/data.
        if not row["submitted_at"]:
            conn.execute("UPDATE complaints SET submitted_at=? WHERE id=?", (submitted_at, cid))

        exists = conn.execute(
            "SELECT 1 FROM classifications WHERE complaint_id=? LIMIT 1", (cid,)
        ).fetchone()
        if not exists and row["sector"] and row["sentiment"] and row["priority"]:
            conn.execute(
                """
                INSERT INTO classifications(
                    complaint_id, model_name, sector, sector_confidence,
                    sentiment, sentiment_score, priority, language, tags_json,
                    is_primary, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    cid,
                    row["model"] or "Legacy Imported Classifier",
                    _canonical_sector(row["sector"]),
                    _confidence_to_real(row["confidence"]),
                    row["sentiment"] if row["sentiment"] in SENTIMENTS else "Negative",
                    row["score"],
                    row["priority"] if row["priority"] in PRIORITIES else "Medium",
                    None,
                    row["tags"],
                    1,
                    submitted_at,
                ),
            )

        status_exists = conn.execute(
            "SELECT 1 FROM case_status_history WHERE complaint_id=? LIMIT 1", (cid,)
        ).fetchone()
        if not status_exists:
            conn.execute(
                """
                INSERT INTO case_status_history(
                    complaint_id, old_status, new_status, changed_by, notes, changed_at
                ) VALUES (?,?,?,?,?,?)
                """,
                (
                    cid,
                    None,
                    row["status"] or "Pending",
                    row["submitted_by"] or "Legacy Import",
                    "Imported from legacy complaints table",
                    submitted_at,
                ),
            )

    if _table_exists(conn, "accuracy_ratings"):
        ratings = conn.execute("SELECT * FROM accuracy_ratings ORDER BY id").fetchall()
        for r in ratings:
            exists = conn.execute(
                "SELECT 1 FROM human_evaluations WHERE legacy_rating_id=?", (r["id"],)
            ).fetchone()
            if exists:
                continue
            complaint = conn.execute(
                "SELECT id FROM complaints WHERE case_code=?", (r["case_code"],)
            ).fetchone()
            conn.execute(
                """
                INSERT INTO human_evaluations(
                    complaint_id, case_code, evaluator_group,
                    sentiment_accuracy, sector_correctness,
                    recommendation_relevance, system_usability,
                    feedback_notes, legacy_rating_id, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    complaint["id"] if complaint else None,
                    r["case_code"],
                    r["evaluator_group"],
                    r["sentiment_accuracy"],
                    r["sector_correctness"],
                    r["recommendation_relevance"],
                    r["system_usability"],
                    r["feedback_notes"],
                    r["id"],
                    r["created_at"],
                ),
            )


def log_audit(
    conn: sqlite3.Connection,
    *,
    actor: str | None,
    action: str,
    entity_type: str,
    entity_id: Any = None,
    details: Any = None,
) -> None:
    created_at = _now()
    conn.execute(
        """
        INSERT INTO audit_logs(actor, action, entity_type, entity_id, details_json, created_at)
        VALUES (?,?,?,?,?,?)
        """,
        (actor, action, entity_type, str(entity_id) if entity_id is not None else None, _json_dumps(details), created_at),
    )
    activity = [
        f"[WEB ACTIVITY] {created_at}",
        action,
        f"actor={actor or 'system'}",
    ]
    if entity_id is not None:
        activity.append(f"{entity_type}#{entity_id}")
    if isinstance(details, dict):
        case_code = details.get("case_code")
        if case_code:
            activity.append(f"case={case_code}")
        old_status = details.get("old_status")
        new_status = details.get("new_status")
        if old_status is not None and new_status is not None:
            activity.append(f"status={old_status} -> {new_status}")
    print(" | ".join(activity), flush=True)


def get_audit_logs(limit: int = 50) -> list[dict[str, Any]]:
    """Return the most recent audit records first."""
    limit = max(0, int(limit))
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, actor, action, entity_type, entity_id, details_json, created_at
            FROM audit_logs
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def _insert_classification(
    conn: sqlite3.Connection,
    complaint_id: int,
    classification: dict[str, Any],
    *,
    is_primary: bool = True,
) -> int:
    sector = _canonical_sector(classification.get("sector"))
    sentiment = str(classification.get("sentiment") or "Negative")
    if sentiment not in SENTIMENTS:
        sentiment = "Negative"
    priority = str(classification.get("priority") or "Medium")
    if priority not in PRIORITIES:
        priority = "Medium"

    model_name = str(classification.get("model") or classification.get("model_name") or "BRGYSentiSense Classifier")
    cur = conn.execute(
        """
        INSERT INTO classifications(
            complaint_id, model_name, model_version, sector, sector_confidence,
            sentiment, sentiment_confidence, sentiment_score,
            priority, priority_confidence, language, tags_json,
            is_primary, created_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            complaint_id,
            model_name,
            classification.get("model_version"),
            sector,
            _confidence_to_real(classification.get("sector_conf", classification.get("confidence"))),
            sentiment,
            _confidence_to_real(classification.get("sentiment_conf", classification.get("confidence"))),
            classification.get("score"),
            priority,
            _confidence_to_real(classification.get("priority_conf")),
            classification.get("language"),
            _json_dumps(classification.get("tags")),
            1 if is_primary else 0,
            _now(),
        ),
    )
    return int(cur.lastrowid)


def _insert_rag_recommendation(
    conn: sqlite3.Connection,
    complaint_id: int,
    classification_id: int | None,
    action_plan: dict[str, Any],
) -> int:
    retriever = action_plan.get("retriever") or "ChromaDB BGE-M3 / TF-IDF fallback"
    generator = action_plan.get("generator_model") or action_plan.get("generator") or "Rule-assisted decision support"
    cur = conn.execute(
        """
        INSERT INTO rag_recommendations(
            complaint_id, classification_id, retriever, generator_model,
            ordinance, precedent, department, sla, retrieved_excerpt,
            action_plan_json, generated_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            complaint_id,
            classification_id,
            retriever,
            generator,
            action_plan.get("ordinance"),
            action_plan.get("precedent"),
            action_plan.get("department"),
            action_plan.get("sla"),
            action_plan.get("excerpt"),
            _json_dumps(action_plan) or "{}",
            _now(),
        ),
    )
    recommendation_id = int(cur.lastrowid)

    # Store RAGAS metrics if available in the action plan
    ragas_data = action_plan.get("ragas") or action_plan.get("ragas_metrics")
    if ragas_data:
        faithfulness = ragas_data.get("faithfulness")
        answer_relevance = ragas_data.get("answer_relevance")
        context_precision = ragas_data.get("context_precision")

        # Only store if we have valid RAGAS scores
        if any(v is not None for v in [faithfulness, answer_relevance, context_precision]):
            record_rag_evaluation(
                recommendation_id=recommendation_id,
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                context_precision=context_precision,
                evaluator_method=str(ragas_data.get("evaluator_method") or "word-overlap heuristic"),
                notes="Auto-stored during recommendation creation",
                conn=conn  # Pass the existing connection to avoid nested transaction issues
            )

    return recommendation_id


def generate_tracking_pin(length: int = 6) -> str:
    """Return a one-time numeric PIN. Only a hash of this value is stored."""
    return "".join(str(secrets.randbelow(10)) for _ in range(max(4, int(length))))


def hash_tracking_pin(pin: str) -> str:
    digest = hashlib.sha256((pin or "").strip().encode("utf-8")).hexdigest()
    return f"pin-sha256${digest}"


def _tracking_pin_matches(pin: str, stored: str | None) -> bool:
    if not stored:
        return False
    pin = (pin or "").strip()
    expected = hash_tracking_pin(pin)
    if stored.startswith("pin-sha256$"):
        return hmac.compare_digest(stored, expected)
    return hmac.compare_digest(str(stored), pin)


def get_case_by_tracking(case_code: str, pin: str) -> dict[str, Any] | None:
    code = (case_code or "").strip().upper()
    if not code or not (pin or "").strip():
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM complaints WHERE UPPER(case_code)=? LIMIT 1",
            (code,),
        ).fetchone()
        if row is None or not _tracking_pin_matches(pin, row["resident_token"]):
            return None
        return dict(row)
    finally:
        conn.close()


def link_case_to_resident(case_code: str, pin: str, resident_user_id: int) -> bool:
    case = get_case_by_tracking(case_code, pin)
    if not case:
        raise ValueError("Case ID or tracking PIN is incorrect.")
    with transaction() as conn:
        cols = _columns(conn, "complaints")
        if "resident_user_id" not in cols:
            return False
        conn.execute(
            "UPDATE complaints SET resident_user_id=?, updated_at=? WHERE id=?",
            (int(resident_user_id), _now(), case["id"]),
        )
    return True


def get_case_history(case_id_or_code: int | str) -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        complaint = conn.execute(
            "SELECT id FROM complaints WHERE id=? OR case_code=? LIMIT 1",
            (case_id_or_code, str(case_id_or_code)),
        ).fetchone()
        if not complaint:
            return []
        rows = conn.execute(
            """
            SELECT old_status, new_status, changed_by, notes, changed_at
            FROM case_status_history
            WHERE complaint_id=?
            ORDER BY changed_at ASC, id ASC
            """,
            (complaint["id"],),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def create_complaint(
    raw_text: str,
    classification: dict[str, Any],
    *,
    submitted_by: str = "Resident User",
    resident_token: str | None = None,
    resident_user_id: int | None = None,
    source: str = "Resident_Portal",
    is_demo: bool = False,
) -> str:
    """Insert a resident complaint plus normalized prediction/RAG records atomically."""
    if not raw_text or not raw_text.strip():
        raise ValueError("raw_text is required")

    from pii_anonymizer import anonymize_text

    scrub = anonymize_text(raw_text)
    raw_text = scrub["text"]
    classification = dict(classification or {})
    classification["pii_engine"] = scrub.get("engine")
    classification["pii_entities"] = scrub.get("entities") or []

    now = _now()
    sector = _canonical_sector(classification.get("sector"))
    sentiment = str(classification.get("sentiment") or "Negative")
    if sentiment not in SENTIMENTS:
        sentiment = "Negative"
    priority = str(classification.get("priority") or "Medium")
    if priority not in PRIORITIES:
        priority = "Medium"
    confidence_text = _confidence_to_text(classification.get("sector_conf", classification.get("confidence")))
    tags = _json_dumps(classification.get("tags"))
    precedent = classification.get("precedent")

    with transaction() as conn:
        cols = _columns(conn, "complaints")
        insert_cols = [
            "case_code", "raw_text", "sector", "sentiment", "score", "priority",
            "confidence", "model", "tags", "precedent", "status",
            "submitted_by", "submitted_at", "resident_token", "source", "is_demo", "updated_at",
        ]
        values: list[Any] = [
            None,
            raw_text.strip(),
            sector,
            sentiment,
            classification.get("score"),
            priority,
            confidence_text,
            classification.get("model") or classification.get("model_name") or "BRGYSentiSense Classifier",
            tags,
            precedent,
            "Pending",
            submitted_by,
            now,
            resident_token,
            source,
            1 if is_demo else 0,
            now,
        ]
        if "resident_user_id" in cols:
            insert_cols.append("resident_user_id")
            values.append(resident_user_id)
        placeholders = ",".join("?" for _ in insert_cols)
        cur = conn.execute(
            f"INSERT INTO complaints({', '.join(insert_cols)}) VALUES ({placeholders})",
            values,
        )
        complaint_id = int(cur.lastrowid)
        case_code = f"BRGY-{datetime.now().year}-{complaint_id:06d}"
        conn.execute("UPDATE complaints SET case_code=? WHERE id=?", (case_code, complaint_id))

        classification_id = _insert_classification(conn, complaint_id, classification)
        for vote in classification.get("model_votes") or []:
            if not isinstance(vote, dict):
                continue
            vote_name = str(vote.get("model") or vote.get("model_name") or "").strip()
            primary_name = str(classification.get("model") or classification.get("model_name") or "").strip()
            if vote_name and vote_name == primary_name:
                continue
            _insert_classification(conn, complaint_id, vote, is_primary=False)
        action_plan = classification.get("action_plan")
        if isinstance(action_plan, dict) and action_plan:
            recommendation_id = _insert_rag_recommendation(conn, complaint_id, classification_id, action_plan)
        else:
            recommendation_id = None

        conn.execute(
            """
            INSERT INTO case_status_history(
                complaint_id, old_status, new_status, changed_by, notes, changed_at
            ) VALUES (?,?,?,?,?,?)
            """,
            (complaint_id, None, "Pending", submitted_by, "Complaint submitted", now),
        )
        log_audit(
            conn,
            actor=submitted_by,
            action="create_complaint",
            entity_type="complaint",
            entity_id=complaint_id,
            details={"case_code": case_code, "classification_id": classification_id, "recommendation_id": recommendation_id},
        )
        return case_code


def add_classification(
    case_code: str,
    classification: dict[str, Any],
    *,
    make_primary: bool = False,
) -> int:
    """Store an additional model prediction for the same complaint.

    This allows mBERT, XLM-RoBERTa and the baseline classifier to be compared on
    one complaint without overwriting each other.
    """
    with transaction() as conn:
        complaint = conn.execute("SELECT * FROM complaints WHERE case_code=?", (case_code,)).fetchone()
        if not complaint:
            raise ValueError(f"Unknown case_code: {case_code}")
        if make_primary:
            conn.execute("UPDATE classifications SET is_primary=0 WHERE complaint_id=?", (complaint["id"],))
        cid = _insert_classification(conn, complaint["id"], classification, is_primary=make_primary)
        if make_primary:
            sector = _canonical_sector(classification.get("sector"))
            conn.execute(
                """
                UPDATE complaints
                SET sector=?, sentiment=?, score=?, priority=?, confidence=?, model=?, tags=?, updated_at=?
                WHERE id=?
                """,
                (
                    sector,
                    classification.get("sentiment"),
                    classification.get("score"),
                    classification.get("priority"),
                    _confidence_to_text(classification.get("sector_conf", classification.get("confidence"))),
                    classification.get("model") or classification.get("model_name"),
                    _json_dumps(classification.get("tags")),
                    _now(),
                    complaint["id"],
                ),
            )
        log_audit(conn, actor="system", action="add_classification", entity_type="complaint", entity_id=complaint["id"], details={"classification_id": cid})
        return cid


def list_classifications_for_case(case_id_or_code: int | str) -> list[dict[str, Any]]:
    """Return every stored model vote for a complaint, primary first."""
    conn = get_connection()
    try:
        token = str(case_id_or_code)
        if token.isdigit():
            complaint = conn.execute("SELECT id FROM complaints WHERE id=?", (int(token),)).fetchone()
        else:
            complaint = conn.execute("SELECT id FROM complaints WHERE case_code=?", (token,)).fetchone()
        if not complaint:
            return []
        rows = conn.execute(
            """
            SELECT * FROM classifications
            WHERE complaint_id=?
            ORDER BY is_primary DESC, id ASC
            """,
            (complaint["id"],),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def list_complaints(*, include_demo: bool = True) -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        where = "" if include_demo else "WHERE is_demo=0"
        rows = conn.execute(
            f"""
            SELECT * FROM complaints
            {where}
            ORDER BY
                CASE priority WHEN 'Urgent' THEN 1 WHEN 'High' THEN 2 WHEN 'Medium' THEN 3 ELSE 4 END,
                COALESCE(score, 0) ASC,
                id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def fetch_complaints_dataframe(*, include_demo: bool = True):
    import pandas as pd

    conn = get_connection()
    try:
        where = "" if include_demo else "WHERE is_demo=0"
        df = pd.read_sql_query(f"SELECT * FROM complaints {where} ORDER BY id DESC", conn)
        if not df.empty and "sector" in df.columns:
            df["sector"] = df["sector"].map(_canonical_sector)
        return df
    finally:
        conn.close()


def update_case_status(
    case_id_or_code: int | str,
    new_status: str,
    *,
    reviewed_by: str = "Desk_Officer_Triangulo",
    notes: str = "",
) -> None:
    with transaction() as conn:
        row = conn.execute(
            "SELECT * FROM complaints WHERE id=? OR case_code=? LIMIT 1",
            (case_id_or_code, str(case_id_or_code)),
        ).fetchone()
        if not row:
            raise ValueError(f"Complaint not found: {case_id_or_code}")
        old_status = row["status"] or "Pending"
        now = _now()
        conn.execute(
            """
            UPDATE complaints
            SET status=?, reviewed_by=?, reviewed_at=?, admin_notes=?, updated_at=?
            WHERE id=?
            """,
            (new_status, reviewed_by, now, notes or row["admin_notes"], now, row["id"]),
        )
        conn.execute(
            """
            INSERT INTO case_status_history(
                complaint_id, old_status, new_status, changed_by, notes, changed_at
            ) VALUES (?,?,?,?,?,?)
            """,
            (row["id"], old_status, new_status, reviewed_by, notes, now),
        )
        log_audit(
            conn,
            actor=reviewed_by,
            action="update_status",
            entity_type="complaint",
            entity_id=row["id"],
            details={"old_status": old_status, "new_status": new_status, "notes": notes},
        )


def record_human_evaluation(
    case_code: str,
    evaluator_group: str,
    sentiment_accuracy: int,
    sector_correctness: int,
    recommendation_relevance: int,
    system_usability: int,
    feedback_notes: str = "",
    evaluator_token: str | None = None,
) -> int:
    vals = [sentiment_accuracy, sector_correctness, recommendation_relevance, system_usability]
    if any(int(v) < 1 or int(v) > 5 for v in vals):
        raise ValueError("All evaluation ratings must be between 1 and 5")
    now = _now()
    with transaction() as conn:
        complaint = conn.execute("SELECT id FROM complaints WHERE case_code=?", (case_code,)).fetchone()

        # Preserve compatibility with older code/queries.
        legacy_cur = conn.execute(
            """
            INSERT INTO accuracy_ratings(
                case_code, evaluator_group, sentiment_accuracy, sector_correctness,
                recommendation_relevance, system_usability, feedback_notes, created_at
            ) VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                case_code,
                evaluator_group,
                int(sentiment_accuracy),
                int(sector_correctness),
                int(recommendation_relevance),
                int(system_usability),
                feedback_notes,
                now,
            ),
        )
        cur = conn.execute(
            """
            INSERT INTO human_evaluations(
                complaint_id, case_code, evaluator_group, evaluator_token,
                sentiment_accuracy, sector_correctness, recommendation_relevance,
                system_usability, feedback_notes, legacy_rating_id, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                complaint["id"] if complaint else None,
                case_code,
                evaluator_group,
                evaluator_token,
                int(sentiment_accuracy),
                int(sector_correctness),
                int(recommendation_relevance),
                int(system_usability),
                feedback_notes,
                int(legacy_cur.lastrowid),
                now,
            ),
        )
        log_audit(conn, actor=evaluator_group, action="submit_evaluation", entity_type="complaint", entity_id=case_code)
        conn.execute(
            """
            UPDATE evaluation_assignments
            SET completed_at=?
            WHERE case_code=? AND evaluator_group=? AND completed_at IS NULL
            """,
            (now, case_code, evaluator_group),
        )
        return int(cur.lastrowid)


def list_feedback_entries(limit: int = 200) -> list[dict[str, Any]]:
    """Return human/intervenor evaluation rows for the admin Feedback Logs tab."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT
                he.id,
                he.case_code,
                he.evaluator_group,
                he.evaluator_token,
                he.sentiment_accuracy,
                he.sector_correctness,
                he.recommendation_relevance,
                he.system_usability,
                he.feedback_notes,
                he.created_at,
                c.raw_text,
                c.sector,
                c.sentiment,
                c.priority,
                c.status
            FROM human_evaluations he
            LEFT JOIN complaints c ON c.case_code = he.case_code
            ORDER BY he.created_at DESC, he.id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        entries: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            notes = (item.get("feedback_notes") or "").strip()
            item["notes"] = notes
            item["comment"] = notes
            item["message"] = notes
            item["evaluator"] = item.get("evaluator_group") or "Evaluator"
            item["created"] = item.get("created_at") or ""
            item["timestamp"] = item.get("created_at") or ""
            avg_vals = [
                item.get("sentiment_accuracy"),
                item.get("sector_correctness"),
                item.get("recommendation_relevance"),
                item.get("system_usability"),
            ]
            numeric = [float(v) for v in avg_vals if v is not None]
            item["average"] = round(sum(numeric) / len(numeric), 2) if numeric else 0.0
            entries.append(item)
        return entries
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def get_evaluation_stats() -> dict[str, Any]:
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   AVG(sentiment_accuracy) AS avg_sent,
                   AVG(sector_correctness) AS avg_sec,
                   AVG(recommendation_relevance) AS avg_rec,
                   AVG(system_usability) AS avg_sus
            FROM human_evaluations
            """
        ).fetchone()
        n = int(row["n"] or 0)
        avg_sent = round(float(row["avg_sent"]), 2) if row["avg_sent"] is not None else 0.0
        avg_sec = round(float(row["avg_sec"]), 2) if row["avg_sec"] is not None else 0.0
        avg_rec = round(float(row["avg_rec"]), 2) if row["avg_rec"] is not None else 0.0
        avg_sus = round(float(row["avg_sus"]), 2) if row["avg_sus"] is not None else 0.0
        overall = round((avg_sent + avg_sec + avg_rec + avg_sus) / 4.0, 2) if n else 0.0
        return {
            "total": n,
            "total_evaluations": n,
            "avg_sent": avg_sent,
            "avg_sentiment": avg_sent,
            "avg_sec": avg_sec,
            "avg_sector": avg_sec,
            "avg_rec": avg_rec,
            "avg_relevance": avg_rec,
            "avg_sus": avg_sus,
            "overall_avg": overall,
            "avg_overall": overall,
            # Kappa requires paired/multi-rater label data; never fabricate it.
            "cohen_kappa": compute_cohen_kappa(),
            "kappa": get_kappa_stats(),
        }
    finally:
        conn.close()


def record_rag_evaluation(
    recommendation_id: int,
    *,
    faithfulness: float | None,
    answer_relevance: float | None,
    context_precision: float | None,
    evaluator_method: str = "RAGAS",
    evaluator_version: str | None = None,
    notes: str = "",
    conn: sqlite3.Connection | None = None,
) -> int:
    for name, value in {
        "faithfulness": faithfulness,
        "answer_relevance": answer_relevance,
        "context_precision": context_precision,
    }.items():
        if value is not None and not 0 <= float(value) <= 1:
            raise ValueError(f"{name} must be in [0, 1]")

    # If no connection provided, use transaction context manager (for standalone calls)
    if conn is None:
        with transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO rag_evaluations(
                    recommendation_id, faithfulness, answer_relevance, context_precision,
                    evaluator_method, evaluator_version, notes, evaluated_at
                ) VALUES (?,?,?,?,?,?,?,?)
                """,
                (
                    recommendation_id,
                    faithfulness,
                    answer_relevance,
                    context_precision,
                    evaluator_method,
                    evaluator_version,
                    notes,
                    _now(),
                ),
            )
            return int(cur.lastrowid)
    else:
        # Use existing connection (for nested calls within a transaction)
        cur = conn.execute(
            """
            INSERT INTO rag_evaluations(
                recommendation_id, faithfulness, answer_relevance, context_precision,
                evaluator_method, evaluator_version, notes, evaluated_at
            ) VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                recommendation_id,
                faithfulness,
                answer_relevance,
                context_precision,
                evaluator_method,
                evaluator_version,
                notes,
                _now(),
            ),
        )
        return int(cur.lastrowid)


def get_rag_evaluation_stats() -> dict[str, Any]:
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   AVG(faithfulness) AS faithfulness,
                   AVG(answer_relevance) AS answer_relevance,
                   AVG(context_precision) AS context_precision
            FROM rag_evaluations
            """
        ).fetchone()
        return {
            "n": int(row["n"] or 0),
            "faithfulness": float(row["faithfulness"]) if row["faithfulness"] is not None else None,
            "answer_relevance": float(row["answer_relevance"]) if row["answer_relevance"] is not None else None,
            "context_precision": float(row["context_precision"]) if row["context_precision"] is not None else None,
        }
    finally:
        conn.close()


def get_latest_rag_evaluation(recommendation_id: int) -> dict[str, Any] | None:
    """Get the most recent RAGAS evaluation for a recommendation."""
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT faithfulness, answer_relevance, context_precision, evaluator_method, evaluated_at
            FROM rag_evaluations
            WHERE recommendation_id = ?
            ORDER BY evaluated_at DESC
            LIMIT 1
            """,
            (recommendation_id,)
        ).fetchone()

        if row is None:
            return None

        return {
            "faithfulness": float(row["faithfulness"]) if row["faithfulness"] is not None else None,
            "answer_relevance": float(row["answer_relevance"]) if row["answer_relevance"] is not None else None,
            "context_precision": float(row["context_precision"]) if row["context_precision"] is not None else None,
            "evaluator_method": row["evaluator_method"],
            "evaluated_at": row["evaluated_at"]
        }
    finally:
        conn.close()


def get_latest_rag_evaluation_for_case(case_code: str) -> dict[str, Any] | None:
    """Return the newest stored RAGAS row for a case, or None if unevaluated."""
    if not case_code:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT e.faithfulness, e.answer_relevance, e.context_precision,
                   e.evaluator_method, e.evaluated_at
            FROM rag_evaluations e
            JOIN rag_recommendations r ON r.id = e.recommendation_id
            JOIN complaints c ON c.id = r.complaint_id
            WHERE c.case_code = ?
            ORDER BY e.evaluated_at DESC, e.id DESC
            LIMIT 1
            """,
            (case_code,),
        ).fetchone()
        if row is None:
            return None
        return {
            "faithfulness": float(row["faithfulness"]) if row["faithfulness"] is not None else None,
            "answer_relevance": float(row["answer_relevance"]) if row["answer_relevance"] is not None else None,
            "context_precision": float(row["context_precision"]) if row["context_precision"] is not None else None,
            "evaluator_method": row["evaluator_method"],
            "evaluated_at": row["evaluated_at"],
        }
    finally:
        conn.close()


def create_model_experiment(**fields: Any) -> int:
    allowed = {
        "experiment_name", "model_name", "model_version", "task", "dataset_name",
        "dataset_size", "train_size", "validation_size", "test_size", "random_seed",
        "split_strategy", "hyperparameters_json", "artifact_path", "started_at",
        "completed_at", "notes",
    }
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown)}")
    required = ["experiment_name", "model_name", "task"]
    for key in required:
        if not fields.get(key):
            raise ValueError(f"{key} is required")
    columns = list(fields)
    values = [fields[c] for c in columns]
    placeholders = ",".join("?" for _ in columns)
    with transaction() as conn:
        cur = conn.execute(
            f"INSERT INTO model_experiments({','.join(columns)}) VALUES ({placeholders})",
            values,
        )
        return int(cur.lastrowid)


def record_model_metrics(experiment_id: int, metrics: dict[str, float], *, split: str = "test", class_label: str | None = None) -> None:
    with transaction() as conn:
        for name, value in metrics.items():
            conn.execute(
                """
                INSERT INTO model_metrics(experiment_id, split, metric_name, metric_value, class_label, recorded_at)
                VALUES (?,?,?,?,?,?)
                """,
                (experiment_id, split, name, float(value), class_label, _now()),
            )


def get_kpis() -> dict[str, Any]:
    conn = get_connection()
    try:
        total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] or 0
        urgent_high = conn.execute("SELECT COUNT(*) FROM complaints WHERE priority IN ('Urgent','High')").fetchone()[0] or 0
        pending = conn.execute("SELECT COUNT(*) FROM complaints WHERE status='Pending'").fetchone()[0] or 0
        avg_score = conn.execute("SELECT AVG(score) FROM complaints").fetchone()[0]
        avg_conf = conn.execute(
            "SELECT AVG(sector_confidence) FROM classifications WHERE is_primary=1 AND sector_confidence IS NOT NULL"
        ).fetchone()[0]
        return {
            "total": int(total),
            "urgent_high": int(urgent_high),
            "pending": int(pending),
            "avg_score": round(float(avg_score), 2) if avg_score is not None else 0.0,
            "avg_conf": f"{float(avg_conf) * 100:.1f}%" if avg_conf is not None else "—",
        }
    finally:
        conn.close()


def get_sentiment_distribution(*, include_demo: bool = False) -> list[dict[str, Any]]:
    """Live complaint shares. Empty when nothing has been stored."""
    conn = get_connection()
    try:
        where = "" if include_demo else "WHERE is_demo=0"
        rows = conn.execute(
            f"SELECT sentiment, COUNT(*) AS cnt FROM complaints {where} GROUP BY sentiment"
        ).fetchall()
    finally:
        conn.close()
    counts = {str(r["sentiment"]): int(r["cnt"] or 0) for r in rows}
    total = sum(counts.values())
    if total <= 0:
        return []
    return [
        {
            "sentiment": name,
            "count": counts.get(name, 0),
            "pct": round(100.0 * counts.get(name, 0) / total, 1),
        }
        for name in ("Negative", "Neutral", "Positive")
    ]


def get_sentiment_trends() -> tuple[list[dict[str, Any]], str]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT SUBSTR(submitted_at,1,10) AS dt,
                   COUNT(*) AS total_cnt,
                   SUM(CASE WHEN sentiment='Negative' THEN 1 ELSE 0 END) AS neg_cnt,
                   AVG(score) AS avg_sc
            FROM complaints
            WHERE submitted_at IS NOT NULL AND LENGTH(submitted_at) >= 10
            GROUP BY dt ORDER BY dt DESC LIMIT 7
            """
        ).fetchall()
        if not rows:
            return [], "No complaint trend data yet"
        rows = list(reversed(rows))
        max_neg = max((r["neg_cnt"] or 0) for r in rows) or 1
        trend: list[dict[str, Any]] = []
        spike_dt = None
        spike_day = None
        for r in rows:
            dt = r["dt"]
            try:
                day = datetime.strptime(dt, "%Y-%m-%d").strftime("%a")
            except Exception:
                day = dt[-5:]
            neg = int(r["neg_cnt"] or 0)
            avg = float(r["avg_sc"] or 0.0)
            spike = (neg >= 25) or (neg == max_neg and neg > 15 and avg < -0.60)
            if spike and spike_dt is None:
                spike_dt, spike_day = dt, day
            trend.append({
                "day": day,
                "neg_h": min(95, max(25, int((neg / max_neg) * 85))) if max_neg else 25,
                "score": f"{avg:.2f}",
                "spike": spike,
            })
        if spike_dt:
            top = conn.execute(
                """
                SELECT sector, COUNT(*) AS cnt FROM complaints
                WHERE SUBSTR(submitted_at,1,10)=?
                GROUP BY sector ORDER BY cnt DESC LIMIT 1
                """,
                (spike_dt,),
            ).fetchone()
            sector = _canonical_sector(top["sector"]) if top else "Unknown"
            warning = f"⚠️ Spike ({spike_day}): High Volume of {sector} Citizen Grievances"
        else:
            warning = "✓ Stable Trend: Normal distribution across all 5 municipal sectors"
        return trend, warning
    finally:
        conn.close()


def get_sector_breakdown() -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] or 0
        if not total:
            return []
        rows = conn.execute("SELECT sector, COUNT(*) AS cnt FROM complaints GROUP BY sector ORDER BY cnt DESC").fetchall()
        return [
            {
                "sector": _canonical_sector(r["sector"]),
                "count": int(r["cnt"]),
                "pct": round(int(r["cnt"]) / total * 100),
            }
            for r in rows
        ]
    finally:
        conn.close()


def export_complaints_csv(export_path: str | Path | None = None) -> tuple[bool, int, str]:
    try:
        export_dir = BASE_DIR / "exports"
        export_dir.mkdir(exist_ok=True)
        path = Path(export_path) if export_path else export_dir / "exported_complaints.csv"
        conn = get_connection()
        try:
            rows = conn.execute(
                """
                SELECT case_code, submitted_at, sector, sentiment, score, priority,
                       confidence, status, raw_text, precedent
                FROM complaints ORDER BY id DESC
                """
            ).fetchall()
        finally:
            conn.close()
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Case Code", "Timestamp", "Sector", "Sentiment", "Sentiment Score",
                "Priority", "Model Confidence", "Status", "Complaint Text", "Precedent / Legal Citation",
            ])
            for r in rows:
                writer.writerow(list(r))
        return True, len(rows), str(path)
    except Exception as exc:
        return False, 0, str(exc)



def get_model_benchmark_summary() -> list[dict[str, Any]]:
    """Return one row per model/task from actually stored experiment metrics.

    No placeholder benchmark values are synthesized. If no experiments have been
    recorded, the caller receives an empty list and should show "Not evaluated".
    """
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT e.id AS experiment_id, e.experiment_name, e.model_name, e.model_version,
                   e.task, e.dataset_name, e.dataset_size, e.train_size,
                   e.validation_size, e.test_size, e.completed_at,
                   MAX(CASE WHEN m.metric_name IN ('macro_f1','f1_macro','macro_f1_score') THEN m.metric_value END) AS macro_f1,
                   MAX(CASE WHEN m.metric_name IN ('accuracy','acc') THEN m.metric_value END) AS accuracy,
                   MAX(CASE WHEN m.metric_name IN ('macro_precision','precision_macro') THEN m.metric_value END) AS macro_precision,
                   MAX(CASE WHEN m.metric_name IN ('macro_recall','recall_macro') THEN m.metric_value END) AS macro_recall
            FROM model_experiments e
            LEFT JOIN model_metrics m ON m.experiment_id=e.id AND m.split='test' AND m.class_label IS NULL
            GROUP BY e.id
            ORDER BY COALESCE(e.completed_at, e.started_at) DESC, e.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _paired_rubric_by_case() -> dict[str, dict[str, list[int]]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT case_code, evaluator_group, sentiment_accuracy, sector_correctness,
                   recommendation_relevance, system_usability, created_at
            FROM human_evaluations
            ORDER BY case_code, created_at, id
            """
        ).fetchall()
    finally:
        conn.close()
    by_case: dict[str, dict[str, list[int]]] = {}
    for row in rows:
        case = str(row["case_code"] or "")
        group = str(row["evaluator_group"] or "Evaluator")
        labels = [
            int(row["sentiment_accuracy"]),
            int(row["sector_correctness"]),
            int(row["recommendation_relevance"]),
            int(row["system_usability"]),
        ]
        by_case.setdefault(case, {})
        if group not in by_case[case]:
            by_case[case][group] = labels
    return by_case


def compute_cohen_kappa() -> float | None:
    """Quadratic weighted κ from two rater groups on the same cases."""
    from annotation_workflow import rubric_quadratic_kappa

    return rubric_quadratic_kappa(_paired_rubric_by_case()).get("cohen_kappa")


def load_annotation_agreement(path: Path | None = None) -> dict[str, Any] | None:
    report_path = path or (BASE_DIR / "results" / "annotation_agreement.json")
    if not report_path.is_file():
        return None
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("kappa_overall") is None and not payload.get("kappa"):
        return None
    return payload


def get_kappa_stats() -> dict[str, Any]:
    from annotation_workflow import KAPPA_THRESHOLD, rubric_quadratic_kappa

    rubric = rubric_quadratic_kappa(_paired_rubric_by_case())
    annotation = load_annotation_agreement()
    annotation_overall = None if annotation is None else annotation.get("kappa_overall")
    return {
        "threshold": KAPPA_THRESHOLD,
        "rubric": rubric,
        "annotation": annotation,
        "annotation_kappa": annotation_overall,
        "cohen_kappa": rubric.get("cohen_kappa"),
    }


def get_priority_heatmap() -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT sector, priority, COUNT(*) AS cnt
            FROM complaints
            WHERE COALESCE(is_demo, 0)=0
            GROUP BY sector, priority
            """
        ).fetchall()
        counts: dict[str, dict[str, int]] = {s: {p: 0 for p in PRIORITIES} for s in SECTORS}
        for row in rows:
            sector = _canonical_sector(row["sector"])
            priority = str(row["priority"] or "Medium")
            if priority not in PRIORITIES:
                priority = "Medium"
            counts[sector][priority] += int(row["cnt"] or 0)
        return [{"sector": sector, **counts[sector]} for sector in SECTORS]
    finally:
        conn.close()


def assign_evaluation_pack(
    n: int = 30,
    *,
    evaluator_groups: tuple[str, ...] = ("Administrator", "Domain Expert"),
    seed: int = 42,
) -> dict[str, Any]:
    import random

    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT case_code FROM complaints
            WHERE case_code IS NOT NULL AND TRIM(case_code) != ''
            ORDER BY id DESC
            """
        ).fetchall()
        codes = [r["case_code"] for r in rows]
    finally:
        conn.close()
    if not codes:
        return {"pack_id": None, "assigned": 0, "requested": n, "cases": []}
    rng = random.Random(seed)
    sample = codes[:]
    rng.shuffle(sample)
    sample = sample[: min(n, len(sample))]
    pack_id = f"PACK-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    now = _now()
    with transaction() as conn:
        for case_code in sample:
            for group in evaluator_groups:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO evaluation_assignments(
                        pack_id, case_code, evaluator_group, assigned_at
                    ) VALUES (?,?,?,?)
                    """,
                    (pack_id, case_code, group, now),
                )
    return {"pack_id": pack_id, "assigned": len(sample), "requested": n, "cases": sample}


def list_evaluation_pack(pack_id: str | None = None) -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        if pack_id:
            rows = conn.execute(
                "SELECT * FROM evaluation_assignments WHERE pack_id=? ORDER BY id",
                (pack_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM evaluation_assignments
                WHERE pack_id = (
                    SELECT pack_id FROM evaluation_assignments ORDER BY assigned_at DESC, id DESC LIMIT 1
                )
                ORDER BY id
                """
            ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def mark_evaluation_complete(case_code: str, evaluator_group: str) -> None:
    with transaction() as conn:
        conn.execute(
            """
            UPDATE evaluation_assignments
            SET completed_at=?
            WHERE case_code=? AND evaluator_group=? AND completed_at IS NULL
            """,
            (_now(), case_code, evaluator_group),
        )


def _experiment_exists(experiment_name: str) -> bool:
    conn = get_connection()
    try:
        existing = conn.execute(
            "SELECT COUNT(*) FROM model_experiments WHERE experiment_name=?",
            (experiment_name,),
        ).fetchone()[0]
        return bool(existing)
    except sqlite3.OperationalError:
        return True
    finally:
        conn.close()


def seed_chapter4_experiments() -> None:
    """Load recorded Chapter 4 metrics into model_experiments once."""
    metrics_path = BASE_DIR / "results" / "evaluation_metrics.json"
    if metrics_path.exists() and not _experiment_exists("chapter4_manuscript_baseline"):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        dataset = payload.get("dataset") or {}
        models = payload.get("models") or {}
        for task_key, block in models.items():
            if not isinstance(block, dict):
                continue
            experiment_id = create_model_experiment(
                experiment_name="chapter4_manuscript_baseline",
                model_name=str(block.get("champion_model") or "TF-IDF + Logistic Regression"),
                model_version="manuscript-500",
                task=str(block.get("target") or task_key),
                dataset_name=str(dataset.get("source") or "manuscript_target_corpus_500.csv"),
                dataset_size=int(dataset.get("total_rows") or 500),
                train_size=int(dataset.get("train_rows") or 350),
                validation_size=75,
                test_size=int(dataset.get("test_rows") or 150),
                split_strategy="70/15/15 held-out",
                artifact_path=str(metrics_path),
                completed_at=_now(),
                notes="Loaded from results/evaluation_metrics.json (5-sector TF-IDF/LR baseline).",
            )
            record_model_metrics(
                experiment_id,
                {
                    "accuracy": float(block.get("accuracy") or 0),
                    "macro_precision": float(block.get("precision_macro") or 0),
                    "macro_recall": float(block.get("recall_macro") or 0),
                    "macro_f1": float(block.get("f1_macro") or 0),
                },
                split="test",
            )
    bench_path = BASE_DIR / "models" / "benchmark_report.json"
    if bench_path.exists() and not _experiment_exists("chapter4_table7_transformer_70"):
        payload = json.loads(bench_path.read_text(encoding="utf-8"))
        for key, block in payload.items():
            if not isinstance(block, dict):
                continue
            model_name = str(block.get("model_name") or key)
            for task in ("sector", "sentiment"):
                metrics = block.get(task) or {}
                if not isinstance(metrics, dict) or "accuracy" not in metrics:
                    continue
                experiment_id = create_model_experiment(
                    experiment_name="chapter4_table7_transformer_70",
                    model_name=model_name,
                    model_version="table7-70",
                    task=task,
                    dataset_name="transformer held-out (4 sectors, 70 cases)",
                    dataset_size=70,
                    test_size=70,
                    split_strategy="held-out 70-case / 4-sector split (not the 500-record 5-sector split)",
                    artifact_path=str(bench_path),
                    completed_at=_now(),
                    notes="Chapter 4 Table 7. Four-sector labels; Peace & Order was folded into Safety/General. Not a 5-sector comparison.",
                )
                record_model_metrics(
                    experiment_id,
                    {
                        "accuracy": float(metrics.get("accuracy") or 0),
                        "macro_precision": float(metrics.get("precision_macro") or 0),
                        "macro_recall": float(metrics.get("recall_macro") or 0),
                        "macro_f1": float(metrics.get("f1_macro") or 0),
                    },
                    split="test",
                )


def get_language_breakdown() -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT COALESCE(language, 'Unknown') AS language, COUNT(*) AS cnt
            FROM classifications
            WHERE is_primary=1 AND language IS NOT NULL AND TRIM(language) != ''
            GROUP BY language
            ORDER BY cnt DESC
            """
        ).fetchall()
        total = sum(int(r["cnt"] or 0) for r in rows) or 1
        return [
            {
                "language": r["language"],
                "count": int(r["cnt"] or 0),
                "pct": round(int(r["cnt"] or 0) * 100 / total),
            }
            for r in rows
        ]
    finally:
        conn.close()


def register_default_knowledge_sources() -> None:
    kb_dir = BASE_DIR / "naga_knowledge_base"
    if not kb_dir.exists():
        return
    conn = get_connection()
    try:
        existing_paths = {
            str(row["source_path"])
            for row in conn.execute("SELECT source_path FROM knowledge_sources WHERE source_path IS NOT NULL").fetchall()
        }
    except sqlite3.OperationalError:
        existing_paths = set()
    finally:
        conn.close()
    for path in sorted(kb_dir.glob("*.txt")):
        if str(path) in existing_paths:
            continue
        register_knowledge_source(
            title=path.stem.replace("_", " ").title(),
            document_type="ordinance_extract",
            source_path=str(path),
            version_label="manuscript-kb",
            is_verified=True,
            verified_by="system",
            content=path.read_text(encoding="utf-8"),
        )


def register_knowledge_source(
    *,
    title: str,
    document_type: str | None = None,
    reference_code: str | None = None,
    source_path: str | None = None,
    version_label: str | None = None,
    is_verified: bool = False,
    verified_by: str | None = None,
    content: str | bytes | None = None,
) -> int:
    if isinstance(content, str):
        content = content.encode("utf-8")
    content_hash = hashlib.sha256(content).hexdigest() if content is not None else None
    now = _now()
    with transaction() as conn:
        cur = conn.execute(
            """
            INSERT INTO knowledge_sources(
                title, document_type, reference_code, source_path, version_label,
                content_hash, is_verified, verified_by, verified_at, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (
                title,
                document_type,
                reference_code,
                source_path,
                version_label,
                content_hash,
                1 if is_verified else 0,
                verified_by,
                now if is_verified else None,
                now,
            ),
        )
        return int(cur.lastrowid)


# ---------------------------------------------------------------------------
# Identity / authentication (users table). Additive only — never drops rows.
# ---------------------------------------------------------------------------
DEVELOPER_TOKEN = os.environ.get("BRGY_DEV_TOKEN", "ALFONSO_DEV_TEAM_2026")
DEFAULT_SUPERADMIN_PASSWORD = "SuperAdmin@2026"

_SUPER_ADMIN_SEEDS = (
    ("atienza_dev", "Lawrence Atienza", "Team Leader"),
    ("morandarte_dev", "John Careal Morandarte", "Core Developer"),
    ("parro_dev", "Carl Gerald Parro", "Core Developer"),
    ("rana_dev", "Mark Vincent Raña", "Core Developer"),
)
_SUPERADMIN_USERNAMES = frozenset(u.lower() for u, _, _ in _SUPER_ADMIN_SEEDS)


def _hash_password(password: str) -> str:
    """Hash a password with bcrypt when available, otherwise salted SHA-256."""
    raw = (password or "").encode("utf-8")
    try:
        import bcrypt  # type: ignore

        return bcrypt.hashpw(raw, bcrypt.gensalt()).decode("ascii")
    except Exception:
        salt = os.urandom(16).hex()
        digest = hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()
        return f"sha256${salt}${digest}"


def _verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    password = password or ""
    if stored.startswith("$2"):
        try:
            import bcrypt  # type: ignore

            return bcrypt.checkpw(password.encode("utf-8"), stored.encode("ascii"))
        except Exception:
            return False
    if stored.startswith("sha256$"):
        parts = stored.split("$", 2)
        if len(parts) != 3:
            return False
        _, salt, digest = parts
        check = hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()
        return hmac.compare_digest(check, digest)
    if "$" in stored:
        salt, digest = stored.split("$", 1)
        candidates = [
            hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest(),
            hashlib.sha256((salt + password).encode("utf-8")).hexdigest(),
            hashlib.sha256((password + salt).encode("utf-8")).hexdigest(),
        ]
        if len(salt) % 2 == 0:
            try:
                candidates.append(hashlib.sha256(bytes.fromhex(salt) + password.encode("utf-8")).hexdigest())
            except ValueError:
                pass
        return any(hmac.compare_digest(c, digest) for c in candidates)
    legacy = hashlib.sha256(password.encode("utf-8")).hexdigest()
    return hmac.compare_digest(legacy, stored)


def _users_layout(conn: sqlite3.Connection) -> dict[str, str | None]:
    """Adapt to whichever users schema is already on disk (never recreate the table)."""
    cols = _columns(conn, "users")
    return {
        "pk": "user_id" if "user_id" in cols else "id",
        "password": "hashed_password" if "hashed_password" in cols else "password_hash",
        "name": "full_name" if "full_name" in cols else ("display_name" if "display_name" in cols else None),
        "display_name": "display_name" if "display_name" in cols else None,
        "designation": "designation" if "designation" in cols else None,
        "profile_picture": "profile_picture" if "profile_picture" in cols else None,
    }


def _insert_user_row(
    conn: sqlite3.Connection,
    *,
    username: str,
    password_hash: str,
    role: str,
    full_name: str,
    designation: str,
    profile_picture: str | None = None,
) -> None:
    layout = _users_layout(conn)
    cols = _columns(conn, "users")
    fields = ["username", str(layout["password"]), "role"]
    values: list[Any] = [username, password_hash, role]
    if layout["name"]:
        fields.append(str(layout["name"]))
        values.append(full_name)
    if layout["display_name"] and layout["display_name"] not in fields:
        fields.append(str(layout["display_name"]))
        values.append(full_name)
    if layout["designation"]:
        fields.append(str(layout["designation"]))
        values.append(designation)
    if layout["profile_picture"]:
        fields.append(str(layout["profile_picture"]))
        values.append(profile_picture)
    if "created_at" in cols:
        fields.append("created_at")
        values.append(_now())
    placeholders = ", ".join("?" for _ in fields)
    conn.execute(
        f"INSERT INTO users({', '.join(fields)}) VALUES ({placeholders})",
        values,
    )


def _normalize_role(role: str | None) -> str:
    value = (role or "resident").strip().lower().replace(" ", "")
    if value in ("super_admin", "super-admin", "superadmin"):
        return "superadmin"
    if value in ("admin", "officer", "official"):
        return "admin"
    return "resident"


def _persistable_role(conn: sqlite3.Connection, role: str) -> str:
    """Keep CHECK constraints on the existing users table intact.

    Some deployments only allow resident/admin/officer/evaluator. Superadmin
    accounts are still seeded; the elevated role is restored in _user_record().
    """
    role = _normalize_role(role)
    ddl_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='users'"
    ).fetchone()
    ddl = (ddl_row[0] if ddl_row else "") or ""
    if role == "superadmin" and "superadmin" not in ddl.lower():
        return "admin"
    return role


def _user_record(row: sqlite3.Row | dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    user_id = data.get("user_id") if data.get("user_id") is not None else data.get("id")
    username = (data.get("username") or "").strip()
    role = _normalize_role(data.get("role"))
    if username.lower() in _SUPERADMIN_USERNAMES:
        role = "superadmin"
    return {
        "user_id": user_id,
        "id": user_id,
        "username": username,
        "role": role,
        "is_super_admin": role == "superadmin",
        "full_name": data.get("full_name") or data.get("display_name") or "",
        "display_name": data.get("display_name") or data.get("full_name") or username,
        "designation": data.get("designation") or "",
        "profile_picture": data.get("profile_picture"),
        "created_at": data.get("created_at"),
        "is_active": bool(data.get("is_active", 1)),
    }


def _stored_password(row: sqlite3.Row | dict[str, Any]) -> str | None:
    data = dict(row)
    return data.get("hashed_password") or data.get("password_hash")


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        pk = _users_layout(conn)["pk"]
        row = conn.execute(f"SELECT * FROM users WHERE {pk} = ?", (user_id,)).fetchone()
        return _user_record(row)
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    """Return a public user dict on success, or None if credentials are invalid."""
    username = (username or "").strip()
    if not username or not password:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
            (username,),
        ).fetchone()
        if row is None:
            return None
        if "is_active" in row.keys() and not bool(row["is_active"]):
            return None
        if not _verify_password(password, _stored_password(row)):
            return None
        return _user_record(row)
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


def list_users() -> list[dict[str, Any]]:
    """Return all user accounts in stable ID order, without password hashes."""
    conn = get_connection()
    try:
        pk = _users_layout(conn)["pk"]
        rows = conn.execute(f"SELECT * FROM users ORDER BY {pk}").fetchall()
        return [user for row in rows if (user := _user_record(row)) is not None]
    finally:
        conn.close()


def set_user_active(user_id: int, is_active: bool, *, actor: str | None = None) -> bool:
    """Enable or disable a user account and record the administrative change."""
    if not user_id:
        raise ValueError("A valid user ID is required.")
    conn = get_connection()
    try:
        pk = _users_layout(conn)["pk"]
        row = conn.execute(
            f"SELECT username FROM users WHERE {pk} = ?",
            (int(user_id),),
        ).fetchone()
        if row is None:
            raise ValueError("User account not found.")
        active = bool(is_active)
        conn.execute(
            f"UPDATE users SET is_active = ? WHERE {pk} = ?",
            (1 if active else 0, int(user_id)),
        )
        log_audit(
            conn,
            actor=actor,
            action="enable_user" if active else "disable_user",
            entity_type="user",
            entity_id=user_id,
            details={"username": row["username"], "is_active": active},
        )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _resident_user_row(row: sqlite3.Row | dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    user_id = data.get("user_id") if data.get("user_id") is not None else data.get("id")
    email = (data.get("email") or data.get("username") or "").strip().lower()
    display_name = (
        data.get("display_name")
        or data.get("full_name")
        or email
        or data.get("username")
        or "Resident User"
    )
    profile_image = data.get("profile_image") or data.get("profile_picture") or ""
    return {
        "id": user_id,
        "user_id": user_id,
        "username": (data.get("username") or email or ""),
        "email": email,
        "role": _normalize_role(data.get("role")),
        "display_name": str(display_name).strip() or "Resident User",
        "full_name": str(data.get("full_name") or display_name or "").strip(),
        "profile_image": profile_image,
        "profile_picture": profile_image,
        "created_at": data.get("created_at"),
    }


def get_resident_by_id(user_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        cols = _columns(conn, "users")
        pk = "user_id" if "user_id" in cols else "id"
        row = conn.execute(f"SELECT * FROM users WHERE {pk} = ?", (user_id,)).fetchone()
        return _resident_user_row(row)
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


def authenticate_resident(email: str, password: str) -> dict[str, Any] | None:
    """Authenticate a resident account by email address."""
    email = (email or "").strip()
    if not email or not password:
        return None
    conn = get_connection()
    try:
        cols = _columns(conn, "users")
        if "email" in cols:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ? COLLATE NOCASE LIMIT 1",
                (email,),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM users WHERE username = ? COLLATE NOCASE LIMIT 1",
                    (email,),
                ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? COLLATE NOCASE LIMIT 1",
                (email,),
            ).fetchone()
        if row is None:
            return None
        if _normalize_role(row["role"]) != "resident":
            return None
        if "is_active" in row.keys() and not bool(row["is_active"]):
            return None
        if not _verify_password(password, _stored_password(row)):
            return None
        return _resident_user_row(row)
    finally:
        conn.close()


def register_resident(email: str, password: str, display_name: str = "") -> dict[str, Any]:
    """Create a resident account and return the user profile."""
    email = (email or "").strip()
    display_name = (display_name or "").strip()
    if not email or not password:
        raise ValueError("Email and password are required.")
    if "@" not in email:
        raise ValueError("Enter a valid email address.")
    conn = get_connection()
    try:
        cols = _columns(conn, "users")
        pk = "user_id" if "user_id" in cols else "id"
        if "email" not in cols:
            _add_column_if_missing(conn, "users", "email TEXT")
        if "display_name" not in cols:
            _add_column_if_missing(conn, "users", "display_name TEXT")
        if "profile_image" not in cols and "profile_picture" not in cols:
            _add_column_if_missing(conn, "users", "profile_image TEXT")
        cols = _columns(conn, "users")
        existing = conn.execute(
            "SELECT * FROM users WHERE email = ? COLLATE NOCASE OR username = ? COLLATE NOCASE LIMIT 1",
            (email, email),
        ).fetchone()
        if existing:
            raise ValueError("A resident account with this email already exists.")
        username_value = email.lower()
        _insert_user_row(
            conn,
            username=username_value,
            password_hash=_hash_password(password),
            role="resident",
            full_name=display_name or email,
            designation="",
        )
        profile_id = int(conn.execute("SELECT last_insert_rowid() ").fetchone()[0])
        if "email" in cols or "email" in _columns(conn, "users"):
            conn.execute(
                f"UPDATE users SET email = ?, display_name = ?, full_name = ? WHERE {pk} = ?",
                (email, display_name or email, display_name or email, profile_id),
            )
        elif "display_name" in _columns(conn, "users"):
            conn.execute(
                f"UPDATE users SET display_name = ?, full_name = ? WHERE {pk} = ?",
                (display_name or email, display_name or email, profile_id),
            )
        conn.commit()
        row = conn.execute(f"SELECT * FROM users WHERE {pk} = ? LIMIT 1", (profile_id,)).fetchone()
        return _resident_user_row(row) or {"id": profile_id, "email": email, "display_name": display_name or email}
    finally:
        conn.close()


def update_resident_profile(
    user_id: int,
    *,
    display_name: str | None = None,
    profile_image: str | None = None,
) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        cols = _columns(conn, "users")
        pk = "user_id" if "user_id" in cols else "id"
        row = conn.execute(f"SELECT * FROM users WHERE {pk} = ?", (user_id,)).fetchone()
        if row is None:
            return None
        user = _resident_user_row(row)
        if user is None:
            return None
        new_name = (display_name or user.get("display_name") or user.get("email") or "Resident User").strip()
        assignments: list[str] = []
        values: list[Any] = []
        if "display_name" in cols:
            assignments.append("display_name = ?")
            values.append(new_name)
        if "full_name" in cols:
            assignments.append("full_name = ?")
            values.append(new_name)
        if profile_image is not None:
            if "profile_image" in cols:
                assignments.append("profile_image = ?")
                values.append(profile_image)
            elif "profile_picture" in cols:
                assignments.append("profile_picture = ?")
                values.append(profile_image)
        if not assignments:
            return user
        values.append(user_id)
        conn.execute(f"UPDATE users SET {', '.join(assignments)} WHERE {pk} = ?", values)
        conn.commit()
        updated = conn.execute(f"SELECT * FROM users WHERE {pk} = ?", (user_id,)).fetchone()
        return _resident_user_row(updated)
    finally:
        conn.close()


def list_resident_complaints(user_id: int) -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM complaints WHERE resident_user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def get_resident_dashboard_stats(user_id: int) -> dict[str, int]:
    conn = get_connection()
    try:
        cols = _columns(conn, "complaints")
        if "resident_user_id" not in cols:
            return {"active": 0, "resolved": 0, "total": 0}
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'Resolved' THEN 1 ELSE 0 END) AS resolved,
                SUM(CASE WHEN status != 'Resolved' THEN 1 ELSE 0 END) AS active
            FROM complaints WHERE resident_user_id = ?
            """,
            (user_id,),
        ).fetchone()
        if row is None:
            return {"active": 0, "resolved": 0, "total": 0}
        return {
            "active": int(row["active"] or 0),
            "resolved": int(row["resolved"] or 0),
            "total": int(row["total"] or 0),
        }
    finally:
        conn.close()


def register_user(
    username: str,
    password: str,
    role: str = "resident",
    full_name: str = "",
    designation: str = "",
    admin_token: str | None = None,
) -> bool:
    """Create a user. Official/superadmin roles require a valid developer token."""
    username = (username or "").strip()
    full_name = (full_name or "").strip()
    designation = (designation or "").strip()
    role = _normalize_role(role)
    if not username or not password:
        return False
    if role in ("admin", "superadmin"):
        if not admin_token or admin_token != DEVELOPER_TOKEN:
            return False
    conn = get_connection()
    try:
        exists = conn.execute(
            "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
            (username,),
        ).fetchone()
        if exists:
            return False
        _insert_user_row(
            conn,
            username=username,
            password_hash=_hash_password(password),
            role=_persistable_role(conn, role),
            full_name=full_name,
            designation=designation,
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def update_user_profile(user_id: int, **kwargs: Any) -> bool:
    """Update display name, designation, optional username, and optional password."""
    if not user_id:
        return False
    conn = get_connection()
    try:
        layout = _users_layout(conn)
        cols = _columns(conn, "users")
        assignments: list[str] = []
        values: list[Any] = []

        full_name = kwargs.get("full_name")
        if full_name is not None:
            if layout["name"]:
                assignments.append(f"{layout['name']} = ?")
                values.append(str(full_name).strip())
            if layout["display_name"] and layout["display_name"] != layout["name"]:
                assignments.append(f"{layout['display_name']} = ?")
                values.append(str(full_name).strip())

        designation = kwargs.get("designation")
        if designation is not None and layout["designation"]:
            assignments.append(f"{layout['designation']} = ?")
            values.append(str(designation).strip())

        username = kwargs.get("username")
        if username is not None:
            assignments.append("username = ?")
            values.append(str(username).strip())

        password = kwargs.get("password") or kwargs.get("new_password")
        if password:
            hashed = _hash_password(str(password))
            assignments.append(f"{layout['password']} = ?")
            values.append(hashed)
            if layout["password"] != "password_hash" and "password_hash" in cols:
                assignments.append("password_hash = ?")
                values.append(hashed)

        if "profile_picture" in kwargs and layout["profile_picture"]:
            assignments.append(f"{layout['profile_picture']} = ?")
            values.append(kwargs.get("profile_picture"))

        if not assignments:
            return False
        values.append(int(user_id))
        conn.execute(
            f"UPDATE users SET {', '.join(assignments)} WHERE {layout['pk']} = ?",
            values,
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def seed_super_admins(password: str = DEFAULT_SUPERADMIN_PASSWORD) -> int:
    """Insert the four development team superadmin accounts if they are missing."""
    created = 0
    conn = get_connection()
    try:
        for username, full_name, designation in _SUPER_ADMIN_SEEDS:
            row = conn.execute(
                "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
                (username,),
            ).fetchone()
            if row:
                continue
            _insert_user_row(
                conn,
                username=username,
                password_hash=_hash_password(password),
                role=_persistable_role(conn, "superadmin"),
                full_name=full_name,
                designation=designation,
            )
            created += 1
        conn.commit()
    except (sqlite3.OperationalError, sqlite3.IntegrityError) as exc:
        print(f"[WARN] Could not seed superadmin accounts: {exc}")
    finally:
        conn.close()
    return created


# Initialize the schema when imported, matching the previous project's behavior,
# but without any destructive demo-data seeding.
init_db()
try:
    seed_super_admins()
except Exception as _seed_exc:
    print(f"[WARN] Superadmin seed skipped: {_seed_exc}")
