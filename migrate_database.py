"""One-command non-destructive database migration for BRGYSentiSense.

Usage:
    python migrate_database.py
    python migrate_database.py --db path/to/barangai.db

The migration preserves existing complaint/evaluation rows, creates a timestamped
backup when upgrading an older database, and mirrors legacy rows into the new
normalized research/audit tables.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", help="Path to barangai.db (optional)")
    args = parser.parse_args()

    if args.db:
        os.environ["BRGY_DB_PATH"] = str(Path(args.db).resolve())

    import database

    database.init_db()
    conn = database.get_connection()
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        version = conn.execute(
            "SELECT value FROM schema_meta WHERE key='schema_version'"
        ).fetchone()[0]
        tables = [
            "complaints",
            "classifications",
            "case_status_history",
            "rag_recommendations",
            "rag_evaluations",
            "human_evaluations",
            "model_experiments",
            "model_metrics",
            "audit_logs",
        ]
        print(f"Database: {database.DB_PATH}")
        print(f"Schema version: {version}")
        print(f"Integrity check: {integrity}")
        print("\nRow counts:")
        for table in tables:
            n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table:28s} {n}")
    finally:
        conn.close()

    backups = sorted((database.DB_PATH.parent / "db_backups").glob("*.db")) \
        if (database.DB_PATH.parent / "db_backups").exists() else []
    if backups:
        print(f"\nLatest pre-upgrade backup: {backups[-1]}")
    print("\nMigration completed without deleting resident complaints.")


if __name__ == "__main__":
    main()
