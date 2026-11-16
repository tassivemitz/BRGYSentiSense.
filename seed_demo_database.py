"""Explicit demo-data seeder for BRGYSentiSense.

Unlike the previous startup code, this script NEVER deletes real resident data.
With --replace-demo it removes only rows marked is_demo=1.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


def as_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=(
            "datasets/manuscript_target_corpus_5000.csv"
            if (Path(__file__).resolve().parent / "datasets/manuscript_target_corpus_5000.csv").exists()
            else "datasets/manuscript_target_corpus_500.csv"
        ),
        help="CSV containing raw_text, sector, sentiment and optional prediction fields",
    )
    parser.add_argument("--replace-demo", action="store_true", help="Delete only existing demo rows before seeding")
    parser.add_argument("--db", help="Path to barangai.db (optional)")
    args = parser.parse_args()

    if args.db:
        os.environ["BRGY_DB_PATH"] = str(Path(args.db).resolve())

    import database

    csv_path = Path(args.csv_path)
    if not csv_path.is_absolute():
        csv_path = Path(__file__).resolve().parent / csv_path
    if not csv_path.exists():
        raise SystemExit(f"Dataset not found: {csv_path}")

    if args.replace_demo:
        with database.transaction() as conn:
            n = conn.execute("SELECT COUNT(*) FROM complaints WHERE is_demo=1").fetchone()[0]
            conn.execute("DELETE FROM complaints WHERE is_demo=1")
            database.log_audit(
                conn,
                actor="seed_demo_database.py",
                action="replace_demo_rows",
                entity_type="complaint",
                details={"deleted_demo_rows": int(n)},
            )
        print(f"Removed {n} existing demo rows; real rows were preserved.")

    inserted = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_text = (row.get("raw_text") or row.get("text") or "").strip()
            if not raw_text:
                continue

            tags = row.get("tags")
            if tags:
                try:
                    tags = json.loads(tags)
                except Exception:
                    tags = [t.strip() for t in str(tags).split(",") if t.strip()]
            else:
                tags = []

            classification = {
                "sector": row.get("sector") or "Others / General",
                "sentiment": row.get("sentiment") or "Negative",
                "score": as_float(row.get("score"), -0.5),
                "priority": row.get("priority") or "Medium",
                "confidence": row.get("confidence") or None,
                "model": row.get("model") or "Demo Corpus Label",
                "language": row.get("language") or None,
                "tags": tags,
                "precedent": row.get("precedent") or None,
            }
            database.create_complaint(
                raw_text,
                classification,
                submitted_by="Demo Dataset",
                source="Demo_Seed",
                is_demo=True,
            )
            inserted += 1

    print(f"Inserted {inserted} demo rows into {database.DB_PATH}")


if __name__ == "__main__":
    main()
