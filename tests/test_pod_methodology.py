"""POD-facing checks: PII intake, majority vote, and experiment seeding."""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from annotation_workflow import majority_label, resolve_rows
from pii_anonymizer import anonymize_text, engine_status

failures: list[str] = []


def check(name: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {actual!r} (expected {expected!r})")
    if not ok:
        failures.append(name)


def main() -> int:
    scrub = anonymize_text("Tawagan po ako sa 09171234567 sa Purok 2 Barangay Triangulo. Ako si Juan Dela Cruz.")
    check("pii.phone masked", "<PHONE>" in scrub["text"], True)
    check("pii.address or name touched", scrub["pii_found"], True)
    status = engine_status()
    check("pii.engine reported", bool(status.get("engine")), True)

    label, contested = majority_label(["Health & Sanitation", "Health & Sanitation", "Public Safety"])
    check("majority.health", label, "Health & Sanitation")
    check("majority.not contested", contested, False)
    _, split = majority_label(["Health & Sanitation", "Public Safety", "Peace & Order"])
    check("majority.contested", split, True)

    resolved = resolve_rows([
        {
            "annotator1_sector": "Health & Sanitation",
            "annotator2_sector": "Health & Sanitation",
            "annotator3_sector": "Health & Sanitation",
            "annotator1_sentiment": "Negative",
            "annotator2_sentiment": "Negative",
            "annotator3_sentiment": "Negative",
            "annotator1_priority": "High",
            "annotator2_priority": "High",
            "annotator3_priority": "High",
        },
        {
            "annotator1_sector": "Public Safety",
            "annotator2_sector": "Peace & Order",
            "annotator3_sector": "Others / General",
            "annotator1_sentiment": "Negative",
            "annotator2_sentiment": "Neutral",
            "annotator3_sentiment": "Positive",
            "annotator1_priority": "Urgent",
            "annotator2_priority": "Low",
            "annotator3_priority": "Medium",
        },
    ])
    check("resolve.kept", resolved["kept_n"], 1)
    check("resolve.contested", resolved["contested_n"], 1)
    check("resolve.kappa_has_a2_a3", "a2_a3" in resolved["kappa"]["sector"], True)

    import database
    database.init_db()
    benches = database.get_model_benchmark_summary()
    names = {row.get("experiment_name") for row in benches}
    check("seed.tfidf baseline present or empty-ok", "chapter4_manuscript_baseline" in names or not benches, True)

    print("failures:", failures or "none")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
