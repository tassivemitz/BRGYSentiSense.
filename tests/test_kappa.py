"""Cohen's κ: unweighted nominal (annotators) and quadratic weighted (rubric)."""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from annotation_workflow import (  # noqa: E402
    cohen_kappa_unweighted,
    majority_label,
    resolve_rows,
    rubric_quadratic_kappa,
    _quadratic_weighted_kappa,
)

failures: list[str] = []


def check(name: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {actual!r} (expected {expected!r})")
    if not ok:
        failures.append(name)


def check_close(name: str, actual, expected, tol: float = 1e-4) -> None:
    ok = actual is not None and abs(actual - expected) <= tol
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {actual!r} (expected {expected!r})")
    if not ok:
        failures.append(name)


def main() -> int:
    # Classic 2x2 table: 20/5/10/15 → Po=0.70, Pe=0.50, κ=0.40
    y1 = ["Yes"] * 25 + ["No"] * 25
    y2 = ["Yes"] * 20 + ["No"] * 5 + ["Yes"] * 10 + ["No"] * 15
    check_close("unweighted.classic_0.4", cohen_kappa_unweighted(y1, y2), 0.4)

    check_close(
        "unweighted.perfect",
        cohen_kappa_unweighted(["Health", "Safety", "Health"], ["Health", "Safety", "Health"]),
        1.0,
    )
    check("unweighted.too_short", cohen_kappa_unweighted(["A"], ["A"]), None)

    check_close(
        "qwk.perfect",
        _quadratic_weighted_kappa([5, 4, 3, 2], [5, 4, 3, 2]),
        1.0,
    )

    label, contested = majority_label(["Health & Sanitation", "Health & Sanitation", "Public Safety"])
    check("majority.keep", (label, contested), ("Health & Sanitation", False))

    resolved = resolve_rows(
        [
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
        ]
    )
    check("resolve.kept", resolved["kept_n"], 1)
    check("resolve.contested", resolved["contested_n"], 1)
    check("resolve.has_annotators", resolved["has_annotators"], True)
    check("resolve.a2_a3_present", "a2_a3" in resolved["kappa"]["sector"], True)

    gold_only = resolve_rows([{"gold_sector": "Health & Sanitation", "gold_sentiment": "Negative", "gold_priority": "High"}])
    check("gold_only.no_kappa", gold_only["kappa_overall"], None)
    check("gold_only.has_annotators", gold_only["has_annotators"], False)

    rubric = rubric_quadratic_kappa(
        {
            "C-1": {
                "Administrator": [5, 5, 4, 4],
                "Domain Expert": [5, 5, 4, 4],
            },
            "C-2": {
                "Administrator": [4, 4, 4, 5],
                "Domain Expert": [4, 4, 5, 5],
            },
        }
    )
    check("rubric.n_cases", rubric["n_paired_cases"], 2)
    check("rubric.has_value", rubric["cohen_kappa"] is not None, True)
    check("rubric.meets_or_high", rubric["cohen_kappa"] >= 0.70, True)

    single = rubric_quadratic_kappa({"C-1": {"Administrator": [5, 5, 5, 5]}})
    check("rubric.unpaired_none", single["cohen_kappa"], None)

    print("failures:", failures or "none")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
