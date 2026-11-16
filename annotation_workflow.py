"""Chapter 3 annotation instrument: 3-rater majority vote, contested exclusion, κ.

Native-speaker labels are collected independently. A record is kept only when at
least two of three annotators agree. Contested rows are excluded from training.

Cohen's κ is unweighted for nominal labels (sector / sentiment / priority).
Quadratic weighted κ is used only for ordinal 1–5 Likert ratings.
The manuscript threshold is κ ≥ 0.70.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

KAPPA_THRESHOLD = 0.70
TASKS = ("sector", "sentiment", "priority")


def _quadratic_weighted_kappa(y1: list[int], y2: list[int], min_rating: int = 1, max_rating: int = 5) -> float | None:
    if len(y1) < 2 or len(y1) != len(y2):
        return None
    n = max_rating - min_rating + 1
    o = [[0.0] * n for _ in range(n)]
    for a, b in zip(y1, y2):
        i = int(a) - min_rating
        j = int(b) - min_rating
        if 0 <= i < n and 0 <= j < n:
            o[i][j] += 1
    hist1 = [sum(row) for row in o]
    hist2 = [sum(o[i][j] for i in range(n)) for j in range(n)]
    total = float(len(y1)) or 1.0
    e = [[hist1[i] * hist2[j] / total for j in range(n)] for i in range(n)]
    denom = (n - 1) ** 2 or 1
    w = [[((i - j) ** 2) / denom for j in range(n)] for i in range(n)]
    num = sum(w[i][j] * o[i][j] for i in range(n) for j in range(n))
    den = sum(w[i][j] * e[i][j] for i in range(n) for j in range(n))
    if den == 0:
        return 1.0 if num == 0 else None
    return round(1.0 - (num / den), 4)


def cohen_kappa_unweighted(y1: list[str], y2: list[str]) -> float | None:
    """Unweighted Cohen's κ for nominal categories."""
    if len(y1) < 2 or len(y1) != len(y2):
        return None
    labels = sorted(set(y1) | set(y2))
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    o = [[0.0] * n for _ in range(n)]
    for a, b in zip(y1, y2):
        o[index[a]][index[b]] += 1
    total = float(len(y1))
    hist1 = [sum(row) for row in o]
    hist2 = [sum(o[i][j] for i in range(n)) for j in range(n)]
    po = sum(o[i][i] for i in range(n)) / total
    pe = sum((hist1[i] / total) * (hist2[i] / total) for i in range(n))
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else None
    return round((po - pe) / (1.0 - pe), 4)


def cohen_kappa_nominal(y1: list[str], y2: list[str]) -> float | None:
    return cohen_kappa_unweighted(y1, y2)


def mean_kappa(values: list[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return round(sum(nums) / len(nums), 4)


def majority_label(votes: list[str]) -> tuple[str | None, bool]:
    cleaned = [str(v).strip() for v in votes if str(v).strip()]
    if len(cleaned) < 2:
        return None, True
    counts = Counter(cleaned)
    top, n = counts.most_common(1)[0]
    contested = n < 2 or (len(counts) > 1 and counts.most_common(2)[1][1] == n)
    return (None if contested else top), contested


def _task_votes(row: dict, task: str) -> list[str]:
    return [
        str(row.get(f"annotator1_{task}") or row.get(f"a1_{task}") or "").strip(),
        str(row.get(f"annotator2_{task}") or row.get(f"a2_{task}") or "").strip(),
        str(row.get(f"annotator3_{task}") or row.get(f"a3_{task}") or "").strip(),
    ]


def rows_have_annotators(rows: list[dict], tasks: tuple[str, ...] = TASKS) -> bool:
    return any(any(_task_votes(row, task)) for row in rows for task in tasks)


def resolve_rows(rows: list[dict], tasks: tuple[str, ...] = TASKS) -> dict:
    kept: list[dict] = []
    contested: list[dict] = []
    pair_a = {pair: {task: [] for task in tasks} for pair in ("a1_a2", "a1_a3", "a2_a3")}
    pair_b = {pair: {task: [] for task in tasks} for pair in ("a1_a2", "a1_a3", "a2_a3")}

    for row in rows:
        resolved = dict(row)
        row_contested = False
        has_votes = False
        for task in tasks:
            v1, v2, v3 = _task_votes(row, task)
            votes = [v1, v2, v3]
            if not any(votes):
                resolved[f"gold_{task}"] = row.get(f"gold_{task}") or row.get(task)
                continue
            has_votes = True
            label, is_contested = majority_label(votes)
            resolved[f"gold_{task}"] = label
            row_contested = row_contested or is_contested
            if v1 and v2:
                pair_a["a1_a2"][task].append(v1)
                pair_b["a1_a2"][task].append(v2)
            if v1 and v3:
                pair_a["a1_a3"][task].append(v1)
                pair_b["a1_a3"][task].append(v3)
            if v2 and v3:
                pair_a["a2_a3"][task].append(v2)
                pair_b["a2_a3"][task].append(v3)
        if row_contested:
            resolved["annotation_status"] = "contested_excluded"
            contested.append(resolved)
        else:
            resolved["annotation_status"] = "majority_vote" if has_votes else (
                resolved.get("annotation_status") or "gold_only"
            )
            kept.append(resolved)

    kappas: dict[str, dict] = {}
    task_means: list[float] = []
    for task in tasks:
        pair_values: dict = {
            pair: cohen_kappa_unweighted(pair_a[pair][task], pair_b[pair][task])
            for pair in ("a1_a2", "a1_a3", "a2_a3")
        }
        pair_values["n_a1_a2"] = len(pair_a["a1_a2"][task])
        pair_values["n_a1_a3"] = len(pair_a["a1_a3"][task])
        pair_values["n_a2_a3"] = len(pair_a["a2_a3"][task])
        pair_values["mean"] = mean_kappa(
            [pair_values["a1_a2"], pair_values["a1_a3"], pair_values["a2_a3"]]
        )
        kappas[task] = pair_values
        if pair_values["mean"] is not None:
            task_means.append(pair_values["mean"])

    overall = round(sum(task_means) / len(task_means), 4) if task_means else None
    return {
        "kept": kept,
        "contested": contested,
        "kappa": kappas,
        "kappa_overall": overall,
        "kept_n": len(kept),
        "contested_n": len(contested),
        "has_annotators": rows_have_annotators(rows, tasks),
        "meets_threshold": overall is not None and overall >= KAPPA_THRESHOLD,
        "threshold": KAPPA_THRESHOLD,
        "method": "unweighted Cohen's kappa, mean of annotator pairs a1-a2 / a1-a3 / a2-a3",
    }


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _label_from_row(row: dict, task: str) -> str:
    return str(
        row.get(f"annotator_{task}")
        or row.get(f"gold_{task}")
        or row.get(task)
        or ""
    ).strip()


def merge_annotator_csvs(paths: list[Path], tasks: tuple[str, ...] = TASKS) -> list[dict]:
    """Join three independent annotator files on record_id (or raw_text)."""
    tables = [load_csv(path) for path in paths]
    keyed: list[dict[str, dict]] = []
    for rows in tables:
        by_id = {}
        for row in rows:
            key = str(row.get("record_id") or row.get("id") or row.get("raw_text") or "").strip()
            if key:
                by_id[key] = row
        keyed.append(by_id)
    keys = sorted(set().union(*[set(d) for d in keyed]))
    merged: list[dict] = []
    for key in keys:
        out: dict = {"record_id": key}
        for i, table in enumerate(keyed, start=1):
            row = table.get(key) or {}
            if i == 1:
                out["raw_text"] = row.get("raw_text") or row.get("text") or ""
                out["source"] = row.get("source") or ""
                out["split"] = row.get("split") or ""
            for task in tasks:
                out[f"annotator{i}_{task}"] = _label_from_row(row, task)
        merged.append(out)
    return merged


def pick_rater_pair(groups: dict[str, list[int]]) -> tuple[str, str] | None:
    names = list(groups)
    if len(names) < 2:
        return None
    preferred = (
        ("Administrator", "Domain Expert"),
        ("Administrator", "Resident"),
        ("Domain Expert", "Resident"),
    )
    for left, right in preferred:
        if left in groups and right in groups:
            return left, right
    ordered = sorted(names)
    return ordered[0], ordered[1]


def rubric_quadratic_kappa(by_case: dict[str, dict[str, list[int]]]) -> dict:
    """Quadratic weighted κ on paired 1–5 rubric vectors (four dimensions)."""
    dimensions = ("sentiment_accuracy", "sector_correctness", "recommendation_relevance", "system_usability")
    y1: list[int] = []
    y2: list[int] = []
    per_dim = {name: ([], []) for name in dimensions}
    n_cases = 0
    for groups in by_case.values():
        pair = pick_rater_pair(groups)
        if not pair:
            continue
        left, right = groups[pair[0]], groups[pair[1]]
        if len(left) != 4 or len(right) != 4:
            continue
        n_cases += 1
        y1.extend(left)
        y2.extend(right)
        for i, name in enumerate(dimensions):
            per_dim[name][0].append(left[i])
            per_dim[name][1].append(right[i])
    overall = _quadratic_weighted_kappa(y1, y2)
    return {
        "cohen_kappa": overall,
        "n_paired_cases": n_cases,
        "n_paired_items": len(y1),
        "meets_threshold": overall is not None and overall >= KAPPA_THRESHOLD,
        "threshold": KAPPA_THRESHOLD,
        "method": "quadratic weighted Cohen's kappa on 1-5 Likert rubric",
        "by_dimension": {
            name: _quadratic_weighted_kappa(vals[0], vals[1])
            for name, vals in per_dim.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply 3-annotator majority vote and Cohen's κ.")
    parser.add_argument("source", type=Path, nargs="?", help="CSV with annotator1_* / annotator2_* / annotator3_* columns")
    parser.add_argument("--from-annotators", nargs=3, type=Path, metavar=("A1", "A2", "A3"))
    parser.add_argument("--kept", type=Path, default=Path("datasets/gold_majority_kept.csv"))
    parser.add_argument("--contested", type=Path, default=Path("datasets/gold_contested_excluded.csv"))
    parser.add_argument("--report", type=Path, default=Path("results/annotation_agreement.json"))
    args = parser.parse_args()

    if args.from_annotators:
        rows = merge_annotator_csvs(list(args.from_annotators))
    elif args.source:
        rows = load_csv(args.source)
    else:
        parser.error("Provide a source CSV or --from-annotators A1.csv A2.csv A3.csv")

    result = resolve_rows(rows)
    if not result["has_annotators"]:
        print(
            json.dumps(
                {
                    "error": "No annotator1_/annotator2_/annotator3_ columns found. "
                    "Gold-only CSVs cannot produce Cohen's κ. Use a 3-rater file or --from-annotators.",
                    "kept": result["kept_n"],
                    "contested": result["contested_n"],
                    "kappa": None,
                }
            )
        )
        return 2

    write_csv(args.kept, result["kept"])
    write_csv(args.contested, result["contested"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kept_n": result["kept_n"],
        "contested_n": result["contested_n"],
        "kappa": result["kappa"],
        "kappa_overall": result["kappa_overall"],
        "meets_threshold": result["meets_threshold"],
        "threshold": result["threshold"],
        "method": result["method"],
    }
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
