"""Ensemble averaging for mBERT + XLM-RoBERTa live heads."""

import os
import sys
from pathlib import Path

os.environ["BRGY_LOAD_TRANSFORMER"] = "0"

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from inference_runtime import EnsembleHeadAdapter, _requested_transformer_names

failures: list[str] = []


class FakeMulti:
    def __init__(self, labels: dict[int, str], probs):
        self.heads = {"sector": object()}
        self.id2label = {"sector": labels}
        self._probs = probs

    def predict_proba_task(self, texts, task: str):
        return [list(self._probs) for _ in texts]


def check(name: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {actual!r} (expected {expected!r})")
    if not ok:
        failures.append(name)


def main() -> int:
    check("default loads both families", _requested_transformer_names(), ["XLM-RoBERTa", "mBERT"])

    xlm = FakeMulti({0: "Health & Sanitation", 1: "Public Safety"}, [0.80, 0.20])
    mbert = FakeMulti({0: "Health & Sanitation", 1: "Public Safety"}, [0.10, 0.90])
    ensemble = EnsembleHeadAdapter([("XLM-RoBERTa", xlm), ("mBERT", mbert)], "sector")
    labels = ensemble.predict(["sample"])
    probs = ensemble.predict_proba(["sample"])[0]
    check("ensemble sector label", labels, ["Public Safety"])
    check("ensemble averaged health", round(probs[0], 2), 0.45)
    check("ensemble averaged safety", round(probs[1], 2), 0.55)

    if failures:
        print(f"\n{len(failures)} failed")
        return 1
    print("\nAll ensemble checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
