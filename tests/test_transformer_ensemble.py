"""Ensemble averaging for mBERT + XLM-RoBERTa live heads."""

import os
import sys
from pathlib import Path

os.environ["BRGY_AUTOLOAD"] = "0"
os.environ["BRGY_LOAD_TRANSFORMER"] = "0"

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from inference_runtime import (
    CANONICAL_LABELS,
    EnsembleHeadAdapter,
    MultiTaskTransformerClassifier,
    TransformerTextClassifier,
    _requested_transformer_names,
    _sequence_labels,
    live_snapshot,
    runtime_status,
)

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

    forward = {index: name for index, name in enumerate(CANONICAL_LABELS["sector"])}
    backward_names = list(reversed(CANONICAL_LABELS["sector"]))
    backward = {index: name for index, name in enumerate(backward_names)}
    health_heavy = [0.50, 0.10, 0.10, 0.10, 0.20]
    health_heavy_reversed = [0.10, 0.10, 0.10, 0.10, 0.60]
    aligned = EnsembleHeadAdapter(
        [
            ("XLM-RoBERTa", FakeMulti(forward, health_heavy)),
            ("mBERT", FakeMulti(backward, health_heavy_reversed)),
        ],
        "sector",
    )
    aligned_probs = aligned.predict_proba(["sample"])[0]
    check("reversed maps still predict Health", aligned.predict(["sample"]), ["Health & Sanitation"])
    check("canonical column 0 is Health", round(aligned_probs[0], 2), 0.55)
    check("canonical column order", aligned._labels, CANONICAL_LABELS["sector"])

    odd = EnsembleHeadAdapter(
        [
            ("A", FakeMulti({0: "Health & Sanitation", 1: "Public Safety"}, [0.20, 0.80])),
            ("B", FakeMulti({0: "Health & Sanitation", 1: "Peace & Order"}, [0.10, 0.90])),
        ],
        "sector",
    )
    check("mismatched maps still return a name", odd.predict(["sample"]), ["Peace & Order"])
    check("mismatched maps warn once", odd._label_warned, True)

    class Cfg:
        id2label = {"0": "Negative", "1": "Neutral", "2": "Positive"}
        num_labels = None

    class BareModel:
        config = Cfg()

    sequence = TransformerTextClassifier(BareModel(), None, None, None, "xlm", task="sentiment")
    check("null num_labels uses id2label", _sequence_labels(sequence), ["Negative", "Neutral", "Positive"])

    class Dev:
        def __init__(self, kind):
            self.type = kind

    class Torch:
        def device(self, name):
            return Dev("cpu" if "cpu" in name else "cuda")

        def inference_mode(self):
            from contextlib import nullcontext
            return nullcontext()

        def softmax(self, logits, dim=-1):
            return logits

        class cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def empty_cache():
                return None

    class Batch(dict):
        def to(self, device):
            return self

    class Tok:
        def __call__(self, texts, truncation=True, padding=True, max_length=128, return_tensors="pt"):
            return Batch(input_ids=[1])

    class Rows:
        def __init__(self, data):
            self.data = data

        def cpu(self):
            return self

        def numpy(self):
            return self.data

    class Encoder:
        def __init__(self):
            self.device = Dev("cuda")

        def to(self, device):
            self.device = device

        def __call__(self, **kwargs):
            if self.device.type != "cpu":
                raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
            return type("Out", (), {"pooler_output": Rows([[0.25, 0.75]]), "last_hidden_state": None})()

    class Head:
        def __call__(self, pooled):
            return pooled

    class Heads(dict):
        def to(self, device):
            return self

    multitask = MultiTaskTransformerClassifier(
        Encoder(),
        Tok(),
        Heads(sector=Head()),
        {"sector": {"Health & Sanitation": 0, "Public Safety": 1}},
        Torch(),
        Dev("cuda"),
        "mBERT",
    )
    recovered = multitask.predict_proba_task(["sample"], "sector")
    check("multitask OOM falls back to CPU", recovered, [[0.25, 0.75]])
    check("multitask device is CPU after OOM", multitask.device.type, "cpu")

    snap = live_snapshot()
    check("autoload off leaves sector empty", snap["sector"] is None, True)
    check("status reports the device flag", runtime_status()["device_request"], "auto")

    if failures:
        print(f"\n{len(failures)} failed")
        return 1
    print("\nAll ensemble checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
