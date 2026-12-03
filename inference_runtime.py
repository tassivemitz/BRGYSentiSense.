"""Production inference loaders for TF-IDF baselines and local transformers.

TF-IDF sector / sentiment / priority / language pickles load at import
unless BRGY_AUTOLOAD=0. When local mBERT and XLM-RoBERTa checkpoints exist,
a background thread loads both heads. Live routing averages their class
probabilities by label name. Each model's raw vote is kept for comparison.
TF-IDF remains the fallback if transformers are disabled or still loading.

BRGY_LOAD_TRANSFORMER=0 skips the transformer thread.
BRGY_TRANSFORMER_MODEL=all|mBERT|XLM-RoBERTa chooses the sector checkpoints.
BRGY_TRANSFORMER_DEVICE=auto|cpu|cuda|cuda:N chooses the device.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

try:
    import joblib
except ImportError:
    joblib = None

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

sector_model = None
priority_model = None
sentiment_model = None
language_model = None
transformer_sector_model = None
transformer_multitask = None
transformer_name = None
transformer_bank: dict = {}
tfidf_sector_model = None
tfidf_sentiment_model = None
tfidf_priority_model = None
_lock = threading.Lock()
_preload_started = False

CANONICAL_LABELS = {
    "sector": [
        "Health & Sanitation",
        "Others / General",
        "Peace & Order",
        "Public Infrastructure",
        "Public Safety",
    ],
    "sentiment": ["Negative", "Neutral", "Positive"],
    "priority": ["High", "Low", "Medium", "Urgent"],
}


def _is_oom(exc: BaseException, device) -> bool:
    if not isinstance(exc, RuntimeError):
        return False
    if "out of memory" not in str(exc).lower():
        return False
    return getattr(device, "type", str(device)) != "cpu"


def live_snapshot() -> dict:
    """One consistent view of the models a live request should use together."""
    with _lock:
        return {
            "sector": sector_model,
            "sentiment": sentiment_model,
            "priority": priority_model,
            "name": transformer_name,
            "language": language_model,
            "tfidf_sector": tfidf_sector_model,
            "tfidf_sentiment": tfidf_sentiment_model,
            "tfidf_priority": tfidf_priority_model,
            "bank": list(transformer_bank.items()),
            "multitask": transformer_multitask,
            "transformer_sector": transformer_sector_model,
        }


class NeutralWeightedSentiment:
    """Apply models/sentiment_config.json the same way the notebook scores sentiment.

    Evaluation multiplies the Neutral probability by NEUTRAL_W before argmax.
    The pickled pipeline does not store that weight, so a raw .predict() call
    would not match the reported score.
    """

    def __init__(self, pipeline, weight: float):
        self.pipeline = pipeline
        self.weight = float(weight)
        self.classes_ = pipeline.classes_

    def predict(self, texts):
        proba = self.predict_proba(texts)
        return self.classes_[proba.argmax(axis=1)]

    def predict_proba(self, texts):
        proba = self.pipeline.predict_proba(texts)
        classes = list(self.pipeline.classes_)
        if self.weight == 1.0 or "Neutral" not in classes:
            return proba
        proba = proba.copy()
        proba[:, classes.index("Neutral")] *= self.weight
        totals = proba.sum(axis=1, keepdims=True)
        return proba / totals


def _neutral_weight() -> float:
    path = MODELS_DIR / "sentiment_config.json"
    if not path.is_file():
        return 1.0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return float(payload.get("neutral_weight", 1.0))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return 1.0


def _load_joblib(candidates: list[str]):
    if joblib is None:
        return None
    for name in candidates:
        path = MODELS_DIR / name
        if not path.exists():
            continue
        try:
            model = joblib.load(path)
            model.predict(["test"])
            print(f"[OK] Loaded {name}", flush=True)
            return model
        except Exception as exc:
            print(f"[WARN] Could not load {name}: {exc}", flush=True)
    return None


def load_edge_models() -> None:
    global sector_model, priority_model, sentiment_model, language_model
    global tfidf_sector_model, tfidf_sentiment_model, tfidf_priority_model
    loaded_sector = _load_joblib(["sector_classifier.pkl", "sector_clf.pkl"])
    loaded_priority = _load_joblib(["priority_classifier.pkl", "priority_clf.pkl"])
    loaded_sentiment = _load_joblib(["sentiment_clf.pkl", "sentiment_classifier.pkl"])
    if loaded_sentiment is not None and hasattr(loaded_sentiment, "predict_proba"):
        neutral_w = _neutral_weight()
        loaded_sentiment = NeutralWeightedSentiment(loaded_sentiment, neutral_w)
        print(f"[OK] TF-IDF sentiment uses neutral_weight={neutral_w}", flush=True)
    loaded_language = _load_joblib(["language_classifier.pkl", "lang_clf.pkl"])
    with _lock:
        tfidf_sector_model = loaded_sector
        tfidf_priority_model = loaded_priority
        tfidf_sentiment_model = loaded_sentiment
        language_model = loaded_language
        if sector_model is None:
            sector_model = tfidf_sector_model
        if priority_model is None:
            priority_model = tfidf_priority_model
        if sentiment_model is None:
            sentiment_model = tfidf_sentiment_model


def _transformer_flag() -> str:
    return os.environ.get("BRGY_LOAD_TRANSFORMER", "auto").strip().lower()


def should_load_transformer() -> bool:
    flag = _transformer_flag()
    if flag in ("0", "false", "no", "off"):
        return False
    if flag in ("1", "true", "yes", "on", "auto", ""):
        return True
    return False


def _requested_transformer_names() -> list[str]:
    preferred = os.environ.get("BRGY_TRANSFORMER_MODEL", "all").strip()
    if preferred.lower() in ("all", "auto", "both", ""):
        return ["XLM-RoBERTa", "mBERT"]
    return [preferred]


def _find_transformer_dirs() -> list[Path]:
    names = _requested_transformer_names()
    roots = [BASE_DIR / "hpc_transformer_models", BASE_DIR.parent / "hpc_transformer_models", MODELS_DIR]
    found: list[Path] = []
    seen_names: set[str] = set()
    for name in names:
        if name in seen_names:
            continue
        for root in roots:
            path = root / name
            has_seq = (path / "config.json").is_file() and (
                (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()
            )
            has_multi = (path / "multitask_model.pt").is_file() and (path / "tokenizer.json").is_file()
            if has_seq or has_multi:
                found.append(path)
                seen_names.add(name)
                break
    return found


def _find_transformer_dir() -> Path | None:
    dirs = _find_transformer_dirs()
    return dirs[0] if dirs else None


class TransformerTextClassifier:
    def __init__(self, model, tokenizer, torch_module, device, label_name: str, task: str = "sector"):
        self.model = model
        self.tokenizer = tokenizer
        self.torch = torch_module
        self.device = device
        self.label_name = label_name
        self.task = task
        self._infer_lock = threading.RLock()

    def _move_to_cpu(self) -> None:
        self.device = self.torch.device("cpu")
        self.model.to(self.device)
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _probabilities(self, texts):
        def _forward():
            inputs = self.tokenizer(
                list(texts),
                truncation=True,
                padding=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits
                return self.torch.softmax(logits, dim=-1).cpu().numpy()

        with self._infer_lock:
            try:
                return _forward()
            except RuntimeError as exc:
                if not _is_oom(exc, self.device):
                    raise
                print(f"[WARN] {self.label_name} GPU out of memory; retrying on CPU", flush=True)
                self._move_to_cpu()
                return _forward()

    def predict_proba(self, texts):
        return self._probabilities(texts)

    def predict(self, texts):
        probabilities = self._probabilities(texts)
        id2label = self.model.config.id2label
        return [
            id2label.get(int(class_id), id2label.get(str(int(class_id)), str(class_id)))
            for class_id in probabilities.argmax(axis=-1)
        ]


class MultiTaskTransformerClassifier:
    """Shared encoder with separate sector / sentiment / priority heads."""

    def __init__(self, encoder, tokenizer, heads, maps, torch_module, device, label_name: str):
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.heads = heads
        self.maps = maps
        self.torch = torch_module
        self.device = device
        self.label_name = label_name
        self._infer_lock = threading.RLock()
        self.id2label = {
            task: {idx: name for name, idx in mapping.items()}
            for task, mapping in maps.items()
        }

    def _move_to_cpu(self) -> None:
        self.device = self.torch.device("cpu")
        self.encoder.to(self.device)
        self.heads.to(self.device)
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _retry(self, forward):
        with self._infer_lock:
            try:
                return forward()
            except RuntimeError as exc:
                if not _is_oom(exc, self.device):
                    raise
                print(f"[WARN] {self.label_name} GPU out of memory; retrying on CPU", flush=True)
                self._move_to_cpu()
                return forward()

    def _pooled(self, texts):
        def _forward():
            inputs = self.tokenizer(
                list(texts),
                truncation=True,
                padding=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                outputs = self.encoder(**inputs)
                if getattr(outputs, "pooler_output", None) is not None:
                    return outputs.pooler_output
                return outputs.last_hidden_state[:, 0]

        return self._retry(_forward)

    def predict_proba_task(self, texts, task: str):
        def _forward():
            pooled = self._pooled(texts)
            with self.torch.inference_mode():
                logits = self.heads[task](pooled)
                return self.torch.softmax(logits, dim=-1).cpu().numpy()

        return self._retry(_forward)

    def predict_task(self, texts, task: str):
        probs = self.predict_proba_task(texts, task)
        labels = self.id2label[task]
        return [labels[int(idx)] for idx in probs.argmax(axis=-1)]

    def predict_one(self, text: str) -> dict:
        def _forward():
            pooled = self._pooled([text])
            result = {}
            with self.torch.inference_mode():
                for task, head in self.heads.items():
                    probs = self.torch.softmax(head(pooled), dim=-1).cpu().numpy()[0]
                    idx = int(probs.argmax())
                    result[task] = self.id2label[task][idx]
                    result[f"{task}_prob"] = float(probs[idx])
            return result

        return self._retry(_forward)

    def predict(self, texts):
        return self.predict_task(texts, "sector")

    def predict_proba(self, texts):
        return self.predict_proba_task(texts, "sector")


class _HeadAdapter:
    """Expose one multitask head as a sklearn-like classifier."""

    def __init__(self, multitask: MultiTaskTransformerClassifier, task: str):
        self.multitask = multitask
        self.task = task

    def predict(self, texts):
        return self.multitask.predict_task(texts, self.task)

    def predict_proba(self, texts):
        return self.multitask.predict_proba_task(texts, self.task)


class EnsembleHeadAdapter:
    """Average class probabilities from mBERT and XLM-RoBERTa (and any other members)."""

    def __init__(self, members: list[tuple[str, object]], task: str):
        self.members = members
        self.task = task
        self._labels: list[str] = []
        self._label_warned = False

    def _member_proba(self, clf, texts):
        labels = _classifier_labels(clf, self.task)
        if labels is None:
            if hasattr(clf, "predict_proba") and self.task == "sector":
                probs = clf.predict_proba(texts)
                labels = [str(i) for i in range(len(probs[0]))]
                return labels, probs
            return None, None
        if hasattr(clf, "predict_proba_task") and hasattr(clf, "id2label"):
            return labels, clf.predict_proba_task(texts, self.task)
        if isinstance(clf, TransformerTextClassifier):
            return labels, clf.predict_proba(texts)
        return None, None

    def _average(self, texts):
        texts = list(texts)
        totals: list[dict[str, float]] = [dict() for _ in texts]
        votes = [0] * len(texts)
        seen: list[str] = []
        member_lists: list[tuple[str, list[str]]] = []
        for name, clf in self.members:
            try:
                labels, probs = self._member_proba(clf, texts)
            except Exception as exc:
                print(f"[WARN] Ensemble vote failed for {name}: {exc}", flush=True)
                labels, probs = None, None
            if labels is None or probs is None:
                continue
            member_lists.append((name, list(labels)))
            for lab in labels:
                if lab not in seen:
                    seen.append(lab)
            for row_i, row in enumerate(probs):
                votes[row_i] += 1
                for lab, value in zip(labels, row):
                    totals[row_i][lab] = totals[row_i].get(lab, 0.0) + float(value)
        if not seen:
            return [[] for _ in texts], []
        canonical = CANONICAL_LABELS.get(self.task)
        sets = {frozenset(labels) for _, labels in member_lists}
        if canonical and sets == {frozenset(canonical)}:
            ordered = list(canonical)
        else:
            ordered = seen
            if len(sets) > 1 and not self._label_warned:
                self._label_warned = True
                detail = "; ".join(f"{name}={labels}" for name, labels in member_lists)
                print(f"[WARN] {self.task} ensemble members do not share labels: {detail}", flush=True)
        matrix = []
        for row_i, acc in enumerate(totals):
            denom = float(max(votes[row_i], 1))
            matrix.append([acc.get(lab, 0.0) / denom for lab in ordered])
        return matrix, ordered

    def predict_proba(self, texts):
        matrix, ordered = self._average(texts)
        self._labels = ordered
        return matrix

    def predict(self, texts):
        probabilities, ordered = self._average(texts)
        if not ordered:
            return ["Others / General" for _ in texts]
        labels = []
        for row in probabilities:
            if not row:
                labels.append("Others / General")
                continue
            best = max(range(len(row)), key=lambda idx: row[idx])
            labels.append(ordered[best])
        return labels


def _sequence_labels(clf: TransformerTextClassifier) -> list[str]:
    id2label = getattr(getattr(clf.model, "config", None), "id2label", None) or {}
    raw_n = getattr(getattr(clf.model, "config", None), "num_labels", None)
    n_labels = 0
    if raw_n not in (None, ""):
        try:
            n_labels = int(raw_n)
        except (TypeError, ValueError):
            n_labels = 0
    if n_labels <= 0:
        n_labels = len(id2label)
    return [
        str(id2label.get(i, id2label.get(str(i), str(i))))
        for i in range(n_labels)
    ]


def _classifier_labels(clf, task: str) -> list[str] | None:
    if hasattr(clf, "predict_proba_task") and hasattr(clf, "id2label"):
        index = (getattr(clf, "id2label", {}) or {}).get(task) or {}
        heads = getattr(clf, "heads", {task: True})
        if task not in heads or not index:
            return None
        return [index[i] for i in range(len(index))]
    if isinstance(clf, TransformerTextClassifier) and getattr(clf, "task", "sector") == task:
        return _sequence_labels(clf)
    return None


def _report_label_agreement(pairs: list[tuple[str, object]], task: str) -> None:
    found: list[tuple[str, list[str]]] = []
    for name, clf in pairs:
        labels = _classifier_labels(clf, task)
        if labels:
            found.append((name, labels))
    if len(found) < 2:
        return
    first = found[0][1]
    names = ", ".join(name for name, _ in found)
    if all(labels == first for _, labels in found):
        print(f"[OK] {task} labels match across {names}: {', '.join(first)}", flush=True)
        return
    detail = "; ".join(f"{name}={labels}" for name, labels in found)
    print(f"[WARN] {task} label maps differ across {names}: {detail}", flush=True)


def _load_label_maps(model_dir: Path) -> dict:
    maps_path = model_dir / "task_label_maps.json"
    if maps_path.is_file():
        return json.loads(maps_path.read_text(encoding="utf-8"))
    return {
        task: {name: index for index, name in enumerate(labels)}
        for task, labels in CANONICAL_LABELS.items()
    }


def _load_multitask(model_dir: Path, torch, device):
    weights_path = model_dir / "multitask_model.pt"
    if not weights_path.is_file():
        return None
    from torch import nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    encoder = AutoModel.from_config(config).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=False)
    encoder_state = {
        key[len("encoder.") :]: value
        for key, value in state.items()
        if key.startswith("encoder.")
    }
    missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)
    if missing:
        print(f"[WARN] Encoder missing keys: {len(missing)}", flush=True)
    if unexpected:
        print(f"[WARN] Encoder unexpected keys: {len(unexpected)}", flush=True)

    maps = _load_label_maps(model_dir)
    hidden = int(config.hidden_size)
    heads = nn.ModuleDict()
    for task, mapping in maps.items():
        key = f"head_{task}"
        layer = nn.Linear(hidden, len(mapping))
        weight = state.get(f"{key}.weight")
        bias = state.get(f"{key}.bias")
        if weight is None:
            continue
        layer.weight.data.copy_(weight)
        if bias is not None:
            layer.bias.data.copy_(bias)
        heads[task] = layer.to(device)
        heads[task].eval()
    encoder.eval()
    return MultiTaskTransformerClassifier(
        encoder, tokenizer, heads, maps, torch, device, model_dir.name
    )


def _import_transformers_symbol(name: str):
    """Import a transformers class after the package has finished initializing.

    Hugging Face v5 binds Auto* classes through a lazy module at the end of
    ``transformers/__init__.py``. A parallel ``from transformers import Auto*``
    during that init (this preload thread vs LlamaIndex embeddings) raises
    ``ImportError: cannot import name ...``.
    """
    import time
    import transformers

    last_error = None
    for _ in range(8):
        symbol = getattr(transformers, name, None)
        if symbol is not None:
            return symbol
        try:
            from transformers.models.auto import modeling_auto

            symbol = getattr(modeling_auto, name, None)
            if symbol is not None:
                return symbol
        except Exception as exc:
            last_error = exc
        time.sleep(0.05)
    raise ImportError(
        f"cannot import name {name!r} from transformers {getattr(transformers, '__version__', '?')}"
    ) from last_error


def _load_sequence_classifier(model_dir: Path, torch, device):
    if not (model_dir / "config.json").is_file():
        return None
    AutoTokenizer = _import_transformers_symbol("AutoTokenizer")
    AutoModelForSequenceClassification = _import_transformers_symbol(
        "AutoModelForSequenceClassification"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    ).to(device)
    model.eval()
    task = "sentiment" if model_dir.name.endswith("-sentiment") else "sector"
    return TransformerTextClassifier(model, tokenizer, torch, device, model_dir.name, task=task)


def _install_live_classifiers(loaded: list[tuple[str, object]]) -> None:
    global sector_model, sentiment_model, priority_model
    global transformer_sector_model, transformer_multitask, transformer_name, transformer_bank
    if not loaded:
        return
    names = [name for name, _ in loaded]
    first_multi = next((clf for _name, clf in loaded if isinstance(clf, MultiTaskTransformerClassifier)), None)
    if len(loaded) == 1:
        name, clf = loaded[0]
        display = f"{name} multitask" if isinstance(clf, MultiTaskTransformerClassifier) else name
        if isinstance(clf, MultiTaskTransformerClassifier):
            live_sector = _HeadAdapter(clf, "sector")
            live_sent = _HeadAdapter(clf, "sentiment") if "sentiment" in clf.heads else sentiment_model
            live_prio = _HeadAdapter(clf, "priority") if "priority" in clf.heads else priority_model
        else:
            live_sector = clf
            live_sent = sentiment_model
            live_prio = priority_model
    else:
        display = " + ".join(names) + " ensemble"
        has_sent = any(
            (isinstance(clf, MultiTaskTransformerClassifier) and "sentiment" in getattr(clf, "heads", {}))
            for _, clf in loaded
        )
        has_prio = any(
            (isinstance(clf, MultiTaskTransformerClassifier) and "priority" in getattr(clf, "heads", {}))
            for _, clf in loaded
        )
        live_sector = EnsembleHeadAdapter(loaded, "sector")
        live_sent = EnsembleHeadAdapter(loaded, "sentiment") if has_sent else sentiment_model
        live_prio = EnsembleHeadAdapter(loaded, "priority") if has_prio else priority_model
    with _lock:
        transformer_bank = {name: clf for name, clf in loaded}
        transformer_name = display
        transformer_multitask = first_multi
        transformer_sector_model = live_sector
        sector_model = live_sector
        sentiment_model = live_sent
        priority_model = live_prio


def _pick_device(torch):
    requested = os.environ.get("BRGY_TRANSFORMER_DEVICE", "auto").strip().lower()
    if requested in ("cpu",):
        return torch.device("cpu")
    if requested.startswith("cuda"):
        return torch.device(requested)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_index = None
    best_free = 0
    for index in range(torch.cuda.device_count()):
        try:
            free, _total = torch.cuda.mem_get_info(index)
        except Exception:
            continue
        if free > best_free:
            best_free = free
            best_index = index
    # Two sequence classifiers need a few gigabytes. A nearly full card
    # raises CUDA OOM and then every later sector vote fails.
    if best_index is None or best_free < 6 * 1024 ** 3:
        print(
            f"[INFO] No GPU has 6 GiB free (best {best_free / 1024 ** 3:.1f} GiB); transformers on CPU",
            flush=True,
        )
        return torch.device("cpu")
    return torch.device(f"cuda:{best_index}")


def _sentiment_dirs() -> list[Path]:
    root = BASE_DIR / "hpc_transformer_models"
    found = []
    for name in ("mBERT-sentiment", "XLM-RoBERTa-sentiment"):
        path = root / name
        if (path / "config.json").is_file() and (
            (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()
        ):
            found.append(path)
    return found


def load_transformer_models() -> None:
    global sentiment_model, transformer_bank
    if not should_load_transformer():
        print("[INFO] Transformer load skipped (BRGY_LOAD_TRANSFORMER disabled)", flush=True)
        return
    model_dirs = _find_transformer_dirs()
    if not model_dirs:
        print("[INFO] No local mBERT/XLM-R checkpoint with weights found", flush=True)
        return
    try:
        import torch
    except Exception as exc:
        print(f"[WARN] Could not load local transformer model: {exc}", flush=True)
        return

    device = _pick_device(torch)
    loaded: list[tuple[str, object]] = []
    for model_dir in model_dirs:
        try:
            weights_pt = model_dir / "multitask_model.pt"
            seq_st = model_dir / "model.safetensors"
            seq_bin = model_dir / "pytorch_model.bin"
            seq_file = seq_st if seq_st.is_file() else (seq_bin if seq_bin.is_file() else None)

            # Prefer sequence classifier if it was retrained more recently than multitask_model.pt
            prefer_seq = False
            if seq_file is not None and weights_pt.is_file():
                if seq_file.stat().st_mtime > weights_pt.stat().st_mtime:
                    prefer_seq = True

            if prefer_seq:
                seq_model = _load_sequence_classifier(model_dir, torch, device)
                if seq_model is not None:
                    loaded.append((model_dir.name, seq_model))
                    print(f"[OK] Loaded freshly retrained transformer sector model from {model_dir} on {device}", flush=True)
                    continue

            loaded_multi = None
            try:
                loaded_multi = _load_multitask(model_dir, torch, device)
            except Exception as exc:
                print(f"[WARN] Multitask transformer load failed ({model_dir.name}): {exc}", flush=True)
            if loaded_multi is not None:
                loaded.append((model_dir.name, loaded_multi))
                print(f"[OK] Loaded multitask transformer from {model_dir} on {device}", flush=True)
                continue
            seq_model = _load_sequence_classifier(model_dir, torch, device)
            if seq_model is not None:
                loaded.append((model_dir.name, seq_model))
                print(f"[OK] Loaded transformer sector model from {model_dir} on {device}", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not load local transformer model ({model_dir.name}): {exc}", flush=True)

    if not loaded:
        print("[WARN] No transformer checkpoint could be loaded", flush=True)
        return
    _install_live_classifiers(loaded)
    _report_label_agreement(loaded, "sector")
    if len(loaded) > 1:
        print(
            f"[OK] Live classifier is probability ensemble of {', '.join(name for name, _ in loaded)}",
            flush=True,
        )

    sentiment_loaded: list[tuple[str, object]] = []
    for model_dir in _sentiment_dirs():
        try:
            seq_model = _load_sequence_classifier(model_dir, torch, device)
        except Exception as exc:
            print(f"[WARN] Could not load sentiment transformer ({model_dir.name}): {exc}", flush=True)
            continue
        if seq_model is None:
            continue
        sentiment_loaded.append((model_dir.name, seq_model))
        print(f"[OK] Loaded transformer sentiment model from {model_dir} on {device}", flush=True)
    if sentiment_loaded:
        live_sent = (
            sentiment_loaded[0][1]
            if len(sentiment_loaded) == 1
            else EnsembleHeadAdapter(sentiment_loaded, "sentiment")
        )
        with _lock:
            sentiment_model = live_sent
            merged = dict(transformer_bank)
            merged.update({name: clf for name, clf in sentiment_loaded})
            transformer_bank = merged
        _report_label_agreement(sentiment_loaded, "sentiment")
        print(
            "[OK] Live sentiment classifier is "
            + (
                sentiment_loaded[0][0]
                if len(sentiment_loaded) == 1
                else "probability ensemble of " + ", ".join(name for name, _ in sentiment_loaded)
            ),
            flush=True,
        )


def raw_model_votes(text: str) -> list[dict]:
    """Raw mBERT / XLM-R / TF-IDF votes for the same complaint (no hybrid rules)."""
    votes: list[dict] = []
    snap = live_snapshot()
    bank = snap["bank"]
    tf_sector = snap["tfidf_sector"]
    tf_sent = snap["tfidf_sentiment"]
    tf_prio = snap["tfidf_priority"]

    def _pack(model_name: str, sector=None, sentiment=None, priority=None, sector_p=None, sent_p=None, prio_p=None):
        rec = {
            "model": model_name,
            "model_name": model_name,
            "sector": sector,
            "sentiment": sentiment,
            "priority": priority,
        }
        if sector_p is not None:
            rec["sector_conf"] = float(sector_p)
        if sent_p is not None:
            rec["sentiment_conf"] = float(sent_p)
            rec["score"] = float(sent_p) * (-1.0 if sentiment == "Negative" else (0.8 if sentiment == "Positive" else 0.0))
        if prio_p is not None:
            rec["priority_conf"] = float(prio_p)
        return rec

    for name, clf in bank:
        try:
            if isinstance(clf, MultiTaskTransformerClassifier):
                one = clf.predict_one(text)
                votes.append(
                    _pack(
                        f"{name} multitask",
                        sector=one.get("sector"),
                        sentiment=one.get("sentiment"),
                        priority=one.get("priority"),
                        sector_p=one.get("sector_prob"),
                        sent_p=one.get("sentiment_prob"),
                        prio_p=one.get("priority_prob"),
                    )
                )
                continue
            label = str(clf.predict([text])[0])
            label_p = None
            if hasattr(clf, "predict_proba"):
                label_p = float(max(clf.predict_proba([text])[0]))
            if getattr(clf, "task", "sector") == "sentiment":
                votes.append(_pack(name, sentiment=label, sent_p=label_p))
            else:
                votes.append(_pack(name, sector=label, sector_p=label_p))
        except Exception as exc:
            print(f"[WARN] Raw vote failed for {name}: {exc}", flush=True)

    if tf_sector is not None or tf_sent is not None or tf_prio is not None:
        try:
            sector = str(tf_sector.predict([text])[0]) if tf_sector is not None else None
            sentiment = str(tf_sent.predict([text])[0]) if tf_sent is not None else None
            priority = str(tf_prio.predict([text])[0]) if tf_prio is not None else None
            sector_p = float(max(tf_sector.predict_proba([text])[0])) if tf_sector is not None and hasattr(tf_sector, "predict_proba") else None
            sent_p = float(max(tf_sent.predict_proba([text])[0])) if tf_sent is not None and hasattr(tf_sent, "predict_proba") else None
            prio_p = float(max(tf_prio.predict_proba([text])[0])) if tf_prio is not None and hasattr(tf_prio, "predict_proba") else None
            votes.append(
                _pack(
                    "TF-IDF + Logistic Regression",
                    sector=sector,
                    sentiment=sentiment,
                    priority=priority,
                    sector_p=sector_p,
                    sent_p=sent_p,
                    prio_p=prio_p,
                )
            )
        except Exception as exc:
            print(f"[WARN] Raw TF-IDF vote failed: {exc}", flush=True)
    return votes


def start_transformer_preload() -> None:
    global _preload_started
    if not should_load_transformer():
        print("[INFO] Transformer load skipped (BRGY_LOAD_TRANSFORMER disabled)", flush=True)
        return
    with _lock:
        if _preload_started:
            return
        _preload_started = True
    try:
        import transformers  # complete lazy-module init on this thread first
        import torch  # noqa: F401
    except Exception as exc:
        with _lock:
            _preload_started = False
        print(f"[WARN] Transformer backends unavailable: {exc}", flush=True)
        return
    thread = threading.Thread(target=load_transformer_models, daemon=True, name="load-transformers")
    thread.start()


def runtime_status() -> dict:
    snap = live_snapshot()
    sector_is_tf = snap["transformer_sector"] is None or snap["sector"] is snap["tfidf_sector"]
    return {
        "transformer_name": snap["name"],
        "transformer_loaded": snap["name"] is not None,
        "transformer_models": [name for name, _clf in snap["bank"]],
        "multitask": snap["multitask"] is not None,
        "tfidf_sector": snap["tfidf_sector"] is not None,
        "tfidf_sentiment": snap["tfidf_sentiment"] is not None,
        "tfidf_priority": snap["tfidf_priority"] is not None,
        "language": snap["language"] is not None,
        "sector_is_tfidf": sector_is_tf,
        "device_request": os.environ.get("BRGY_TRANSFORMER_DEVICE", "auto"),
        "model_request": os.environ.get("BRGY_TRANSFORMER_MODEL", "all"),
    }


def _live_is_transformer(model) -> bool:
    return isinstance(model, (_HeadAdapter, EnsembleHeadAdapter, TransformerTextClassifier, MultiTaskTransformerClassifier))


def active_model_label(
    used_ml_sector: bool,
    used_ml_priority: bool,
    used_ml_sentiment: bool,
    snapshot: dict | None = None,
) -> str:
    snap = snapshot or live_snapshot()
    parts = []
    name = snap.get("name") or "Transformer"
    if used_ml_sector:
        if _live_is_transformer(snap.get("sector")):
            parts.append(f"{name} Sector")
        else:
            parts.append("TF-IDF Sector")
    if used_ml_priority:
        if _live_is_transformer(snap.get("priority")):
            parts.append(f"{name} Priority")
        else:
            parts.append("TF-IDF Priority")
    if used_ml_sentiment:
        if _live_is_transformer(snap.get("sentiment")):
            parts.append(f"{name} Sentiment")
        else:
            parts.append("TF-IDF Sentiment")
    if parts:
        return " + ".join(parts)
    return "Hybrid linguistic rules"


def _autoload_enabled() -> bool:
    flag = os.environ.get("BRGY_AUTOLOAD", "1").strip().lower()
    return flag not in ("0", "false", "no", "off")


if _autoload_enabled():
    load_edge_models()
    start_transformer_preload()
