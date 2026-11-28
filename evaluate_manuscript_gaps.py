"""Fill the manuscript gaps that model_training.ipynb left open.

Writes models/manuscript_gap_report.json after each stage:

1. Sector score of the pretrained encoder with an untrained classification head,
   on the same 5,430 least-similar test complaints as the fine-tuned models.
2. Sector score of a model trained without 12 held-out offense titles.
3. Sentiment score of mBERT and XLM-RoBERTa fine-tuned on the same split.
   The earlier notebook trained those two models for sector only.

The 0.9265 TF-IDF figure stays the least-similar-wording result. It is not an
unseen-offense score.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent
REPORT_PATH = ROOT / "models" / "manuscript_gap_report.json"
CSV_PATH = ROOT / "extracted_pdf_dataset.csv"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

BIKOL_COMMUNITY_STOPWORDS = {
    "an", "ang", "mga", "si", "su", "ki", "nin", "sa", "ka",
    "ako", "ko", "ika", "mo", "siya", "niya", "kami", "kita", "ta", "kamo", "sinda",
    "ini", "iyan", "idto", "baga", "man", "na", "pa", "sana", "lang", "lamang",
    "ngani", "nanggad", "palan", "tabi", "gayo", "asin", "o", "tanganing", "dai", "iyo",
    "sina", "ng", "ni", "nina", "kay", "kina", "akin", "ikaw", "kanya",
    "namin", "amin", "tayo", "natin", "atin", "kayo", "ninyo", "inyo",
    "sila", "nila", "kanila", "ito", "iyon", "at", "pero",
    "ngunit", "subalit", "dahil", "kasi", "upang", "para", "habang",
    "din", "rin", "lamang", "ba", "po", "opo", "naman", "daw", "raw",
    "ay", "may", "mayroon", "wala", "hindi", "huwag",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a",
    "the", "and", "but", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "should", "now",
    "d", "ll", "m", "re", "ve", "y", "ain", "aren", "couldn",
    "didn", "doesn", "hadn", "hasn", "haven", "isn", "ma", "mightn",
    "mustn", "needn", "shan", "shouldn", "wasn", "weren", "won", "wouldn",
}


def preprocess_multilingual_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^\w\s\?\!\.]", "", text)
    tokens = [w for w in text.split() if w not in BIKOL_COMMUNITY_STOPWORDS and len(w) > 1]
    return " ".join(tokens)


def complaint_template(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"\d+(:\d+)?\s*(am|pm)?", " ", t)
    t = re.sub(r"\b(barangay|brgy)\s+[a-zà-úñ'\- ]{0,40}", " barangay ", t)
    t = re.sub(r"\b(purok|zone|sitio)\s+\w+", " ", t)
    t = re.sub(
        r"\b(lunes|martes|miyerkules|huwebes|biyernes|sabado|linggo|domingo|"
        r"enero|pebrero|marzo|abril|mayo|hunyo|hulyo|agosto|setyembre|oktubre|nobyembre|disyembre|"
        r"january|february|march|april|june|july|august|september|october|november|december|"
        r"nakaaging|nakaraang|kanina|kahapon|kagabi|ngunyan|ngayon|kaninang|kasoogma)\b",
        " ",
        t,
    )
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def scenario_family(text: str) -> str:
    return " ".join(complaint_template(text).split()[:18])


def _split_keys(frame, key_col, test_size, seed):
    meta = (
        frame.groupby(key_col)["sector"]
        .agg(lambda s: s.mode().iloc[0])
        .rename("sector")
        .reset_index()
    )
    counts = meta["sector"].value_counts()
    stratify = meta["sector"] if counts.min() >= 2 else None
    train_keys, test_keys = train_test_split(
        meta[key_col], test_size=test_size, random_state=seed, stratify=stratify
    )
    return set(train_keys), set(test_keys)


def _take(frame, key_col, keys, per_key):
    part = frame[frame[key_col].isin(keys)].copy()
    return part.groupby(key_col, sort=False).head(per_key)


def _distant_split(frame, test_size):
    test_keys, train_keys = set(), set()
    titles = frame["for_title"].fillna("none").astype(str)
    for _, g in frame.groupby(titles):
        fams = g.groupby("template_key")["clean_text"].first()
        if len(fams) < 4:
            train_keys.update(fams.index)
            continue
        vec = TfidfVectorizer(ngram_range=(1, 1), min_df=1)
        matrix = vec.fit_transform(fams.astype(str))
        centroid = np.asarray(matrix.mean(axis=0)).ravel()
        sims = np.asarray(matrix.dot(centroid)).ravel()
        order = np.argsort(sims)
        n_te = max(1, int(round(len(fams) * test_size)))
        names = list(fams.index)
        test_keys.update(names[i] for i in order[:n_te])
        train_keys.update(names[i] for i in order[n_te:])
    return train_keys, test_keys


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, label2id):
        self.texts = list(texts)
        self.labels = [int(label2id[str(label)]) for label in labels]
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(str(self.texts[idx]), truncation=True, max_length=128, padding=False)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": self.labels[idx],
        }


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        weight = None if self.class_weights is None else self.class_weights.to(outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def _metrics_fn(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    _, _, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"macro_f1": f1}


def score_predictions(y_true, y_pred) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, zero_division=0, digits=4, output_dict=True)
    per_class = {
        label: {
            "precision": round(float(vals["precision"]), 4),
            "recall": round(float(vals["recall"]), 4),
            "f1": round(float(vals["f1-score"]), 4),
            "support": int(vals["support"]),
        }
        for label, vals in report.items()
        if isinstance(vals, dict) and label not in ("macro avg", "weighted avg")
    }
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "per_class": per_class,
    }


def predict_model(model, tokenizer, texts, label2id, batch_size=64) -> list[str]:
    id2label = {idx: label for label, idx in label2id.items()}
    model.eval()
    preds = []
    for start in range(0, len(texts), batch_size):
        batch = [str(t) for t in texts[start:start + batch_size]]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=128, return_tensors="pt")
        enc = {key: value.to(DEVICE) for key, value in enc.items()}
        with torch.inference_mode():
            logits = model(**enc).logits
        preds.extend(int(i) for i in logits.argmax(dim=-1).cpu().tolist())
    return [id2label[i] for i in preds]


def load_sequence(source, label2id, id2label):
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(DEVICE)
    return tokenizer, model


def fresh_head(source, label2id, id2label):
    """Pretrained encoder plus a new classification head. This is the before score."""
    torch.manual_seed(42)
    tokenizer, model = load_sequence(source, label2id, id2label)
    return tokenizer, model


def train_model(model, tokenizer, train_frame, val_frame, label_col, label2id, out_dir, class_weights=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=2,
        weight_decay=0.01,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        learning_rate=2e-5,
        fp16=DEVICE.type == "cuda",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        report_to="none",
        dataloader_pin_memory=DEVICE.type == "cuda",
    )
    trainer_cls = WeightedTrainer if class_weights is not None else Trainer
    extra = {}
    if class_weights is not None:
        extra["class_weights"] = class_weights
    trainer = trainer_cls(
        model=model,
        args=args,
        train_dataset=TextDataset(train_frame["clean_text"], train_frame[label_col], tokenizer, label2id),
        eval_dataset=TextDataset(val_frame["clean_text"], val_frame[label_col], tokenizer, label2id),
        processing_class=tokenizer,
        compute_metrics=_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
        **extra,
    )
    trainer.train()
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return trainer.model


def write_report(report: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {REPORT_PATH}", flush=True)


def _notebook_preprocess():
    nb = json.loads((ROOT / "model_training.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][6]["source"]).split('df["clean_text"]')[0]
    ns = {"re": re}
    exec(src, ns)
    return ns["preprocess_multilingual_text"]


def build_frames():
    df = pd.read_csv(CSV_PATH)
    df["clean_text"] = df["raw_text"].map(_notebook_preprocess())
    title_part = df["for_title"].fillna("none").astype(str)
    df["template_key"] = title_part + " || " + df["clean_text"].map(scenario_family)
    easy_keys, hard_keys = _distant_split(df, 0.25)
    hard_frame = df[df["template_key"].isin(hard_keys)]
    val_keys, test_keys = _split_keys(hard_frame, "template_key", 0.5, 42)
    df_fit = _take(df, "template_key", easy_keys, 3)
    df_val = _take(df, "template_key", val_keys, 1)
    df_test = _take(df, "template_key", test_keys, 1)
    titled = df[df["for_title"].notna() & df["for_title"].astype(str).str.strip().ne("")].copy()
    offense_train, offense_test = _split_keys(titled, "for_title", 0.20, 4)
    df_gen_train = _take(titled, "for_title", offense_train, 80)
    df_gen_test = _take(titled, "for_title", offense_test, 40)
    leaked = set(df_gen_train["for_title"]) & set(df_gen_test["for_title"])
    if leaked:
        raise RuntimeError(f"Offense titles leaked into training: {sorted(leaked)[:5]}")
    gen_val_keys, gen_fit_keys = _split_keys(df_gen_train, "template_key", 0.10, 7)
    # _split_keys returns train, test. Use the larger side to fit.
    if len(gen_fit_keys) < len(gen_val_keys):
        gen_fit_keys, gen_val_keys = gen_val_keys, gen_fit_keys
    df_gen_fit = df_gen_train[df_gen_train["template_key"].isin(gen_fit_keys)].copy()
    df_gen_val = df_gen_train[df_gen_train["template_key"].isin(gen_val_keys)].copy()
    print(
        f"Fit {len(df_fit):,} | val {len(df_val):,} | test {len(df_test):,} | "
        f"unseen-offense train {len(df_gen_fit):,} val {len(df_gen_val):,} test {len(df_gen_test):,} "
        f"titles {df_gen_test['for_title'].nunique()}",
        flush=True,
    )
    return df, df_fit, df_val, df_test, df_gen_fit, df_gen_val, df_gen_test


def main():
    print(f"[INFO] Device {DEVICE}", flush=True)
    df, df_fit, df_val, df_test, df_gen_fit, df_gen_val, df_gen_test = build_frames()
    sector_labels = sorted(df["sector"].dropna().unique())
    sentiment_labels = sorted(df["sentiment"].dropna().unique())
    sector_map = {label: idx for idx, label in enumerate(sector_labels)}
    sentiment_map = {label: idx for idx, label in enumerate(sentiment_labels)}
    sector_id2 = {idx: label for label, idx in sector_map.items()}
    sentiment_id2 = {idx: label for label, idx in sentiment_map.items()}

    report = {
        "device": str(DEVICE),
        "split": {
            "corpus_rows": int(len(df)),
            "fit_rows": int(len(df_fit)),
            "validation_rows": int(len(df_val)),
            "least_similar_test_rows": int(len(df_test)),
            "unseen_offense_fit_rows": int(len(df_gen_fit)),
            "unseen_offense_validation_rows": int(len(df_gen_val)),
            "unseen_offense_test_rows": int(len(df_gen_test)),
            "unseen_offense_titles": sorted(df_gen_test["for_title"].astype(str).unique()),
            "families_shared_by_fit_and_test": int(len(set(df_fit["template_key"]) & set(df_test["template_key"]))),
        },
        "least_similar_wording_is_not_unseen_offense": (
            "The TF-IDF sector accuracy 0.9265 and macro F1 0.9192 score a different wording "
            "of an offense title that still appears in training. The unseen-offense block below "
            "is the only score on titles withheld from that training run."
        ),
        "dataset_validation": {
            "label_source": "Synthetic summons labeled from the sector folder and the governance lexicon. The 160,625 rows were not independently labeled by three annotators.",
            "split_check": "Scenario families do not cross the fit, validation, and least-similar test sets. A row-wise split leaked near-copy wording into the test set, so that split is not used.",
            "human_review": "One barangay official from Pili reviewed contextual plausibility. Cohen's kappa is not reported because a second and third annotator did not rate the corpus.",
        },
        "llama3": {
            "trained_in_this_notebook": False,
            "role": "Local Llama 3 in rag_service.py drafts administrative steps from ordinances retrieved by ChromaDB. It is not the sentiment or sector classifier.",
            "tagalog_and_bikol": "Tagalog steps are an English Llama 3 draft translated by NLLB-200. Bikol-Naga steps are requested from Llama 3 directly. English is the model's primary pretraining language (Touvron et al., 2023). Adoptante et al. (2025) report that open models answer English and code-switched Filipino-English queries more reliably than pure Filipino queries; that paper's measured models are Mistral and SeaLLM.",
        },
        "training_hyperparameters_for_new_runs": {
            "epochs": 2,
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "train_batch_size": 16,
            "eval_batch_size": 64,
            "max_length": 128,
            "fp16": DEVICE.type == "cuda",
            "optimizer": "AdamW",
            "best_model_metric": "validation macro F1",
            "sentiment_loss": "class-weighted cross-entropy because Negative dominates the corpus",
        },
    }
    write_report(report)

    bases = {
        "mBERT": "bert-base-multilingual-cased",
        "XLM-RoBERTa": "xlm-roberta-base",
    }
    tuned_dirs = {
        "mBERT": ROOT / "hpc_transformer_models" / "mBERT",
        "XLM-RoBERTa": ROOT / "hpc_transformer_models" / "XLM-RoBERTa",
    }
    report["sector_before_and_after"] = {}
    y_sector = df_test["sector"].astype(str).tolist()
    for name, base in bases.items():
        print(f"[BEFORE] {name} untuned head", flush=True)
        tokenizer, model = fresh_head(base, sector_map, sector_id2)
        before = score_predictions(y_sector, predict_model(model, tokenizer, df_test["clean_text"], sector_map))
        del model
        torch.cuda.empty_cache()
        print(f"[AFTER] {name} fine-tuned sector checkpoint", flush=True)
        tokenizer, model = load_sequence(tuned_dirs[name], sector_map, sector_id2)
        after = score_predictions(y_sector, predict_model(model, tokenizer, df_test["clean_text"], sector_map))
        del model
        torch.cuda.empty_cache()
        report["sector_before_and_after"][name] = {
            "test": "least-similar wording, 5430 complaints, five sectors",
            "before_fine_tuning": before,
            "after_fine_tuning": after,
        }
        print(f"{name} before macro F1 {before['macro_f1']} | after {after['macro_f1']}", flush=True)
        write_report(report)

    report["unseen_offense"] = {"models": {}}
    y_unseen = df_gen_test["sector"].astype(str).tolist()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(C=1.0, max_iter=600, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(df_gen_fit["clean_text"], df_gen_fit["sector"])
    report["unseen_offense"]["models"]["TF-IDF + Logistic Regression"] = score_predictions(
        y_unseen, pipe.predict(df_gen_test["clean_text"])
    )
    for name, base in bases.items():
        print(f"[UNSEEN] training {name} without the held-out offense titles", flush=True)
        tokenizer, model = fresh_head(base, sector_map, sector_id2)
        out = ROOT / "hpc_transformer_models" / f"{name}-unseen-offense"
        model = train_model(model, tokenizer, df_gen_fit, df_gen_val, "sector", sector_map, out)
        scored = score_predictions(y_unseen, predict_model(model, tokenizer, df_gen_test["clean_text"], sector_map))
        report["unseen_offense"]["models"][name] = scored
        print(f"{name} unseen-offense macro F1 {scored['macro_f1']}", flush=True)
        del model
        torch.cuda.empty_cache()
        write_report(report)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(sentiment_labels),
        y=df_fit["sentiment"].astype(str),
    )
    weight_tensor = torch.tensor(weights, dtype=torch.float)
    report["sentiment_transformers"] = {
        "test": "same 5430 least-similar complaints",
        "class_weight": {label: round(float(w), 4) for label, w in zip(sentiment_labels, weights)},
        "models": {},
    }
    y_sent = df_test["sentiment"].astype(str).tolist()
    for name, base in bases.items():
        print(f"[SENTIMENT] training {name}", flush=True)
        tokenizer, model = fresh_head(base, sentiment_map, sentiment_id2)
        out = ROOT / "hpc_transformer_models" / f"{name}-sentiment"
        model = train_model(
            model, tokenizer, df_fit, df_val, "sentiment", sentiment_map, out, class_weights=weight_tensor
        )
        scored = score_predictions(y_sent, predict_model(model, tokenizer, df_test["clean_text"], sentiment_map))
        report["sentiment_transformers"]["models"][name] = scored
        print(f"{name} sentiment macro F1 {scored['macro_f1']}", flush=True)
        del model
        torch.cuda.empty_cache()
        write_report(report)

    print("[DONE] manuscript gap report is complete", flush=True)


if __name__ == "__main__":
    main()
