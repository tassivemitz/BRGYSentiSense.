# ============================================================
# CELL B (FIXED): mBERT vs XLM-R - before/after fine-tuning, per-epoch, 3 seeds, sector + sentiment
# Standalone na ito: kinukuha ang splits mula sa datasets/splits_v2_*.csv (galing sa Cell A).
# Pwede ring i-paste sa notebook; ang "load splits" na bahagi ay hindi makakasama.
# Tantya: ~5 min bawat run sa A5000 -> 2 models x 2 tasks x 3 seeds = ~1 oras.
# Resumable: nagse-save sa models/transformer_runs.json bawat run.
#
# Mabilis na test muna: SEEDS = [42] at TASKS = ["sector"]
# ============================================================
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import precision_recall_fscore_support, classification_report
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer,
                          TrainingArguments, EarlyStoppingCallback, set_seed)

MODELS = {"mBERT": "bert-base-multilingual-cased", "XLM-RoBERTa": "xlm-roberta-base"}
TASKS  = ["sector", "sentiment"]
SEEDS  = [42, 43, 44]
EPOCHS, MAXLEN = 2, 128
RESULTS_PATH = Path("models/transformer_runs.json")

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# ---------- Load splits (galing sa Cell A) ----------
SPLIT_FILES = {k: Path(f"datasets/splits_v2_{k}.csv") for k in ("fit", "val", "test")}
missing = [str(p) for p in SPLIT_FILES.values() if not p.exists()]
if missing:
    sys.exit(f"[STOP] Wala ang {missing}. I-run muna ang Cell A sa notebook para magawa ang mga ito.")

df_fit2  = pd.read_csv(SPLIT_FILES["fit"])
df_val2  = pd.read_csv(SPLIT_FILES["val"])
df_test2 = pd.read_csv(SPLIT_FILES["test"])
for d in (df_fit2, df_val2, df_test2):
    d["clean_text"] = d["clean_text"].fillna("").astype(str)
print(f"fit={len(df_fit2):,} | val={len(df_val2):,} | test={len(df_test2):,}")
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")


class TextDS(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok, l2i, max_len=MAXLEN):
        self.t, self.y, self.tok, self.m = list(texts), [l2i[l] for l in labels], tok, max_len
    def __len__(self): return len(self.t)
    def __getitem__(self, i):
        e = self.tok(str(self.t[i]), truncation=True, max_length=self.m, padding=False)
        return {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"], "label": int(self.y[i])}

def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=-1)
    f1 = precision_recall_fscore_support(p.label_ids, preds, average="macro", zero_division=0)[2]
    return {"macro_f1": f1, "accuracy": float((preds == p.label_ids).mean())}

class WeightedTrainer(Trainer):
    """Weighted cross-entropy (para sa imbalanced sentiment)."""
    def __init__(self, *a, class_weights=None, **k):
        super().__init__(*a, **k); self.cw = class_weights
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        w = self.cw.to(out.logits.device) if self.cw is not None else None
        loss = torch.nn.functional.cross_entropy(out.logits.float(), labels, weight=w)
        return (loss, out) if return_outputs else loss

def run_one(model_key, task, seed):
    set_seed(seed)
    # Gamitin ang lahat ng klase mula sa fit+val+test para hindi mag-KeyError kung may kulang sa isang split
    classes = sorted(set(df_fit2[task]) | set(df_val2[task]) | set(df_test2[task]))
    l2i = {c: i for i, c in enumerate(classes)}
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    ds = {k: TextDS(d["clean_text"], d[task], tok, l2i) for k, d in
          (("train", df_fit2), ("val", df_val2), ("test", df_test2))}
    model = AutoModelForSequenceClassification.from_pretrained(
        MODELS[model_key], num_labels=len(classes),
        id2label={i: c for c, i in l2i.items()}, label2id=l2i)

    cw = None
    if task == "sentiment":
        cnt = np.bincount([l2i[x] for x in df_fit2[task]], minlength=len(classes)).astype(float)
        cnt = np.maximum(cnt, 1.0)
        cw = torch.tensor((cnt.sum() / (len(classes) * cnt)) ** 0.5, dtype=torch.float)

    out_dir = f"./runs/{model_key}_{task}_{seed}"
    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=EPOCHS, weight_decay=0.01,
        per_device_train_batch_size=32, per_device_eval_batch_size=64, learning_rate=2e-5,
        fp16=torch.cuda.is_available(), logging_steps=100, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, save_only_model=True, load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1", greater_is_better=True, report_to="none",
        seed=seed, data_seed=seed)   # default optimizer = AdamW
    tr = WeightedTrainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
                         processing_class=tok, compute_metrics=compute_metrics, class_weights=cw,
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])

    before = tr.evaluate(ds["test"], metric_key_prefix="test")      # BEFORE fine-tuning (random head)
    tr.train()
    after = tr.evaluate(ds["test"], metric_key_prefix="test")       # AFTER
    epochs = [{"epoch": l["epoch"], "val_macro_f1": l["eval_macro_f1"], "val_loss": l["eval_loss"]}
              for l in tr.state.log_history if "eval_macro_f1" in l]

    pred = tr.predict(ds["test"])
    yp = np.argmax(pred.predictions, -1)
    rep = classification_report(pred.label_ids, yp, labels=list(range(len(classes))),
                                target_names=classes, output_dict=True, zero_division=0)
    rec = {"model": model_key, "task": task, "seed": seed,
           "before_macro_f1": float(before["test_macro_f1"]), "before_acc": float(before["test_accuracy"]),
           "after_macro_f1": float(after["test_macro_f1"]), "after_acc": float(after["test_accuracy"]),
           "epochs": epochs,
           "neutral_recall": rep.get("Neutral", {}).get("recall")}
    shutil.rmtree(out_dir, ignore_errors=True)
    del model, tr; torch.cuda.empty_cache()
    return rec

runs = json.load(open(RESULTS_PATH)) if RESULTS_PATH.exists() else []
done = {(r["model"], r["task"], r["seed"]) for r in runs}

for task in TASKS:
    for model_key in MODELS:
        for seed in SEEDS:
            if (model_key, task, seed) in done:
                print(f"[skip] {model_key} {task} seed={seed}"); continue
            print(f"\n=== {model_key} | {task} | seed={seed} ===")
            runs.append(run_one(model_key, task, seed))
            json.dump(runs, open(RESULTS_PATH, "w"), indent=2)

# ---------- Summary table (mean +/- std sa seeds) ----------
R = pd.DataFrame(runs)
R["val_f1_epoch1"] = R["epochs"].map(lambda e: e[0]["val_macro_f1"] if len(e) > 0 else np.nan)
R["val_f1_epoch2"] = R["epochs"].map(lambda e: e[1]["val_macro_f1"] if len(e) > 1 else np.nan)
summary = (R.groupby(["task", "model"])[["before_macro_f1", "val_f1_epoch1", "val_f1_epoch2",
                                          "after_macro_f1", "after_acc", "neutral_recall"]]
             .agg(["mean", "std"]).round(4))
print("\n=== BEFORE vs AFTER FINE-TUNING (test, mean/std over seeds) ===")
print(summary.to_string())
summary.to_csv("results/transformer_summary.csv")