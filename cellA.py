# ============================================================
# CELL A (STANDALONE): leak-free split + re-evaluation + hand-labeled test
# Runs on its own: python cellA_leakfree_eval_standalone.py
# Needs in the folder: extracted_pdf_dataset_balanced.csv OR extracted_pdf_dataset.csv
#   (mga column: raw_text, sector, sentiment, priority, for_title)
# Built from model_training.ipynb (Cells 2, 4, 6, 8, 10) + cellA_leakfree_eval.py.
# ============================================================
import re, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
warnings.filterwarnings("ignore")

# ---------- 0. Load dataset (from Cell 4 of the notebook) ----------
CSV_CANDIDATES = [Path("extracted_pdf_dataset_balanced.csv"), Path("extracted_pdf_dataset.csv")]
COMPILED_CSV = next((p for p in CSV_CANDIDATES if p.exists()), None)
if COMPILED_CSV is None:
    sys.exit("[STOP] Neither extracted_pdf_dataset_balanced.csv nor extracted_pdf_dataset.csv is in this folder.")
df = pd.read_csv(COMPILED_CSV)
need = {"raw_text", "sector", "sentiment", "priority", "for_title"}
if not need.issubset(df.columns):
    sys.exit(f"[STOP] Missing columns in {COMPILED_CSV}: {sorted(need - set(df.columns))}")
print(f"[OK] Loaded {len(df):,} records from {COMPILED_CSV}")
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
text_col = "raw_text"

# ---------- Barangay names (Cell 4) ----------
NAGA_BARANGAYS = [
    "Panicuason", "Cararayan", "Balatas", "Concepcion Pequeña", "Triangulo",
    "Sabang", "Abella", "Tinago", "Calauag", "Pacol", "San Felipe", "Mabolo",
]

# ---------- Preprocessing (Cell 6) ----------
BIKOL_COMMUNITY_STOPWORDS = set({
    "an", "ang", "mga", "si", "su", "ki", "nin", "sa", "ka",
    "ako", "ko", "ika", "mo", "siya", "niya", "kami", "kita", "ta", "kamo", "sinda",
    "ini", "iyan", "idto", "baga", "man", "na", "pa", "sana", "lang", "lamang",
    "ngani", "nanggad", "palan", "tabi", "gayo", "asin", "o", "tanganing", "dai", "iyo",
    "ang", "mga", "si", "sina", "ng", "ni", "nina", "sa", "kay", "kina",
    "ako", "ko", "akin", "ikaw", "ka", "mo", "iyo", "siya", "niya", "kanya",
    "kami", "namin", "amin", "tayo", "natin", "atin", "kayo", "ninyo", "inyo",
    "sila", "nila", "kanila", "ito", "iyan", "iyon", "na", "at", "o", "pero",
    "ngunit", "subalit", "dahil", "kasi", "upang", "para", "habang", "pa",
    "din", "rin", "lang", "lamang", "ba", "po", "opo", "naman", "daw", "raw",
    "sana", "ay", "may", "mayroon", "wala", "hindi", "huwag",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", 
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", 
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", 
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that", 
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", 
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", 
    "the", "and", "but", "or", "because", "as", "until", "while", "of", "at", 
    "by", "for", "with", "about", "against", "between", "into", "through", 
    "during", "before", "after", "above", "below", "to", "from", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", 
    "once", "here", "there", "when", "where", "why", "how", "all", "any", 
    "both", "each", "few", "more", "most", "other", "some", "such", "no", 
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", 
    "t", "can", "will", "just", "don", "don't", "should", "should've", "now", 
    "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "aren't", "couldn", 
    "couldn't", "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't", "hasn", 
    "hasn't", "haven", "haven't", "isn", "isn't", "ma", "mightn", "mightn't", 
    "mustn", "mustn't", "needn", "needn't", "shan", "shan't", "shouldn", 
    "shouldn't", "wasn", "wasn't", "weren", "weren't", "won", "won't", "wouldn", 
    "wouldn't"
})
def preprocess_multilingual_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^\w\s\?\!\.]", "", text)
    tokens = [w for w in text.split() if w not in BIKOL_COMMUNITY_STOPWORDS and len(w) > 1]
    return " ".join(tokens)


df["clean_text"] = df[text_col].apply(preprocess_multilingual_text)

# ---------- Template-family split ng notebook (Cell 8) ----------
def complaint_template(text: str) -> str:
    """Strip times, zones, and barangay names so copied skeletons share one key."""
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
    """Opening of the complaint, so near-copies share one key.

    The full cleaned text is almost unique even when two rows are the same
    script with a different clock time. Using only the opening groups those
    copies. A row-wise 75/25 split put about 98% of test skeletons in train.
    """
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
        meta[key_col],
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    return set(train_keys), set(test_keys)

def _take(frame, key_col, keys, per_key):
    part = frame[frame[key_col].isin(keys)].copy()
    return part.groupby(key_col, sort=False).head(per_key)

# Test set = the least-similar wording of each known offense.
# A random family holdout scores about 0.999 because the same sector words remain.
title_part = df["for_title"].fillna("none").astype(str) if "for_title" in df.columns else "none"
df["template_key"] = title_part + " || " + df["clean_text"].map(scenario_family)

def _distant_split(frame, test_size):
    test_keys, train_keys = set(), set()
    titles = frame["for_title"].fillna("none").astype(str) if "for_title" in frame.columns else "none"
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

easy_keys, hard_keys = _distant_split(df, 0.25)
hard_frame = df[df["template_key"].isin(hard_keys)]
val_keys, test_keys = _split_keys(hard_frame, "template_key", 0.5, 42)
fit_keys = easy_keys
df_fit = _take(df, "template_key", fit_keys, 3)
df_val = _take(df, "template_key", val_keys, 1)
df_test = _take(df, "template_key", test_keys, 1)
df_train = df_fit

X_train = df_train["clean_text"]
X_test = df_test["clean_text"]

shared_test = set(df_fit["template_key"]) & set(df_test["template_key"])
shared_val = set(df_fit["template_key"]) & set(df_val["template_key"])
shared_val_test = set(df_val["template_key"]) & set(df_test["template_key"])
print(f"Scenario families: {df['template_key'].nunique():,}")
print(f"Fit rows: {len(df_fit):,} from {df_fit['template_key'].nunique():,} families")
print(f"Validation rows: {len(df_val):,} (least-similar wording, early stopping)")
print(f"Test rows: {len(df_test):,} (least-similar wording, held out)")
print(f"Families shared by fit and test: {len(shared_test)}")
print(f"Families shared by fit and validation: {len(shared_val)}")
print(f"Families shared by validation and test: {len(shared_val_test)}")
if shared_test or shared_val or shared_val_test:
    raise RuntimeError("Template leakage remains in the split.")

# Unseen offense. The sector has been seen; this offense title has not.
# Citizen-feedback rows have no for_title, so they stay in the training pool.
df_gen_train = df_train
df_gen_test = df_test.iloc[0:0].copy()
if "for_title" in df.columns and df["for_title"].nunique(dropna=True) >= 10:
    titled = df[df["for_title"].notna() & df["for_title"].astype(str).str.strip().ne("")].copy()
    offense_train, offense_test = _split_keys(titled, "for_title", 0.20, 4)
    df_gen_train = _take(titled, "for_title", offense_train, 80)
    df_gen_test = _take(titled, "for_title", offense_test, 40)
    leaked_titles = set(df_gen_train["for_title"]) & set(df_gen_test["for_title"])
    print(f"Unseen-offense titles: {df_gen_test['for_title'].nunique()} held out")
    print(f"Unseen-offense rows: train {len(df_gen_train):,} / test {len(df_gen_test):,}")
    if leaked_titles:
        raise RuntimeError("Offense-title leakage remains in the generalization split.")


# ---------- fold_shared_terms (Cell 10) ----------
def fold_shared_terms(text: str) -> str:
    """Fold Bikol, Filipino, and English forms of the same complaint word.

    Least-similar wording was often the other language of the same offense:
    linderos versus boundary, kudal versus bakod, naglaog versus pinasok.
    """
    folds = (
        (r"\b(?:linderos|lindero|boundary|landmark|muhon)\b", " mohon "),
        (r"\b(?:pigisog|inisog|inusog|ginalaw)\b", " inusog "),
        (r"\b(?:konkretong|konkreto)\b", " concrete "),
        (r"\b(?:kudal|bakod)\b", " bakod "),
        (r"\b(?:gagabaon|bubungalon|raoton|sisirain|siraon)\b", " raoton "),
        (r"\b(?:paghadit|pangamba|kahaditan)\b", " pangamba "),
        (r"\b(?:pinasok|naglaog|pumasok)\b", " naglaog "),
        (r"\b(?:bahay|harong)\b", " harong "),
        (r"\b(?:pinto|pwerta)\b", " pinto "),
    )
    folded = f" {text} "
    for pattern, replacement in folds:
        folded = re.sub(pattern, replacement, folded)
    return re.sub(r"\s+", " ", folded).strip()



# ---------- priority_pipeline (Cell 12 config) for hand-labeled priority ----------
from sklearn.metrics import accuracy_score
priority_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
    ("clf", LogisticRegression(C=2.0, max_iter=500, class_weight="balanced", random_state=42)),
]).fit(df_fit["clean_text"], df_fit["priority"])

# ============================================================
# CELL A (orihinal)
# ============================================================
# ============================================================
# CELL A: Leak-free (template-level) split + re-evaluation + hand-labeled test
# Original Cell A code.
# Required existing variables: df, df_fit, df_val, df_test, NAGA_BARANGAYS,
#   preprocess_multilingual_text, fold_shared_terms, priority_pipeline
# ============================================================
import re, json
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, recall_score)

SEED = 42
rng = np.random.RandomState(SEED)

# ---------- 1. Template-level split for Neutral/Positive ----------
def skeleton(t):
    t = str(t)
    for b in sorted(NAGA_BARANGAYS, key=len, reverse=True):
        t = t.replace(b, "<B>")
    t = re.sub(r"(?i)\b(purok|zone|sitio)\s*\d+", "<P>", t)
    t = re.sub(r"\d+", "<N>", t)
    return re.sub(r"\s+", " ", t).strip().lower()

def merge_near_duplicate_skeletons(frame, thr=0.88):
    """Pagsamahin ang mga skeleton na halos magkapareho (hal. barangay na wala sa listahan),
    so one template never lands in two different splits. Within the same sector+sentiment only."""
    from difflib import SequenceMatcher
    mapping = {}
    for (sec, sent), g in frame.groupby(["sector", "sentiment"]):
        sk = sorted(g["skel0"].unique(), key=lambda x: (-(g["skel0"] == x).sum(), x))
        parent = {x: x for x in sk}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for i, a in enumerate(sk):
            for b in sk[i + 1:]:
                r = SequenceMatcher(None, a, b).ratio()
                if r >= thr and find(a) != find(b):
                    print(f"  [MERGE] {sec}/{sent} ratio={r:.2f}\n     A: {a[:90]}\n     B: {b[:90]}")
                    parent[find(b)] = find(a)
        for x in sk:
            mapping[(sec, sent, x)] = find(x)
    return [mapping[(a, b, c)] for a, b, c in zip(frame["sector"], frame["sentiment"], frame["skel0"])]

has_title = df["for_title"].notna() & df["for_title"].astype(str).str.strip().ne("")
is_tpl = ~has_title & df["sentiment"].isin(["Positive", "Neutral"])   # templates are Positive/Neutral only
print(f"Rows with no for_title that are NOT Positive/Neutral (not templates, excluded): {int((~has_title & ~is_tpl).sum()):,}")
tpl = df[is_tpl].copy()
tpl["skel0"] = tpl["raw_text"].map(skeleton)
print(f"Skeletons before merging: {tpl['skel0'].nunique()}")
tpl["skel"] = merge_near_duplicate_skeletons(tpl)
print(f"Template (citizen-feedback) rows: {len(tpl):,} (expected ~12,000) | "
      f"unique skeletons after merging: {tpl['skel'].nunique()} (expected ~60)")
_vc = tpl.groupby(["sector", "sentiment"])["skel"].nunique()
print("Skeletons per sector/sentiment (expected 6 each):"); print(_vc.to_string())

_small = tpl["skel"].value_counts()
_small = _small[_small < 100]
print(f"Skeletons with fewer than 100 rows ({len(_small)}), probably NOT from the main 60-template generator:")
for _s, _n in _small.items():
    _r = tpl.loc[tpl["skel"] == _s].iloc[0]
    print(f"  n={_n:<4} {_r['sector']} / {_r['sentiment']} | {_s[:110]}")

CAP = {"train": 150, "val": 40, "test": 40}      # max rows per template
parts = {"train": [], "val": [], "test": []}
for (sec, sent), g in tpl.groupby(["sector", "sentiment"]):
    skels = sorted(g["skel"].unique())
    rng.shuffle(skels)
    if len(skels) < 3:
        print(f"[WARN] {sec}/{sent}: only {len(skels)} templates, all placed in train")
        assign = {s: "train" for s in skels}
    else:
        assign = {skels[0]: "test", skels[1]: "val"}
        assign.update({s: "train" for s in skels[2:]})
    for s, split in assign.items():
        gs = g[g["skel"] == s]
        parts[split].append(gs.sample(min(len(gs), CAP[split]), random_state=SEED))

tpl_train, tpl_val, tpl_test = (pd.concat(parts[k]) for k in ("train", "val", "test"))
assert not (set(tpl_train.skel) & set(tpl_test.skel)), "Template leak: train/test"
assert not (set(tpl_train.skel) & set(tpl_val.skel)), "Template leak: train/val"
assert not (set(tpl_val.skel) & set(tpl_test.skel)), "Template leak: val/test"

def _pdf_rows(d):
    m = d["for_title"].notna() & d["for_title"].astype(str).str.strip().ne("")
    return d[m]

cols = ["raw_text", "clean_text", "sector", "sentiment", "priority"]
df_fit2  = pd.concat([_pdf_rows(df_fit)[cols],  tpl_train[cols]]).sample(frac=1, random_state=SEED).reset_index(drop=True)
df_val2  = pd.concat([_pdf_rows(df_val)[cols],  tpl_val[cols]]).sample(frac=1, random_state=SEED).reset_index(drop=True)
df_test2 = pd.concat([_pdf_rows(df_test)[cols], tpl_test[cols]]).sample(frac=1, random_state=SEED).reset_index(drop=True)

Path("datasets").mkdir(exist_ok=True); Path("results").mkdir(exist_ok=True)
for name, d in (("fit", df_fit2), ("val", df_val2), ("test", df_test2)):
    d.to_csv(f"datasets/splits_v2_{name}.csv", index=False)
    print(f"{name:>4}: {len(d):>6,} rows | sentiment: {d['sentiment'].value_counts().to_dict()}")

# ---------- 2. Helpers ----------
def boot_ci(y, p, fn, n=1000, seed=SEED):
    r = np.random.RandomState(seed); y = np.asarray(y); p = np.asarray(p); out = []
    for _ in range(n):
        i = r.randint(0, len(y), len(y))
        out.append(fn(y[i], p[i]))
    return np.nanpercentile(out, [2.5, 97.5])

def macro_f1(y, p):
    return precision_recall_fscore_support(y, p, average="macro", zero_division=0)[2]

def neutral_recall(y, p):
    return recall_score(y, p, labels=["Neutral"], average=None, zero_division=0)[0]

def report(name, y, p):
    f1 = macro_f1(y, p); lo, hi = boot_ci(y, p, macro_f1)
    print(f"{name}: acc={accuracy_score(y, p):.4f} | macro F1={f1:.4f} (95% CI {lo:.4f}-{hi:.4f})")
    return {"acc": float(accuracy_score(y, p)), "macro_f1": float(f1), "ci": [float(lo), float(hi)]}

# ---------- 3. Sentiment (TF-IDF word+char, tuned Neutral weight sa df_val2) ----------
sent2 = Pipeline([
    ("feats", FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 3), max_features=20000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=30000, sublinear_tf=True)),
    ])),
    ("clf", LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=SEED)),
]).fit(df_fit2["clean_text"], df_fit2["sentiment"])

classes2 = list(sent2.classes_); n_idx2 = classes2.index("Neutral")

def predict_sent2(texts, w=None):
    p = sent2.predict_proba(texts)
    p[:, n_idx2] *= (W2 if w is None else w)
    return np.array(classes2)[p.argmax(1)]

W2, best = 1.0, -1
pv = sent2.predict_proba(df_val2["clean_text"])
for w in [1, 1.5, 2, 3, 5, 8, 12, 20]:
    q = pv.copy(); q[:, n_idx2] *= w
    f1 = macro_f1(df_val2["sentiment"], np.array(classes2)[q.argmax(1)])
    print(f"  val w={w:<5} macro F1={f1:.4f}")
    if f1 > best + 1e-9: best, W2 = f1, float(w)
print(f"[OK] W2 = {W2}")

yt = df_test2["sentiment"].values
yp = predict_sent2(df_test2["clean_text"])
res = {"sentiment_tfidf_lr": report("Sentiment TF-IDF+LR", yt, yp)}
lo, hi = boot_ci(yt, yp, neutral_recall)
print(f"Neutral recall = {neutral_recall(yt, yp):.4f} (95% CI {lo:.4f}-{hi:.4f}) | Neutral support = {(yt=='Neutral').sum()}")
print(classification_report(yt, yp, digits=4, zero_division=0))

# ---------- 4. Sector (parehong config ng sector_pipeline) ----------
sec2 = Pipeline([
    ("tfidf", TfidfVectorizer(preprocessor=fold_shared_terms, ngram_range=(1, 2), max_features=5000, min_df=2, sublinear_tf=True)),
    ("clf", LogisticRegression(C=1.0, max_iter=600, class_weight="balanced", random_state=SEED)),
]).fit(df_fit2["clean_text"], df_fit2["sector"])
res["sector_tfidf_lr"] = report("Sector TF-IDF+LR", df_test2["sector"].values, sec2.predict(df_test2["clean_text"]))

# ---------- 4b. Template-level cross-validation (every template is held out once) ----------
# The single test split has only ~5 templates per class, so one badly handled template can move
# Neutral recall by 20 points. Here each template is held out exactly once (grouped 5-fold CV)
# and the CI is a cluster bootstrap over TEMPLATES, not over rows.
from sklearn.model_selection import StratifiedGroupKFold
CV_PDF_CAP = 20000   # PDF (Negative) training rows per fold, to keep the run time reasonable
pdf_pool = _pdf_rows(df_fit)[cols]
pdf_pool = pdf_pool.sample(min(len(pdf_pool), CV_PDF_CAP), random_state=SEED)
tpl_cv = tpl.reset_index(drop=True)
strat = (tpl_cv["sector"] + "|" + tpl_cv["sentiment"]).values
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_rows = []
for k, (tr_i, te_i) in enumerate(sgkf.split(tpl_cv, strat, groups=tpl_cv["skel"].values), 1):
    tr = tpl_cv.iloc[tr_i]; te = tpl_cv.iloc[te_i]
    assert not (set(tr["skel"]) & set(te["skel"])), "CV template leak"
    tr = tr.sample(frac=1, random_state=SEED).groupby("skel").head(CAP["train"])
    te = te.sample(frac=1, random_state=SEED).groupby("skel").head(CAP["test"])
    fit_k = pd.concat([pdf_pool[cols], tr[cols]])
    m_sent = Pipeline([
        ("feats", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 3), max_features=20000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=30000, sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=SEED)),
    ]).fit(fit_k["clean_text"], fit_k["sentiment"])
    cls_k = list(m_sent.classes_); n_k = cls_k.index("Neutral")
    pr = m_sent.predict_proba(te["clean_text"]); pr[:, n_k] *= W2
    te = te.assign(pred=np.array(cls_k)[pr.argmax(1)])
    m_sec = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=fold_shared_terms, ngram_range=(1, 2), max_features=5000, min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(C=1.0, max_iter=600, class_weight="balanced", random_state=SEED)),
    ]).fit(fit_k["clean_text"], fit_k["sector"])
    te["pred_sector"] = m_sec.predict(te["clean_text"])
    cv_rows.append(te)
    print(f"  CV fold {k}/5 done: {te['skel'].nunique()} held-out templates, {len(te):,} rows")

cv = pd.concat(cv_rows)
cv["ok_sent"] = (cv["pred"] == cv["sentiment"]).astype(int)
cv["ok_sec"] = (cv["pred_sector"] == cv["sector"]).astype(int)
per_t = (cv.groupby(["skel", "sector", "sentiment"])
           .agg(n=("ok_sent", "size"), ok_sent=("ok_sent", "sum"), ok_sec=("ok_sec", "sum"),
                top_pred=("pred", lambda x: x.value_counts().index[0])).reset_index())
per_t["recall_sent"] = per_t["ok_sent"] / per_t["n"]
per_t["acc_sector"] = per_t["ok_sec"] / per_t["n"]

def _pooled(d, lab):
    d = d[d["sentiment"] == lab]
    return d["ok_sent"].sum() / d["n"].sum() if len(d) else np.nan

cvr = np.random.RandomState(SEED); boots = []
for _ in range(1000):
    d = per_t.iloc[cvr.randint(0, len(per_t), len(per_t))]
    boots.append((_pooled(d, "Neutral"), _pooled(d, "Positive"), d["ok_sec"].sum() / d["n"].sum()))
boots = np.array(boots, dtype=float)
ci = lambda j: np.nanpercentile(boots[:, j], [2.5, 97.5])
print(f"\n=== TEMPLATE-LEVEL CV (citizen-feedback rows; {len(per_t)} templates, each held out once) ===")
print(f"Neutral  recall: {_pooled(per_t, 'Neutral'):.4f} (95% cluster-bootstrap CI {ci(0)[0]:.4f}-{ci(0)[1]:.4f})")
print(f"Positive recall: {_pooled(per_t, 'Positive'):.4f} (95% cluster-bootstrap CI {ci(1)[0]:.4f}-{ci(1)[1]:.4f})")
print(f"Sector accuracy: {per_t['ok_sec'].sum() / per_t['n'].sum():.4f} (95% cluster-bootstrap CI {ci(2)[0]:.4f}-{ci(2)[1]:.4f})")
print(f"Templates with sentiment recall < 0.5: {(per_t['recall_sent'] < 0.5).sum()} of {len(per_t)}")
print("Worst templates (sentiment):")
for _, r in per_t.sort_values("recall_sent").head(10).iterrows():
    print(f"  recall={r['recall_sent']:.2f} true={r['sentiment']:<8} mostly predicted={r['top_pred']:<8} | {r['sector']} | {r['skel'][:90]}")
per_t.to_csv("results/template_cv_per_template.csv", index=False)
res["template_cv"] = {"neutral_recall": float(_pooled(per_t, "Neutral")), "neutral_recall_ci": [float(x) for x in ci(0)],
                      "positive_recall": float(_pooled(per_t, "Positive")), "positive_recall_ci": [float(x) for x in ci(1)],
                      "sector_acc": float(per_t["ok_sec"].sum() / per_t["n"].sum()), "sector_acc_ci": [float(x) for x in ci(2)],
                      "n_templates": int(len(per_t))}

# ---------- 5. Random Forest baseline (manuscript Table 6; not in the notebook) ----------
for task in ("sentiment", "sector"):
    rf = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)),
        ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced", random_state=SEED)),
    ]).fit(df_fit2["clean_text"], df_fit2[task])
    res[f"{task}_random_forest"] = report(f"{task.capitalize()} RandomForest", df_test2[task].values, rf.predict(df_test2["clean_text"]))

Path("models").mkdir(exist_ok=True)
json.dump({"neutral_weight": W2, "results": res}, open("models/leakfree_results.json", "w"), indent=2)

# ---------- 6. Hand-labeled test set (real messages, not from templates) ----------
def eval_handlabeled(path="datasets/handlabeled_eval.csv"):
    path = Path(path)
    if not path.exists():
        print(f"[SKIP] {path} does not exist yet. Fill in handlabeled_eval_template.csv and save it there."); return
    h = pd.read_csv(path)
    if "source" in h.columns:
        h = h[h["source"].astype(str).str.upper() != "EXAMPLE"]
    h = h.dropna(subset=["text"]).copy()
    h["clean_text"] = h["text"].map(preprocess_multilingual_text)
    print(f"Hand-labeled rows: {len(h)}  (target: 60-100+)")
    print("Sentiment support:", h["sentiment"].value_counts().to_dict())
    if len(h) < 30: print("[WARN] Too few rows for a meaningful CI.")
    out = {}
    for task, pred in (("sector", sec2.predict(h["clean_text"])), ("sentiment", predict_sent2(h["clean_text"]))):
        m = h[task].notna()
        out[task] = report(f"HAND {task}", h.loc[m, task].values, np.asarray(pred)[m.values])
        print(classification_report(h.loc[m, task], np.asarray(pred)[m.values], digits=3, zero_division=0))
    if "priority" in h.columns and h["priority"].notna().any() and priority_pipeline is not None:
        m = h["priority"].notna()
        out["priority"] = report("HAND priority", h.loc[m, "priority"].values, priority_pipeline.predict(h.loc[m, "clean_text"]))
    json.dump(out, open("models/handlabeled_results.json", "w"), indent=2)

eval_handlabeled()