"""TF-IDF + Logistic Regression baseline.  python -m src.training.baseline
Fit on train only; pick config by val Macro-F1; evaluate test + external_test once."""
import itertools
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.evaluation.metrics import LABELS, evaluate, save_confusion, save_json

SEED = 42
GRID = {"ngram": [(1, 1), (1, 2)], "C": [1.0, 4.0], "class_weight": [None, "balanced"]}


def load(name):
    return pd.read_csv(f"data/processed/{name}.csv", keep_default_na=False)


def main():
    tr, va, te, ex = (load(n) for n in ["train", "val", "test", "external_test"])
    results = []
    for ngram, C, cw in itertools.product(GRID["ngram"], GRID["C"], GRID["class_weight"]):
        t0 = time.time()
        vec = TfidfVectorizer(ngram_range=ngram, min_df=2, max_features=300_000, sublinear_tf=True)
        Xtr = vec.fit_transform(tr["norm"])                       # fit on train ONLY
        clf = LogisticRegression(C=C, class_weight=cw, max_iter=300, random_state=SEED)
        clf.fit(Xtr, tr["label"])
        f1 = f1_score(va["label"], clf.predict(vec.transform(va["norm"])), labels=LABELS, average="macro")
        cfg = {"ngram": list(ngram), "C": C, "class_weight": cw}
        results.append({**cfg, "val_macro_f1": f1})
        print(f"{cfg}  val macro-F1={f1:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if f1 >= max(r["val_macro_f1"] for r in results):
            best = (vec, clf, cfg, f1)

    vec, clf, cfg, val_f1 = best
    print("\nBEST:", cfg, f"val macro-F1={val_f1:.4f}")
    out = {"model": "tfidf_logreg", "config": cfg, "seed": SEED, "grid_results": results}
    for name, df in [("val", va), ("test", te), ("external_test", ex)]:
        pred = clf.predict(vec.transform(df["norm"]))
        out[name] = evaluate(df["label"], pred)
        if name != "val":
            save_confusion(df["label"], pred, f"reports/baseline_confusion_{name}.png", f"Baseline: {name}")
    save_json(out, "reports/baseline_metrics.json")
    joblib.dump({"vectorizer": vec, "model": clf, "config": cfg}, "artifacts/baseline_tfidf_logreg.joblib")
    for s in ["val", "test", "external_test"]:
        print(f"{s:14s} acc={out[s]['accuracy']:.4f}  macro-F1={out[s]['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
