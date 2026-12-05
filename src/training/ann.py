"""Feed-forward ANN/MLP on TF-IDF features (PyTorch).  python -m src.training.ann [--quick]
Fit TF-IDF on train only; pick config + epoch by val Macro-F1; evaluate test + external_test once."""
import argparse
import copy
import itertools
import random
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

from src.models.mlp import MLP
from src.evaluation.metrics import LABELS, evaluate, save_confusion, save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
L2I = {l: i for i, l in enumerate(LABELS)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
GRID = {"hidden": [256, 512], "dropout": [0.3, 0.5], "lr": [1e-3, 3e-4]}
WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE, MAX_FEATURES = 1e-5, 256, 12, 2, 50_000


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def batches(X, y, bs, shuffle, rng):
    idx = rng.permutation(X.shape[0]) if shuffle else np.arange(X.shape[0])
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        yield (torch.from_numpy(X[b].toarray()).float().to(DEV),
               torch.from_numpy(y[b]).to(DEV))


@torch.no_grad()
def eval_split(model, X, y):
    model.eval(); lossf = nn.CrossEntropyLoss(reduction="sum")
    preds, total = [], 0.0
    for xb, yb in batches(X, y, 1024, False, None):
        out = model(xb); total += lossf(out, yb).item(); preds.append(out.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    return f1_score(y, preds, average="macro"), total / len(y), preds


def train_run(cfg, Xtr, ytr, Xva, yva, max_epochs):
    seed_all()
    model = MLP(Xtr.shape[1], cfg["hidden"], cfg["dropout"]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    lossf, rng = nn.CrossEntropyLoss(), np.random.RandomState(SEED)
    best, hist, bad = {"f1": -1}, [], 0
    for ep in range(1, max_epochs + 1):
        model.train(); tl = n = 0
        for xb, yb in batches(Xtr, ytr, BATCH, True, rng):
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
            tl += loss.item() * len(yb); n += len(yb)
        f1, vl, _ = eval_split(model, Xva, yva)
        hist.append({"epoch": ep, "train_loss": tl / n, "val_loss": vl, "val_macro_f1": f1})
        print(f"   ep{ep:2d} train_loss={tl/n:.4f} val_loss={vl:.4f} val_macro_f1={f1:.4f}", flush=True)
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": ep, "state": copy.deepcopy(model.state_dict())}; bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return best, hist


def main(quick=False):
    seed_all()
    d = {n: pd.read_csv(f"data/processed/{n}.csv", keep_default_na=False)
         for n in ["train", "val", "test", "external_test"]}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                          max_features=2000 if quick else MAX_FEATURES)
    X = {"train": vec.fit_transform(d["train"]["norm"])}                 # fit on train ONLY
    for n in ["val", "test", "external_test"]:
        X[n] = vec.transform(d[n]["norm"])
    y = {n: d[n]["label"].map(L2I).to_numpy() for n in d}
    print("device:", DEV, "| input dim:", X["train"].shape[1])

    grid = list(itertools.product(GRID["hidden"], GRID["dropout"], GRID["lr"]))
    grid, epochs = (grid[:1], 2) if quick else (grid, MAX_EPOCHS)
    results, overall = [], None
    for hidden, dropout, lr in grid:
        cfg = {"hidden": hidden, "dropout": dropout, "lr": lr}
        print("\nCONFIG", cfg, flush=True); t0 = time.time()
        best, hist = train_run(cfg, X["train"], y["train"], X["val"], y["val"], epochs)
        results.append({**cfg, "best_epoch": best["epoch"], "val_macro_f1": best["f1"]})
        print(f"   -> best val macro-F1={best['f1']:.4f} @ epoch {best['epoch']} ({time.time()-t0:.0f}s)")
        if overall is None or best["f1"] > overall["best"]["f1"]:
            overall = {"cfg": cfg, "best": best, "hist": hist}

    cfg, best, hist = overall["cfg"], overall["best"], overall["hist"]
    model = MLP(X["train"].shape[1], cfg["hidden"], cfg["dropout"]).to(DEV)
    model.load_state_dict(best["state"])
    print("\nBEST:", cfg, f"epoch={best['epoch']} val macro-F1={best['f1']:.4f}")

    out = {"model": "tfidf_mlp", "config": {**cfg, "weight_decay": WEIGHT_DECAY, "batch": BATCH,
           "max_features": X["train"].shape[1], "best_epoch": best["epoch"]},
           "seed": SEED, "grid_results": results, "history": hist}
    for name in ["val", "test", "external_test"]:
        _, _, pred = eval_split(model, X[name], y[name])
        labels_pred = [LABELS[i] for i in pred]
        out[name] = evaluate(d[name]["label"], labels_pred)
        if name != "val":
            save_confusion(d[name]["label"], labels_pred, f"reports/ann_confusion_{name}.png", f"ANN: {name}")
    save_json(out, "reports/ann_metrics.json")
    joblib.dump(vec, "artifacts/ann_tfidf.joblib")
    torch.save({"state_dict": model.state_dict(), "config": cfg, "input_dim": X["train"].shape[1],
                "labels": LABELS}, "artifacts/ann_mlp.pt")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ep = [h["epoch"] for h in hist]
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train"); ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["val_macro_f1"] for h in hist]); ax[1].set_title("Val Macro-F1"); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig("reports/ann_training_curves.png", dpi=150)
    for s in ["val", "test", "external_test"]:
        print(f"{s:14s} acc={out[s]['accuracy']:.4f}  macro-F1={out[s]['macro_f1']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
