"""BiLSTM on token sequences (PyTorch).   python -m src.training.bilstm [--quick]

Same protocol as src/training/ann.py:
  * reads the `norm` column of data/processed/{train,val,test,external_test}.csv
  * vocabulary fit on TRAIN only
  * config + epoch chosen by VAL Macro-F1 (early stopping, best checkpoint kept)
  * test and external_test are evaluated ONCE, after selection
Run on a GPU (Colab T4) for the full grid; --quick is only a smoke test.
"""
import argparse
import copy
import itertools
import random
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.evaluation.metrics import LABELS, evaluate, save_confusion, save_json
from src.models.bilstm import PAD_ID, BiLSTMClassifier, Vocab

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
L2I = {l: i for i, l in enumerate(LABELS)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Small grid (16 configs). Embedding size is fixed: with ~69k training rows, a larger
# embedding mostly adds parameters; sequence length, hidden size, dropout and lr are searched.
GRID = {"max_len": [64, 128], "hidden": [128, 256], "dropout": [0.3, 0.5], "lr": [1e-3, 5e-4]}
EMBED_DIM, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE = 128, 1e-5, 128, 10, 2
MIN_FREQ, MAX_VOCAB, CLIP = 2, 50_000, 1.0
QUICK_TRAIN_PER_CLASS, QUICK_VAL_PER_CLASS = 256, 128


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def encode_split(vocab, texts):
    """-> ids (N, max_len) int64 padded with PAD_ID, lengths (N,)"""
    ids = np.full((len(texts), vocab.max_len), PAD_ID, dtype=np.int64)
    lens = np.zeros(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        e, n = vocab.encode(t)
        ids[i, :n] = e; lens[i] = n
    return ids, lens


def quick_subset(df, per_class, seed=SEED):
    """Small stratified subset from one existing split, without crossing split boundaries."""
    if set(df["label"]) != set(LABELS):
        raise ValueError("Quick smoke test requires all three labels in the source split.")
    parts = [group.sample(n=min(per_class, len(group)), random_state=seed)
             for _, group in df.groupby("label", sort=True)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def batches(ids, lens, y, bs, shuffle, rng):
    order = rng.permutation(len(ids)) if shuffle else np.arange(len(ids))
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        t = int(lens[b].max())                          # trim padding per batch
        yield (torch.from_numpy(ids[b, :t]).to(DEV), torch.from_numpy(lens[b]).to(DEV),
               torch.from_numpy(y[b]).to(DEV))


@torch.no_grad()
def eval_split(model, ids, lens, y):
    model.eval(); lossf = nn.CrossEntropyLoss(reduction="sum")
    preds, total = [], 0.0
    for xb, lb, yb in batches(ids, lens, y, 512, False, None):
        out = model(xb, lb); total += lossf(out, yb).item(); preds.append(out.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    return f1_score(y, preds, average="macro"), total / len(y), preds


def train_run(cfg, vocab_size, tr, va, max_epochs):
    seed_all()
    model = BiLSTMClassifier(vocab_size, EMBED_DIM, cfg["hidden"], cfg["dropout"]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    lossf, rng = nn.CrossEntropyLoss(), np.random.RandomState(SEED)
    best, hist, bad = {"f1": -1}, [], 0
    for ep in range(1, max_epochs + 1):
        model.train(); tl = n = 0
        for xb, lb, yb in batches(*tr, BATCH, True, rng):
            opt.zero_grad(); loss = lossf(model(xb, lb), yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP); opt.step()
            tl += loss.item() * len(yb); n += len(yb)
        f1, vl, _ = eval_split(model, *va)
        hist.append({"epoch": ep, "train_loss": tl / n, "val_loss": vl, "val_macro_f1": f1})
        print(f"   ep{ep:2d} train_loss={tl/n:.4f} val_loss={vl:.4f} val_macro_f1={f1:.4f}", flush=True)
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": ep, "state": copy.deepcopy(model.state_dict())}; bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return best, hist


def main(quick=False, processed="data/processed", artifacts="artifacts", reports="reports"):
    seed_all()
    split_names = ["train", "val"] if quick else ["train", "val", "test", "external_test"]
    d = {n: pd.read_csv(f"{processed}/{n}.csv", keep_default_na=False) for n in split_names}
    if quick:
        print("SMOKE TEST ONLY: using train/validation subsets; test splits will not be loaded or evaluated.", flush=True)
        d["train"] = quick_subset(d["train"], QUICK_TRAIN_PER_CLASS)
        d["val"] = quick_subset(d["val"], QUICK_VAL_PER_CLASS)
    y = {n: d[n]["label"].map(L2I).to_numpy() for n in d}
    print("device:", DEV, "| rows:", {n: len(d[n]) for n in d})

    grid = list(itertools.product(GRID["max_len"], GRID["hidden"], GRID["dropout"], GRID["lr"]))
    grid, epochs = (grid[:1], 2) if quick else (grid, MAX_EPOCHS)

    vocabs, data = {}, {}                                  # one vocab per max_len; vocab fit on train only
    results, overall = [], None
    for max_len, hidden, dropout, lr in grid:
        cfg = {"max_len": max_len, "hidden": hidden, "dropout": dropout, "lr": lr}
        if max_len not in vocabs:
            v = Vocab.build(d["train"]["norm"], max_len, MIN_FREQ, MAX_VOCAB)
            vocabs[max_len] = v
            data[max_len] = {n: encode_split(v, d[n]["norm"].tolist()) for n in d}
        v, enc = vocabs[max_len], data[max_len]
        print("\nCONFIG", cfg, "| vocab size:", len(v), flush=True); t0 = time.time()
        best, hist = train_run(cfg, len(v), (*enc["train"], y["train"]), (*enc["val"], y["val"]), epochs)
        results.append({**cfg, "best_epoch": best["epoch"], "val_macro_f1": best["f1"]})
        print(f"   -> best val macro-F1={best['f1']:.4f} @ epoch {best['epoch']} ({time.time()-t0:.0f}s)")
        if overall is None or best["f1"] > overall["best"]["f1"]:
            overall = {"cfg": cfg, "best": best, "hist": hist}

    cfg, best, hist = overall["cfg"], overall["best"], overall["hist"]
    if quick:
        print(f"SMOKE TEST COMPLETE (not a final model evaluation): best config={cfg}, "
              f"best validation Macro-F1={best['f1']:.4f} at epoch={best['epoch']}. "
              "No test/external_test metrics or model artifacts were produced.", flush=True)
        return

    vocab, enc = vocabs[cfg["max_len"]], data[cfg["max_len"]]
    model = BiLSTMClassifier(len(vocab), EMBED_DIM, cfg["hidden"], cfg["dropout"]).to(DEV)
    model.load_state_dict(best["state"])
    print("\nBEST:", cfg, f"epoch={best['epoch']} val macro-F1={best['f1']:.4f}")

    out = {"model": "bilstm",
           "config": {**cfg, "embed_dim": EMBED_DIM, "weight_decay": WEIGHT_DECAY, "batch": BATCH,
                      "vocab_size": len(vocab), "min_freq": MIN_FREQ, "best_epoch": best["epoch"]},
           "seed": SEED, "grid_results": results, "history": hist}
    for name in ["val", "test", "external_test"]:         # test/external evaluated ONCE, after selection
        _, _, pred = eval_split(model, *enc[name], y[name])
        labels_pred = [LABELS[i] for i in pred]
        out[name] = evaluate(d[name]["label"], labels_pred)
        out[name]["pred_distribution"] = {l: int(sum(p == l for p in labels_pred)) for l in LABELS}
        if name != "val":
            save_confusion(d[name]["label"], labels_pred, f"{reports}/bilstm_confusion_{name}.png", f"BiLSTM: {name}")
    save_json(out, f"{reports}/bilstm_metrics.json")
    vocab.save(f"{artifacts}/bilstm_vocab.json")
    torch.save({"state_dict": model.state_dict(), "labels": LABELS, "vocab_size": len(vocab),
                "embed_dim": EMBED_DIM, "hidden": cfg["hidden"], "dropout": cfg["dropout"],
                "max_len": cfg["max_len"], "vocab_fingerprint": vocab.fingerprint()},
               f"{artifacts}/bilstm.pt")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ep = [h["epoch"] for h in hist]
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train"); ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["val_macro_f1"] for h in hist]); ax[1].set_title("Val Macro-F1"); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(f"{reports}/bilstm_training_curves.png", dpi=150)
    for s in ["val", "test", "external_test"]:
        print(f"{s:14s} acc={out[s]['accuracy']:.4f}  macro-F1={out[s]['macro_f1']:.4f}  preds={out[s]['pred_distribution']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 config x 2 epochs (smoke test only)")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    main(a.quick, a.processed, a.artifacts, a.reports)
