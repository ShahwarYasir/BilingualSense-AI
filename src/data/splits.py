"""Clean, dedupe and split. This is the SHARED CONTRACT: both members use its output."""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing.clean import normalize_text, row_id

SEED = 42
LABELS = ["Negative", "Neutral", "Positive"]
URDU = re.compile(r"[\u0600-\u06FF]")   # Urdu/Arabic script: out of scope, dropped + counted


def clean_and_dedupe(df: pd.DataFrame):
    """Returns (clean_df, stats). Every dropped row is counted so the report is honest."""
    stats = {"input_rows": len(df)}
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["norm"] = df["text"].map(normalize_text)

    def drop(name, mask_keep):
        nonlocal df
        before = len(df)
        df = df[mask_keep(df)]
        stats[name] = before - len(df)

    drop("dropped_empty", lambda d: d["norm"] != "")
    drop("dropped_urdu_script", lambda d: ~d["text"].str.contains(URDU))
    drop("dropped_bad_label", lambda d: d["label"].isin(LABELS))
    conflict = df.groupby("norm")["label"].nunique()
    bad = set(conflict[conflict > 1].index)
    stats["conflicting_label_texts"] = len(bad)
    drop("dropped_conflicting_label_rows", lambda d: ~d["norm"].isin(bad))
    drop("dropped_exact_duplicates", lambda d: ~d["norm"].duplicated())

    df = df.reset_index(drop=True)
    df["row_id"] = df["norm"].map(row_id)
    stats["final_rows"] = len(df)
    return df, stats


def make_splits(main: pd.DataFrame, ext: pd.DataFrame, out_dir="data/splits"):
    # External (human-labeled Sharf) set is kept whole. Every main row whose text appears in it
    # is removed from main, so no external text is ever seen during training/validation/test.
    ext, ext_stats = clean_and_dedupe(ext)
    ext_norms = set(ext["norm"])
    main = main.copy()
    main["_n"] = main["text"].fillna("").astype(str).map(normalize_text)
    n0 = len(main)
    main = main[~main["_n"].isin(ext_norms)].drop(columns="_n")
    overlap = n0 - len(main)
    main, main_stats = clean_and_dedupe(main)
    main_stats["input_rows"] = n0
    main_stats["dropped_overlap_with_external"] = overlap

    train, rest = train_test_split(main, test_size=0.2, stratify=main["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)
    parts = {"train": train, "val": val, "test": test, "external_test": ext}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, d in parts.items():
        (out / f"{name}_ids.json").write_text(json.dumps(sorted(d["row_id"])))
    (out / "label_map.json").write_text(
        json.dumps({"label2id": {l: i for i, l in enumerate(LABELS)},
                    "id2label": {i: l for i, l in enumerate(LABELS)}}, indent=2))
    summary = {"cleaning_main": main_stats, "cleaning_external": ext_stats,
               "splits": {n: {"rows": len(d), "classes": d["label"].value_counts().to_dict()}
                          for n, d in parts.items()}}
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    return parts, summary
