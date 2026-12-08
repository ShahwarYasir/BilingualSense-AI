"""python -m scripts.error_analysis  ->  reports/bilstm_error_analysis_DRAFT.md

Needs a trained artifacts/bilstm.pt and data/processed/. Produces numbers (prediction distribution vs
true distribution, per-class recall) and a RANDOM sample of misclassified rows per split.
It is a DRAFT: read the samples yourself, drop anything sensitive or offensive, and write the
conclusions by hand. Nothing in the draft is interpretation.
"""
import json
import sys

import pandas as pd

from src.models.predictors import LABELS, BiLSTMPredictor

N_SAMPLES, SEED = 8, 42


def main():
    pred = BiLSTMPredictor()
    metrics = json.load(open("reports/bilstm_metrics.json"))
    out = ["# BiLSTM error analysis (DRAFT, review before committing)\n",
           "Samples are random misclassified rows (seed 42), not hand-picked. Remove anything sensitive.\n"]
    for split in ["test", "external_test"]:
        df = pd.read_csv(f"data/processed/{split}.csv", keep_default_na=False)
        df["pred"] = [pred.predict(t)["sentiment_label"] for t in df["text"]]
        m = metrics[split]
        out += [f"\n## {split}  (n={m['n']}, macro-F1={m['macro_f1']:.4f}, accuracy={m['accuracy']:.4f})\n",
                "| class | true count | predicted count | recall | precision |", "|---|---|---|---|---|"]
        for l in LABELS:
            pc = m["per_class"][l]
            out.append(f"| {l} | {int((df['label'] == l).sum())} | {int((df['pred'] == l).sum())} | "
                       f"{pc['recall']:.3f} | {pc['precision']:.3f} |")
        wrong = df[df["label"] != df["pred"]]
        out.append(f"\nMisclassified: {len(wrong)} of {len(df)}. Random sample:\n")
        out += ["| text | true | predicted |", "|---|---|---|"]
        for r in wrong.sample(min(N_SAMPLES, len(wrong)), random_state=SEED).itertuples():
            out.append(f"| {r.text[:160].replace('|', '/').replace(chr(10), ' ')} | {r.label} | {r.pred} |")
    open("reports/bilstm_error_analysis_DRAFT.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("wrote reports/bilstm_error_analysis_DRAFT.md")


if __name__ == "__main__":
    sys.exit(main())
