"""Dataset audit -> reports/dataset_audit_raw.md (raw counts; the written audit is reports/dataset_audit.md)  (python -m src.data.audit)"""
import re
from pathlib import Path

import pandas as pd

from src.data.load import load_external, load_main

URDU = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[A-Za-z]")


def audit_one(name: str, df: pd.DataFrame) -> str:
    t = df["text"].fillna("").astype(str)
    lines = [f"## {name}", f"- rows: {len(df)}",
             f"- missing/empty text: {(t.str.strip() == '').sum()}",
             f"- exact duplicate texts: {t.duplicated().sum()}",
             f"- rows containing Urdu-script characters: {t.str.contains(URDU).sum()}",
             f"- rows containing Latin characters: {t.str.contains(LATIN).sum()}",
             f"- length (chars) mean/median/p95: {t.str.len().mean():.0f} / "
             f"{t.str.len().median():.0f} / {t.str.len().quantile(.95):.0f}",
             "- class counts:"]
    lines += [f"  - {k}: {v}" for k, v in df["label"].value_counts().items()]
    return "\n".join(lines)


if __name__ == "__main__":
    report = "# Dataset audit\n\n" + audit_one("Main (Inferencelab)", load_main()) + "\n\n" \
             + audit_one("External (Sharf, Roman Urdu)", load_external()) + "\n"
    Path("reports").mkdir(exist_ok=True)
    Path("reports/dataset_audit_raw.md").write_text(report)
    print(report)
