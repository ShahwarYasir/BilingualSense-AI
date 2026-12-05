"""python -m scripts.make_splits  -> writes data/splits/*.json and data/processed/*.csv"""
from pathlib import Path

from src.data.load import load_external, load_main
from src.data.splits import make_splits

if __name__ == "__main__":
    parts, summary = make_splits(load_main(), load_external())
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    for name, d in parts.items():
        d[["row_id", "text", "norm", "label"]].to_csv(f"data/processed/{name}.csv", index=False)
    print(summary)
