"""Load the two source datasets into one schema: columns [text, label] (+ source)."""
import pandas as pd

MAIN_ID = "Inferencelab/RomanUrdu-NLP-Sentiment-Corpus"   # dataset 1: train/val/test
EXT_ID = "community-datasets/roman_urdu"                  # dataset 2: external test only
LABELS = ["Negative", "Neutral", "Positive"]               # fixed order -> label_map.json


def _to_label(series: pd.Series, names=None) -> pd.Series:
    if names is not None and pd.api.types.is_integer_dtype(series):
        series = series.map(lambda i: names[i])
    out = series.astype(str).str.strip().str.capitalize().replace({"Neative": "Negative"})
    return out


def load_main() -> pd.DataFrame:
    from datasets import load_dataset
    dd = load_dataset(MAIN_ID)
    df = pd.concat([d.to_pandas() for d in dd.values()], ignore_index=True)
    df = df.rename(columns={"message": "text"})[["text", "label"]]
    df["label"] = _to_label(df["label"])
    df["source"] = "main"
    return df


def load_external() -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset(EXT_ID, split="train")
    names = ds.features["sentiment"].names
    df = ds.to_pandas().rename(columns={"sentence": "text", "sentiment": "label"})
    df["label"] = _to_label(df["label"], names)
    df["source"] = "external"
    return df[["text", "label", "source"]]
