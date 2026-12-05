import pandas as pd
from src.data.splits import clean_and_dedupe, make_splits
from src.preprocessing.clean import normalize_text, row_id


def test_normalize_keeps_negation_and_emoji():
    out = normalize_text("Ye ACHA nahi hai!!! 😡 http://x.co @ali")
    assert "nahi" in out and "😡" in out and "!!" in out
    assert "<url>" in out and "<user>" in out


def test_repeat_collapse_and_id_stable():
    assert normalize_text("sahiiiii") == "sahii"
    assert row_id("abc") == row_id("abc")


def test_no_leakage_between_splits(tmp_path):
    labels = ["Positive", "Negative", "Neutral"]
    main = pd.DataFrame({"text": [f"main text {i}" for i in range(300)],
                         "label": [labels[i % 3] for i in range(300)]})
    ext = pd.DataFrame({"text": [f"main text {i}" for i in range(5)] + [f"ext {i}" for i in range(30)],
                        "label": ["Positive"] * 35})
    parts, _ = make_splits(main, ext, out_dir=tmp_path)
    ids = {k: set(v["row_id"]) for k, v in parts.items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"])
    assert not (ids["external_test"] & (ids["train"] | ids["val"] | ids["test"]))
    assert len(ids["external_test"]) == 35
