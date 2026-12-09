"""Model performance page: reads reports/model_comparison.csv and the confusion-matrix PNGs."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
CONF = {"TF-IDF + LogReg": "baseline", "TF-IDF + ANN (MLP)": "ann", "BiLSTM": "bilstm"}


def render():
    st.header("Model performance")
    csv = ROOT / "reports" / "model_comparison.csv"
    if not csv.exists():
        st.error("`reports/model_comparison.csv` not found. Run `python -m scripts.compare_models`.")
        return
    df = pd.read_csv(csv)

    st.subheader("Macro-F1 by model and split")
    piv = df.pivot(index="model", columns="split", values="macro_f1")[["val", "test", "external_test"]]
    st.dataframe(piv.style.format("{:.3f}"))
    st.bar_chart(piv[["test", "external_test"]])
    st.caption("`test` is held-out data from the same source as training. `external_test` is a separate "
               "human-labeled set (see `reports/dataset_audit.md`); every model scores much lower on it.")

    split = st.radio("Split", ["test", "external_test"], horizontal=True)
    st.subheader(f"Per-class scores ({split})")
    cols = ["model", "n", "accuracy", "macro_f1", "f1_negative", "f1_neutral", "f1_positive",
            "recall_negative", "recall_neutral", "recall_positive"]
    st.dataframe(df[df["split"] == split][cols].set_index("model").style.format("{:.3f}", subset=cols[2:]),
                 use_container_width=True)

    st.subheader(f"Confusion matrices ({split})")
    models = [m for m in df["model"].unique()]
    shown = st.columns(max(len(models), 1))
    for col, m in zip(shown, models):
        png = ROOT / "reports" / f"{CONF.get(m, '')}_confusion_{split}.png"
        with col:
            st.caption(m)
            if png.exists():
                st.image(str(png))
            else:
                st.info("Image not available.")
    st.caption("Rows are the true class, columns the predicted class; cell shows count and share of the true class.")
