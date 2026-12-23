"""Model Performance dashboard backed by the generated comparison CSV and report images."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.components.data import image_path, read_csv


CONFUSION_PREFIX = {
    "TF-IDF + LogReg": "baseline",
    "TF-IDF + ANN (MLP)": "ann",
    "BiLSTM": "bilstm",
}
SPLIT_NAMES = {
    "Validation": "val",
    "Test": "test",
    "External test": "external_test",
}
MODEL_COLORS = {
    "TF-IDF + LogReg": "#62D8E8",
    "TF-IDF + ANN (MLP)": "#9A8CFF",
    "BiLSTM": "#57D6A4",
}


def _metric_chart(frame: pd.DataFrame) -> alt.Chart:
    melted = frame[["model", "accuracy", "macro_f1"]].melt(
        id_vars="model", var_name="metric", value_name="score"
    )
    return alt.Chart(melted).mark_bar(cornerRadiusEnd=5).encode(
        x=alt.X("model:N", sort=list(MODEL_COLORS), axis=alt.Axis(title=None, labelAngle=0)),
        xOffset=alt.XOffset("metric:N"),
        y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", title=None, gridColor="#29344A")),
        color=alt.Color("metric:N", scale=alt.Scale(
            domain=["accuracy", "macro_f1"], range=["#62D8E8", "#9A8CFF"]
        ), legend=alt.Legend(title=None)),
        tooltip=["model:N", "metric:N", alt.Tooltip("score:Q", format=".3f")],
    ).properties(height=300)


def _class_f1_chart(frame: pd.DataFrame) -> alt.Chart:
    f1_columns = ["f1_negative", "f1_neutral", "f1_positive"]
    melted = frame[["model", *f1_columns]].melt(
        id_vars="model", var_name="class", value_name="f1"
    )
    melted["class"] = melted["class"].str.removeprefix("f1_").str.title()
    return alt.Chart(melted).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("class:N", sort=["Negative", "Neutral", "Positive"], title=None),
        y=alt.Y("f1:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", title=None, gridColor="#29344A")),
        color=alt.Color("model:N", scale=alt.Scale(
            domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())
        ), legend=alt.Legend(title=None)),
        tooltip=["model:N", "class:N", alt.Tooltip("f1:Q", format=".3f")],
    ).properties(height=300)


def _show_confusion_matrices(split: str, models: list[str]) -> None:
    st.subheader("Confusion matrices")
    if split == "val":
        st.info("Confusion matrices were not generated for the validation split.")
        return

    columns = st.columns(max(1, len(models)))
    for column, model in zip(columns, models):
        prefix = CONFUSION_PREFIX.get(model)
        path = image_path(f"reports/{prefix}_confusion_{split}.png") if prefix else None
        with column:
            st.markdown(f"**{model}**")
            if path and path.is_file():
                st.image(str(path), caption=f"{model} - {split}", width="stretch")
            else:
                st.info("This confusion matrix is not available.")


def render() -> None:
    st.markdown('<div class="bs-eyebrow">Evaluation results</div>', unsafe_allow_html=True)
    st.title("Model Performance")
    st.markdown("Compare the three classifiers using metrics generated from their saved evaluation reports.")

    try:
        comparison = read_csv("reports/model_comparison.csv")
    except (OSError, ValueError) as exc:
        st.error(f"The model comparison report could not be loaded: {exc}")
        return

    required = {
        "model", "split", "n", "accuracy", "macro_f1", "f1_negative", "f1_neutral",
        "f1_positive", "recall_negative", "recall_neutral", "recall_positive",
    }
    if not required.issubset(comparison.columns):
        st.error("The comparison CSV is missing required metric columns.")
        return

    split_label = st.radio("Evaluation split", list(SPLIT_NAMES), horizontal=True)
    split = SPLIT_NAMES[split_label]
    current = comparison[comparison["split"] == split].copy()
    if current.empty:
        st.warning(f"No comparison results are available for {split_label.lower()}.")
        return

    st.caption({
        "val": "Validation metrics were used for model selection.",
        "test": "Held-out in-domain test metrics, evaluated after model selection.",
        "external_test": "Separate human-labeled external evaluation; it was not used for model selection.",
    }[split])

    st.subheader(f"{split_label} comparison")
    st.altair_chart(_metric_chart(current), width="stretch")
    st.dataframe(
        current[["model", "n", "accuracy", "macro_f1", "f1_negative", "f1_neutral",
                 "f1_positive", "recall_negative", "recall_neutral", "recall_positive"]]
        .set_index("model").style.format("{:.3f}", subset=[
            "accuracy", "macro_f1", "f1_negative", "f1_neutral", "f1_positive",
            "recall_negative", "recall_neutral", "recall_positive",
        ]),
        width="stretch",
    )

    with st.expander("Per-class F1 comparison", expanded=False):
        st.altair_chart(_class_f1_chart(current), width="stretch")

    _show_confusion_matrices(split, current["model"].tolist())

    curves = image_path("reports/bilstm_training_curves.png")
    if curves.is_file():
        st.subheader("BiLSTM training curves")
        st.image(str(curves), caption="Training and validation loss and validation Macro-F1",
                 width="stretch")

    try:
        bilstm = comparison[comparison["model"] == "BiLSTM"].set_index("split")
        if {"test", "external_test"}.issubset(bilstm.index):
            test_f1 = float(bilstm.loc["test", "macro_f1"])
            external_f1 = float(bilstm.loc["external_test", "macro_f1"])
            st.warning(
                f"The BiLSTM external-test Macro-F1 is {external_f1:.4f}, compared with "
                f"{test_f1:.4f} on the in-domain test split. This indicates a generalization gap."
            )
    except (KeyError, TypeError, ValueError):
        pass
    st.info(
        "The dataset audit reports different label practices and class balance between the main "
        "corpus and the human-labeled Sharf set. It found about 75.5% label agreement on shared "
        "texts, with many Sharf-Neutral items labeled Negative or Positive in the main corpus. "
        "The project reports also note that the Baseline and ANN over-predict Negative and "
        "under-recall Neutral on the external split. These differences provide context for the "
        "lower external-test scores."
    )
