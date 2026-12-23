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
    "TF-IDF + LogReg": "#6FC3B0",
    "TF-IDF + ANN (MLP)": "#DA7B93",
    "BiLSTM": "#376E6F",
}


def _metric_chart(frame: pd.DataFrame) -> alt.Chart:
    melted = frame[["model", "accuracy", "macro_f1"]].melt(
        id_vars="model", var_name="metric", value_name="score"
    )
    return alt.Chart(melted).mark_bar(cornerRadiusEnd=8).encode(
        x=alt.X("model:N", sort=list(MODEL_COLORS), axis=alt.Axis(title=None, labelAngle=0)),
        xOffset=alt.XOffset("metric:N"),
        y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", title=None, gridColor="#2F4454")),
        color=alt.Color("metric:N", scale=alt.Scale(
            domain=["accuracy", "macro_f1"], range=["#DA7B93", "#376E6F"]
        ), legend=alt.Legend(title=None)),
        tooltip=["model:N", "metric:N", alt.Tooltip("score:Q", format=".3f")],
    ).properties(height=300).configure_view(strokeWidth=0)


def _class_f1_chart(frame: pd.DataFrame) -> alt.Chart:
    f1_columns = ["f1_negative", "f1_neutral", "f1_positive"]
    melted = frame[["model", *f1_columns]].melt(
        id_vars="model", var_name="class", value_name="f1"
    )
    melted["class"] = melted["class"].str.removeprefix("f1_").str.title()
    return alt.Chart(melted).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("class:N", sort=["Negative", "Neutral", "Positive"], title=None),
        y=alt.Y("f1:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", title=None, gridColor="#2F4454")),
        color=alt.Color("model:N", scale=alt.Scale(
            domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())
        ), legend=alt.Legend(title=None)),
        tooltip=["model:N", "class:N", alt.Tooltip("f1:Q", format=".3f")],
    ).properties(height=300).configure_view(strokeWidth=0)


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

    # Split selector in a card
    with st.container():
        st.markdown('<div class="bs-card">', unsafe_allow_html=True)
        split_label = st.radio(
            "Evaluation split",
            list(SPLIT_NAMES),
            horizontal=True,
            label_visibility="collapsed",
        )
        split = SPLIT_NAMES[split_label]
        current = comparison[comparison["split"] == split].copy()
        st.markdown('</div>', unsafe_allow_html=True)

    if current.empty:
        st.warning(f"No comparison results are available for {split_label.lower()}.")
        return

    # Context caption
    split_captions = {
        "val": "✓ Validation metrics were used for model selection.",
        "test": "✓ Held-out in-domain test metrics, evaluated after model selection.",
        "external_test": "⚠ Separate human-labeled external evaluation; it was not used for model selection.",
    }
    st.caption(split_captions[split])

    # Metric summary cards
    st.markdown("### Split Overview")
    metric_cols = st.columns(4)
    sample_count = int(current["n"].iloc[0]) if not current.empty and "n" in current.columns else 0
    best_acc_model = current.loc[current["accuracy"].idxmax(), "model"] if not current.empty else "—"
    best_f1_model = current.loc[current["macro_f1"].idxmax(), "model"] if not current.empty else "—"
    avg_f1 = current["macro_f1"].mean() if not current.empty else 0.0

    with metric_cols[0]:
        st.markdown(f'''
        <div class="bs-card">
            <div class="bs-label">Samples</div>
            <div class="bs-value">{sample_count:,}</div>
        </div>
        ''', unsafe_allow_html=True)

    with metric_cols[1]:
        st.markdown(f'''
        <div class="bs-card">
            <div class="bs-label">Best Accuracy</div>
            <div class="bs-value" style="font-size: 1rem;">{best_acc_model}</div>
        </div>
        ''', unsafe_allow_html=True)

    with metric_cols[2]:
        st.markdown(f'''
        <div class="bs-card">
            <div class="bs-label">Best Macro-F1</div>
            <div class="bs-value" style="font-size: 1rem;">{best_f1_model}</div>
        </div>
        ''', unsafe_allow_html=True)

    with metric_cols[3]:
        st.markdown(f'''
        <div class="bs-card">
            <div class="bs-label">Avg Macro-F1</div>
            <div class="bs-value">{avg_f1:.3f}</div>
        </div>
        ''', unsafe_allow_html=True)

    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📊 Comparison", "📈 Per-Class F1", "🔢 Confusion Matrices"])

    with tab1:
        st.markdown(f"#### {split_label} comparison")
        st.altair_chart(_metric_chart(current), use_container_width=True)
        st.dataframe(
            current[["model", "n", "accuracy", "macro_f1", "f1_negative", "f1_neutral",
                     "f1_positive", "recall_negative", "recall_neutral", "recall_positive"]]
            .set_index("model").style.format("{:.3f}", subset=[
                "accuracy", "macro_f1", "f1_negative", "f1_neutral", "f1_positive",
                "recall_negative", "recall_neutral", "recall_positive",
            ]),
            use_container_width=True,
        )

    with tab2:
        st.markdown(f"#### Per-class F1 comparison")
        st.altair_chart(_class_f1_chart(current), use_container_width=True)

    with tab3:
        _show_confusion_matrices(split, current["model"].tolist())

    # BiLSTM training curves
    curves = image_path("reports/bilstm_training_curves.png")
    if curves.is_file():
        st.markdown("### BiLSTM Training Curves")
        with st.container():
            st.image(str(curves), caption="Training and validation loss and validation Macro-F1",
                     width="stretch")

    # External-test warning
    try:
        bilstm = comparison[comparison["model"] == "BiLSTM"].set_index("split")
        if {"test", "external_test"}.issubset(bilstm.index):
            test_f1 = float(bilstm.loc["test", "macro_f1"])
            external_f1 = float(bilstm.loc["external_test", "macro_f1"])
            st.warning(
                f"⚠ The BiLSTM external-test Macro-F1 is {external_f1:.4f}, compared with "
                f"{test_f1:.4f} on the in-domain test split. This indicates a generalization gap."
            )
    except (KeyError, TypeError, ValueError):
        pass

    st.info(
        "ℹ The dataset audit reports different label practices and class balance between the main "
        "corpus and the human-labeled Sharf set. It found about 75.5% label agreement on shared "
        "texts, with many Sharf-Neutral items labeled Negative or Positive in the main corpus. "
        "The project reports also note that the Baseline and ANN over-predict Negative and "
        "under-recall Neutral on the external split. These differences provide context for the "
        "lower external-test scores."
    )

