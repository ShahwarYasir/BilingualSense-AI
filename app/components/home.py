"""Home page with project facts read from the repository's reports and contracts."""

import streamlit as st

from app.components.data import read_csv, read_json


MODEL_SOURCES = [
    ("TF-IDF + LogReg", "baseline", "Baseline"),
    ("TF-IDF + ANN (MLP)", "ann", "ANN"),
    ("BiLSTM", "bilstm", "BiLSTM"),
]


def _configuration(key: str, config: dict) -> str:
    if key == "baseline":
        ngram = "-".join(str(part) for part in config.get("ngram", [])) or "n/a"
        return f"Word n-gram: {ngram} · C: {config.get('C', 'n/a')}"
    if key == "ann":
        return (f"Hidden units: {config.get('hidden', 'n/a')} · "
                f"Dropout: {config.get('dropout', 'n/a')} · "
                f"Learning rate: {config.get('lr', 'n/a')}")
    return (f"Max length: {config.get('max_len', 'n/a')} · "
            f"Hidden units: {config.get('hidden', 'n/a')} · "
            f"Dropout: {config.get('dropout', 'n/a')} · "
            f"Learning rate: {config.get('lr', 'n/a')}")


def render() -> None:
    st.markdown(
        """
        <section class="bs-hero">
          <div class="bs-eyebrow">University NLP project</div>
          <h1>BilingualSense-AI</h1>
          <p class="bs-subtle" style="font-size:1.12rem;max-width:850px">
            Roman Urdu sentiment analysis powered by machine learning and deep learning.
            Compare three models that classify short English and Roman Urdu messages.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    try:
        summary = read_json("data/splits/split_summary.json")["splits"]
        label_map = read_json("data/splits/label_map.json")["label2id"]
        comparison = read_csv("reports/model_comparison.csv")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Project summary files could not be loaded: {exc}")
        return

    stats = st.columns(4)
    for col, split, label in zip(
        stats,
        ("train", "val", "test", "external_test"),
        ("Training rows", "Validation rows", "Test rows", "External test rows"),
    ):
        with col:
            count = summary[split]["rows"]
            st.metric(label, f"{count:,}")

    st.subheader("Three sentiment classes")
    class_columns = st.columns(3)
    for col, (label, class_id) in zip(class_columns, sorted(label_map.items(), key=lambda item: item[1])):
        with col:
            with st.container(border=True):
                st.markdown(f"### {label}")
                st.caption(f"Class index {class_id}")

    st.subheader("Compare the models")
    model_columns = st.columns(3)
    for col, (display_name, key, short_name) in zip(model_columns, MODEL_SOURCES):
        with col:
            with st.container(border=True):
                st.markdown(f"### {short_name}")
                try:
                    report = read_json(f"reports/{key}_metrics.json")
                    config = report["config"]
                    val_row = comparison[
                        (comparison["model"] == display_name) & (comparison["split"] == "val")
                    ]
                    test_row = comparison[
                        (comparison["model"] == display_name) & (comparison["split"] == "test")
                    ]
                    if val_row.empty or test_row.empty:
                        st.warning("Comparison metrics are not available yet.")
                        continue
                    first, second = st.columns(2)
                    first.metric("Validation Macro-F1", f"{val_row.iloc[0]['macro_f1']:.4f}")
                    second.metric("Test Macro-F1", f"{test_row.iloc[0]['macro_f1']:.4f}")
                    st.caption(_configuration(key, config))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    st.warning(f"Model summary could not be loaded: {exc}")

    st.subheader("Project workflow")
    st.markdown(
        "The shared preprocessing and split contract feeds the Baseline, ANN and BiLSTM. "
        "Models are selected using validation Macro-F1; held-out test and external-test "
        "metrics are reported after selection. The external set is a separately sourced, "
        "human-labeled evaluation set."
    )
