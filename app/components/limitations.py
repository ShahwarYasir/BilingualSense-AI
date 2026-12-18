"""About page describing the project, evaluation contract and supported use."""

import streamlit as st

from app.components.data import read_json


def render() -> None:
    st.markdown('<div class="bs-eyebrow">Project guide</div>', unsafe_allow_html=True)
    st.title("About BilingualSense-AI")
    st.markdown(
        "A university project that studies sentiment classification for short English and "
        "Roman Urdu messages. It compares a traditional text baseline with two neural models."
    )

    st.subheader("Sentiment labels")
    try:
        label_map = read_json("data/splits/label_map.json")["label2id"]
    except (OSError, ValueError) as exc:
        st.error(f"The label map could not be loaded: {exc}")
        return
    class_columns = st.columns(3)
    descriptions = {
        "Negative": "The message expresses an unfavorable sentiment.",
        "Neutral": "The message is neutral, factual, or has no clear polarity.",
        "Positive": "The message expresses a favorable sentiment.",
    }
    for column, (label, class_id) in zip(class_columns, sorted(label_map.items(), key=lambda item: item[1])):
        with column:
            with st.container(border=True):
                st.markdown(f"### {label}")
                st.caption(f"Label {class_id}")
                st.write(descriptions[label])

    st.subheader("Models")
    model_columns = st.columns(3)
    model_descriptions = [
        ("Baseline", "TF-IDF word features with Logistic Regression; a compact reference model."),
        ("ANN", "A feed-forward neural network trained on TF-IDF features."),
        ("BiLSTM", "A token-based bidirectional LSTM with masked max and mean pooling."),
    ]
    for column, (name, description) in zip(model_columns, model_descriptions):
        with column:
            with st.container(border=True):
                st.markdown(f"### {name}")
                st.write(description)

    st.subheader("Data and preprocessing")
    st.markdown(
        "The main corpus is the Hugging Face Roman Urdu sentiment corpus; the independent "
        "external test is the human-labeled Sharf Roman Urdu dataset. The data pipeline removes "
        "normalized-text overlap with the external set before creating the main train, validation "
        "and test splits. Shared normalization uses Unicode NFKC, lowercases text, replaces URLs "
        "and mentions with placeholders, reduces repeated-letter runs and collapses whitespace. "
        "It keeps negation, punctuation and emojis."
    )
    st.markdown(
        "Vectorizers and the BiLSTM vocabulary are fit on the training split only. Validation "
        "Macro-F1 selects configurations and neural-network epochs. The held-out test and "
        "external-test splits are evaluated after model selection."
    )

    st.subheader("Limitations")
    st.markdown(
        """- The supported text is English and Roman Urdu. Urdu-script input is unsupported and causes an inference warning.
- Labels in the main corpus are partly LLM-assisted; external labels are human-labeled.
- External-test performance is lower, reflecting a generalization gap and source/label differences.
- Probability outputs are uncalibrated model scores, not certainty.
- This is a sentiment classifier, not a crisis, risk or diagnostic system."""
    )

    st.subheader("Grounded next steps")
    st.markdown(
        "Project documentation identifies error analysis for sarcasm, negation, spelling variation "
        "and short messages, as well as exploring additional manually annotated Roman Urdu datasets. "
        "Those are future evaluation directions; no additional dataset or feature is claimed here."
    )
