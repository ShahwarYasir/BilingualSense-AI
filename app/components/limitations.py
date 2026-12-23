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

    # Sentiment labels section
    st.markdown("### Sentiment Labels")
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
    sentiment_colors = {
        "Negative": "#DA7B93",
        "Neutral": "#A9BDC0",
        "Positive": "#6FC3B0",
    }
    
    for column, (label, class_id) in zip(class_columns, sorted(label_map.items(), key=lambda item: item[1])):
        with column:
            color = sentiment_colors.get(label, "#A9BDC0")
            st.markdown(f'''
            <div class="bs-card">
                <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                    <span class="material-icons" style="color: {color}; font-size: 1.5rem;">label</span>
                    <h3 style="margin: 0; font-size: 1.25rem;">{label}</h3>
                </div>
                <div class="bs-label" style="margin-bottom: 0.5rem;">Label {class_id}</div>
                <p style="margin: 0; color: #A9BDC0; font-size: 0.9rem;">{descriptions[label]}</p>
            </div>
            ''', unsafe_allow_html=True)

    # Models section
    st.markdown("### Models")
    model_columns = st.columns(3)
    model_descriptions = [
        ("Baseline", "TF-IDF word features with Logistic Regression; a compact reference model.", "analytics"),
        ("ANN", "A feed-forward neural network trained on TF-IDF features.", "hub"),
        ("BiLSTM", "A token-based bidirectional LSTM with masked max and mean pooling.", "neurology"),
    ]
    
    for column, (name, description, icon) in zip(model_columns, model_descriptions):
        with column:
            st.markdown(f'''
            <div class="bs-card">
                <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                    <span class="material-icons" style="color: #376E6F; font-size: 1.5rem;">{icon}</span>
                    <h3 style="margin: 0; font-size: 1.25rem;">{name}</h3>
                </div>
                <p style="margin: 0; color: #A9BDC0; font-size: 0.9rem;">{description}</p>
            </div>
            ''', unsafe_allow_html=True)

    # Data and preprocessing section
    st.markdown("### Data and Preprocessing")
    with st.container():
        st.markdown('''
        <div class="bs-card">
            <p style="margin: 0 0 1rem 0; color: #F4EDEF;">
                The main corpus is the Hugging Face Roman Urdu sentiment corpus; the independent 
                external test is the human-labeled Sharf Roman Urdu dataset. The data pipeline removes 
                normalized-text overlap with the external set before creating the main train, validation 
                and test splits.
            </p>
            <p style="margin: 0 0 1rem 0; color: #A9BDC0;">
                Shared normalization uses Unicode NFKC, lowercases text, replaces URLs 
                and mentions with placeholders, reduces repeated-letter runs and collapses whitespace. 
                It keeps negation, punctuation and emojis.
            </p>
            <p style="margin: 0; color: #A9BDC0;">
                Vectorizers and the BiLSTM vocabulary are fit on the training split only. Validation 
                Macro-F1 selects configurations and neural-network epochs. The held-out test and 
                external-test splits are evaluated after model selection.
            </p>
        </div>
        ''', unsafe_allow_html=True)

    # Limitations section
    st.markdown("### Limitations")
    limitations = [
        ("translate", "Language Support", "The supported text is English and Roman Urdu. Urdu-script input is unsupported and causes an inference warning."),
        ("fact_check", "Label Quality", "Labels in the main corpus are partly LLM-assisted; external labels are human-labeled."),
        ("troubleshoot", "Generalization", "External-test performance is lower, reflecting a generalization gap and source/label differences."),
        ("percent", "Probability Scores", "Probability outputs are uncalibrated model scores, not certainty."),
        ("medical_services", "Use Case", "This is a sentiment classifier, not a crisis, risk or diagnostic system."),
    ]
    
    limit_cols = st.columns(2)
    for idx, (icon, title, text) in enumerate(limitations):
        with limit_cols[idx % 2]:
            st.markdown(f'''
            <div class="bs-card" style="margin-bottom: 1rem;">
                <div style="display: flex; align-items: start; gap: 0.75rem;">
                    <span class="material-icons" style="color: #DA7B93; font-size: 1.5rem;">{icon}</span>
                    <div>
                        <div style="font-weight: 600; color: #F4EDEF; margin-bottom: 0.25rem;">{title}</div>
                        <div style="color: #A9BDC0; font-size: 0.9rem;">{text}</div>
                    </div>
                </div>
            </div>
            ''', unsafe_allow_html=True)

    # Next steps section
    st.markdown("### Grounded Next Steps")
    with st.container():
        st.markdown('''
        <div class="bs-card">
            <p style="margin: 0; color: #A9BDC0;">
                Project documentation identifies error analysis for sarcasm, negation, spelling variation 
                and short messages, as well as exploring additional manually annotated Roman Urdu datasets. 
                Those are future evaluation directions; no additional dataset or feature is claimed here.
            </p>
        </div>
        ''', unsafe_allow_html=True)
