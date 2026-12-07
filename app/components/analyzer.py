"""Analyzer page: text box -> prediction card + probability bars."""
import streamlit as st

from app.components.loader import MODELS, ArtifactError, DevStubPredictor, available_models, dev_stub_enabled, load_predictor

EXAMPLES = {"(none)": "", "English": "I really enjoyed this, it was great.",
            "Roman Urdu": "yeh movie bohat achi thi", "Mixed": "service bohat bad thi, never again"}
COLORS = {"Negative": "#c0392b", "Neutral": "#7f8c8d", "Positive": "#27ae60"}


def _get_predictor(key):
    if key == "stub":
        return DevStubPredictor()
    return load_predictor(key)


def render():
    st.header("Message analyzer")
    st.caption("Sentiment of a short English or Roman Urdu message. Sentiment only: this is not a crisis or risk detector.")

    keys = available_models()
    stub = dev_stub_enabled()
    if stub:
        st.error("DEVELOPMENT STUB ACTIVE: predictions below are FAKE and not produced by any trained model.")
    if not keys and not stub:
        st.error("No trained model files were found, so the analyzer is unavailable. "
                 "See the README (Git LFS / Hugging Face download) to provide `artifacts/`.")
        return

    options = (["stub"] if stub else []) + keys
    key = st.sidebar.selectbox("Model", options, format_func=lambda k: "DEV STUB (fake)" if k == "stub" else MODELS[k][0])

    ex = st.selectbox("Example (optional)", list(EXAMPLES))
    text = st.text_area("Message", value=EXAMPLES[ex], height=120, max_chars=2000,
                        placeholder="Type or paste a message in English or Roman Urdu")
    if not st.button("Analyze", type="primary"):
        return

    try:
        predictor = _get_predictor(key)
        r = predictor.predict(text)
    except ValueError as e:                     # empty / whitespace-only input
        st.warning(str(e))
        return
    except ArtifactError as e:
        st.error(str(e))
        return
    except Exception:
        st.error("Something went wrong while analysing this message. Please try again with different text.")
        return

    for w in r["warnings"]:
        st.warning(w)
    c = COLORS[r["sentiment_label"]]
    st.markdown(f"<div style='padding:14px;border-left:6px solid {c};background:rgba(128,128,128,.12)'>"
                f"<span style='font-size:.85rem;opacity:.7'>Predicted sentiment</span><br>"
                f"<span style='font-size:1.8rem;font-weight:700;color:{c}'>{r['sentiment_label']}</span></div>",
                unsafe_allow_html=True)
    st.write("")
    for label, p in sorted(r["sentiment_scores"].items(), key=lambda kv: -kv[1]):
        st.progress(min(max(p, 0.0), 1.0), text=f"{label}: {p:.1%}")
    st.caption(f"Model: {r['model_name']} ({r['model_version']}). These scores are model outputs, not certainty: "
               "they come from an uncalibrated model and can be very high for wrong answers.")
