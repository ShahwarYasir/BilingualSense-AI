"""Sentiment Analyzer page with explicit model selection and probability display."""

import altair as alt
import pandas as pd
import streamlit as st

from app.components.loader import (
    MODELS,
    ArtifactError,
    available_models,
    dev_stub_enabled,
    load_predictor,
)
from src.models.predictors import LABELS


LABEL_COLORS = {
    "Negative": "#F27B8A",
    "Neutral": "#62D8E8",
    "Positive": "#57D6A4",
}
EXAMPLES = [
    ("English", "I loved the story; it was thoughtful and uplifting."),
    ("Roman Urdu positive", "yeh movie bohat achi thi, mujhe bohat pasand ayi"),
    ("Roman Urdu negative", "yeh film bohat buri thi, bilkul pasand nahi ayi"),
    ("Mixed", "service bohat bad thi, lekin staff ne issue resolve kar diya"),
]


def _use_example(text: str) -> None:
    st.session_state["analyzer_message"] = text
    st.session_state.pop("analyzer_result", None)


def _probability_chart(scores: dict, predicted_label: str) -> alt.Chart:
    frame = pd.DataFrame(
        [{"label": label, "probability": float(scores[label])} for label in LABELS]
    )
    color = alt.condition(
        alt.datum.label == predicted_label,
        alt.value(LABEL_COLORS[predicted_label]),
        alt.value("#35415D"),
    )
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=6, height=24).encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", title=None, gridColor="#29344A")),
        y=alt.Y("label:N", sort=list(LABELS), axis=alt.Axis(title=None, labelColor="#DDE6F8")),
        color=color,
        tooltip=[alt.Tooltip("label:N", title="Class"),
                 alt.Tooltip("probability:Q", format=".1%", title="Probability")],
    )
    labels = alt.Chart(frame).mark_text(align="left", dx=7, color="#EAF0FF").encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("label:N", sort=list(LABELS)),
        text=alt.Text("probability:Q", format=".1%"),
    )
    return (bars + labels).properties(height=150)


def render() -> None:
    st.markdown('<div class="bs-eyebrow">Live inference</div>', unsafe_allow_html=True)
    st.title("Sentiment Analyzer")
    st.markdown("Choose a saved model, enter a message, and inspect its class probabilities.")

    if dev_stub_enabled():
        st.error("DEVELOPMENT STUB ACTIVE: predictions are fake and are not produced by a trained model.")

    available = set(available_models())
    model_keys = [key for key in ("baseline", "ann", "bilstm") if key in available]
    if dev_stub_enabled():
        model_keys.insert(0, "stub")
    if not model_keys:
        st.error("No trained model artifacts are available. Check the artifacts folder and Git LFS pull.")
        return

    def model_name(key: str) -> str:
        return "DEVELOPMENT STUB (fake)" if key == "stub" else MODELS[key][0]

    default_key = "bilstm" if "bilstm" in model_keys else model_keys[0]
    selected_model = st.selectbox(
        "Model",
        model_keys,
        index=model_keys.index(default_key),
        format_func=model_name,
        key="analyzer_model",
    )

    st.markdown("#### Try an example")
    example_columns = st.columns(2)
    for index, (label, sentence) in enumerate(EXAMPLES):
        with example_columns[index % 2]:
            with st.container(border=True):
                st.caption(label)
                st.write(sentence)
                st.button(
                    "Use this example",
                    key=f"example_{index}",
                    on_click=_use_example,
                    args=(sentence,),
                )

    if "analyzer_message" not in st.session_state:
        st.session_state["analyzer_message"] = ""
    message = st.text_area(
        "Message",
        key="analyzer_message",
        height=170,
        max_chars=2000,
        placeholder="Write a short message in English or Roman Urdu...",
    )
    analyze = st.button("Analyze sentiment", type="primary")

    if analyze:
        st.session_state.pop("analyzer_result", None)
        try:
            if selected_model == "stub":
                from app.components.loader import DevStubPredictor
                predictor = DevStubPredictor()
            else:
                predictor = load_predictor(selected_model)
            result = predictor.predict(message)
            st.session_state["analyzer_result"] = {
                "input": message,
                "model": selected_model,
                "result": result,
            }
        except ValueError as exc:
            st.warning(str(exc))
        except ArtifactError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

    saved = st.session_state.get("analyzer_result")
    if not saved or saved["input"] != message or saved["model"] != selected_model:
        return

    result = saved["result"]
    for warning in result.get("warnings", []):
        st.warning(warning)

    predicted = result["sentiment_label"]
    confidence = float(result["sentiment_scores"][predicted])
    st.write("")
    with st.container(border=True):
        left, right = st.columns([0.9, 1.1], vertical_alignment="center")
        with left:
            st.caption("PREDICTED SENTIMENT")
            st.markdown(
                f'<div class="bs-result-label" style="color:{LABEL_COLORS[predicted]}">{predicted}</div>',
                unsafe_allow_html=True,
            )
            st.write("")
            st.metric("Model confidence", f"{confidence:.1%}")
            st.caption(f"{result['model_name']} ? version {result['model_version']}")
        with right:
            st.markdown("#### Class probabilities")
            st.altair_chart(_probability_chart(result["sentiment_scores"], predicted), width="stretch")
        st.caption("Probabilities are uncalibrated model scores, not certainty.")
