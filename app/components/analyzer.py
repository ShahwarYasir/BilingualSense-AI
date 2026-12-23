"""Sentiment Analyzer page with model selection and live inference."""

import streamlit as st

from app.components.loader import (
    MODELS,
    ArtifactError,
    available_models,
    dev_stub_enabled,
    load_predictor,
)
from app.theme import COLORS, SENTIMENT_COLORS
from src.models.predictors import LABELS


def render() -> None:
    """Render sentiment analyzer page."""
    
    st.markdown("### Sentiment Analyzer")
    st.caption("Real-time sentiment classification for Roman Urdu and English text")
    
    if dev_stub_enabled():
        st.error("⚠️  DEVELOPMENT STUB ACTIVE — predictions are fake, not from trained models.")
    
    # ── Model selector ─────────────────────────────────────────────────────
    available = set(available_models())
    model_keys = [k for k in ("baseline", "ann", "bilstm") if k in available]
    if dev_stub_enabled():
        model_keys.insert(0, "stub")
    
    if not model_keys:
        st.error("No trained model artifacts are available. Check the `artifacts/` folder or run `git lfs pull`.")
        return
    
    def model_label(key: str) -> str:
        if key == "stub":
            return "DEVELOPMENT STUB (fake)"
        return MODELS[key][0]
    
    default_key = "bilstm" if "bilstm" in model_keys else model_keys[0]
    
    # Layout: left = input, right = result
    left_col, right_col = st.columns([1, 1], gap="large")
    
    with left_col:
        st.markdown("#### Model Selection")
        selected_model = st.selectbox(
            "Choose a model",
            model_keys,
            index=model_keys.index(default_key),
            format_func=model_label,
            key="analyzer_model",
        )
        
        st.markdown("#### Input Text")
        if "analyzer_message" not in st.session_state:
            st.session_state["analyzer_message"] = ""
        
        message = st.text_area(
            "Enter Roman Urdu or English text",
            key="analyzer_message",
            height=200,
            max_chars=2000,
            placeholder="Example: yeh movie bohat achi thi, mujhe bohot pasand ayi",
            label_visibility="collapsed",
        )
        
        analyze = st.button(
            "Analyze Sentiment",
            type="primary",
            use_container_width=True,
            disabled=(not message.strip()),
        )
        
        if not message.strip():
            st.caption("⚠️  Enter text above to enable analysis")
    
    with right_col:
        st.markdown("#### Prediction Result")
        
        # ── Run prediction ─────────────────────────────────────────────────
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
                st.error(f"Prediction failed: {exc}")
        
        # ── Display result ─────────────────────────────────────────────────
        saved = st.session_state.get("analyzer_result")
        
        if not saved or saved["input"] != message or saved["model"] != selected_model:
            st.markdown(
                '<div class="bs-result">'
                '  <div style="color: var(--muted); text-align: center; padding: 3rem 1rem;">'
                '    <div style="font-size: 3rem; margin-bottom: 1rem;">🤖</div>'
                '    <div style="font-size: 1rem;">Enter text and click Analyze to see results</div>'
                '  </div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            result = saved["result"]
            
            # Show warnings
            for warning in result.get("warnings", []):
                st.warning(warning)
            
            predicted = result["sentiment_label"]
            confidence = float(result["sentiment_scores"][predicted])
            color = SENTIMENT_COLORS[predicted]
            
            # Result card
            st.markdown(
                f'<div class="bs-result">'
                f'  <div style="margin-bottom: 1rem;">'
                f'    <div style="color: var(--muted); font-size: 0.75rem; text-transform: uppercase; '
                f'         letter-spacing: 0.08em; font-weight: 600; margin-bottom: 0.5rem;">Predicted Sentiment</div>'
                f'    <div class="bs-result-label {predicted}">{predicted}</div>'
                f'    <div style="display: flex; align-items: center; gap: 0.5rem; margin-top: 0.5rem;">'
                f'      <span style="width: 8px; height: 8px; border-radius: 50%; background: {color};"></span>'
                f'      <span class="mono" style="color: var(--muted); font-size: 0.9rem;">'
                f'        Confidence: {confidence:.1%}</span>'
                f'    </div>'
                f'  </div>',
                unsafe_allow_html=True,
            )
            
            # Probability bars
            st.markdown(
                '<div style="margin-top: 1.5rem;">'
                '  <div style="color: var(--muted); font-size: 0.75rem; text-transform: uppercase; '
                '       letter-spacing: 0.08em; font-weight: 600; margin-bottom: 1rem;">Class Probabilities</div>',
                unsafe_allow_html=True,
            )
            
            for label in LABELS:
                prob = float(result["sentiment_scores"][label])
                label_color = SENTIMENT_COLORS[label]
                is_predicted = label == predicted
                
                st.markdown(
                    f'<div class="bs-prob-bar">'
                    f'  <div class="bs-prob-label">'
                    f'    <span class="bs-prob-label-name" style="font-weight: {"700" if is_predicted else "600"};">{label}</span>'
                    f'    <span class="bs-prob-label-value">{prob:.1%}</span>'
                    f'  </div>'
                    f'  <div class="bs-prob-track">'
                    f'    <div class="bs-prob-fill {label.lower()}" style="width: {prob*100}%;"></div>'
                    f'  </div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            
            st.markdown('</div></div>', unsafe_allow_html=True)
            
            # Model info and disclaimer
            st.markdown(
                f'<div style="margin-top: 1rem; padding: 0.75rem 1rem; background: rgba(55,110,111,0.15); '
                f'border: 1px solid rgba(55,110,111,0.3); border-radius: 12px; font-size: 0.8rem;">'
                f'  <div style="color: var(--muted);">'
                f'    <strong>Model:</strong> {result["model_name"]} · '
                f'    <strong>Version:</strong> {result["model_version"]}'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            
            st.caption("ℹ️  Probabilities are uncalibrated model scores, not certainty estimates.")
