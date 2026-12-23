"""Home page with cover, stats, sentiment cards, model cards and workflow."""

from pathlib import Path

import streamlit as st

from app.components.data import read_csv, read_json
from app.theme import COLORS, SENTIMENT_COLORS

# Asset paths resolved from file location
ASSETS = Path(__file__).parents[1] / "assets"


def render() -> None:
    """Render home page."""
    
    # ── Cover image ────────────────────────────────────────────────────────
    cover_path = ASSETS / "bilingualsense_cover.png"
    if cover_path.exists():
        st.markdown('<div class="bs-cover">', unsafe_allow_html=True)
        st.image(str(cover_path), width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # ── CTA button ─────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🔍  Try the Analyzer", type="primary", use_container_width=True, key="cta_analyzer"):
            st.session_state["nav_page"] = "Sentiment Analyzer"
            st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ── Load data ──────────────────────────────────────────────────────────
    try:
        summary = read_json("data/splits/split_summary.json")
        label_map = read_json("data/splits/label_map.json")["label2id"]
        comparison = read_csv("reports/model_comparison.csv")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Project data could not be loaded: {exc}")
        return

    splits = summary["splits"]
    
    # ── Dataset split stats ────────────────────────────────────────────────
    st.markdown("### Dataset Splits")
    
    split_cols = st.columns(4)
    split_data = [
        ("Training", "train"),
        ("Validation", "val"),
        ("Test", "test"),
        ("External", "external_test"),
    ]
    
    for col, (label, key) in zip(split_cols, split_data):
        with col:
            count = splits[key]["rows"]
            st.metric(label, f"{count:,}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ── Sentiment classes ──────────────────────────────────────────────────
    st.markdown("### Sentiment Classes")
    
    class_cols = st.columns(3)
    class_descriptions = {
        "Negative": "Unfavorable or critical sentiment",
        "Neutral": "Factual, balanced, or no clear polarity",
        "Positive": "Favorable or approving sentiment",
    }
    
    for col, (label, class_id) in zip(class_cols, sorted(label_map.items(), key=lambda x: x[1])):
        desc = class_descriptions[label]
        color = SENTIMENT_COLORS[label]
        
        # Count from training split
        train_count = splits["train"]["classes"].get(label, 0)
        train_total = splits["train"]["rows"]
        pct = (train_count / train_total * 100) if train_total > 0 else 0
        
        with col:
            with st.container(border=True):
                st.markdown(
                    f'<div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.75rem;">'
                    f'  <span style="width: 10px; height: 10px; border-radius: 50%; background: {color};"></span>'
                    f'  <span style="color: {color}; font-size: 1.1rem; font-weight: 700;">{label}</span>'
                    f'  <span class="mono" style="color: var(--muted); font-size: 0.75rem; margin-left: auto;">Class {class_id}</span>'
                    f'</div>'
                    f'<div style="color: var(--muted); font-size: 0.85rem; margin-bottom: 0.75rem;">{desc}</div>'
                    f'<div class="mono" style="color: var(--text); font-size: 1.3rem; font-weight: 700;">{train_count:,}</div>'
                    f'<div style="color: var(--muted); font-size: 0.75rem;">{pct:.1f}% of training</div>',
                    unsafe_allow_html=True,
                )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ── Model comparison ───────────────────────────────────────────────────
    st.markdown("### Model Comparison")
    
    model_cols = st.columns(3)
    models = [
        ("TF-IDF + LogReg", "baseline", "Baseline"),
        ("TF-IDF + ANN (MLP)", "ann", "ANN"),
        ("BiLSTM", "bilstm", "BiLSTM"),
    ]
    
    for col, (model_name, key, short_name) in zip(model_cols, models):
        with col:
            # Get validation and test metrics
            val_row = comparison[
                (comparison["model"] == model_name) & (comparison["split"] == "val")
            ]
            test_row = comparison[
                (comparison["model"] == model_name) & (comparison["split"] == "test")
            ]
            
            if not val_row.empty and not test_row.empty:
                val_f1 = float(val_row.iloc[0]["macro_f1"])
                test_f1 = float(test_row.iloc[0]["macro_f1"])
                
                with st.container(border=True):
                    st.markdown(f"**{short_name}**")
                    st.markdown(f'<div style="font-size:0.75rem;color:var(--muted);margin-bottom:0.75rem;">{model_name}</div>', unsafe_allow_html=True)
                    
                    col_a, col_b = st.columns(2)
                    col_a.metric("Val Macro-F1", f"{val_f1:.4f}")
                    col_b.metric("Test Macro-F1", f"{test_f1:.4f}")
            else:
                st.info(f"Metrics for {short_name} not available")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ── Workflow ───────────────────────────────────────────────────────────
    st.markdown("### Workflow")
    
    st.markdown(
        """
        <div class="bs-workflow">
          <div class="bs-workflow-step">
            <div class="bs-workflow-icon">1</div>
            <div class="bs-workflow-label">Clean text</div>
          </div>
          <div class="bs-workflow-arrow">→</div>
          <div class="bs-workflow-step">
            <div class="bs-workflow-icon">2</div>
            <div class="bs-workflow-label">Run model</div>
          </div>
          <div class="bs-workflow-arrow">→</div>
          <div class="bs-workflow-step">
            <div class="bs-workflow-icon">3</div>
            <div class="bs-workflow-label">Read sentiment</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    st.caption("Preprocessing normalizes text, removes duplicates, and prevents leakage between splits.")
