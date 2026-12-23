"""BilingualSense AI dashboard; run ``streamlit run app/streamlit_app.py``."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="BilingualSense-AI", page_icon="\U0001F4AC", layout="wide")

from app.components import analyzer, home, limitations, metrics_page  # noqa: E402
from app.theme import apply_theme  # noqa: E402

apply_theme()

PAGES = {
    "Home": home.render,
    "Sentiment Analyzer": analyzer.render,
    "Model Performance": metrics_page.render,
    "About": limitations.render,
}

st.sidebar.markdown("## BilingualSense-AI")
st.sidebar.caption("Roman Urdu sentiment analysis")
st.sidebar.divider()
page = st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Negative ? Neutral ? Positive")
PAGES[page]()
