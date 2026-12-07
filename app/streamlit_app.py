"""BilingualSense AI: Streamlit app.   streamlit run app/streamlit_app.py   (from the repo root)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))          # so `src` and `app` import on Streamlit Cloud too

import streamlit as st  # noqa: E402

st.set_page_config(page_title="BilingualSense AI", page_icon="🗣️", layout="centered")

from app.components import analyzer, limitations, metrics_page  # noqa: E402

PAGES = {"Analyzer": analyzer.render, "Model performance": metrics_page.render,
         "About & limitations": limitations.render}

st.sidebar.title("BilingualSense AI")
st.sidebar.caption("English / Roman Urdu sentiment classifier")
page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
PAGES[page]()
