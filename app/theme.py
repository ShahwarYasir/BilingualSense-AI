"""Shared visual theme for the BilingualSense Streamlit application."""

import streamlit as st


THEME_CSS = """
<style>
:root {
  --bs-bg: #0a1020;
  --bs-surface: rgba(18, 27, 48, 0.88);
  --bs-border: rgba(150, 170, 210, 0.16);
  --bs-text: #edf2ff;
  --bs-muted: #a7b3cc;
  --bs-violet: #9a8cff;
  --bs-cyan: #62d8e8;
}
[data-testid="stAppViewContainer"] {
  background: radial-gradient(ellipse at 80% -10%, rgba(92, 82, 183, .2), transparent 42%),
              radial-gradient(ellipse at 5% 20%, rgba(37, 124, 151, .10), transparent 36%),
              var(--bs-bg);
  color: var(--bs-text);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #10182b 0%, #0d1425 100%);
  border-right: 1px solid var(--bs-border);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--bs-muted); }
.block-container { max-width: 1440px; padding-top: 2.2rem; padding-bottom: 3rem; }
h1, h2, h3 { letter-spacing: -0.025em; color: var(--bs-text); }
[data-testid="stMetric"] {
  background: var(--bs-surface);
  border: 1px solid var(--bs-border);
  border-radius: 16px;
  padding: 16px 18px;
}
[data-testid="stMetricLabel"] { color: var(--bs-muted); }
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--bs-surface);
  border-color: var(--bs-border) !important;
  border-radius: 18px;
}
.stButton > button {
  border-radius: 12px;
  border: 1px solid var(--bs-border);
  transition: border-color .15s ease, background .15s ease;
}
.stButton > button:hover { border-color: var(--bs-violet); color: var(--bs-text); }
[data-testid="stTextArea"] textarea, [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  border-radius: 12px;
  border-color: var(--bs-border);
}
.bs-eyebrow { color: var(--bs-cyan); text-transform: uppercase; letter-spacing: .14em; font-size: .78rem; font-weight: 700; }
.bs-subtle { color: var(--bs-muted); }
.bs-hero {
  padding: clamp(24px, 5vw, 54px);
  border: 1px solid var(--bs-border);
  border-radius: 24px;
  background: linear-gradient(130deg, rgba(37, 48, 82, .82), rgba(17, 27, 48, .76));
  box-shadow: 0 24px 70px rgba(0, 0, 0, .18);
}
.bs-hero h1 { margin: .35rem 0 .65rem 0; font-size: clamp(2.1rem, 5vw, 3.6rem); }
.bs-result-label { font-size: clamp(2rem, 4vw, 3rem); font-weight: 750; line-height: 1.05; }
@media (max-width: 700px) {
  .block-container { padding: 1.2rem 1rem 2rem; }
  [data-testid="stMetric"] { padding: 12px; }
}
</style>
"""


def apply_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)
