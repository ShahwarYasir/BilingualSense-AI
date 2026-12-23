"""Design system for BilingualSense AI - Polished dashboard theme."""

import streamlit as st

# ═══════════════════════════════════════════════════════════════════════════
# Design tokens
# ═══════════════════════════════════════════════════════════════════════════

COLORS = {
    "bg":           "#142427",
    "sidebar":      "#1C3334",
    "card":         "#2F4454",
    "wine":         "#2E151B",
    "pink":         "#DA7B93",
    "teal":         "#376E6F",
    "text":         "#F4EDEF",
    "muted":        "#A9BDC0",
    "border":       "rgba(169, 189, 192, 0.15)",
    "shadow":       "0 2px 8px rgba(0, 0, 0, 0.2)",
    "negative":     "#DA7B93",
    "neutral":      "#A9BDC0",
    "positive":     "#6FC3B0",
}

SENTIMENT_COLORS = {
    "Negative": COLORS["negative"],
    "Neutral":  COLORS["neutral"],
    "Positive": COLORS["positive"],
}

MODEL_COLORS = {
    "TF-IDF + LogReg":    COLORS["teal"],
    "TF-IDF + ANN (MLP)": COLORS["pink"],
    "BiLSTM":             COLORS["positive"],
}

# Plotly chart theme
PLOTLY_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor":  "rgba(0,0,0,0)",
    "font": {
        "family": "'Space Grotesk', sans-serif",
        "color": COLORS["text"],
        "size": 12,
    },
    "xaxis": {
        "gridcolor": "rgba(169,189,192,0.1)",
        "linecolor": "rgba(169,189,192,0.15)",
        "tickfont":  {"color": COLORS["muted"], "size": 11},
        "zerolinecolor": "rgba(169,189,192,0.15)",
    },
    "yaxis": {
        "gridcolor": "rgba(169,189,192,0.1)",
        "linecolor": "rgba(169,189,192,0.15)",
        "tickfont":  {"color": COLORS["muted"], "size": 11},
        "zerolinecolor": "rgba(169,189,192,0.15)",
    },
    "legend": {
        "bgcolor": "rgba(0,0,0,0)",
        "font": {"color": COLORS["muted"], "size": 11},
        "bordercolor": "rgba(0,0,0,0)",
    },
    "margin": {"l": 50, "r": 50, "t": 50, "b": 50},
    "hoverlabel": {
        "bgcolor": COLORS["card"],
        "bordercolor": COLORS["border"],
        "font": {"color": COLORS["text"], "family": "'Space Grotesk', sans-serif"},
    },
}

# ═══════════════════════════════════════════════════════════════════════════
# CSS Theme
# ═══════════════════════════════════════════════════════════════════════════

THEME_CSS = """
<style>
/* ── Fonts ───────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
@import url('https://fonts.googleapis.com/icon?family=Material+Icons');

/* ── Root variables ──────────────────────────────────────────────────── */
:root {
  --bg:           #142427;
  --sidebar:      #1C3334;
  --card:         #2F4454;
  --wine:         #2E151B;
  --pink:         #DA7B93;
  --teal:         #376E6F;
  --text:         #F4EDEF;
  --muted:        #A9BDC0;
  --border:       rgba(169, 189, 192, 0.15);
  --shadow:       0 2px 8px rgba(0, 0, 0, 0.2);
  --negative:     #DA7B93;
  --neutral:      #A9BDC0;
  --positive:     #6FC3B0;
  --radius:       16px;
}

/* ── App shell ───────────────────────────────────────────────────────── */
[data-testid="stAppViewContainer"] {
  background-color: var(--bg);
  background-image: radial-gradient(circle at 1px 1px, rgba(169, 189, 192, 0.08) 1px, transparent 0);
  background-size: 24px 24px;
  color: var(--text);
  font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stHeader"] {
  background: transparent !important;
}

/* Hide default menu and footer */
#MainMenu, footer, header {
  visibility: hidden;
}

/* Keep sidebar toggle visible */
[data-testid="collapsedControl"] {
  visibility: visible !important;
  background: var(--pink) !important;
  color: var(--wine) !important;
  border-radius: 8px;
}

/* ── Block container ─────────────────────────────────────────────────── */
.block-container {
  max-width: 1320px !important;
  padding: 2rem 2rem 3rem !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--sidebar) !important;
  border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebarContent"] {
  padding: 1.5rem 1rem !important;
}

/* ── Typography ──────────────────────────────────────────────────────── */
h1, h2, h3, h4, h5, h6 {
  color: var(--text) !important;
  font-family: 'Space Grotesk', sans-serif !important;
  font-weight: 700 !important;
  letter-spacing: -0.02em !important;
}

h1 { font-size: 2rem !important; }
h2 { font-size: 1.5rem !important; }
h3 { font-size: 1.25rem !important; }

p, li, label, div {
  color: var(--text);
  font-family: 'Space Grotesk', sans-serif;
  line-height: 1.6;
}

/* Numbers in JetBrains Mono */
.mono {
  font-family: 'JetBrains Mono', monospace !important;
}

[data-testid="stMetricValue"] {
  font-family: 'JetBrains Mono', monospace !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stButton > button {
  font-family: 'Space Grotesk', sans-serif !important;
  font-weight: 600 !important;
  border-radius: var(--radius) !important;
  border: none !important;
  transition: all 0.2s ease !important;
}

.stButton > button[kind="primary"] {
  background: var(--pink) !important;
  color: var(--wine) !important;
  box-shadow: var(--shadow) !important;
}

.stButton > button[kind="primary"]:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(218, 123, 147, 0.3) !important;
}

.stButton > button[kind="primary"]:focus {
  outline: 3px solid rgba(218, 123, 147, 0.4) !important;
  outline-offset: 2px !important;
}

.stButton > button[kind="secondary"] {
  background: var(--teal) !important;
  color: var(--text) !important;
  box-shadow: var(--shadow) !important;
}

.stButton > button[kind="secondary"]:hover {
  transform: translateY(-1px);
}

.stButton > button[kind="secondary"]:focus {
  outline: 3px solid rgba(55, 110, 111, 0.4) !important;
  outline-offset: 2px !important;
}

/* ── Cards ───────────────────────────────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  box-shadow: var(--shadow) !important;
}

/* ── Metrics ─────────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  padding: 1.25rem !important;
  box-shadow: var(--shadow) !important;
}

[data-testid="stMetricLabel"] {
  color: var(--muted) !important;
  font-size: 0.75rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
  color: var(--text) !important;
  font-size: 1.75rem !important;
  font-weight: 700 !important;
}

[data-testid="stMetricDelta"] {
  font-size: 0.8rem !important;
}

/* ── Inputs ──────────────────────────────────────────────────────────── */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  color: var(--text) !important;
  font-family: 'Space Grotesk', sans-serif !important;
}

[data-testid="stTextArea"] textarea:focus,
[data-testid="stTextInput"] input:focus {
  border-color: var(--pink) !important;
  outline: 3px solid rgba(218, 123, 147, 0.2) !important;
  outline-offset: 0 !important;
}

[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  color: var(--text) !important;
}

/* Radio buttons */
[data-testid="stRadio"] [role="radiogroup"] label {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 0.5rem 1rem !important;
  margin-right: 0.5rem !important;
  transition: all 0.2s ease !important;
}

[data-testid="stRadio"] [role="radiogroup"] label:hover {
  border-color: var(--pink) !important;
}

[data-testid="stRadio"] [role="radiogroup"] label[data-checked="true"] {
  background: var(--pink) !important;
  color: var(--wine) !important;
  border-color: var(--pink) !important;
}

/* ── Tabs ────────────────────────────────────────────────────────────── */
[data-baseweb="tab-list"] {
  background: var(--card) !important;
  border-radius: 12px !important;
  padding: 4px !important;
}

[data-baseweb="tab"] {
  background: transparent !important;
  color: var(--muted) !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
}

[data-baseweb="tab"]:hover {
  background: rgba(169, 189, 192, 0.1) !important;
}

[aria-selected="true"][data-baseweb="tab"] {
  background: var(--pink) !important;
  color: var(--wine) !important;
}

/* ── Expander ────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
}

/* ── Alerts ──────────────────────────────────────────────────────────── */
[data-testid="stAlert"] {
  background: var(--card) !important;
  border-left: 4px solid var(--pink) !important;
  border-radius: var(--radius) !important;
  color: var(--text) !important;
}

[data-testid="stAlert"][data-baseweb="notification"][kind="info"] {
  border-left-color: var(--teal) !important;
}

/* ── Images ──────────────────────────────────────────────────────────── */
[data-testid="stImage"] img {
  border-radius: var(--radius) !important;
}

/* ── Dataframe ───────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
  border-radius: var(--radius) !important;
}

/* ── Divider ─────────────────────────────────────────────────────────── */
hr {
  border-color: var(--border) !important;
  margin: 1.5rem 0 !important;
}

/* ── Caption ─────────────────────────────────────────────────────────── */
[data-testid="stCaptionContainer"], .stCaption {
  color: var(--muted) !important;
  font-size: 0.8rem !important;
}

/* ═══════════════════════════════════════════════════════════════════════
   Custom components
   ═══════════════════════════════════════════════════════════════════════ */

/* Logo */
.bs-logo {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 0 0 1.5rem 0;
  margin-bottom: 1.5rem;
  border-bottom: 1px solid var(--border);
}

.bs-logo img {
  max-width: 180px;
  height: auto;
}

/* Navigation */
.bs-nav-btn {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.75rem 1rem;
  margin-bottom: 0.5rem;
  background: transparent;
  border: 1px solid transparent;
  border-radius: 12px;
  color: var(--muted);
  font-size: 0.95rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s ease;
  text-decoration: none;
}

.bs-nav-btn:hover {
  background: rgba(169, 189, 192, 0.08);
  border-color: var(--border);
}

.bs-nav-btn.active {
  background: var(--pink);
  color: var(--wine);
  border-color: var(--pink);
  font-weight: 600;
}

.bs-nav-btn .material-icons {
  font-size: 20px;
}

/* Footer sentiment labels */
.bs-footer {
  margin-top: auto;
  padding-top: 1.5rem;
  border-top: 1px solid var(--border);
}

.bs-sentiment-row {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  margin-top: 0.75rem;
}

.bs-sentiment-tag {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 0.4rem 0.75rem;
  border-radius: 8px;
}

.bs-sentiment-tag.negative {
  background: rgba(218, 123, 147, 0.15);
  color: var(--negative);
  border: 1px solid rgba(218, 123, 147, 0.3);
}

.bs-sentiment-tag.neutral {
  background: rgba(169, 189, 192, 0.15);
  color: var(--neutral);
  border: 1px solid rgba(169, 189, 192, 0.3);
}

.bs-sentiment-tag.positive {
  background: rgba(111, 195, 176, 0.15);
  color: var(--positive);
  border: 1px solid rgba(111, 195, 176, 0.3);
}

.bs-sentiment-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
}

/* Cover image */
.bs-cover {
  margin-bottom: 2rem;
  border-radius: var(--radius);
  overflow: hidden;
  box-shadow: var(--shadow);
}

/* Workflow */
.bs-workflow {
  display: flex;
  align-items: center;
  gap: 1rem;
  margin: 2rem 0;
  padding: 1.5rem;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
}

.bs-workflow-step {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  flex: 1;
}

.bs-workflow-icon {
  width: 48px;
  height: 48px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--pink);
  color: var(--wine);
  border-radius: 12px;
  font-size: 24px;
  font-weight: 700;
  flex-shrink: 0;
  font-family: 'JetBrains Mono', monospace;
}

.bs-workflow-arrow {
  color: var(--muted);
  font-size: 1.5rem;
}

.bs-workflow-label {
  font-size: 0.95rem;
  font-weight: 600;
  color: var(--text);
}

/* Result card */
.bs-result {
  background: var(--card);
  border: 2px solid var(--border);
  border-radius: var(--radius);
  padding: 2rem;
  box-shadow: var(--shadow);
}

.bs-result-label {
  font-size: 2rem;
  font-weight: 700;
  margin-bottom: 1rem;
  font-family: 'Space Grotesk', sans-serif;
}

.bs-result-label.Negative { color: var(--negative); }
.bs-result-label.Neutral  { color: var(--neutral); }
.bs-result-label.Positive { color: var(--positive); }

/* Probability bar */
.bs-prob-bar {
  margin-bottom: 0.75rem;
}

.bs-prob-label {
  display: flex;
  justify-content: space-between;
  margin-bottom: 0.3rem;
  font-size: 0.85rem;
}

.bs-prob-label-name {
  font-weight: 600;
  color: var(--text);
}

.bs-prob-label-value {
  font-family: 'JetBrains Mono', monospace;
  color: var(--muted);
}

.bs-prob-track {
  height: 24px;
  background: rgba(169, 189, 192, 0.1);
  border-radius: 12px;
  overflow: hidden;
}

.bs-prob-fill {
  height: 100%;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: flex-end;
  padding-right: 0.5rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  font-weight: 600;
}

.bs-prob-fill.negative { background: var(--negative); color: var(--wine); }
.bs-prob-fill.neutral  { background: var(--neutral);  color: var(--wine); }
.bs-prob-fill.positive { background: var(--positive); color: var(--wine); }

/* ── Responsive ──────────────────────────────────────────────────────── */
@media (max-width: 768px) {
  .block-container {
    padding: 1rem !important;
  }
  
  .bs-workflow {
    flex-direction: column;
  }
  
  .bs-workflow-arrow {
    transform: rotate(90deg);
  }
  
  h1 { font-size: 1.5rem !important; }
  h2 { font-size: 1.25rem !important; }
}
</style>
"""


def apply_theme() -> None:
    """Inject global CSS theme."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)
