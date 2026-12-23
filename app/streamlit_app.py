"""BilingualSense AI — run ``streamlit run app/streamlit_app.py``."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

# Resolve asset paths from app directory
ASSETS = Path(__file__).parent / "assets"
app_icon_path = ASSETS / "app_icon.svg"

st.set_page_config(
    page_title="BilingualSense AI",
    page_icon=str(app_icon_path) if app_icon_path.exists() else "💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.components import analyzer, home, limitations, metrics_page  # noqa: E402
from app.theme import apply_theme, COLORS  # noqa: E402

apply_theme()

# ═══════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # Logo
    logo_path = ASSETS / "bilingualsense_logo.svg"
    if logo_path.exists():
        import base64
        logo_b64 = base64.b64encode(logo_path.read_bytes()).decode()
        st.markdown(
            f'<div class="bs-logo">'
            f'  <img src="data:image/svg+xml;base64,{logo_b64}" alt="BilingualSense AI">'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="bs-logo"><h2>BilingualSense AI</h2></div>', unsafe_allow_html=True)

    # Initialize session state
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    # Navigation with Material Icons
    NAV_ITEMS = [
        ("home", "Home"),
        ("analytics", "Sentiment Analyzer"),
        ("bar_chart", "Model Performance"),
        ("info", "About"),
    ]

    for icon, label in NAV_ITEMS:
        is_active = st.session_state["nav_page"] == label
        active_class = "active" if is_active else ""
        
        st.markdown(
            f'<div class="bs-nav-btn {active_class}">'
            f'  <span class="material-icons">{icon}</span>'
            f'  <span>{label}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        
        if st.button(label, key=f"nav_{label}", type="primary" if is_active else "secondary", use_container_width=True):
            st.session_state["nav_page"] = label
            st.rerun()

    # Footer with sentiment classes
    st.markdown(
        f"""
        <div class="bs-footer">
          <div style="font-size: 0.7rem; color: var(--muted); text-transform: uppercase; 
                      letter-spacing: 0.08em; font-weight: 600; margin-bottom: 0.5rem;">
            Sentiment Classes
          </div>
          <div class="bs-sentiment-row">
            <div class="bs-sentiment-tag negative">
              <span class="bs-sentiment-dot" style="background: {COLORS['negative']};"></span>
              Negative
            </div>
            <div class="bs-sentiment-tag neutral">
              <span class="bs-sentiment-dot" style="background: {COLORS['neutral']};"></span>
              Neutral
            </div>
            <div class="bs-sentiment-tag positive">
              <span class="bs-sentiment-dot" style="background: {COLORS['positive']};"></span>
              Positive
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════════════
# Page routing
# ═══════════════════════════════════════════════════════════════════════════

PAGES = {
    "Home": home.render,
    "Sentiment Analyzer": analyzer.render,
    "Model Performance": metrics_page.render,
    "About": limitations.render,
}

PAGES[st.session_state["nav_page"]]()
