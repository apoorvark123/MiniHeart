"""HeartSoundAI — Modern Streamlit entrypoint with multipage sidebar navigation."""

from __future__ import annotations

import streamlit as st

from ui.config import ICON_PATH, LOGO_DARK, LOGO_LIGHT
from ui.styles import inject_global_styles

st.set_page_config(
    page_title="HeartSoundAI — Intelligent Heart Sound Analysis",
    page_icon=ICON_PATH,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply subtle glassmorphism, rounded cards, hover transitions, and responsive CSS
inject_global_styles()

# Adaptive sidebar logo based on current light/dark theme
active_logo = LOGO_DARK if (st.context.theme.type or "light") == "dark" else LOGO_LIGHT
st.logo(active_logo, icon_image=ICON_PATH, size="large")

pages = [
    st.Page(
        "app_pages/dashboard.py",
        title="Dashboard",
        icon=":material/dashboard:",
        default=True,
        url_path="dashboard",
        help="Overview of HeartSoundAI metrics, system readiness, and dataset balance.",
    ),
    st.Page(
        "app_pages/analyze.py",
        title="Analyze Heart Sound",
        icon=":material/graphic_eq:",
        url_path="analyze",
        help="Upload a WAV recording, inspect waveform and spectrogram plots, and run the CNN model.",
    ),
    st.Page(
        "app_pages/performance.py",
        title="Model Performance",
        icon=":material/monitoring:",
        url_path="performance",
        help="View actual V2 test metrics, verified confusion matrix, CNN architecture, and dataset splits.",
    ),
    st.Page(
        "app_pages/about.py",
        title="About Project",
        icon=":material/info:",
        url_path="about",
        help="Learn about the PhysioNet/CinC 2016 dataset, technology stack, and ML pipeline.",
    ),
    st.Page(
        "app_pages/settings.py",
        title="Settings",
        icon=":material/settings:",
        url_path="settings",
        help="Adjust visualization preferences and inspect the read-only model configuration.",
    ),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.html(
        """
        <div class="hs-sidebar-footer">
            <strong>HeartSoundAI</strong> · CNN V2<br/>
            Powered by Deep Learning<br/>
            <span style="opacity:0.85;">Academic screening prototype</span>
        </div>
        """
    )

page.run()
