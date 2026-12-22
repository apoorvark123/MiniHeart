"""Settings page — display preferences and read-only runtime configuration."""

from __future__ import annotations

import platform
import sys

import librosa
import numpy as np
import pandas as pd
import streamlit as st

from ui.config import MAX_FRAMES, MODEL_PATH, N_MFCC, SR, THRESHOLD_PATH
from ui.model_service import format_bytes, read_threshold

st.title("Settings", icon=":material/settings:", anchor=False)
st.caption("Customize visual display options and inspect the read-only ML runtime configuration.")

# Initialize defaults safely
if "pref_cmap" not in st.session_state:
    st.session_state["pref_cmap"] = "YlGn"
if "pref_waveform_points" not in st.session_state:
    st.session_state["pref_waveform_points"] = 1200
if "pref_show_spectrogram" not in st.session_state:
    st.session_state["pref_show_spectrogram"] = True

col_left, col_right = st.columns(2, gap="medium")

with col_left:
    with st.container(border=True, height="stretch"):
        st.subheader("Appearance", icon=":material/palette:")
        active_mode = (st.context.theme.type or "light").capitalize()
        st.metric("Active theme mode", active_mode)
        st.markdown(
            """
            HeartSoundAI defaults to a soft cream and forest green **Light** theme.
            To switch to the matching botanical **Dark** theme:

            1. Click the **⋮** menu in the top-right corner of the app.
            2. Select **Settings**.
            3. Choose **Light**, **Dark**, or **Use system setting**.
            """
        )

with col_right:
    with st.container(border=True, height="stretch"):
        st.subheader("Visualization preferences", icon=":material/tune:")
        st.selectbox(
            "Spectrogram color map",
            options=["YlGn", "viridis", "cividis", "magma", "GnBu"],
            key="pref_cmap",
            help="Color palette applied to the Mel, STFT, and MFCC plots on the Analyze page.",
        )
        st.slider(
            "Waveform display resolution (points)",
            min_value=400,
            max_value=2400,
            step=200,
            key="pref_waveform_points",
            help="Higher values show finer detail; lower values keep plotting ultra-fast on mobile.",
        )
        st.toggle(
            "Show spectrogram & MFCC panel on Analyze page",
            key="pref_show_spectrogram",
        )
        if st.button("Clear cached prediction state", icon=":material/restart_alt:"):
            st.session_state["last_prediction"] = None
            st.session_state["last_analyzed_hash"] = None
            st.session_state["active_sample_key"] = None
            st.success("Session analysis state cleared.", icon=":material/check_circle:")

with st.container(border=True):
    st.subheader("Model & pipeline configuration (read-only)", icon=":material/lock:")
    st.caption("These values mirror the trained V2 backend and cannot be modified from the UI.")

    try:
        active_thresh = f"{read_threshold():.6f}"
    except Exception as exc:
        active_thresh = f"Unavailable ({exc})"

    model_size = format_bytes(MODEL_PATH.stat().st_size) if MODEL_PATH.exists() else "Missing"
    thresh_status = "Present" if THRESHOLD_PATH.exists() else "Missing"

    config_df = pd.DataFrame(
        [
            {"Parameter": "Model file", "Value": f"{MODEL_PATH.name} ({model_size})"},
            {"Parameter": "Threshold file", "Value": f"{THRESHOLD_PATH.name} ({thresh_status})"},
            {"Parameter": "Active classification threshold", "Value": active_thresh},
            {"Parameter": "Target sample rate (SR)", "Value": f"{SR} Hz (mono)"},
            {"Parameter": "MFCC coefficients (N_MFCC)", "Value": str(N_MFCC)},
            {"Parameter": "Frame window (MAX_FRAMES)", "Value": str(MAX_FRAMES)},
            {"Parameter": "Input tensor shape", "Value": "(1, 160, 40, 1)"},
            {"Parameter": "Python version", "Value": sys.version.split()[0]},
            {"Parameter": "Platform", "Value": platform.system() + " " + platform.release()},
            {"Parameter": "Streamlit / Librosa / NumPy", "Value": f"{st.__version__} / {librosa.__version__} / {np.__version__}"},
        ]
    )
    st.dataframe(
        config_df,
        hide_index=True,
        width="stretch",
        alt="Read-only model files, preprocessing constants, and Python library versions",
    )
