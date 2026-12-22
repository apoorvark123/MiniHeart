"""About Project page for HeartSoundAI."""

from __future__ import annotations

import streamlit as st

from ui.config import DATASET_STATS, MODEL_ARCHITECTURE, TECHNOLOGIES
from ui.styles import render_hero, render_pipeline_steps, render_tech_grid

render_hero(
    eyebrow="Academic Deep Learning Project",
    title="Heart Sound Classification Using Deep Learning",
    subtitle="Phonocardiogram analysis with CNN & MFCC features",
    description=(
        "An end-to-end machine learning pipeline that transforms raw heart sound audio into "
        "compact time-frequency representations and screens them as Normal or Abnormal."
    ),
)

st.subheader("End-to-end workflow", icon=":material/account_tree:")
st.caption("Audio Input → Preprocessing → MFCC Feature Extraction → CNN Classification → Prediction Result")
render_pipeline_steps(
    [
        (
            "Audio input",
            "User uploads a WAV phonocardiogram recording captured via electronic stethoscope.",
            "Input",
        ),
        (
            "Preprocessing",
            "Librosa loads the signal at 2,000 Hz mono and normalizes amplitude across the waveform.",
            "Preprocess",
        ),
        (
            "MFCC extraction",
            "40 Mel-frequency cepstral coefficients are extracted and padded or truncated to 160 frames.",
            "MFCC",
        ),
        (
            "CNN classification",
            "The 3-block Conv2D + BatchNorm network (27,857 params) outputs an abnormality probability.",
            "CNN",
        ),
        (
            "Prediction result",
            "Score is compared with the saved threshold to report Normal or Abnormal with full context.",
            "Output",
        ),
    ]
)

left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True, height="stretch"):
        st.subheader("Dataset overview", icon=":material/database:")
        st.markdown(
            f"""
            - **Source:** {DATASET_STATS['name']}
            - **Total recordings:** {DATASET_STATS['total_recordings']:,} WAV files
            - **Normal class:** {DATASET_STATS['normal_count']:,} recordings (79.5%)
            - **Abnormal class:** {DATASET_STATS['abnormal_count']:,} recordings (20.5%)
            - **Class imbalance handling:** Balanced class weights during training
            - **Split strategy:** Stratified random recording-level split ({DATASET_STATS['split_ratio']})
            """
        )

with right:
    with st.container(border=True, height="stretch"):
        st.subheader("Why MFCC + 2D CNN?", icon=":material/psychology:")
        st.markdown(
            f"""
            - **Acoustic compactness:** 40 MFCCs summarize cardiac frequency envelopes while discarding irrelevant phase noise.
            - **Fixed input window:** Padding/truncating to `160` frames standardizes recordings of varying duration.
            - **Lightweight architecture:** `{MODEL_ARCHITECTURE['total_params']:,}` parameters with Global Average Pooling, BatchNorm, L2, and Dropout reduce overfitting.
            - **Interpretable output:** Sigmoid probability combined with a tuned threshold makes sensitivity vs. precision transparent.
            """
        )

st.subheader("Technologies used", icon=":material/build:")
render_tech_grid(TECHNOLOGIES)

st.warning(
    "HeartSoundAI is an academic mini-project prototype developed for educational demonstrations, "
    "research exploration, and portfolio presentation. It is **not** a certified medical device and "
    "must not be used for clinical diagnosis, treatment decisions, or emergency triage.",
    title="Academic prototype disclaimer",
    icon=":material/warning:",
)
