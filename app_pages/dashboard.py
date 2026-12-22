"""Main Dashboard page for HeartSoundAI."""

from __future__ import annotations

import streamlit as st

from ui.charts import build_dataset_donut_spec
from ui.config import (
    DATASET_STATS,
    MODEL_ARCHITECTURE,
    MODEL_PATH,
    THRESHOLD_PATH,
    V2_BENCHMARK_METRICS,
)
from ui.model_service import read_threshold
from ui.styles import get_palette, render_hero, render_kpi_cards, render_pipeline_steps

palette = get_palette()

render_hero(
    eyebrow="Clinical AI Research Prototype · CNN V2",
    title="HeartSoundAI",
    subtitle="Intelligent Heart Sound Analysis",
    description="AI-powered classification of phonocardiogram recordings.",
)

# Quick actions right below hero
with st.container(horizontal=True, vertical_alignment="center"):
    if st.button(
        "Analyze heart sound",
        type="primary",
        icon=":material/graphic_eq:",
        key="btn_hero_analyze",
    ):
        st.switch_page("app_pages/analyze.py")
    if st.button(
        "View model performance",
        icon=":material/monitoring:",
        key="btn_hero_perf",
    ):
        st.switch_page("app_pages/performance.py")

render_kpi_cards(
    [
        {
            "label": "Classification categories",
            "value": "Normal / Abnormal",
            "sub": "Binary PCG audio screening",
            "icon": "◎",
            "compact": True,
        },
        {
            "label": "Model accuracy",
            "value": f"{V2_BENCHMARK_METRICS['accuracy']:.2f}%",
            "sub": "V2 held-out test split (n=486)",
            "icon": "✓",
        },
        {
            "label": "Abnormal precision",
            "value": f"{V2_BENCHMARK_METRICS['precision']:.2f}%",
            "sub": "Positive predictive rate",
            "icon": "◈",
        },
        {
            "label": "Abnormal recall",
            "value": f"{V2_BENCHMARK_METRICS['recall']:.2f}%",
            "sub": "Sensitivity to abnormal PCGs",
            "icon": "∿",
        },
    ]
)

left, right = st.columns([1.35, 1], gap="medium")

with left:
    with st.container(border=True, height="stretch"):
        st.subheader("System readiness", icon=":material/verified_user:")
        model_ready = MODEL_PATH.exists()
        threshold_ready = THRESHOLD_PATH.exists()

        if model_ready and threshold_ready:
            try:
                active_thresh = read_threshold()
                st.success(
                    f"Trained CNN V2 model and threshold ({active_thresh:.3f}) are loaded and ready for analysis.",
                    title="Inference pipeline online",
                    icon=":material/check_circle:",
                )
            except Exception as exc:
                st.error(f"Threshold validation error: {exc}", icon=":material/error:")
        else:
            st.error(
                "One or more model artifacts are missing in the `models/` folder.",
                title="Model artifacts missing",
                icon=":material/error:",
            )

        st.markdown(
            """
            Upload any `.wav` phonocardiogram recording on the **Analyze Heart Sound** page to inspect
            its normalized waveform, spectral profile, and 40×160 MFCC tensor before running the CNN.
            """
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Parameters", f"{MODEL_ARCHITECTURE['total_params']:,}")
        m2.metric("Sample rate", "2,000 Hz")
        m3.metric("MFCC tensor", "160 × 40")

with right:
    with st.container(border=True, height="stretch"):
        st.subheader("Dataset balance", icon=":material/donut_large:")
        st.caption(f"{DATASET_STATS['name']} · {DATASET_STATS['total_recordings']:,} recordings")
        st.echarts_chart(
            build_dataset_donut_spec(palette),
            height=230,
            alt="Dataset class distribution: 2,575 normal (79.5%) and 665 abnormal (20.5%) recordings",
        )

st.subheader("Acoustic classification pipeline", icon=":material/account_tree:")
st.caption("Every uploaded recording follows the exact preprocessing pipeline used during V2 training.")
render_pipeline_steps(
    [
        ("Audio input", "Upload a WAV phonocardiogram recording via drag-and-drop.", "WAV"),
        ("Preprocessing", "Resample to 2 kHz mono and normalize waveform amplitude.", "2 kHz"),
        ("MFCC extraction", "Compute 40 MFCCs, pad or truncate to 160 time frames.", "40×160"),
        ("CNN inference", "Run the trained 3-block Conv2D + BatchNorm V2 model.", "CNN"),
        ("Screening result", "Compare sigmoid probability against active threshold.", "Score"),
    ]
)

st.caption(
    ":material/info: Academic prototype for educational and research demonstration only. "
    "Not intended for medical diagnosis or clinical decision-making."
)
