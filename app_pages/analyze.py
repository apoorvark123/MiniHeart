"""Heart Sound Analysis page — WAV upload, acoustic visualizations, and CNN prediction."""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import streamlit as st

from ui.charts import (
    build_probability_gauge_spec,
    build_threshold_bar_spec,
    build_waveform_spec,
    make_spectrogram_figure,
)
from ui.config import MODEL_PATH, SAMPLE_RECORDINGS, THRESHOLD_PATH
from ui.model_service import (
    format_bytes,
    predict_heart_sound,
    preprocess_for_display,
    read_threshold,
)
from ui.styles import (
    get_palette,
    render_metadata_strip,
    render_result_card,
)

palette = get_palette()

st.title("Analyze heart sound", icon=":material/graphic_eq:", anchor=False)
st.caption(
    "Upload a phonocardiogram (PCG) WAV recording to inspect its acoustic profile and run the trained CNN V2 model."
)

# Read visualization preferences from Settings (with clean defaults)
cmap_choice = st.session_state.get("pref_cmap", "YlGn")
waveform_points = int(st.session_state.get("pref_waveform_points", 1200))
show_spec_default = bool(st.session_state.get("pref_show_spectrogram", True))

# Upload panel
with st.container(border=True):
    up_col, side_col = st.columns([1.65, 1], gap="large")
    with up_col:
        uploaded = st.file_uploader(
            "Upload heart sound WAV recording",
            type=["wav"],
            accept_multiple_files=False,
            help="Supported format: uncompressed or standard .wav phonocardiogram recordings. Stereo audio is automatically converted to mono at 2,000 Hz.",
            key="pcg_uploader",
        )
    with side_col:
        st.markdown("**Recording guidelines**")
        st.caption(
            ":material/audio_file: Format: `.wav` (mono or stereo)\n\n"
            ":material/speed: Resampled to `2,000 Hz` mono internally\n\n"
            ":material/auto_fix_high: Peak-normalized & converted to `40 × 160` MFCCs"
        )

# Optional real dataset sample loader for quick live demonstrations
available_samples = [s for s in SAMPLE_RECORDINGS if s["path"].exists()]
if uploaded is not None:
    file_bytes = uploaded.getvalue()
    filename = uploaded.name
    st.session_state["active_sample_key"] = None
else:
    file_bytes = None
    filename = None
    if available_samples:
        with st.expander("Try a real dataset sample (optional demo shortcut)", icon=":material/science:"):
            st.caption("Loads an actual PhysioNet/CinC 2016 WAV file from `data/` and runs the real CNN model.")
            sample_cols = st.columns(len(available_samples))
            for col, sample in zip(sample_cols, available_samples):
                with col:
                    if st.button(sample["label"], key=f"load_{sample['path'].stem}", width="stretch"):
                        st.session_state["active_sample_key"] = sample["path"].stem
                    st.caption(sample["note"])

        active_key = st.session_state.get("active_sample_key")
        if active_key:
            match = next((s for s in available_samples if s["path"].stem == active_key), None)
            if match is not None:
                file_bytes = match["path"].read_bytes()
                filename = match["path"].name

if file_bytes is None or filename is None:
    with st.container(border=True):
        st.markdown("**:material/upload_file: Waiting for a recording**")
        st.caption(
            "Drag and drop a `.wav` file above or click **Browse files** to begin. "
            "Once uploaded, the waveform, spectrogram, playback controls, and CNN screening panel will appear here."
        )
    st.stop()

# Preprocess uploaded recording with the exact pipeline used during inference
try:
    bundle = preprocess_for_display(file_bytes, filename)
except Exception as exc:
    st.error(
        f"Could not process `{filename}`. Please upload a valid, non-empty WAV recording. Details: {exc}",
        title="Invalid audio file",
        icon=":material/error:",
    )
    st.stop()

meta = bundle["metadata"]
file_hash = meta.sha256_short

# Clear stale prediction if a new recording is loaded
if st.session_state.get("last_analyzed_hash") != file_hash:
    st.session_state["last_prediction"] = None
    st.session_state["last_analyzed_hash"] = file_hash

# Recording metadata & player
st.subheader("Uploaded recording", icon=":material/library_music:")
render_metadata_strip(
    [
        ("File name", meta.filename),
        ("Duration", f"{meta.duration_seconds:.2f} s"),
        ("Sample rate", f"{meta.native_sample_rate:,} Hz"),
        ("File size", f"{format_bytes(meta.file_size_bytes)} · {meta.channels} ch"),
    ]
)

with st.container(border=True):
    player_col, action_col = st.columns([1.8, 1], vertical_alignment="center", gap="medium")
    with player_col:
        st.audio(
            file_bytes,
            format="audio/wav",
            alt=f"Audio playback for uploaded heart sound recording {meta.filename}",
        )
    with action_col:
        analyze_clicked = st.button(
            "Analyze heart sound",
            type="primary",
            icon=":material/biotech:",
            width="stretch",
            key="btn_analyze",
        )

# Acoustic inspection visualizations
st.subheader("Acoustic visualization", icon=":material/monitoring:")
with st.container(border=True):
    st.markdown("**Normalized phonocardiogram waveform**")
    st.caption(
        f"Resampled to {bundle['sr']:,} Hz mono · {meta.total_samples_2khz:,} samples "
        f"(drag slider or scroll over chart to zoom)."
    )
    waveform_spec = build_waveform_spec(
        bundle["audio"],
        bundle["sr"],
        palette,
        max_points=waveform_points,
    )
    st.echarts_chart(
        waveform_spec,
        height=270,
        alt=f"Normalized waveform of {meta.filename} spanning {meta.duration_seconds:.2f} seconds",
    )

if show_spec_default:
    with st.container(border=True):
        tab_mel, tab_stft, tab_mfcc = st.tabs(
            [
                ":material/waves: Mel spectrogram",
                ":material/equalizer: STFT spectrogram",
                ":material/grid_view: MFCC model input (40×160)",
            ]
        )
        with tab_mel:
            fig_mel = make_spectrogram_figure(bundle["mel_db"], mode="mel", palette=palette, cmap=cmap_choice)
            st.pyplot(
                fig_mel,
                width="stretch",
                alt=f"Log-mel spectrogram of {meta.filename} showing frequency energy up to 1000 Hz over time",
            )
            plt.close(fig_mel)
            st.caption("Most heart sound energy (S1/S2 lub-dub and murmurs) concentrates below 600 Hz.")
        with tab_stft:
            fig_stft = make_spectrogram_figure(bundle["stft_db"], mode="stft", palette=palette, cmap=cmap_choice)
            st.pyplot(
                fig_stft,
                width="stretch",
                alt=f"STFT power spectrogram of {meta.filename} across time and frequency",
            )
            plt.close(fig_stft)
            st.caption("Short-time Fourier transform across the resampled 2,000 Hz signal.")
        with tab_mfcc:
            fig_mfcc = make_spectrogram_figure(bundle["mfcc_padded"], mode="mfcc", palette=palette, cmap=cmap_choice)
            st.pyplot(
                fig_mfcc,
                width="stretch",
                alt=f"40 by 160 MFCC feature matrix extracted from {meta.filename} as input to the CNN model",
            )
            plt.close(fig_mfcc)
            frames_raw = bundle["mfcc_raw_frames"]
            note = (
                f"Extracted {frames_raw} frames and zero-padded to 160."
                if frames_raw < 160
                else f"Extracted {frames_raw} frames and truncated to the first 160."
            )
            st.caption(f"Exact tensor fed into `heart_sound_cnn_v2.keras`: shape `(1, 160, 40, 1)`. {note}")

# Run CNN inference when requested
if analyze_clicked:
    try:
        if not MODEL_PATH.exists():
            st.error("CNN model not found. Train the model first.", icon=":material/error:")
            st.stop()
        if not THRESHOLD_PATH.exists():
            st.error("Threshold file not found. Run train_v2.py first.", icon=":material/error:")
            st.stop()

        with st.spinner("Running CNN V2 inference on extracted MFCC features..."):
            result = predict_heart_sound(file_bytes, meta)
            st.session_state["last_prediction"] = result
            st.session_state["last_analyzed_hash"] = hashlib.sha256(file_bytes).hexdigest()[:12]
    except Exception as exc:
        st.error(f"Prediction failed: {exc}", title="Inference error", icon=":material/error:")

# Display prediction result card
result = st.session_state.get("last_prediction")
if result is not None:
    st.subheader("Classification result", icon=":material/clinical_notes:")

    render_result_card(
        label=result.label,
        abnormal_probability=result.abnormal_probability,
        predicted_class_probability=result.predicted_class_probability,
        threshold=result.threshold,
    )

    is_abnormal = result.label == "Abnormal"
    g_col, b_col = st.columns([1, 1.25], gap="medium")
    with g_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Abnormality probability gauge**")
            st.caption("Green segment indicates scores below threshold; red indicates scores at or above threshold.")
            st.echarts_chart(
                build_probability_gauge_spec(
                    result.abnormal_probability,
                    result.threshold,
                    is_abnormal,
                    palette,
                ),
                height=265,
                alt=f"Abnormality probability gauge showing {result.abnormal_probability:.1%} against threshold {result.threshold:.1%}",
            )
    with b_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Class probability breakdown**")
            st.caption("Raw sigmoid output `p` compared with complement `1 - p` and active decision boundary.")
            st.echarts_chart(
                build_threshold_bar_spec(
                    result.abnormal_probability,
                    result.threshold,
                    is_abnormal,
                    palette,
                ),
                height=265,
                alt=f"Probability breakdown showing Normal {(1-result.abnormal_probability):.1%} and Abnormal {result.abnormal_probability:.1%}",
            )

    with st.container(border=True):
        st.markdown("**Recording & inference summary**")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Predicted class", result.label)
        d2.metric("Active threshold", f"{result.threshold:.3f}")
        d3.metric("Input tensor", "×".join(str(x) for x in result.feature_shape))
        d4.metric("Recording duration", f"{result.metadata.duration_seconds:.2f} s")

    st.warning(
        "This prediction comes from an academic deep-learning prototype trained on PhysioNet/CinC 2016 "
        "recordings. A model probability is **not** diagnostic certainty or medical advice. Always consult "
        "a qualified healthcare professional for clinical interpretation.",
        title="Important clinical disclaimer",
        icon=":material/warning:",
    )
else:
    # Preview active threshold gracefully before prediction
    try:
        active_t = read_threshold()
        st.caption(
            f":material/tune: Ready for inference with active model threshold `{active_t:.3f}`. "
            "Click **Analyze heart sound** above to generate a prediction."
        )
    except Exception:
        pass
