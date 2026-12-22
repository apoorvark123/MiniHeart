import base64
import hashlib
import html
import io
import wave
from pathlib import Path

import librosa
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from backend.predictor import (
    SR,
    get_benchmark_evaluations,
    get_model_status,
    predict_heart_sound,
    read_threshold,
)
from ui_3d.heart_viewer import (
    build_heart_viewer_html,
    ensure_static_heart_model,
)


st.set_page_config(
    page_title="HeartSound AI — Heart Sound Classification",
    page_icon="assets/anatomical-heart-3d.jpg",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent
CSS_PATH = BASE_DIR / "assets" / "styles.css"
HEART_IMG_PATH = BASE_DIR / "assets" / "anatomical-heart-3d.jpg"

PAGES = [
    ("Home", "section-home"),
    ("Heart Sound Analysis", "section-analysis"),
    ("Model Performance", "section-performance"),
    ("About Project", "section-about"),
]
PAGE_IDS = {name: anchor for name, anchor in PAGES}

if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGE_IDS:
    st.session_state["active_page"] = "Home"

if "scroll_target" not in st.session_state:
    st.session_state["scroll_target"] = None

if "dw_uploader_version" not in st.session_state:
    st.session_state["dw_uploader_version"] = 0

if "dw_file_hash" not in st.session_state:
    st.session_state["dw_file_hash"] = None

if "dw_prediction" not in st.session_state:
    st.session_state["dw_prediction"] = None


def reset_workspace() -> None:
    """Clear uploaded file, waveform state, and previous prediction completely."""
    st.session_state["dw_uploader_version"] = int(st.session_state.get("dw_uploader_version", 0)) + 1
    st.session_state["dw_file_hash"] = None
    st.session_state["dw_prediction"] = None


@st.cache_data(show_spinner=False, max_entries=16)
def decode_audio_for_display(file_bytes: bytes) -> dict:
    """Decode and normalize uploaded WAV bytes solely for waveform visualization.

    Uses the exact same SR=2000 mono loading and normalization as backend/predictor.py
    without altering prediction logic.
    """
    if not file_bytes:
        raise ValueError("The uploaded file is empty (0 bytes).")

    native_sr = 0
    channels = 1
    try:
        with wave.open(io.BytesIO(file_bytes), "rb") as wav:
            native_sr = int(wav.getframerate())
            channels = int(wav.getnchannels())
    except (wave.Error, EOFError, OSError):
        pass

    try:
        audio, loaded_sr = librosa.load(io.BytesIO(file_bytes), sr=SR, mono=True)
    except Exception as exc:
        raise ValueError(f"Unable to decode WAV audio file: {exc}") from exc

    if len(audio) == 0:
        raise ValueError("Audio file contains no samples.")

    audio_norm = librosa.util.normalize(audio)
    duration = float(len(audio_norm) / loaded_sr)

    # Smart downsampling for smooth, responsive Plotly rendering
    max_points = 1400
    total = len(audio_norm)
    if total > max_points:
        idx = np.linspace(0, total - 1, num=max_points, dtype=int)
        times = np.round(idx / loaded_sr, 3)
        amps = np.round(audio_norm[idx], 4)
    else:
        times = np.round(np.arange(total) / loaded_sr, 3)
        amps = np.round(audio_norm, 4)

    return {
        "times": times,
        "amps": amps,
        "duration": duration,
        "sample_count": int(total),
        "native_sr": native_sr if native_sr > 0 else int(loaded_sr),
        "channels": channels,
    }


def build_real_waveform_figure(times: np.ndarray, amps: np.ndarray, duration: float) -> go.Figure:
    """Build an interactive forest-green Plotly waveform from the actual uploaded recording."""
    fig = go.Figure(
        go.Scatter(
            x=times,
            y=amps,
            mode="lines",
            name="Normalized PCG",
            line={"color": "#1B4332", "width": 1.4},
            fill="tozeroy",
            fillcolor="rgba(45, 106, 79, 0.13)",
            hovertemplate="Time: %{x:.2f} s<br>Amplitude: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FCFBF8",
        height=175,
        margin=dict(l=40, r=12, t=8, b=34),
        xaxis={
            "title": {"text": "Time (s)", "font": {"size": 10.5, "color": "#5F6E66"}},
            "range": [0, max(duration, 0.1)],
            "showgrid": True,
            "gridcolor": "#E6ECE7",
            "zeroline": False,
            "tickfont": {"size": 10, "color": "#5F6E66"},
        },
        yaxis={
            "range": [-1.1, 1.1],
            "showgrid": True,
            "gridcolor": "#E6ECE7",
            "zeroline": True,
            "zerolinecolor": "#C2D2C6",
            "tickfont": {"size": 10, "color": "#5F6E66"},
            "tickvals": [-1, 0, 1],
        },
        font={"family": "Instrument Sans, Segoe UI, sans-serif"},
        showlegend=False,
    )
    return fig


def build_probability_vs_threshold_figure(abn_prob: float, threshold: float, is_normal: bool) -> go.Figure:
    """Compact horizontal bar comparing raw abnormality probability against active threshold."""
    pct = max(0.0, min(abn_prob * 100.0, 100.0))
    thr_pct = threshold * 100.0
    bar_color = "#1F6E4A" if is_normal else "#A62C2B"
    fig = go.Figure(
        go.Bar(
            x=[pct],
            y=["P(Abnormal)"],
            orientation="h",
            marker={"color": bar_color, "line": {"width": 0}},
            text=[f"{pct:.2f}%"],
            textposition="auto",
            textfont={"size": 11, "color": "#FFFFFF" if pct >= 18 else "#1C2621"},
            hovertemplate="Abnormal probability: %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_vline(
        x=thr_pct,
        line_width=2,
        line_dash="dash",
        line_color="#1B4332",
        annotation_text=f"Threshold {thr_pct:.0f}%",
        annotation_position="top",
        annotation_font={"size": 10.5, "color": "#1B4332"},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F2F5F1",
        height=92,
        margin=dict(l=8, r=12, t=24, b=20),
        xaxis={
            "range": [0, 100],
            "ticksuffix": "%",
            "showgrid": True,
            "gridcolor": "#DFE7E1",
            "tickfont": {"size": 10, "color": "#5F6E66"},
        },
        yaxis={"showticklabels": False},
        font={"family": "Instrument Sans, Segoe UI, sans-serif"},
        showlegend=False,
    )
    return fig


def go_to(page: str) -> None:
    st.session_state["active_page"] = page
    st.session_state["scroll_target"] = PAGE_IDS.get(page, "section-home")


def load_css(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


@st.cache_data(show_spinner=False)
def load_heart_data_uri(path: str, mtime: float) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return ""
    encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


css_text = load_css(CSS_PATH)
if css_text:
    st.html(f"<style>{css_text}</style>")

heart_mtime = HEART_IMG_PATH.stat().st_mtime if HEART_IMG_PATH.exists() else 0.0
heart_data_uri = load_heart_data_uri(str(HEART_IMG_PATH), heart_mtime)


def render_html(markup: str) -> None:
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def get_duration(upload) -> float | None:
    try:
        with wave.open(io.BytesIO(upload.getvalue()), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            return frames / float(rate) if rate else None
    except (wave.Error, EOFError, OSError):
        return None


def duration_text(seconds: float | None) -> str:
    if seconds is None:
        return "Unavailable"
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def file_size(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MB"
    return f"{size / 1024:.1f} KB"


def render_heart_media(css_class: str, alt_text: str) -> str:
    if heart_data_uri:
        return (
            f'<img class="{css_class}" src="{heart_data_uri}" '
            f'alt="{html.escape(alt_text)}" loading="eager" />'
        )
    return ""


def build_metrics_bar_chart(eval_data: dict, chart_title: str) -> go.Figure:
    metric_labels = [
        ("Accuracy", "accuracy", "#1B4332"),
        ("Precision", "precision", "#2D6A4F"),
        ("Recall", "recall", "#40916C"),
        ("F1-score", "f1_score", "#A62C2B"),
    ]
    labels = [label for label, _, _ in metric_labels]
    values = [max(0.0, min(float(eval_data.get(key, 0.0)), 1.0)) * 100 for _, key, _ in metric_labels]
    bar_colors = [tone for _, _, tone in metric_labels]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker={"color": bar_colors},
            text=[f"{value:.2f}%" for value in values],
            textposition="outside",
            textfont={"color": "#1C2621", "size": 12},
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title={"text": chart_title, "font": {"size": 14.5, "color": "#1C2621"}, "x": 0.02, "xanchor": "left"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        autosize=True,
        height=310,
        margin=dict(l=44, r=18, t=52, b=34),
        xaxis={"tickfont": {"color": "#394841", "size": 11.5}, "showgrid": False, "linecolor": "#D4DDD5"},
        yaxis={
            "range": [0, 112],
            "ticksuffix": "%",
            "gridcolor": "#E6ECE7",
            "tickfont": {"color": "#5F6E66", "size": 11},
        },
        font={"family": "Instrument Sans, Segoe UI, sans-serif"},
    )
    return fig


def build_confusion_matrix_chart(matrix: list[list[int]], chart_title: str) -> go.Figure:
    matrix_fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Pred Normal", "Pred Abnormal"],
            y=["Actual Normal", "Actual Abnormal"],
            colorscale=[[0, "#F2F6F2"], [0.45, "#A8C8B4"], [1, "#1B4332"]],
            text=matrix,
            texttemplate="%{text}",
            textfont={"size": 16},
            showscale=True,
        )
    )
    matrix_fig.update_layout(
        title={"text": chart_title, "font": {"size": 14.5, "color": "#1C2621"}, "x": 0.02, "xanchor": "left"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        autosize=True,
        height=310,
        margin=dict(l=102, r=20, t=52, b=38),
        xaxis={"tickfont": {"size": 11, "color": "#394841"}},
        yaxis={"autorange": "reversed", "tickfont": {"size": 11, "color": "#394841"}},
        font={"family": "Instrument Sans, Segoe UI, sans-serif", "color": "#1C2621"},
    )
    return matrix_fig


def render_evaluation_block(eval_data: dict, heading: str, badge_text: str, chart_key: str, matrix_key: str) -> None:
    threshold = float(eval_data["threshold"])
    metric_labels = [
        ("Accuracy", "accuracy", "#1B4332"),
        ("Abnormal Precision", "precision", "#2D6A4F"),
        ("Abnormal Recall", "recall", "#40916C"),
        ("Abnormal F1-score", "f1_score", "#A62C2B"),
    ]
    render_html(
        f"""
        <div class="section-header" style="margin-top:1.25rem;margin-bottom:0.85rem;">
          <div>
            <span class="section-kicker">Threshold = {threshold:.7g} &middot; n = {eval_data['test_size']}</span>
            <h3 style="margin:0.15rem 0 0 0;">{html.escape(heading)}</h3>
          </div>
          <div class="status-badge neutral">
            <span aria-hidden="true"></span>
            {html.escape(badge_text)}
          </div>
        </div>
        """
    )

    with st.container(key=f"metrics_grid_{chart_key}"):
        cards = st.columns(4, gap="medium")
        for col, (label, key, tone) in zip(cards, metric_labels):
            value = max(0.0, min(float(eval_data.get(key, 0.0)), 1.0))
            pct = value * 100
            with col:
                render_html(
                    f"""
                    <article class="metric-card">
                      <span class="metric-label">{label}</span>
                      <div class="metric-value">{pct:.2f}<span>%</span></div>
                      <div class="metric-bar"><i style="width:{pct:.2f}%;background:{tone}"></i></div>
                    </article>
                    """
                )

    chart_col, matrix_col = st.columns([1.2, 0.8], gap="medium", vertical_alignment="top")
    with chart_col:
        bar_fig = build_metrics_bar_chart(eval_data, f"Evaluation Metrics (Threshold {threshold:.4g})")
        st.plotly_chart(
            bar_fig,
            width="stretch",
            config={"displayModeBar": False},
            key=chart_key,
            alt=(
                f"{heading} at threshold {threshold}: Accuracy {eval_data['accuracy']*100:.2f}%, "
                f"Precision {eval_data['precision']*100:.2f}%, Recall {eval_data['recall']*100:.2f}%, "
                f"F1-score {eval_data['f1_score']*100:.2f}%"
            ),
        )
    with matrix_col:
        matrix = eval_data.get("confusion_matrix")
        cm_fig = build_confusion_matrix_chart(matrix, f"Confusion Matrix (t = {threshold:.4g})")
        st.plotly_chart(
            cm_fig,
            width="stretch",
            config={"displayModeBar": False},
            key=matrix_key,
            alt=(
                f"Confusion matrix for {heading}: TN {matrix[0][0]}, FP {matrix[0][1]}, "
                f"FN {matrix[1][0]}, TP {matrix[1][1]}"
            ),
        )


# ---------------------------------------------------------------------------
# Sticky Top Navigation Bar (Native Streamlit Buttons + Smooth Section Jump)
# ---------------------------------------------------------------------------
active_page = st.session_state["active_page"]

with st.container(key="top_nav"):
    brand_col, nav_col = st.columns([0.28, 0.72], gap="medium", vertical_alignment="center")
    with brand_col:
        render_html(
            """
            <div class="nav-brand">
              <span class="nav-mark" aria-hidden="true">
                <svg viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
                  <path d="M2 14h6l2.5-6 4 12 3-8 2 2h6.5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
              </span>
              <strong>HeartSound <em>AI</em></strong>
            </div>
            """
        )
    with nav_col:
        tab_cols = st.columns([0.78, 1.42, 1.28, 1.02], gap="small", vertical_alignment="center")
        for idx, (col, (page_name, _)) in enumerate(zip(tab_cols, PAGES)):
            is_active = active_page == page_name
            btn_key = f"nav_active_{idx}" if is_active else f"nav_tab_{idx}"
            with col:
                st.button(
                    page_name,
                    key=btn_key,
                    on_click=go_to,
                    args=(page_name,),
                    width="stretch",
                )


# ---------------------------------------------------------------------------
# Section 1: Home / Hero
# ---------------------------------------------------------------------------
hero_left, hero_right = st.columns([0.92, 1.08], gap="large", vertical_alignment="center")

with hero_left:
    render_html(
        """
        <div id="section-home" class="hero-copy page-anchor home-anchor hs-reveal">
          <div class="eyebrow-tag">
            <span class="eyebrow-dot" aria-hidden="true"></span>
            Clinical AI Research Prototype &middot; CNN V2
          </div>
          <h1>HeartSound <em class="brand-ai">AI</em></h1>
          <h2>Intelligent Heart Sound Classification</h2>
          <p class="hero-lead">
            Transform phonocardiogram (PCG) recordings into transparent AI-assisted
            screening insights using 40&times;160 MFCC acoustic modeling and an
            interactive 3D cardiac visualization.
          </p>
        </div>
        """
    )
    with st.container(key="hero_cta_wrap"):
        cta1, cta2 = st.columns([1.1, 1.0], gap="small")
        with cta1:
            st.button(
                "Analyze Heart Sound  →",
                type="primary",
                key="explore_analysis_btn",
                on_click=go_to,
                args=("Heart Sound Analysis",),
                width="stretch",
            )
        with cta2:
            st.button(
                "Model Benchmarks",
                key="explore_benchmarks_btn",
                on_click=go_to,
                args=("Model Performance",),
                width="stretch",
            )
    render_html(
        """
        <div class="hero-stats-row hs-reveal" aria-label="Verified project specifications">
          <div class="hero-stat-item">
            <strong>3,240</strong>
            <span>PCG Recordings</span>
          </div>
          <div class="hero-stat-sep" aria-hidden="true"></div>
          <div class="hero-stat-item">
            <strong>90.12%</strong>
            <span>V2 Benchmark</span>
          </div>
          <div class="hero-stat-sep" aria-hidden="true"></div>
          <div class="hero-stat-item">
            <strong>72 BPM</strong>
            <span>Live 3D Sync</span>
          </div>
        </div>
        <div class="spec-row hs-reveal" aria-label="Supported technologies">
          <span>WAV Audio</span>
          <i aria-hidden="true"></i>
          <span>MFCC Features</span>
          <i aria-hidden="true"></i>
          <span>CNN V2 Model</span>
        </div>
        """
    )

with hero_right:
    glb_ready = ensure_static_heart_model()
    with st.container(key="anatomy_3d_card", border=True):
        if glb_ready:
            viewer_html = build_heart_viewer_html(heart_data_uri)
            st.iframe(
                viewer_html,
                width="stretch",
                height=495,
                alt="Interactive 3D anatomical human heart model with orbit rotation, zoom, 72 BPM lub-dub animation, and optional sound",
            )
        else:
            render_html(
                f"""
                <div class="anatomy-frame">
                  {render_heart_media("anatomy-img", "3D anatomical render of the human heart showing the aortic arch, superior and inferior vena cava, pulmonary trunk, pulmonary veins, atria, ventricles, and coronary vessels")}
                </div>
                """
            )
        render_html(
            """
            <div class="anatomy-caption">
              <div class="caption-text">
                <span class="caption-title">Human Heart &mdash; Anterior View</span>
                <span class="caption-detail">Interactive 3D model &middot; Aorta, pulmonary trunk, ventricles &amp; vessels</span>
              </div>
              <div class="rhythm-readout" aria-label="Reference heart rate">
                <span class="rhythm-label"><i aria-hidden="true"></i>Live Signal</span>
                <strong>72 <span>BPM</span></strong>
              </div>
            </div>
            <div class="anatomy-attribution">
              3D model: <a href="https://sketchfab.com/3d-models/realistic-human-heart-3f8072336ce94d18b3d0d055a1ece089" target="_blank" rel="noopener noreferrer">Realistic Human Heart</a>
              by <a href="https://sketchfab.com/neshallads" target="_blank" rel="noopener noreferrer">neshallads</a>
              (<a href="http://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC-BY-4.0</a>)
            </div>
            """
        )

render_html(
    """
    <div class="process-strip">
      <article class="process-item">
        <span class="process-num">01 / UPLOAD</span>
        <h3>Secure Audio Intake</h3>
        <p>Upload a WAV heart sound recording for analysis.</p>
      </article>
      <article class="process-item">
        <span class="process-num">02 / ANALYZE</span>
        <h3>Deep Feature Analysis</h3>
        <p>Preprocess audio (2 kHz mono, 40×160 MFCC) and run CNN V2 inference.</p>
      </article>
      <article class="process-item">
        <span class="process-num">03 / SCREEN</span>
        <h3>Clear Screening Result</h3>
        <p>Review the predicted class, abnormality probability, and threshold.</p>
      </article>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Section 2: Heart Sound Analysis
# ---------------------------------------------------------------------------
status_text = get_model_status()
status_cls = "connected" if status_text.lower() == "connected" else "disconnected"
header_badge_cls = "ready" if status_cls == "connected" else "neutral"
header_badge_text = "Analysis System Ready" if status_cls == "connected" else "Model Disconnected"

render_html(
    f"""
    <div id="section-analysis" class="page-anchor section-divider">
      <div class="section-header">
        <div>
          <span class="section-kicker">Diagnostic Workspace</span>
          <h2>Heart Sound Analysis</h2>
        </div>
        <div class="status-badge {header_badge_cls}">
          <span aria-hidden="true"></span>
          {header_badge_text}
        </div>
      </div>
    </div>
    """
)

left, right = st.columns([1.08, 0.92], gap="large", vertical_alignment="top")

uploader_ver = int(st.session_state.get("dw_uploader_version", 0))
uploader_key = f"heart_sound_upload_{uploader_ver}"

file_bytes: bytes | None = None
audio_info: dict | None = None
audio_error: str | None = None
audio_valid = False

with left:
    with st.container(key="upload_panel", border=True, height="stretch"):
        render_html(
            """
            <div class="panel-heading">
              <span class="panel-index">01</span>
              <div>
                <span class="panel-kicker">Audio Source</span>
                <h3>Upload Heart Sound Recording</h3>
              </div>
            </div>
            <div class="dw-spec-chips" aria-label="Supported audio format specifications">
              <span class="dw-chip"><span class="dw-chip-dot" aria-hidden="true"></span>.WAV format</span>
              <span class="dw-chip">Max 200 MB</span>
              <span class="dw-chip">2 kHz mono</span>
              <span class="dw-chip">40×160 MFCC</span>
            </div>
            """
        )

        uploaded = st.file_uploader(
            "Drag and drop a WAV heart sound recording, or browse files",
            type=["wav"],
            accept_multiple_files=False,
            help="Upload a standard .wav phonocardiogram recording (up to 200 MB). Stereo files are automatically converted to mono at 2,000 Hz.",
            key=uploader_key,
        )

        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            current_hash = hashlib.sha256(file_bytes).hexdigest()[:16]

            # Clear stale prediction whenever a different recording is uploaded
            if st.session_state.get("dw_file_hash") != current_hash:
                st.session_state["dw_file_hash"] = current_hash
                st.session_state["dw_prediction"] = None

            try:
                audio_info = decode_audio_for_display(file_bytes)
                audio_valid = True
            except Exception as exc:
                audio_error = str(exc)
                audio_valid = False
                st.session_state["dw_prediction"] = None

            if audio_valid and audio_info is not None:
                safe_name = html.escape(uploaded.name)
                dur_str = f"{audio_info['duration']:.2f} s"
                ch_str = f"{audio_info['channels']} ch"
                render_html(
                    f"""
                    <div class="audio-file-card">
                      <div class="audio-file-icon" aria-hidden="true">
                        <svg viewBox="0 0 20 20" fill="none">
                          <path d="M10 3v10.5M10 13.5c0 1.4-1.1 2.5-2.5 2.5S5 14.9 5 13.5 6.1 11 7.5 11s2.5 1.1 2.5 2.5ZM10 5l6-1.5v8M16 11.5c0 1.4-1.1 2.5-2.5 2.5S11 12.9 11 11.5 12.1 9 13.5 9s2.5 1.1 2.5 2.5Z" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
                        </svg>
                      </div>
                      <div class="audio-file-info">
                        <span class="file-kicker">Valid WAV Loaded</span>
                        <strong>{safe_name}</strong>
                        <span class="file-meta">{file_size(uploaded.size)} &middot; {duration_text(audio_info['duration'])} ({dur_str})</span>
                      </div>
                      <div class="verified-mark" aria-label="File valid and ready">
                        <svg viewBox="0 0 16 16" fill="none">
                          <path d="M3.5 8.5l3 3 6-6.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                        </svg>
                      </div>
                    </div>
                    <div class="dw-meta-grid">
                      <div class="dw-meta-tile">
                        <span class="dw-meta-label">File Size</span>
                        <span class="dw-meta-value">{file_size(uploaded.size)}</span>
                      </div>
                      <div class="dw-meta-tile">
                        <span class="dw-meta-label">Duration</span>
                        <span class="dw-meta-value">{dur_str}</span>
                      </div>
                      <div class="dw-meta-tile">
                        <span class="dw-meta-label">Sample Rate</span>
                        <span class="dw-meta-value">{audio_info['native_sr']:,} Hz</span>
                      </div>
                      <div class="dw-meta-tile">
                        <span class="dw-meta-label">Channels</span>
                        <span class="dw-meta-value">{ch_str}</span>
                      </div>
                    </div>
                    """
                )

                st.audio(
                    file_bytes,
                    format="audio/wav",
                    alt=f"Audio playback for uploaded recording {uploaded.name}",
                )

                render_html(
                    f"""
                    <div class="dw-waveform-head">
                      <span class="dw-waveform-title">Recorded PCG Waveform</span>
                      <span class="dw-waveform-sub">Normalized 2 kHz mono &middot; {audio_info['sample_count']:,} samples</span>
                    </div>
                    """
                )
                wf_fig = build_real_waveform_figure(
                    audio_info["times"],
                    audio_info["amps"],
                    audio_info["duration"],
                )
                st.plotly_chart(
                    wf_fig,
                    width="stretch",
                    config={"displayModeBar": False},
                    key=f"real_waveform_{current_hash}",
                    alt=f"Actual normalized audio waveform of {uploaded.name} spanning {dur_str}",
                )
            else:
                safe_err = html.escape(audio_error or "Invalid or unsupported WAV file.")
                render_html(
                    f"""
                    <div class="notice-box warning" style="margin-top:8px;">
                      <div class="notice-icon" aria-hidden="true">!</div>
                      <div>
                        <span class="notice-kicker">Invalid Audio File</span>
                        <strong>Could not read this WAV recording</strong>
                        <p>{safe_err} Please upload a valid, non-empty <code>.wav</code> file.</p>
                      </div>
                    </div>
                    """
                )

            st.button(
                "Reset / Upload Another Recording",
                icon=":material/restart_alt:",
                width="stretch",
                key="dw_reset_btn",
                on_click=reset_workspace,
            )
        else:
            if st.session_state.get("dw_file_hash") is not None:
                st.session_state["dw_file_hash"] = None
                st.session_state["dw_prediction"] = None
            render_html(
                """
                <div class="dw-idle-card">
                  <div class="upload-icon" style="margin:0 auto 10px auto;" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none">
                      <path d="M12 16V4m0 0-4.5 4.5M12 4l4.5 4.5M4 17v1a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                  </div>
                  <h4 style="margin:0 0 4px 0;font-size:14px;color:#1C2621;">Ready for phonocardiogram input</h4>
                  <p style="margin:0;font-size:12.5px;color:#5F6E66;">Drop a WAV file above to preview playback and its real waveform.</p>
                </div>
                """
            )

try:
    active_threshold_preview = read_threshold()
except Exception:
    active_threshold_preview = None

with right:
    with st.container(key="result_panel", border=True, height="stretch"):
        render_html(
            """
            <div class="panel-heading">
              <span class="panel-index secondary">02</span>
              <div>
                <span class="panel-kicker">AI Engine</span>
                <h3>Screening Result</h3>
              </div>
            </div>
            """
        )

        analyze_clicked = st.button(
            "Analyze Heart Sound",
            type="primary",
            icon=":material/biotech:",
            width="stretch",
            disabled=not (audio_valid and file_bytes is not None and status_cls == "connected"),
            key="analyze_heart_sound_btn",
        )

        if analyze_clicked and file_bytes is not None and audio_valid:
            pred_error = None
            result = None
            with st.status("Analyzing heart sound recording...", expanded=True) as status_box:
                st.write("Validating audio stream (`2,000 Hz` mono)...")
                st.write("Extracting `40 × 160` MFCC features and running CNN V2...")
                try:
                    result = predict_heart_sound(file_bytes)
                except Exception as exc:
                    pred_error = str(exc)

                if pred_error is not None or result is None:
                    status_box.update(label="Analysis failed", state="error", expanded=True)
                else:
                    st.session_state["dw_prediction"] = result
                    status_box.update(label="Analysis complete", state="complete", expanded=False)

            if pred_error is not None:
                safe_err = html.escape(pred_error)
                render_html(
                    f"""
                    <div class="notice-box warning" style="margin-top:10px;">
                      <div class="notice-icon" aria-hidden="true">!</div>
                      <div>
                        <span class="notice-kicker">Inference Error</span>
                        <strong>Could not analyze this recording</strong>
                        <p>{safe_err}</p>
                      </div>
                    </div>
                    """
                )
            elif result is None:
                render_html(
                    """
                    <div class="notice-box warning" style="margin-top:10px;">
                      <div class="notice-icon" aria-hidden="true">i</div>
                      <div>
                        <span class="notice-kicker">Backend Connection</span>
                        <strong>Model integration required</strong>
                        <p>Verify models/heart_sound_cnn_v2.keras and models/threshold_v2.txt exist.</p>
                      </div>
                    </div>
                    """
                )

        # Persist and render the active prediction across Streamlit reruns
        persisted = st.session_state.get("dw_prediction")
        if persisted is not None and audio_valid:
            label = str(persisted["label"]).strip().upper()
            confidence = max(0.0, min(float(persisted["confidence"]), 1.0))
            abn_prob = max(0.0, min(float(persisted.get("abnormal_probability", confidence)), 1.0))
            threshold = float(persisted.get("threshold", 0.60))
            is_normal = label == "NORMAL"
            kind = "normal" if is_normal else "abnormal"
            accent = "#1F6E4A" if is_normal else "#A62C2B"
            status_eyebrow = "Within Normal Range" if is_normal else "Flagged Above Threshold"
            banner_copy = (
                "The CNN V2 abnormality score is below the active decision boundary."
                if is_normal
                else "The CNN V2 abnormality score is at or above the active decision boundary."
            )

            render_html(
                f"""
                <div class="dw-result-banner {kind}" role="status" aria-live="polite">
                  <div class="dw-result-eyebrow">
                    <span class="dw-status-dot" aria-hidden="true"></span>
                    {status_eyebrow}
                  </div>
                  <div class="dw-result-heading">{label}</div>
                  <p class="dw-result-copy">{banner_copy}</p>
                </div>
                """
            )

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=confidence * 100,
                    number={"suffix": "%", "font": {"color": accent, "size": 32}},
                    gauge={
                        "axis": {"range": [0, 100], "visible": False},
                        "bar": {"color": accent, "thickness": 0.24},
                        "bgcolor": "#E8EEE9",
                        "borderwidth": 0,
                    },
                    title={
                        "text": "PREDICTED CLASS CONFIDENCE",
                        "font": {"size": 10.5, "color": "#5F6E66"},
                    },
                )
            )
            gauge.update_layout(
                height=168,
                margin=dict(l=18, r=18, t=26, b=4),
                paper_bgcolor="rgba(0,0,0,0)",
                font={"family": "Instrument Sans, Segoe UI, sans-serif"},
            )
            st.plotly_chart(
                gauge,
                width="stretch",
                config={"displayModeBar": False},
                key=f"prediction_gauge_chart_{st.session_state.get('dw_file_hash')}",
                alt=f"Predicted class {label} with confidence {confidence*100:.2f}% and abnormal probability {abn_prob*100:.2f}%",
            )

            render_html(
                f"""
                <div class="dw-metrics-grid">
                  <div class="dw-metric-box">
                    <span class="dw-metric-label">Prediction</span>
                    <span class="dw-metric-val {kind}">{label}</span>
                  </div>
                  <div class="dw-metric-box">
                    <span class="dw-metric-label">Confidence Score</span>
                    <span class="dw-metric-val">{confidence:.2%}</span>
                  </div>
                  <div class="dw-metric-box">
                    <span class="dw-metric-label">Abnormal Probability</span>
                    <span class="dw-metric-val">{abn_prob:.2%}</span>
                  </div>
                  <div class="dw-metric-box">
                    <span class="dw-metric-label">Threshold</span>
                    <span class="dw-metric-val">{threshold:.3f}</span>
                  </div>
                </div>
                """
            )

            thr_fig = build_probability_vs_threshold_figure(abn_prob, threshold, is_normal)
            st.plotly_chart(
                thr_fig,
                width="stretch",
                config={"displayModeBar": False},
                key=f"threshold_bar_chart_{st.session_state.get('dw_file_hash')}",
                alt=f"Abnormal probability {abn_prob*100:.2f}% compared to threshold {threshold*100:.1f}%",
            )

            render_html(
                """
                <div class="dw-disclaimer">
                  <strong>Screening notice:</strong> Values above represent raw CNN V2 sigmoid output
                  probabilities, <em>not</em> diagnostic certainty or clinical advice.
                </div>
                """
            )
        else:
            thr_text = f"{active_threshold_preview:.3f}" if active_threshold_preview is not None else "Unavailable"
            idle_title = "Ready to analyze" if audio_valid else "Waiting for valid WAV"
            idle_msg = (
                "Click <strong>Analyze Heart Sound</strong> above to run CNN V2 inference."
                if audio_valid
                else "Upload a valid WAV recording on the left to enable analysis."
            )
            render_html(
                f"""
                <div class="dw-idle-card">
                  <div class="awaiting-icon" style="margin:0 auto 10px auto;" aria-hidden="true">
                    <svg viewBox="0 0 28 28" fill="none">
                      <path d="M2 14h6l2.5-6 4 12 3-8 2 2h6.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                  </div>
                  <h4 style="margin:0 0 4px 0;font-size:14.5px;color:#1C2621;">{idle_title}</h4>
                  <p style="margin:0;font-size:12.5px;color:#5F6E66;">{idle_msg}</p>
                  <div class="dw-idle-meta">CNN V2 &middot; Active threshold: <strong>{thr_text}</strong></div>
                </div>
                """
            )

        render_html(
            f"""
            <div class="backend-status {status_cls}">
              <span class="status-dot" aria-hidden="true"></span>
              <span class="status-label">Backend</span>
              <strong>{status_text}</strong>
            </div>
            """
        )


# ---------------------------------------------------------------------------
# Section 3: Model Performance (BOTH Verified Benchmarks Clearly Distinguished)
# ---------------------------------------------------------------------------
render_html(
    """
    <div id="section-performance" class="page-anchor section-divider">
      <div class="section-header">
        <div>
          <span class="section-kicker">Model Analytics</span>
          <h2>Performance Intelligence</h2>
        </div>
        <div class="status-badge neutral">
          <span aria-hidden="true"></span>
          Stratified Test Split (n=486)
        </div>
      </div>
    </div>
    """
)

evals = get_benchmark_evaluations()
benchmark_eval = evals["benchmark"]
active_eval = evals["active"]

render_evaluation_block(
    benchmark_eval,
    heading="Reproducible V2 Training Benchmark",
    badge_text="train_v2.py Optimal Threshold",
    chart_key="perf_bar_benchmark",
    matrix_key="perf_cm_benchmark",
)

render_evaluation_block(
    active_eval,
    heading="Active Inference Performance",
    badge_text="models/threshold_v2.txt (Live)",
    chart_key="perf_bar_active",
    matrix_key="perf_cm_active",
)

render_html(
    """
    <div class="notice-box warning wide" style="margin-top:0.75rem;">
      <div class="notice-icon" aria-hidden="true">i</div>
      <div>
        <span class="notice-kicker">Methodology &amp; Threshold Transparency</span>
        <strong>Why two sets of verified metrics are shown</strong>
        <p>
          Both evaluations run the exact same trained <code>heart_sound_cnn_v2.keras</code> model on the
          reproduced stratified random recording-level test split (<code>n = 486</code>: 387 Normal, 99 Abnormal,
          seed <code>42</code>, ROC-AUC <code>0.9581</code>; <strong>not patient-independent</strong>).
          Lowering the threshold from the original validation-F1 optimum (<code>0.6174263</code> &rarr; <strong>90.12%</strong>)
          to the active runtime threshold (<code>0.600</code> &rarr; <strong>88.68%</strong>) flips 7 true Normal
          recordings from TN to FP while keeping Abnormal Recall identical at <strong>78.79%</strong> (78 / 99).
        </p>
      </div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Section 4: About Project
# ---------------------------------------------------------------------------
steps = [
    ("01", "Heart Sound Dataset", "PhysioNet/CinC 2016 (3,240 WAVs)"),
    ("02", "Preprocessing", "2,000 Hz mono & peak normalization"),
    ("03", "Feature Extraction", "40 MFCCs × 160 padded/truncated frames"),
    ("04", "CNN V2 Model", "3-block Conv2D + BatchNorm (27,857 params)"),
    ("05", "Prediction", "Normal or Abnormal via active threshold"),
]
workflow_html = "".join(
    f"""
    <li class="pipeline-step">
      <span class="pipeline-index">{number}</span>
      <h4>{title}</h4>
      <p>{text}</p>
    </li>
    """
    for number, title, text in steps
)

render_html(
    f"""
    <div id="section-about" class="page-anchor section-divider">
      <div class="section-header">
        <div>
          <span class="section-kicker">Project Intelligence</span>
          <h2>About the Project</h2>
        </div>
        <div class="status-badge neutral">
          <span aria-hidden="true"></span>
          CSE Mini Project
        </div>
      </div>
      <div class="about-overview">
        <div class="about-copy">
          <span class="section-kicker">The Objective</span>
          <h3>AI-assisted heart sound screening</h3>
          <p>
            This project explores how digital signal processing and convolutional
            neural networks can support preliminary classification of heart sound
            recordings as Normal or Abnormal.
          </p>
        </div>
        <div class="about-pillars">
          <article>
            <span>01</span>
            <div>
              <h4>Preliminary screening</h4>
              <p>Provide a fast, repeatable digital screening interface.</p>
            </div>
          </article>
          <article>
            <span>02</span>
            <div>
              <h4>Audio understanding</h4>
              <p>Learn discriminative acoustic patterns from 40×160 MFCC representations.</p>
            </div>
          </article>
          <article>
            <span>03</span>
            <div>
              <h4>Clinical awareness</h4>
              <p>Communicate that model probabilities support screening and are not diagnoses.</p>
            </div>
          </article>
        </div>
      </div>
      <div class="pipeline-section">
        <div class="pipeline-heading">
          <span class="section-kicker">Deep Learning Pipeline</span>
          <h3>From raw sound to screening insight</h3>
        </div>
        <ol class="pipeline-list">
          {workflow_html}
        </ol>
      </div>
      <div class="info-split">
        <article class="info-panel">
          <span class="section-kicker">Technology Stack</span>
          <h4>Built for research and presentation</h4>
          <ul class="tech-list">
            <li>Python</li>
            <li>TensorFlow</li>
            <li>Keras</li>
            <li>Librosa</li>
            <li>NumPy</li>
            <li>Streamlit</li>
            <li>CNN</li>
            <li>MFCC</li>
            <li>Plotly</li>
          </ul>
        </article>
        <article class="info-panel">
          <span class="section-kicker">Dataset Information</span>
          <h4>PhysioNet/CinC Challenge 2016</h4>
          <p>
            3,240 labeled phonocardiogram WAV recordings (2,575 Normal, 665 Abnormal),
            split into stratified train (2,268), validation (486), and test (486) sets.
            Evaluation is recording-level rather than patient-independent.
          </p>
        </article>
      </div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Footer & Medical Disclaimer
# ---------------------------------------------------------------------------
render_html(
    """
    <footer class="site-footer">
      <div class="footer-top">
        <div class="footer-brand">
          <strong>HeartSound <em>AI</em></strong>
          <span>Project: Heart Sound Classification Using Deep Learning</span>
        </div>
        <p>Developed as a CSE Mini Project.</p>
      </div>
      <div class="medical-disclaimer" role="note">
        <span aria-hidden="true">i</span>
        <p>
          <strong>Medical Disclaimer</strong> &mdash;
          This application is intended for preliminary screening support only.
          It is not a medical diagnostic tool and does not replace professional
          medical examination.
        </p>
      </div>
    </footer>
    """
)


# ---------------------------------------------------------------------------
# Smooth Scroll Trigger (fires only when a nav tab or Explore Analysis is clicked)
# ---------------------------------------------------------------------------
scroll_target = st.session_state.pop("scroll_target", None)
if scroll_target:
    st.iframe(
        f"""<!DOCTYPE html><html><body style="margin:0;padding:0;overflow:hidden;">
        <script>
        (function() {{
          var targetId = "{scroll_target}";
          var tries = 0;
          function jump() {{
            var el = window.parent.document.getElementById(targetId);
            if (el) {{
              el.scrollIntoView({{ behavior: "smooth", block: "start" }});
              return;
            }}
            if (++tries < 15) setTimeout(jump, 40);
          }}
          jump();
        }})();
        </script>
        </body></html>""",
        width=1,
        height=1,
        alt="Smooth scroll navigation helper",
    )
