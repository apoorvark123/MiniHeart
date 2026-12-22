import base64
import html
import io
import wave
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from backend.predictor import (
    get_benchmark_evaluations,
    get_model_status,
    predict_heart_sound,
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
    st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)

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
        ("Accuracy", "accuracy", "#0F5C6E"),
        ("Precision", "precision", "#2C7A8C"),
        ("Recall", "recall", "#1F6E52"),
        ("F1-score", "f1_score", "#9E2A3B"),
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
            textfont={"color": "#14212B", "size": 12},
        )
    )
    fig.update_layout(
        title={"text": chart_title, "font": {"size": 15, "color": "#14212B"}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=310,
        margin=dict(l=20, r=20, t=50, b=28),
        xaxis={"tickfont": {"color": "#41525F"}, "showgrid": False, "linecolor": "#DCE3E8"},
        yaxis={
            "range": [0, 110],
            "ticksuffix": "%",
            "gridcolor": "#EFF3F6",
            "tickfont": {"color": "#60717F"},
        },
        font={"family": "Inter, Segoe UI, sans-serif"},
    )
    return fig


def build_confusion_matrix_chart(matrix: list[list[int]], chart_title: str) -> go.Figure:
    matrix_fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Pred Normal", "Pred Abnormal"],
            y=["Actual Normal", "Actual Abnormal"],
            colorscale=[[0, "#F0F5F7"], [1, "#0F5C6E"]],
            text=matrix,
            texttemplate="%{text}",
            textfont={"size": 16},
            showscale=True,
        )
    )
    matrix_fig.update_layout(
        title={"text": chart_title, "font": {"size": 15, "color": "#14212B"}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=310,
        margin=dict(l=20, r=20, t=50, b=28),
        yaxis={"autorange": "reversed"},
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#14212B"},
    )
    return matrix_fig


def render_evaluation_block(eval_data: dict, heading: str, badge_text: str, chart_key: str, matrix_key: str) -> None:
    threshold = float(eval_data["threshold"])
    metric_labels = [
        ("Accuracy", "accuracy", "#0F5C6E"),
        ("Abnormal Precision", "precision", "#2C7A8C"),
        ("Abnormal Recall", "recall", "#1F6E52"),
        ("Abnormal F1-score", "f1_score", "#9E2A3B"),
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

    chart_col, matrix_col = st.columns([1.25, 0.75], gap="large")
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
    brand_col, nav_col = st.columns([0.30, 0.70], vertical_alignment="center")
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
        tab_cols = st.columns([0.72, 1.48, 1.32, 1.02], gap="small")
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
render_html('<div id="section-home" class="page-anchor home-anchor"></div>')

hero_left, hero_right = st.columns([1.12, 0.88], gap="large", vertical_alignment="center")

with hero_left:
    render_html(
        """
        <div class="hero-copy">
          <div class="eyebrow-tag">
            <span class="eyebrow-dot" aria-hidden="true"></span>
            AI Cardiology Platform
          </div>
          <h1>HeartSound <span>AI</span></h1>
          <h2>Intelligent Heart Sound Classification</h2>
          <p class="hero-lead">
            Transform heart sound recordings into rapid AI-assisted screening insights
            using advanced audio preprocessing and deep learning.
          </p>
        </div>
        """
    )
    with st.container(key="hero_cta_wrap"):
        st.button(
            "Explore Analysis  →",
            type="primary",
            key="explore_analysis_btn",
            on_click=go_to,
            args=("Heart Sound Analysis",),
        )
    render_html(
        """
        <div class="spec-row" aria-label="Supported technologies">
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
        st.markdown(
            """
            <style>
            .st-key-anatomy_3d_card {
                background: #FFFFFF;
                border: 1px solid #DCE3E8 !important;
                border-radius: 18px !important;
                padding: 0.55rem 0.55rem 0.85rem 0.55rem !important;
                box-shadow: 0 18px 42px -28px rgba(15, 92, 110, 0.30);
                overflow: hidden;
            }
            .st-key-anatomy_3d_card iframe {
                border-radius: 13px;
                display: block;
            }
            .anatomy-attribution {
                font-size: 11px;
                color: #60717F;
                padding: 6px 10px 0 10px;
                line-height: 1.35;
            }
            .anatomy-attribution a {
                color: #0F5C6E;
                text-decoration: none;
                font-weight: 500;
            }
            .anatomy-attribution a:hover {
                text-decoration: underline;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        if glb_ready:
            viewer_html = build_heart_viewer_html(heart_data_uri)
            st.iframe(
                viewer_html,
                width="stretch",
                height=420,
                alt="Interactive 3D anatomical human heart model with orbit rotation and zoom",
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
            <div class="anatomy-caption" style="padding:10px 10px 0 10px;">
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

left, right = st.columns([1.2, 0.8], gap="large")

with left:
    with st.container(key="upload_panel", border=True):
        render_html(
            """
            <div class="panel-heading">
              <span class="panel-index">01</span>
              <div>
                <span class="panel-kicker">Audio Source</span>
                <h3>Upload recording</h3>
              </div>
            </div>
            """
        )

        uploaded = st.file_uploader(
            "Upload WAV heart sound recording",
            type=["wav"],
            label_visibility="collapsed",
            key="heart_sound_upload",
        )

        if uploaded:
            duration = get_duration(uploaded)
            safe_name = html.escape(uploaded.name)
            render_html(
                f"""
                <div class="audio-file-card">
                  <div class="audio-file-icon" aria-hidden="true">
                    <svg viewBox="0 0 20 20" fill="none">
                      <path d="M10 3v10.5M10 13.5c0 1.4-1.1 2.5-2.5 2.5S5 14.9 5 13.5 6.1 11 7.5 11s2.5 1.1 2.5 2.5ZM10 5l6-1.5v8M16 11.5c0 1.4-1.1 2.5-2.5 2.5S11 12.9 11 11.5 12.1 9 13.5 9s2.5 1.1 2.5 2.5Z" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                  </div>
                  <div class="audio-file-info">
                    <span class="file-kicker">WAV Recording</span>
                    <strong>{safe_name}</strong>
                    <span class="file-meta">{file_size(uploaded.size)} &middot; {duration_text(duration)}</span>
                  </div>
                  <div class="verified-mark" aria-label="File loaded">
                    <svg viewBox="0 0 16 16" fill="none">
                      <path d="M3.5 8.5l3 3 6-6.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                  </div>
                </div>
                """
            )
            st.audio(
                uploaded,
                format="audio/wav",
                alt=f"Audio playback for uploaded recording {uploaded.name}",
            )

            bars = "".join(
                f'<i style="height:{14 + ((n * 23) % 44)}px;animation-delay:{n * 0.035:.3f}s"></i>'
                for n in range(44)
            )
            render_html(f'<div class="waveform" aria-hidden="true">{bars}</div>')

            if st.button("Remove recording", width="stretch"):
                st.session_state.pop("heart_sound_upload", None)
                st.rerun()
        else:
            render_html(
                """
                <div class="upload-guide">
                  <div class="upload-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none">
                      <path d="M12 16V4m0 0-4.5 4.5M12 4l4.5 4.5M4 17v1a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                  </div>
                  <h4>Drop your WAV recording here</h4>
                  <p>or use Browse files above</p>
                  <span class="dropzone-spec">SUPPORTED: .WAV &middot; MAX 200 MB</span>
                </div>
                """
            )

with right:
    with st.container(key="result_panel", border=True):
        render_html(
            """
            <div class="panel-heading">
              <span class="panel-index secondary">02</span>
              <div>
                <span class="panel-kicker">AI Engine</span>
                <h3>Screening result</h3>
              </div>
            </div>
            """
        )

        predict_clicked = st.button(
            "Predict Heart Sound",
            type="primary",
            width="stretch",
            disabled=uploaded is None,
            key="predict_heart_sound_btn",
        )

        if predict_clicked:
            result = None
            pred_error = None
            with st.spinner("Analyzing cardiac signal — preprocessing, extracting MFCCs, running CNN V2 inference"):
                try:
                    result = predict_heart_sound(uploaded)
                except Exception as exc:
                    pred_error = str(exc)

            if pred_error is not None:
                safe_err = html.escape(pred_error)
                render_html(
                    f"""
                    <div class="notice-box warning">
                      <div class="notice-icon" aria-hidden="true">!</div>
                      <div>
                        <span class="notice-kicker">Audio Processing Error</span>
                        <strong>Could not analyze this recording</strong>
                        <p>{safe_err}</p>
                      </div>
                    </div>
                    """
                )
            elif result is None:
                render_html(
                    """
                    <div class="notice-box warning">
                      <div class="notice-icon" aria-hidden="true">i</div>
                      <div>
                        <span class="notice-kicker">Backend Connection</span>
                        <strong>Model integration required</strong>
                        <p>The trained CNN is not connected. Verify models/heart_sound_cnn_v2.keras and models/threshold_v2.txt exist.</p>
                      </div>
                    </div>
                    """
                )
            else:
                label = str(result["label"]).strip().upper()
                confidence = max(0.0, min(float(result["confidence"]), 1.0))
                abn_prob = max(0.0, min(float(result.get("abnormal_probability", confidence)), 1.0))
                threshold = float(result.get("threshold", 0.60))
                is_normal = label == "NORMAL"
                kind = "normal" if is_normal else "abnormal"
                accent = "#1F6E52" if is_normal else "#9E2A3B"
                explanation = (
                    f"Abnormal probability: {abn_prob:.2%} (below active threshold {threshold:.3f}). "
                    "Experimental model output — not diagnostic certainty."
                    if is_normal
                    else f"Abnormal probability: {abn_prob:.2%} (at or above active threshold {threshold:.3f}). "
                    "Experimental model output — not diagnostic certainty."
                )

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=confidence * 100,
                        number={"suffix": "%", "font": {"color": accent, "size": 34}},
                        gauge={
                            "axis": {"range": [0, 100], "visible": False},
                            "bar": {"color": accent, "thickness": 0.22},
                            "bgcolor": "#EFF3F6",
                            "borderwidth": 0,
                        },
                        title={
                            "text": "PREDICTED CLASS SCORE",
                            "font": {"size": 11, "color": "#60717F"},
                        },
                    )
                )
                gauge.update_layout(
                    height=200,
                    margin=dict(l=20, r=20, t=28, b=8),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Inter, Segoe UI, sans-serif"},
                )

                render_html(
                    f"""
                    <div class="prediction-result {kind}">
                      <div class="result-kicker"><span aria-hidden="true"></span>Classification complete</div>
                      <span class="result-meta-label">Predicted result</span>
                      <h4>{label}</h4>
                    </div>
                    """
                )
                st.plotly_chart(
                    gauge,
                    width="stretch",
                    config={"displayModeBar": False},
                    key="prediction_gauge_chart",
                    alt=f"Predicted class {label} with model score {confidence*100:.1f}% and abnormal probability {abn_prob*100:.1f}%",
                )
                render_html(
                    f'<div class="result-explanation {kind}">{html.escape(explanation)}</div>'
                )
        else:
            render_html(
                """
                <div class="awaiting-state">
                  <div class="awaiting-icon" aria-hidden="true">
                    <svg viewBox="0 0 28 28" fill="none">
                      <path d="M2 14h6l2.5-6 4 12 3-8 2 2h6.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                  </div>
                  <h4>Ready for analysis</h4>
                  <p>Upload a WAV recording to activate prediction.</p>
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
