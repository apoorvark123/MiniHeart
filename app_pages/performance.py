"""Model Performance evaluation dashboard for HeartSound CNN V2."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.charts import build_confusion_matrix_spec, build_metrics_comparison_spec
from ui.config import (
    ACTIVE_EVAL_SNAPSHOT,
    DATASET_STATS,
    MODEL_ARCHITECTURE,
    V2_BENCHMARK_METRICS,
)
from ui.model_service import read_threshold
from ui.styles import get_palette, render_kpi_cards

palette = get_palette()

st.title("Model performance", icon=":material/monitoring:", anchor=False)
st.caption(
    "Evaluation results, architecture details, and dataset split protocol for HeartSound CNN V2."
)

# Reported V2 benchmark KPI cards (exact figures requested / README.md)
st.subheader("V2 test set benchmark", icon=":material/verified:")
render_kpi_cards(
    [
        {
            "label": "Accuracy",
            "value": f"{V2_BENCHMARK_METRICS['accuracy']:.2f}%",
            "sub": "Held-out stratified test split",
            "icon": "✓",
        },
        {
            "label": "Abnormal precision",
            "value": f"{V2_BENCHMARK_METRICS['precision']:.2f}%",
            "sub": "True abnormal / predicted abnormal",
            "icon": "◈",
        },
        {
            "label": "Abnormal recall",
            "value": f"{V2_BENCHMARK_METRICS['recall']:.2f}%",
            "sub": "True abnormal / actual abnormal",
            "icon": "∿",
        },
        {
            "label": "Abnormal F1-score",
            "value": f"{V2_BENCHMARK_METRICS['f1_score']:.2f}%",
            "sub": "Harmonic mean of precision & recall",
            "icon": "∑",
        },
    ]
)

st.info(
    "Evaluation used a **stratified random recording-level split** (70% train / 15% validation / 15% test, "
    "seed `42`) and was **not patient-independent**. Multiple recordings from the same subject or clinical "
    "site may appear across splits, so real-world performance on unseen patients may differ.",
    title="Evaluation methodology note",
    icon=":material/info:",
)

chart_col, cm_col = st.columns([1.1, 1], gap="medium")

with chart_col:
    with st.container(border=True, height="stretch"):
        st.markdown("**Metric comparison (V2 test benchmark)**")
        st.caption("Overall accuracy alongside abnormal-class precision, recall, and F1-score.")
        st.echarts_chart(
            build_metrics_comparison_spec(
                V2_BENCHMARK_METRICS["accuracy"],
                V2_BENCHMARK_METRICS["precision"],
                V2_BENCHMARK_METRICS["recall"],
                V2_BENCHMARK_METRICS["f1_score"],
                palette,
            ),
            height=310,
            alt=(
                f"Bar chart comparing V2 test metrics: Accuracy {V2_BENCHMARK_METRICS['accuracy']}%, "
                f"Precision {V2_BENCHMARK_METRICS['precision']}%, Recall {V2_BENCHMARK_METRICS['recall']}%, "
                f"and F1-score {V2_BENCHMARK_METRICS['f1_score']}%"
            ),
        )

with cm_col:
    with st.container(border=True, height="stretch"):
        try:
            active_t = read_threshold()
        except Exception:
            active_t = ACTIVE_EVAL_SNAPSHOT["threshold"]

        st.markdown(f"**Verified confusion matrix (active threshold = {active_t:.2f})**")
        st.caption(
            f"Reproduced directly on the held-out test split (`n={ACTIVE_EVAL_SNAPSHOT['test_size']}`: "
            f"{ACTIVE_EVAL_SNAPSHOT['normal_support']} Normal, {ACTIVE_EVAL_SNAPSHOT['abnormal_support']} Abnormal)."
        )
        cm = ACTIVE_EVAL_SNAPSHOT["confusion_matrix"]
        st.echarts_chart(
            build_confusion_matrix_spec(cm, palette),
            height=310,
            alt=(
                f"Confusion matrix at threshold {active_t:.2f}: "
                f"353 true negatives, 34 false positives, 21 false negatives, 78 true positives"
            ),
        )

with st.container(border=True):
    st.markdown("**Active threshold verification note**")
    st.caption(
        f"The `README.md` V2 benchmark above reports **90.12%** accuracy, **74.29%** abnormal precision, "
        f"**78.79%** abnormal recall, and **76.47%** abnormal F1-score. "
        f"Running the saved `heart_sound_cnn_v2.keras` model at the threshold currently stored in "
        f"`models/threshold_v2.txt` (`{ACTIVE_EVAL_SNAPSHOT['threshold']:.2f}`) on the reproduced test split "
        f"produces the verified confusion matrix shown above: "
        f"**{ACTIVE_EVAL_SNAPSHOT['accuracy']:.2f}%** accuracy, "
        f"**{ACTIVE_EVAL_SNAPSHOT['precision']:.2f}%** abnormal precision, "
        f"**{ACTIVE_EVAL_SNAPSHOT['recall']:.2f}%** abnormal recall, "
        f"**{ACTIVE_EVAL_SNAPSHOT['f1_score']:.2f}%** abnormal F1-score, and "
        f"**{ACTIVE_EVAL_SNAPSHOT['roc_auc']:.4f}** ROC-AUC."
    )

# Dataset & CNN architecture section
d_col, a_col = st.columns([1, 1.35], gap="medium")

with d_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Dataset summary", icon=":material/database:")
        ds_df = pd.DataFrame(
            [
                {"Property": "Dataset", "Value": DATASET_STATS["name"]},
                {"Property": "Total recordings", "Value": f"{DATASET_STATS['total_recordings']:,}"},
                {"Property": "Normal class", "Value": f"{DATASET_STATS['normal_count']:,} (79.5%)"},
                {"Property": "Abnormal class", "Value": f"{DATASET_STATS['abnormal_count']:,} (20.5%)"},
                {"Property": "Train split (70%)", "Value": f"{DATASET_STATS['train_count']:,}"},
                {"Property": "Validation split (15%)", "Value": f"{DATASET_STATS['val_count']:,}"},
                {"Property": "Test split (15%)", "Value": f"{DATASET_STATS['test_count']:,}"},
                {"Property": "Random seed", "Value": str(DATASET_STATS["seed"])},
            ]
        )
        st.dataframe(
            ds_df,
            hide_index=True,
            width="stretch",
            alt="PhysioNet CinC 2016 dataset counts and 70-15-15 stratified split summary",
        )

with a_col:
    with st.container(border=True, height="stretch"):
        st.subheader("CNN V2 architecture", icon=":material/layers:")
        st.caption(
            f"Sequential 2D CNN · Input `{MODEL_ARCHITECTURE['input_shape']}` · "
            f"Output `{MODEL_ARCHITECTURE['output_shape']}` · "
            f"**{MODEL_ARCHITECTURE['total_params']:,}** trainable/total parameters · "
            f"{MODEL_ARCHITECTURE['optimizer']}"
        )
        arch_df = pd.DataFrame(MODEL_ARCHITECTURE["layers"])
        st.dataframe(
            arch_df,
            hide_index=True,
            height=290,
            width="stretch",
            column_config={
                "layer": st.column_config.TextColumn("Layer"),
                "type": st.column_config.TextColumn("Operation"),
                "output_shape": st.column_config.TextColumn("Output shape"),
                "params": st.column_config.NumberColumn("Params", format="%d"),
                "notes": st.column_config.TextColumn("Role"),
            },
            alt="Layer-by-layer Keras architecture table for HeartSound CNN V2 with 27,857 total parameters",
        )
