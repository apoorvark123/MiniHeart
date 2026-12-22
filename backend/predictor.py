"""MiniHeart backend adapter connected to the existing HeartSound CNN V2 model.

Preserves the exact preprocessing, model loading, and thresholding logic from
the original HeartSoundProject app.py and train_v2.py.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "heart_sound_cnn_v2.keras"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold_v2.txt"

# Exact preprocessing constants matching train_v2.py and original app.py
SR = 2000
N_MFCC = 40
MAX_FRAMES = 160

# Verified evaluation results reproduced on the exact train_v2.py stratified
# held-out test split (n=486: 387 Normal, 99 Abnormal, seed=42, ROC-AUC=0.9581).
V2_BENCHMARK_EVAL: dict[str, Any] = {
    "name": "Reproducible V2 Training Benchmark",
    "threshold": 0.6174263,
    "accuracy": 0.901235,
    "precision": 0.742857,
    "recall": 0.787879,
    "f1_score": 0.764706,
    "roc_auc": 0.958108,
    "test_size": 486,
    "normal_support": 387,
    "abnormal_support": 99,
    "confusion_matrix": [[360, 27], [21, 78]],
    "note": "Validation-F1 optimal threshold produced by train_v2.py.",
}

ACTIVE_INFERENCE_EVAL: dict[str, Any] = {
    "name": "Active Inference Performance",
    "threshold": 0.600,
    "accuracy": 0.886831,
    "precision": 0.696429,
    "recall": 0.787879,
    "f1_score": 0.739336,
    "roc_auc": 0.958108,
    "test_size": 486,
    "normal_support": 387,
    "abnormal_support": 99,
    "confusion_matrix": [[353, 34], [21, 78]],
    "note": "Performance at the active threshold currently saved in models/threshold_v2.txt.",
}


@st.cache_resource(show_spinner=False)
def load_model() -> Any:
    """Load the trained V2 Keras CNN model once per server process."""
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"CNN model not found: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)


MODEL_LOADER = load_model
MODEL = MODEL_PATH if MODEL_PATH.exists() else None


def read_threshold() -> float:
    """Read and validate the active classification threshold from threshold_v2.txt."""
    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(f"Threshold file not found: {THRESHOLD_PATH}")
    threshold = float(THRESHOLD_PATH.read_text(encoding="utf-8").strip())
    if not 0 < threshold < 1:
        raise ValueError(f"Invalid classification threshold: {threshold}")
    return threshold


def get_model_status() -> str:
    """Return 'Connected' when the trained V2 model and threshold are present."""
    if not MODEL_PATH.exists() or not THRESHOLD_PATH.exists():
        return "Not connected"
    try:
        read_threshold()
    except Exception:
        return "Not connected"
    return "Connected" if callable(MODEL_LOADER) else "Not connected"


def extract_features(file_bytes: bytes) -> np.ndarray:
    """Extract the exact MFCC feature tensor expected by heart_sound_cnn_v2.keras.

    Matches the original app.py preprocessing pipeline verbatim.
    """
    if not file_bytes:
        raise ValueError("Audio file is empty.")

    try:
        audio, _ = librosa.load(
            io.BytesIO(file_bytes),
            sr=SR,
            mono=True,
        )
    except Exception as exc:
        raise ValueError(f"Could not decode WAV audio file: {exc}") from exc

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    audio = librosa.util.normalize(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SR,
        n_mfcc=N_MFCC,
    )

    if mfcc.shape[1] < MAX_FRAMES:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, MAX_FRAMES - mfcc.shape[1])),
        )
    else:
        mfcc = mfcc[:, :MAX_FRAMES]

    return mfcc.T.astype("float32")[np.newaxis, ..., np.newaxis]


def predict_heart_sound(audio_file: Any) -> dict[str, Any] | None:
    """Run real V2 CNN inference on an uploaded WAV file-like object or bytes.

    Returns:
        {
            "label": "Normal" | "Abnormal",
            "confidence": float,            # model output for predicted class
            "abnormal_probability": float,  # raw sigmoid output P(Abnormal)
            "threshold": float,             # active threshold from threshold_v2.txt
            "feature_shape": tuple[int, ...],
        }
    """
    if not MODEL_PATH.exists() or not THRESHOLD_PATH.exists():
        return None

    file_bytes = (
        audio_file
        if isinstance(audio_file, (bytes, bytearray))
        else audio_file.getvalue()
    )

    model = load_model()
    threshold = read_threshold()
    x = extract_features(bytes(file_bytes))

    score = float(model.predict(x, verbose=0)[0][0])
    label = "Abnormal" if score >= threshold else "Normal"
    confidence = score if label == "Abnormal" else 1.0 - score

    return {
        "label": label,
        "confidence": confidence,
        "abnormal_probability": score,
        "threshold": threshold,
        "feature_shape": tuple(int(d) for d in x.shape),
    }


def get_model_performance() -> dict[str, Any]:
    """Return the verified reproducible V2 training benchmark metrics."""
    return dict(V2_BENCHMARK_EVAL)


def get_benchmark_evaluations() -> dict[str, dict[str, Any]]:
    """Return both verified V2 evaluation snapshots for side-by-side display."""
    return {
        "benchmark": dict(V2_BENCHMARK_EVAL),
        "active": dict(ACTIVE_INFERENCE_EVAL),
    }
