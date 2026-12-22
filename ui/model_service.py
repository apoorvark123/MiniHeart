"""Preserved inference pipeline and audio inspection helpers for HeartSoundAI.

All model loading, MFCC feature extraction, and thresholding logic matches the
original app.py and train_v2.py implementation verbatim.
"""

from __future__ import annotations

import hashlib
import io
import os
import wave
from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np
import streamlit as st

from ui.config import MAX_FRAMES, MODEL_PATH, N_MFCC, SR, THRESHOLD_PATH

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass(frozen=True)
class AudioMetadata:
    filename: str
    file_size_bytes: int
    duration_seconds: float
    native_sample_rate: int
    channels: int
    total_samples_2khz: int
    sha256_short: str


@dataclass(frozen=True)
class PredictionResult:
    label: str
    abnormal_probability: float
    predicted_class_probability: float
    threshold: float
    feature_shape: tuple[int, ...]
    metadata: AudioMetadata


@st.cache_resource(show_spinner=False)
def load_model() -> Any:
    """Load the trained V2 Keras CNN model once per server process."""
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError("CNN model not found. Train the model first.")
    return tf.keras.models.load_model(MODEL_PATH)


def read_threshold() -> float:
    """Read and validate the active classification threshold from threshold_v2.txt."""
    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError("Threshold file not found. Run train_v2.py first.")

    threshold = float(THRESHOLD_PATH.read_text(encoding="utf-8").strip())
    if not 0 < threshold < 1:
        raise ValueError("Invalid classification threshold.")
    return threshold


def inspect_wav_header(file_bytes: bytes) -> tuple[int, int]:
    """Read native sample rate and channel count from a WAV payload safely."""
    try:
        with wave.open(io.BytesIO(file_bytes), "rb") as wf:
            return int(wf.getframerate()), int(wf.getnchannels())
    except Exception:
        # Fallback for non-PCM or compressed WAV variants readable by soundfile/librosa
        return 0, 1


def extract_features(file_bytes: bytes) -> np.ndarray:
    """Extract the exact MFCC tensor expected by heart_sound_cnn_v2.keras.

    Identical to the original app.py preprocessing pipeline.
    """
    audio, _ = librosa.load(
        io.BytesIO(file_bytes),
        sr=SR,
        mono=True,
    )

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


@st.cache_data(show_spinner=False, max_entries=16)
def preprocess_for_display(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Compute audio waveform, spectrograms, MFCCs, and metadata for UI display.

    Uses the exact same SR=2000 mono loading and normalization as inference.
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    native_sr, channels = inspect_wav_header(file_bytes)

    try:
        audio, loaded_sr = librosa.load(
            io.BytesIO(file_bytes),
            sr=SR,
            mono=True,
        )
    except Exception as exc:
        raise ValueError(f"Could not decode WAV audio file: {exc}") from exc

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    audio_norm = librosa.util.normalize(audio)
    duration = float(len(audio) / loaded_sr)
    digest = hashlib.sha256(file_bytes).hexdigest()[:12]

    # Exact MFCC tensor used by the CNN
    mfcc_raw = librosa.feature.mfcc(y=audio_norm, sr=SR, n_mfcc=N_MFCC)
    if mfcc_raw.shape[1] < MAX_FRAMES:
        mfcc_padded = np.pad(
            mfcc_raw,
            ((0, 0), (0, MAX_FRAMES - mfcc_raw.shape[1])),
        )
    else:
        mfcc_padded = mfcc_raw[:, :MAX_FRAMES]

    # Mel spectrogram & STFT spectrogram for clinical acoustic inspection
    mel_spec = librosa.feature.melspectrogram(
        y=audio_norm,
        sr=SR,
        n_mels=64,
        n_fft=256,
        hop_length=64,
        fmax=SR // 2,
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    stft = np.abs(librosa.stft(audio_norm, n_fft=256, hop_length=64))
    stft_db = librosa.amplitude_to_db(stft, ref=np.max)

    metadata = AudioMetadata(
        filename=filename,
        file_size_bytes=len(file_bytes),
        duration_seconds=duration,
        native_sample_rate=native_sr if native_sr > 0 else int(loaded_sr),
        channels=channels,
        total_samples_2khz=int(len(audio_norm)),
        sha256_short=digest,
    )

    return {
        "audio": audio_norm,
        "sr": int(loaded_sr),
        "mfcc_raw_frames": int(mfcc_raw.shape[1]),
        "mfcc_padded": mfcc_padded.astype("float32"),
        "mel_db": mel_db.astype("float32"),
        "stft_db": stft_db.astype("float32"),
        "metadata": metadata,
    }


def predict_heart_sound(file_bytes: bytes, metadata: AudioMetadata) -> PredictionResult:
    """Run the existing trained V2 CNN model using the exact original decision rule."""
    model = load_model()
    threshold = read_threshold()
    x = extract_features(file_bytes)

    score = float(model.predict(x, verbose=0)[0][0])
    label = "Abnormal" if score >= threshold else "Normal"
    confidence = score if label == "Abnormal" else 1.0 - score

    return PredictionResult(
        label=label,
        abnormal_probability=score,
        predicted_class_probability=confidence,
        threshold=threshold,
        feature_shape=tuple(int(d) for d in x.shape),
        metadata=metadata,
    )


def format_bytes(num_bytes: int) -> str:
    """Format a byte count concisely for recording metadata."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"
