"""Reusable inference helper for integrating the trained heart sound CNN into a backend."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Optional

import tensorflow as tf

from src.config import (
    DEFAULT_FEATURE_CONFIG_PATH,
    DEFAULT_MODEL_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DISCLAIMER,
    LABEL_MAP,
    POSITIVE_CLASS_INDEX,
    POSITIVE_CLASS_NAME,
    ProjectConfig,
)
from src.feature_extraction import prepare_model_input


@dataclass
class HeartModelBundle:
    """Loaded Keras model paired with its exact feature config and inference metadata."""

    model: tf.keras.Model
    config: ProjectConfig
    feature_type: str
    decision_threshold: float
    model_path: Path


def load_heart_model_bundle(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    feature_config_path: Path | str = DEFAULT_FEATURE_CONFIG_PATH,
    metadata_path: Optional[Path | str] = DEFAULT_MODEL_METADATA_PATH,
) -> HeartModelBundle:
    """Load the saved model, feature configuration, and decision threshold once at startup."""
    m_path = Path(model_path)
    if not m_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at '{m_path}'. Train the model first using `python -m src.train`."
        )

    c_path = Path(feature_config_path)
    if not c_path.is_file():
        raise FileNotFoundError(
            f"Feature config not found at '{c_path}'. Run feature extraction/training first."
        )

    cfg = ProjectConfig.from_json(c_path)
    feature_type = "log_mel"
    threshold = cfg.decision_threshold

    if metadata_path is not None and Path(metadata_path).is_file():
        with Path(metadata_path).open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        feature_type = str(meta.get("feature_type", feature_type))
        threshold = float(meta.get("decision_threshold", threshold))

    model = tf.keras.models.load_model(str(m_path))
    return HeartModelBundle(
        model=model,
        config=cfg,
        feature_type=feature_type,
        decision_threshold=threshold,
        model_path=m_path,
    )


def predict_heart_sound(
    wav_path: Path | str,
    bundle: Optional[HeartModelBundle] = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    feature_config_path: Path | str = DEFAULT_FEATURE_CONFIG_PATH,
    metadata_path: Optional[Path | str] = DEFAULT_MODEL_METADATA_PATH,
    threshold: Optional[float] = None,
) -> Dict[str, object]:
    """Predict Normal vs Abnormal for a single WAV recording.

    Returns a JSON-serializable dictionary containing:
      - label: "Normal" or "Abnormal"
      - label_index: 0 (Normal) or 1 (Abnormal)
      - probability_abnormal: raw sigmoid output P(Abnormal | audio)
      - confidence: probability of the predicted class
      - positive_class: "Abnormal"
      - disclaimer: preliminary screening research warning
    """
    active_bundle = bundle or load_heart_model_bundle(
        model_path=model_path,
        feature_config_path=feature_config_path,
        metadata_path=metadata_path,
    )
    active_threshold = (
        float(threshold) if threshold is not None else active_bundle.decision_threshold
    )

    model_input = prepare_model_input(
        wav_path=wav_path,
        config=active_bundle.config,
        feature_type=active_bundle.feature_type,
    )
    prob_abnormal = float(active_bundle.model.predict(model_input, verbose=0).reshape(-1)[0])
    label_index = POSITIVE_CLASS_INDEX if prob_abnormal >= active_threshold else 0
    label_name = LABEL_MAP[label_index]
    confidence = prob_abnormal if label_index == POSITIVE_CLASS_INDEX else (1.0 - prob_abnormal)

    return {
        "wav_path": str(wav_path),
        "label": label_name,
        "label_index": label_index,
        "probability_abnormal": round(prob_abnormal, 6),
        "confidence": round(confidence, 6),
        "threshold": active_threshold,
        "feature_type": active_bundle.feature_type,
        "positive_class": POSITIVE_CLASS_NAME,
        "input_shape": list(model_input.shape[1:]),
        "disclaimer": DISCLAIMER,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference on a single heart sound WAV recording."
    )
    parser.add_argument("wav_path", type=Path, help="Path to input WAV file.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_MODEL_METADATA_PATH)
    parser.add_argument("--threshold", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_heart_sound(
        wav_path=args.wav_path,
        model_path=args.model,
        feature_config_path=args.feature_config,
        metadata_path=args.metadata,
        threshold=args.threshold,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
