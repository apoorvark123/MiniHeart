"""Central configuration and label definitions for heart sound classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_MODEL_PATH = MODELS_DIR / "heart_model.keras"
DEFAULT_FEATURE_CONFIG_PATH = MODELS_DIR / "feature_config.json"
DEFAULT_MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_FEATURES_FILE = FEATURES_DIR / "features.npz"
DEFAULT_METADATA_CSV = FEATURES_DIR / "metadata.csv"
DEFAULT_SPLITS_FILE = FEATURES_DIR / "splits.npz"

# Canonical binary label mapping.
# PhysioNet/CinC 2016 REFERENCE.csv uses -1 for Normal and +1 for Abnormal.
LABEL_MAP: Dict[int, str] = {
    0: "Normal",
    1: "Abnormal",
}
LABEL_TO_INDEX: Dict[str, int] = {
    "normal": 0,
    "0": 0,
    "-1": 0,
    "abnormal": 1,
    "1": 1,
    "+1": 1,
}
POSITIVE_CLASS_INDEX = 1
POSITIVE_CLASS_NAME = LABEL_MAP[POSITIVE_CLASS_INDEX]

DISCLAIMER = (
    "This prototype is for preliminary screening research only and cannot "
    "replace professional medical diagnosis."
)


@dataclass
class ProjectConfig:
    """Audio, feature extraction, splitting, and training configuration."""

    # Audio standardization (PhysioNet/CinC 2016 recordings are 2000 Hz)
    sample_rate: int = 2000
    duration_seconds: float = 5.0
    pad_crop_mode: str = "center"  # "center" or "start"
    peak_normalize_audio: bool = True

    # Time-frequency transform parameters
    # At 2000 Hz: n_fft=256 (128 ms window), hop_length=64 (32 ms hop)
    n_fft: int = 256
    hop_length: int = 64
    fmin: float = 20.0
    fmax: float = 800.0

    # Feature dimensions
    n_mels: int = 64
    n_mfcc: int = 40
    normalize_features: str = "per_sample_zscore"  # "per_sample_zscore" or "none"

    # Dataset split (70% train / 15% val / 15% test)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    # Training hyperparameters
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 1e-3
    dropout_rate: float = 0.30
    early_stopping_patience: int = 8
    reduce_lr_patience: int = 4
    use_class_weights: bool = True
    decision_threshold: float = 0.50

    @property
    def target_num_samples(self) -> int:
        return int(round(self.sample_rate * self.duration_seconds))

    @property
    def expected_frames(self) -> int:
        # Matches librosa default center=True STFT framing: 1 + floor(N / hop_length)
        return 1 + (self.target_num_samples // self.hop_length)

    @property
    def log_mel_input_shape(self) -> Tuple[int, int, int]:
        return (self.n_mels, self.expected_frames, 1)

    @property
    def mfcc_input_shape(self) -> Tuple[int, int, int]:
        return (self.n_mfcc, self.expected_frames, 1)

    def input_shape_for(self, feature_type: str) -> Tuple[int, int, int]:
        if feature_type == "log_mel":
            return self.log_mel_input_shape
        if feature_type == "mfcc":
            return self.mfcc_input_shape
        raise ValueError(
            f"Unsupported feature_type '{feature_type}'. Expected 'log_mel' or 'mfcc'."
        )

    def to_feature_config_dict(self) -> Dict[str, Any]:
        """Serializable feature contract saved for backend integration."""
        data = asdict(self)
        data.update(
            {
                "target_num_samples": self.target_num_samples,
                "expected_frames": self.expected_frames,
                "log_mel_input_shape": list(self.log_mel_input_shape),
                "mfcc_input_shape": list(self.mfcc_input_shape),
                "label_map": {str(k): v for k, v in LABEL_MAP.items()},
                "positive_class_index": POSITIVE_CLASS_INDEX,
                "positive_class_name": POSITIVE_CLASS_NAME,
                "disclaimer": DISCLAIMER,
            }
        )
        return data

    def save(self, path: Path | str = DEFAULT_FEATURE_CONFIG_PATH) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_feature_config_dict(), fh, indent=2)
        return out_path

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_FEATURE_CONFIG_PATH) -> "ProjectConfig":
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


def ensure_directories() -> None:
    """Create standard project directories if they do not exist."""
    for directory in (
        PROCESSED_DATA_DIR,
        FEATURES_DIR,
        MODELS_DIR,
        RESULTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
