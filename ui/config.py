"""Central configuration, verified metrics, and metadata for HeartSoundAI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = BASE_DIR / "data"

MODEL_PATH = MODELS_DIR / "heart_sound_cnn_v2.keras"
THRESHOLD_PATH = MODELS_DIR / "threshold_v2.txt"

LOGO_LIGHT = str(ASSETS_DIR / "heartsound_logo.svg")
LOGO_DARK = str(ASSETS_DIR / "heartsound_logo_dark.svg")
ICON_PATH = str(ASSETS_DIR / "heartsound_icon.svg")

# Exact preprocessing constants matching train_v2.py and original app.py
SR = 2000
N_MFCC = 40
MAX_FRAMES = 160

# Official V2 test benchmark figures from README.md (reported by project author)
V2_BENCHMARK_METRICS = {
    "accuracy": 90.12,
    "precision": 74.29,
    "recall": 78.79,
    "f1_score": 76.47,
}

# Verified live evaluation on the reproduced stratified test split (n=486, seed=42)
# using the active runtime threshold currently saved in models/threshold_v2.txt (0.60).
ACTIVE_EVAL_SNAPSHOT = {
    "threshold": 0.60,
    "test_size": 486,
    "normal_support": 387,
    "abnormal_support": 99,
    "accuracy": 88.68,
    "precision": 69.64,
    "recall": 78.79,
    "f1_score": 73.93,
    "roc_auc": 0.9581,
    "normal_precision": 94.39,
    "normal_recall": 91.21,
    "normal_f1": 92.77,
    # Rows = actual [Normal, Abnormal], Cols = predicted [Normal, Abnormal]
    "confusion_matrix": [[353, 34], [21, 78]],
}

# Verified dataset counts (PhysioNet/CinC Challenge 2016 prepared in data/)
DATASET_STATS = {
    "name": "PhysioNet/CinC Challenge 2016",
    "total_recordings": 3240,
    "normal_count": 2575,
    "abnormal_count": 665,
    "train_count": 2268,
    "val_count": 486,
    "test_count": 486,
    "split_ratio": "70% / 15% / 15%",
    "seed": 42,
}

# Actual inspected architecture of models/heart_sound_cnn_v2.keras (27,857 parameters)
MODEL_ARCHITECTURE = {
    "name": "HeartSound CNN V2",
    "input_shape": "(160, 40, 1)",
    "output_shape": "(1,)",
    "total_params": 27857,
    "optimizer": "Adam (lr=0.0005)",
    "loss": "Binary cross-entropy",
    "regularization": "BatchNorm, L2 (0.001), Dropout (0.40)",
    "class_weighting": "Balanced class weights",
    "layers": [
        {"layer": "Input", "type": "InputLayer", "output_shape": "(160, 40, 1)", "params": 0, "notes": "Normalized MFCC matrix"},
        {"layer": "conv2d", "type": "Conv2D (16, 3x3)", "output_shape": "(160, 40, 16)", "params": 144, "notes": "Same padding, no bias"},
        {"layer": "batch_normalization", "type": "BatchNormalization", "output_shape": "(160, 40, 16)", "params": 64, "notes": "Feature stabilization"},
        {"layer": "activation", "type": "ReLU", "output_shape": "(160, 40, 16)", "params": 0, "notes": "Non-linearity"},
        {"layer": "max_pooling2d", "type": "MaxPooling2D (2x2)", "output_shape": "(80, 20, 16)", "params": 0, "notes": "Spatial downsampling"},
        {"layer": "conv2d_1", "type": "Conv2D (32, 3x3)", "output_shape": "(80, 20, 32)", "params": 4608, "notes": "Same padding, no bias"},
        {"layer": "batch_normalization_1", "type": "BatchNormalization", "output_shape": "(80, 20, 32)", "params": 128, "notes": "Feature stabilization"},
        {"layer": "activation_1", "type": "ReLU", "output_shape": "(80, 20, 32)", "params": 0, "notes": "Non-linearity"},
        {"layer": "max_pooling2d_1", "type": "MaxPooling2D (2x2)", "output_shape": "(40, 10, 32)", "params": 0, "notes": "Spatial downsampling"},
        {"layer": "conv2d_2", "type": "Conv2D (64, 3x3)", "output_shape": "(40, 10, 64)", "params": 18432, "notes": "L2 regularization (0.001)"},
        {"layer": "batch_normalization_2", "type": "BatchNormalization", "output_shape": "(40, 10, 64)", "params": 256, "notes": "Feature stabilization"},
        {"layer": "activation_2", "type": "ReLU", "output_shape": "(40, 10, 64)", "params": 0, "notes": "Non-linearity"},
        {"layer": "global_average_pooling2d", "type": "GlobalAveragePooling2D", "output_shape": "(64,)", "params": 0, "notes": "Reduces overfitting"},
        {"layer": "dense", "type": "Dense (64, ReLU)", "output_shape": "(64,)", "params": 4160, "notes": "L2 regularization (0.001)"},
        {"layer": "dropout", "type": "Dropout (0.40)", "output_shape": "(64,)", "params": 0, "notes": "Regularization"},
        {"layer": "dense_1", "type": "Dense (1, Sigmoid)", "output_shape": "(1,)", "params": 65, "notes": "Abnormality probability"},
    ],
}

TECHNOLOGIES = [
    ("Python", "Core runtime & pipeline orchestration", ":material/code:"),
    ("TensorFlow", "Deep learning execution & model serving", ":material/neurology:"),
    ("Keras", "Sequential 2D CNN architecture & loading", ":material/layers:"),
    ("Librosa", "PCG loading, normalization & MFCC extraction", ":material/graphic_eq:"),
    ("NumPy", "Numerical array shaping & padding", ":material/calculate:"),
    ("Streamlit", "Interactive clinical web dashboard", ":material/dashboard:"),
    ("CNN", "Spatial-temporal pattern recognition", ":material/grid_view:"),
    ("MFCC", "40-coefficient acoustic feature matrices", ":material/equalizer:"),
]

SAMPLE_RECORDINGS = [
    {
        "label": "Sample normal PCG (e00569.wav)",
        "path": DATA_DIR / "Normal" / "e00569.wav",
        "note": "Dataset recording from PhysioNet/CinC 2016 (Normal class)",
    },
    {
        "label": "Sample abnormal PCG (a0191.wav)",
        "path": DATA_DIR / "Abnormal" / "a0191.wav",
        "note": "Dataset recording from PhysioNet/CinC 2016 (Abnormal class)",
    },
]
