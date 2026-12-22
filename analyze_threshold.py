
import os
import glob
import numpy as np
import librosa
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

SR = 2000
N_MFCC = 40
MAX_FRAMES = 160

MODEL_PATH = "models/heart_sound_cnn_v2.keras"


def extract_features(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)

    if len(audio) == 0:
        raise ValueError(f"Empty audio: {path}")

    audio = librosa.util.normalize(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SR,
        n_mfcc=N_MFCC
    )

    frames = mfcc.shape[1]

    if frames < MAX_FRAMES:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, MAX_FRAMES - frames))
        )
    else:
        mfcc = mfcc[:, :MAX_FRAMES]

    return mfcc.T.astype("float32")


print("Loading dataset...")

X, y = [], []

for label, target in {"Normal": 0, "Abnormal": 1}.items():
    files = glob.glob(os.path.join("data", label, "*.wav"))

    print(f"{label}: {len(files)} files")

    for file in files:
        X.append(extract_features(file))
        y.append(target)

X = np.array(X, dtype="float32")[..., np.newaxis]
y = np.array(y, dtype="int32")

print("Recreating original validation split...")

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Loading V2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Predicting validation probabilities...")

probabilities = model.predict(X_val, verbose=1).flatten()

thresholds = [
    0.45, 0.50, 0.55, 0.60,
    0.6174263, 0.65, 0.70, 0.75
]

print("\nVALIDATION THRESHOLD COMPARISON")
print("-" * 90)
print(
    f"{'Threshold':<12}{'Accuracy':<12}"
    f"{'Precision':<12}{'Recall':<12}{'F1':<12}"
)
print("-" * 90)

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print(
        f"{threshold:<12.4f}"
        f"{accuracy:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
    )

print("\nConfusion matrices:")

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)
    print(f"\nThreshold: {threshold:.4f}")
    print(confusion_matrix(y_val, predictions))

print("\nAnalysis completed.")
print("Do not change threshold_v2.txt yet.")
