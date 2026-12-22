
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
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

# Configuration
SR = 2000
N_MFCC = 40
MAX_FRAMES = 160

LABELS = {
    "Normal": 0,
    "Abnormal": 1
}

# Extract MFCC features
def features(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)

    if len(audio) == 0:
        raise ValueError("Empty audio: " + path)

    audio = librosa.util.normalize(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SR,
        n_mfcc=N_MFCC
    )

    if mfcc.shape[1] < MAX_FRAMES:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, MAX_FRAMES - mfcc.shape[1]))
        )
    else:
        mfcc = mfcc[:, :MAX_FRAMES]

    return mfcc.T.astype("float32")


# Load dataset
X, y = [], []

for label, target in LABELS.items():

    files = glob.glob(
        os.path.join("data", label, "*.wav")
    )

    print(label, "files:", len(files))

    for file in files:
        try:
            X.append(features(file))
            y.append(target)
        except Exception as e:
            print("Skipped", file, e)

if len(X) < 10 or len(set(y)) < 2:
    raise SystemExit(
        "Need at least 10 usable WAV files and both classes."
    )

X = np.array(X)[..., np.newaxis]
y = np.array(y)

print("Feature shape:", X.shape)

# Split dataset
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

# Balance class contribution during training
classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("Class weights:", class_weights)

# Build CNN
model = models.Sequential([
    layers.Input(shape=(MAX_FRAMES, N_MFCC, 1)),

    layers.Conv2D(
        16, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(64, activation="relu"),

    layers.Dropout(0.30),

    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Early stopping
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )
]

# Train CNN
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=16,
    callbacks=callbacks,
    class_weight=class_weights
)


# Tune threshold using validation data only
from sklearn.metrics import precision_recall_curve

val_prob = model.predict(X_val, verbose=0).ravel()

precision, recall, thresholds = precision_recall_curve(
    y_val, val_prob
)

f1_values = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-8)
)

best_index = np.argmax(f1_values)
best_threshold = float(thresholds[best_index])

print("\nSelected validation threshold:", best_threshold)
print("Validation F1:", f1_values[best_index])

# Evaluate on untouched test data
test_prob = model.predict(X_test, verbose=0).ravel()

pred = (test_prob >= best_threshold).astype(int)

print("\nFINAL MODEL EVALUATION")

print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, zero_division=0))
print("Recall:", recall_score(y_test, pred, zero_division=0))
print("F1-score:", f1_score(y_test, pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    pred,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

# Save model and selected threshold
os.makedirs("models", exist_ok=True)

model.save("models/heart_sound_cnn.keras")

with open("models/threshold.txt", "w") as f:
    f.write(str(best_threshold))

print("\nCNN model and threshold saved successfully!")

