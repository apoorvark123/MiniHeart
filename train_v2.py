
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
    confusion_matrix,
    classification_report
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models, regularizers

# ---------------- CONFIGURATION ----------------

SR = 2000
N_MFCC = 40
MAX_FRAMES = 160
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

LABELS = {"Normal": 0, "Abnormal": 1}

# ---------------- FEATURE EXTRACTION ----------------

def extract_features(path):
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

# ---------------- LOAD DATASET ----------------

X, y = [], []

for label, target in LABELS.items():
    files = glob.glob(os.path.join("data", label, "*.wav"))

    print(label, "recordings:", len(files))

    for file in files:
        try:
            X.append(extract_features(file))
            y.append(target)
        except Exception as e:
            print("Skipped:", file, e)

X = np.array(X, dtype="float32")[..., np.newaxis]
y = np.array(y, dtype="int32")

if len(X) == 0 or len(np.unique(y)) != 2:
    raise SystemExit("Dataset must contain both classes.")

print("\nDataset shape:", X.shape)

# ---------------- DATA SPLITTING ----------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# ---------------- CLASS WEIGHTS ----------------

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("Class weights:", class_weights)

# ---------------- IMPROVED CNN ----------------

model = models.Sequential([
    layers.Input(shape=(MAX_FRAMES, N_MFCC, 1)),

    layers.Conv2D(
        16, (3, 3),
        padding="same",
        use_bias=False
    ),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        32, (3, 3),
        padding="same",
        use_bias=False
    ),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        64, (3, 3),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(0.001)
    ),
    layers.BatchNormalization(),
    layers.Activation("relu"),

    layers.GlobalAveragePooling2D(),

    layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=regularizers.l2(0.001)
    ),

    layers.Dropout(0.40),

    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# ---------------- CALLBACKS ----------------

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    )
]

# ---------------- TRAIN ----------------

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=40,
    batch_size=16,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ---------------- THRESHOLD TUNING ----------------

val_prob = model.predict(X_val, verbose=0).ravel()

# Select threshold using validation F1 only
from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(
    y_val, val_prob
)

f1_values = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-8)
)

best_index = int(np.argmax(f1_values))
best_threshold = float(thresholds[best_index])

print("\nSelected threshold:", best_threshold)
print("Validation F1:", f1_values[best_index])

# ---------------- FINAL TEST ----------------

test_prob = model.predict(X_test, verbose=0).ravel()

test_pred = (test_prob >= best_threshold).astype(int)

print("\n========== V2 TEST RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, test_pred))
print("Precision:", precision_score(y_test, test_pred, zero_division=0))
print("Recall:", recall_score(y_test, test_pred, zero_division=0))
print("F1-score:", f1_score(y_test, test_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_pred,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

# ---------------- SAVE V2 MODEL ----------------

os.makedirs("models", exist_ok=True)

model.save("models/heart_sound_cnn_v2.keras")

with open("models/threshold_v2.txt", "w") as f:
    f.write(str(best_threshold))

print("\nV2 model and threshold saved successfully!")