
import glob
import numpy as np
import librosa
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

SR = 2000
N_MFCC = 40
MAX_FRAMES = 160
THRESHOLD = float(open("models/threshold_v2.txt").read())

model = tf.keras.models.load_model(
    "models/heart_sound_cnn_v2.keras"
)

def extract_features(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)

    if len(audio) == 0:
        raise ValueError("Empty audio")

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

    return mfcc.T.astype("float32")[None, ..., None]

all_scores = []
all_labels = []

for folder, actual_label in [
    ("Normal", 0),
    ("Abnormal", 1)
]:
    files = glob.glob(f"data/{folder}/*.wav")

    print(f"\nChecking {folder}: {len(files)} files")

    correct = 0

    for path in files:
        try:
            x = extract_features(path)
            score = float(model.predict(x, verbose=0)[0][0])
            prediction = int(score >= THRESHOLD)

            all_scores.append(score)
            all_labels.append(actual_label)

            if prediction == actual_label:
                correct += 1

        except Exception as e:
            print("Skipped:", path, e)

    print("Correct:", correct, "/", len(files))

all_scores = np.array(all_scores)
all_labels = np.array(all_labels)

predictions = (all_scores >= THRESHOLD).astype(int)

print("\nThreshold:", THRESHOLD)
print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, predictions))

print("\nClassification Report:")
print(classification_report(
    all_labels,
    predictions,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

for label, name in [(0, "Normal"), (1, "Abnormal")]:
    scores = all_scores[all_labels == label]

    print(f"\n{name} probability statistics:")
    print("Minimum:", round(float(scores.min()), 4))
    print("Maximum:", round(float(scores.max()), 4))
    print("Mean:", round(float(scores.mean()), 4))
    print("Median:", round(float(np.median(scores)), 4))
