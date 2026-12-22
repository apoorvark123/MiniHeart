
import glob
import numpy as np
import tensorflow as tf
import librosa
from sklearn.metrics import classification_report, confusion_matrix

SR = 2000
N_MFCC = 40
MAX_FRAMES = 160

model = tf.keras.models.load_model("models/heart_sound_cnn.keras")
threshold = float(open("models/threshold.txt").read().strip())

def extract_features(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    audio = librosa.util.normalize(audio)

    mfcc = librosa.feature.mfcc(
        y=audio, sr=SR, n_mfcc=N_MFCC
    )

    if mfcc.shape[1] < MAX_FRAMES:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, MAX_FRAMES - mfcc.shape[1]))
        )
    else:
        mfcc = mfcc[:, :MAX_FRAMES]

    return mfcc.T.astype("float32")[None, ..., None]

normal_files = glob.glob("data/Normal/*.wav")
abnormal_files = glob.glob("data/Abnormal/*.wav")

files = normal_files + abnormal_files
y_true = [0] * len(normal_files) + [1] * len(abnormal_files)

probabilities = []

for i, path in enumerate(files):
    x = extract_features(path)
    probability = float(model.predict(x, verbose=0)[0][0])
    probabilities.append(probability)

    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(files)}")

y_pred = (np.array(probabilities) >= threshold).astype(int)

print("\nThreshold:", threshold)
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_true, y_pred,
    target_names=["Normal", "Abnormal"]
))
