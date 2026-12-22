
import glob
import numpy as np
import tensorflow as tf
import librosa

SR = 2000
N_MFCC = 40
MAX_FRAMES = 160

model = tf.keras.models.load_model(
    "models/heart_sound_cnn.keras"
)

threshold = float(
    open("models/threshold.txt").read().strip()
)

def extract_features(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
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


files = glob.glob("data/Abnormal/*.wav")[:20]

print("Threshold:", threshold)
print("\nABNORMAL RECORDING TEST")

for path in files:
    x = extract_features(path)
    probability = float(model.predict(x, verbose=0)[0][0])

    result = "Abnormal" if probability >= threshold else "Normal"

    print(
        path.split("\\")[-1],
        "| Probability:", round(probability * 100, 2), "%",
        "| Prediction:", result
    )
