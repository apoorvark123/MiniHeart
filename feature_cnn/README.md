# Heart Sound Classification Using Deep Learning
## Module: Feature Extraction & CNN Model Development

> **Medical Disclaimer:** This prototype is strictly for **preliminary screening research and educational purposes**. It is **not** a certified medical device and **cannot replace professional medical diagnosis** by a qualified clinician.

---

### Scope

This module covers the ML core for the mini project:
1. Audio standardization and feature extraction (**log-Mel spectrograms** and **MFCCs**).
2. Leak-free **70% / 15% / 15%** grouped, stratified dataset splitting.
3. Lightweight **2D CNN** training with early stopping, best validation checkpointing, and training-set class weights.
4. Held-out test-set evaluation (accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC).
5. Model export (`models/heart_model.keras`), feature config export, and reusable inference functions for the backend teammate.

Streamlit UI and full backend/API development are intentionally kept outside this module's scope.

---

### Folder Structure

```text
heart_sound_project/
├── data/
│   ├── processed/          # Cleaned WAV recordings + REFERENCE.csv or manifest CSV
│   └── features/           # features.npz, metadata.csv, splits.npz
├── src/
│   ├── __init__.py
│   ├── config.py           # Central config, paths, label mapping & disclaimer
│   ├── feature_extraction.py
│   ├── data_split.py
│   ├── cnn_model.py
│   ├── train.py
│   └── predict.py          # Reusable inference wrapper for backend integration
├── models/
│   ├── heart_model.keras   # Best validation checkpoint (created after real training)
│   ├── feature_config.json # Audio & feature contract for inference
│   └── model_metadata.json # Input shape, feature type, threshold & test summary
├── results/                # Feature plots, split summary, curves, metrics & reports
├── tests/
│   └── test_pipeline.py    # Unit tests & temporary end-to-end smoke test
├── requirements.txt
└── README.md
```

---

### Label Convention

| Index | Class Name | PhysioNet/CinC 2016 `REFERENCE.csv` Value | Role |
| :---: | :---: | :---: | :--- |
| `0` | `Normal` | `-1` | Negative class |
| `1` | `Abnormal` | `+1` (or `1`) | **Positive class** |

Precision, recall, F1-score, and the sigmoid output probability `P(Abnormal | audio)` all treat **`Abnormal` (label = `1`) as the positive class**.

---

### 1. Setup & Installation

Run all commands from inside `heart_sound_project/`:

```bash
cd "heart_sound_project"
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Recommended Python version: Python 3.9–3.11 for smooth TensorFlow compatibility.)*

---

### 2. Obtaining the PhysioNet/CinC 2016 Dataset & Importing Labels

Real heart sound recordings are not bundled in this repository. Download the official **PhysioNet/CinC Challenge 2016: Classification of Heart Sound Recordings** dataset from:

- Official page: https://physionet.org/content/challenge-2016/1.0.0/
- Direct training archive (`training-a` through `training-f`): downloadable from the same PhysioNet page (`training.zip`).

After downloading and having your preprocessing teammate clean the WAV files, place them in **any one** of these three supported layouts:

#### Option A — Official PhysioNet layout (recommended)
Keep the official `REFERENCE.csv` file in each subset folder (headerless format `record_name,-1` or `record_name,1`):
```text
data/processed/
├── training-a/
│   ├── a0001.wav
│   ├── a0002.wav
│   └── REFERENCE.csv
├── training-b/
│   └── ...
└── training-f/
    └── ...
```

#### Option B — Custom CSV manifest from preprocessing teammate
Pass `--manifest path/to/labels.csv`. Flexible column names are supported:
- File column: `filename`, `file`, `wav_path`, `path`, or `audio_path`
- Label column: `label`, `class`, `target`, or `diagnosis` (`Normal`/`Abnormal`, `0`/`1`, or `-1`/`1`)
- Optional grouping columns: `patient_id` (or `subject_id`/`group_id`) and `recording_id`

Example `labels.csv`:
```csv
filename,label,recording_id,patient_id
a0001_seg1.wav,-1,a0001,patient_001
a0001_seg2.wav,-1,a0001,patient_001
a0002_seg1.wav,1,a0002,patient_002
```
*(If `patient_id` is omitted, the pipeline automatically strips suffixes like `_seg1`, `_chunk2`, `_part1` from filenames so segments of the same recording always stay in the same split.)*

#### Option C — Class subfolders
```text
data/processed/
├── normal/
│   └── *.wav
└── abnormal/
    └── *.wav
```

---

### 3. Execution Commands

#### Step 1 — Extract log-Mel spectrograms & MFCCs
```bash
python -m src.feature_extraction
# Or with a custom CSV manifest:
python -m src.feature_extraction --data-dir data/processed --manifest data/processed/labels.csv
```
Outputs:
- `data/features/features.npz` (`log_mel`, `mfcc`, `labels`, `recording_ids`, `patient_ids`, `filenames`, `subsets`)
- `data/features/metadata.csv`
- `models/feature_config.json`
- `results/example_features_comparison.png`

#### Step 2 — Create leak-free 70/15/15 grouped stratified split
```bash
python -m src.data_split
```
Outputs:
- `data/features/splits.npz` (`train_idx`, `val_idx`, `test_idx`, `random_seed=42`)
- `results/split_summary.json` and `results/split_summary.csv`

*(Note: `src.train` also generates this split automatically if `splits.npz` does not exist yet.)*

#### Step 3 — Train & evaluate the CNN on log-Mel spectrograms (primary model)
```bash
python -m src.train --feature-type log_mel
```
Optional flags: `--epochs 50 --batch-size 32 --learning-rate 0.001 --seed 42 --no-class-weights --threshold 0.5`

Outputs:
- `models/heart_model.keras` (best validation checkpoint, reloaded and verified on disk)
- `models/model_metadata.json`
- `models/feature_config.json`
- `results/training_curves.png` & `results/training_history.json`
- `results/evaluation_metrics.json`
- `results/classification_report.txt`
- `results/confusion_matrix.png`

#### Step 4 — Predict on a new WAV file (CLI check)
```bash
python -m src.predict path/to/new_recording.wav
```

#### Step 5 — Run automated tests & smoke test
```bash
python -m unittest discover -s tests -v
```
*(All synthetic smoke-test data runs in a temporary directory and is cleaned up automatically, so `models/` and `results/` never contain fake/synthetic metrics.)*

---

### 4. Running the Separate MFCC Experiment

Both **log-Mel spectrograms** (`64 × 157`) and **MFCCs** (`40 × 157`) are extracted and stored in `data/features/features.npz`.
To train a separate CNN on MFCCs using the **exact same held-out 70/15/15 split** (without overwriting `models/heart_model.keras`):

```bash
python -m src.train --feature-type mfcc
```

This automatically writes separate outputs:
- `models/heart_model_mfcc.keras`
- `models/model_metadata_mfcc.json`
- `results/mfcc_training_curves.png` & `results/mfcc_training_history.json`
- `results/mfcc_evaluation_metrics.json`
- `results/mfcc_classification_report.txt`
- `results/mfcc_confusion_matrix.png`

You can then compare `results/evaluation_metrics.json` (log-Mel) vs `results/mfcc_evaluation_metrics.json` (MFCC) fairly because both used identical patient-grouped train/val/test splits and the same random seed (`42`).

---

### 5. Backend Integration Guide (For Your Teammate)

Your backend can load the model once at startup and classify every uploaded WAV file with just a few lines of Python:

```python
from src.predict import load_heart_model_bundle, predict_heart_sound

# Load once when the backend/API starts
bundle = load_heart_model_bundle(
    model_path="models/heart_model.keras",
    feature_config_path="models/feature_config.json",
    metadata_path="models/model_metadata.json",
)

# Call for each uploaded WAV file
result = predict_heart_sound("path/to/uploaded.wav", bundle=bundle)
print(result)
```

Example output format:
```json
{
  "wav_path": "path/to/uploaded.wav",
  "label": "Abnormal",
  "label_index": 1,
  "probability_abnormal": 0.842311,
  "confidence": 0.842311,
  "threshold": 0.5,
  "feature_type": "log_mel",
  "positive_class": "Abnormal",
  "input_shape": [64, 157, 1],
  "disclaimer": "This prototype is for preliminary screening research only and cannot replace professional medical diagnosis."
}
```

If the backend wants only the preprocessed NumPy tensor for direct `model.predict()` calls:
```python
import tensorflow as tf
from src.feature_extraction import prepare_model_input

model = tf.keras.models.load_model("models/heart_model.keras")
x = prepare_model_input(
    "path/to/uploaded.wav",
    config_path="models/feature_config.json",
    feature_type="log_mel",
)
# x.shape is (1, 64, 157, 1)
prob_abnormal = float(model.predict(x, verbose=0)[0][0])
label = "Abnormal" if prob_abnormal >= 0.5 else "Normal"
confidence = prob_abnormal if label == "Abnormal" else (1.0 - prob_abnormal)
```

---

### 6. Simple Viva Explanation (Mini-Project Defense Guide)

1. **What is the input?**
   A **phonocardiogram (PCG)** WAV recording — the acoustic recording of heartbeats (S1 "lub", S2 "dub", and any abnormal murmurs/extra sounds).
2. **Why resample to 2000 Hz and fix duration to 5 seconds?**
   Heart sound frequencies are mainly between 20 Hz and 400 Hz (well below the 1000 Hz Nyquist limit of 2000 Hz). Resampling keeps every file consistent, and padding (if shorter) or cropping (if longer) gives every recording exactly `10,000` samples so the CNN always receives the exact same image size.
3. **Why convert audio to log-Mel spectrograms?**
   A CNN works best on 2D grid data (like images). A **log-Mel spectrogram** turns a 1D heartbeat wave into a 2D time-frequency image (`64 Mel bands × 157 time frames`) showing which frequencies occur at each moment — making murmurs and irregular rhythms visually distinct.
4. **Why also extract MFCCs?**
   **MFCCs** (Mel-Frequency Cepstral Coefficients) are a more compact summary of the spectral envelope (`40 × 157`). Saving them allows a clean, controlled experiment comparing log-Mel vs MFCC representations on the same splits.
5. **Why per-sample z-score normalization?**
   Different stethoscopes and recording hospitals have different loudness levels. Peak-normalizing audio and z-score normalizing each spectrogram centers every sample around mean 0 and std 1, and requires no external dataset scaler during inference.
6. **Why 70% / 15% / 15% grouped by patient?**
   - **Train (70%)**: used to learn CNN weights and compute class weights.
   - **Validation (15%)**: used to pick the best epoch (`ModelCheckpoint`), adjust learning rate, and stop early (`EarlyStopping`).
   - **Test (15%)**: untouched until final evaluation to measure realistic generalization.
   - **Grouping by patient / recording ID**: prevents **data leakage** (otherwise, two clips from the same heartbeat could land in train and test, giving falsely high accuracy).
7. **How does the lightweight 2D CNN work?**
   - **Conv2D** layers learn local time-frequency patterns (like S1/S2 peaks and murmur textures).
   - **Batch Normalization** stabilizes and speeds up training.
   - **MaxPooling2D** shrinks feature maps to reduce computation and capture broader patterns.
   - **Dropout** randomly turns off neurons during training to prevent overfitting.
   - **GlobalAveragePooling2D** keeps parameter count small compared to flattening.
   - **Sigmoid output** produces a probability between `0` and `1` representing `P(Abnormal)`.
8. **Why use class weights and early stopping?**
   In PhysioNet/CinC 2016, Normal recordings outnumber Abnormal ones. **Training-set class weights** penalize missed Abnormal cases more strongly so the model does not just guess "Normal" for everything. **Early stopping** stops training when validation loss stops improving, preventing overfitting.
9. **What do Precision, Recall, and F1-score mean here (positive class = Abnormal)?**
   - **Recall (Sensitivity)**: out of all truly Abnormal heart sounds, how many did we catch? (Important in screening so abnormal cases aren't missed.)
   - **Precision**: out of all heart sounds flagged Abnormal, how many truly were Abnormal?
   - **F1-score**: harmonic mean balancing precision and recall.
   - **Confusion Matrix**: shows exact counts of TN (Normal→Normal), FP (Normal→Abnormal), FN (Abnormal→Normal), and TP (Abnormal→Abnormal).
10. **Limitations:**
    Trained/designed on public benchmark recordings; noise, stethoscope differences, and small fixed 5-second windows can affect accuracy. This is strictly a preliminary screening research prototype, never a medical diagnosis.
