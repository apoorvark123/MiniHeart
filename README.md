# Heart Sound Classification Using CNN

## Project Overview
This project uses a Convolutional Neural Network (CNN) to classify heart sound recordings into two categories:
- Normal
- Abnormal

The application allows users to upload WAV audio recordings and receive a model prediction with an abnormality probability score.

## Dataset
- Dataset: PhysioNet/CinC Challenge 2016
- Total recordings: 3,240
- Normal recordings: 2,575
- Abnormal recordings: 665

## Technologies Used
- Python
- TensorFlow and Keras
- Librosa
- NumPy
- Streamlit
- Convolutional Neural Network (CNN)
- MFCC feature extraction

## Model Performance
V2 model evaluation on the held-out test split:

| Metric | Result |
|---|---:|
| Accuracy | 90.12% |
| Abnormal Precision | 74.29% |
| Abnormal Recall | 78.79% |
| Abnormal F1-score | 76.47% |

The evaluation used a stratified random recording-level split. It was not a patient-independent evaluation.

## Run Locally

1. Clone this repository.
2. Open the project folder in VS Code.
3. Create and activate a virtual environment.
4. Install dependencies:

   pip install -r requirements.txt

5. Run the application:

   streamlit run app.py

## Model Files
The trained V2 CNN model and its classification threshold are stored in the models folder.

## Disclaimer
This project is an academic prototype developed for educational purposes. It is not intended for medical diagnosis or clinical decision-making.
