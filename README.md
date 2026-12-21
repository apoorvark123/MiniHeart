# Heart Sound Classification Using Deep Learning

A Streamlit healthcare dashboard for WAV heart sound analysis. The app is a frontend integration ready for a trained CNN model and does not generate fake predictions.

## Folder structure

- `app.py`: Streamlit frontend
- `backend/predictor.py`: model integration contract
- `assets/styles.css`: custom application styling
- `requirements.txt`: Python dependencies
- Plotly: interactive model analytics

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

Open the local URL displayed by Streamlit.

## Backend integration

Set `MODEL_LOADER` and `MODEL` in `backend/predictor.py`, then implement preprocessing and inference in `predict_heart_sound`. Return:

```python
{"label": "Normal", "confidence": 0.92}
```

or:

```python
{"label": "Abnormal", "confidence": 0.87}
```

Return actual values from `get_model_performance`. Until connected, the app reports that the model and metrics are unavailable.
