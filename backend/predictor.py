MODEL_LOADER = None
MODEL = None


def get_model_status():
    return "Connected" if MODEL is not None and callable(MODEL_LOADER) else "Not connected"


def predict_heart_sound(audio_file):
    """Return a real model prediction or None until the backend is connected."""
    if MODEL is None:
        return None

    # TODO: Add the teammate's preprocessing and model inference here.
    # Return {"label": "Normal", "confidence": 0.92} or
    # {"label": "Abnormal", "confidence": 0.87}.
    return None


def get_model_performance():
    """Return actual evaluation metrics or None until the backend is connected."""
    # TODO: Replace this return value with actual model evaluation results:
    # {
    #     "accuracy": 0.91,
    #     "precision": 0.89,
    #     "recall": 0.93,
    #     "f1_score": 0.91,
    #     "confusion_matrix": [[...]],
    # }
    return None
