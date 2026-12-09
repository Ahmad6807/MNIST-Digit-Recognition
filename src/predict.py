import sys
import argparse
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_runtime import load_model as load_model_file
from src.preprocess import preprocess_for_web


def load_model(model_path: str = "models/best_cnn_model.keras"):
    """Load a saved Keras or TFLite model from disk."""
    path = Path(model_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Train the CNN first with: python src/train.py"
        )
    return load_model_file(str(path))


def predict_single_image(image_input, model,
                         invert_threshold: float = 127.0) -> Dict:
    """Predict digit from an image.

    Args:
        image_input: Either a file path (str) or a numpy array (H,W) or (H,W,C).
        model: Loaded Keras model or TFLite wrapper.
        invert_threshold: Mean pixel threshold for auto-inversion.

    Returns:
        dict with keys: predicted_class, confidence, all_probabilities
    """
    if isinstance(image_input, str):
        img = cv2.imread(image_input, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not read image: {image_input}")
        processed = preprocess_for_web(img, invert_threshold)
    elif isinstance(image_input, np.ndarray):
        processed = preprocess_for_web(image_input, invert_threshold)
    else:
        raise TypeError(f"Unsupported input type: {type(image_input)}")

    predictions = np.asarray(model.predict(processed, verbose=0), dtype=np.float32)[0]
    predicted_class = int(np.argmax(predictions))
    confidence = float(predictions[predicted_class])

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "all_probabilities": predictions
    }
