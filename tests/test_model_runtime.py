"""Tests for the shared Keras/TFLite model loader."""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model_runtime import load_model, is_tflite

TFLITE_PATH = Path(__file__).resolve().parent.parent / "models" / "mnist_cnn.tflite"


class TestModelRuntime:
    def test_is_tflite(self):
        assert is_tflite("models/mnist_cnn.tflite")
        assert not is_tflite("models/best_cnn_model.keras")

    def test_missing_model_raises(self):
        with pytest.raises(FileNotFoundError):
            load_model("models/does_not_exist.tflite")

    def test_tflite_predict_shape(self):
        if not TFLITE_PATH.exists():
            pytest.skip("TFLite model not exported")
        model = load_model(str(TFLITE_PATH))
        image = np.zeros((28, 28, 1), dtype=np.float32)
        image[8:20, 10:18] = 0.8
        probabilities = model.predict(image[None, ...], verbose=0)
        assert probabilities.shape == (1, 10)
        assert abs(float(probabilities[0].sum()) - 1.0) < 1e-4
        assert 0 <= int(np.argmax(probabilities[0])) <= 9
