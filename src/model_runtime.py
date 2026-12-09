"""Load a Keras or TFLite model behind one small interface.

The web app uses the small TFLite file so it can run on a serverless host.
Training, evaluation and the CLI can still use the full Keras model.
"""
from pathlib import Path
from typing import List

import numpy as np


class TFLiteModel:
    """Small wrapper that gives a TFLite interpreter a Keras-like predict()."""

    def __init__(self, model_path: str):
        import threading

        self.model_path = model_path
        self._lock = threading.Lock()
        self._interpreter = self._build_interpreter(model_path)
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]
        self._output = self._interpreter.get_output_details()[0]

    @staticmethod
    def _build_interpreter(model_path: str):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                from tensorflow.lite import Interpreter
        return Interpreter(model_path=model_path)

    def predict(self, data, verbose: int = 0) -> np.ndarray:
        """Run inference on a batch shaped (N, 28, 28, 1)."""
        batch = np.asarray(data, dtype=np.float32)
        if batch.ndim == 3:
            batch = batch[None, ...]
        if batch.ndim != 4:
            raise ValueError(f"Expected a 4D batch, got shape {batch.shape}")

        results: List[np.ndarray] = []
        with self._lock:
            for image in batch:
                self._interpreter.set_tensor(
                    self._input["index"], image[None, ...].astype(self._input["dtype"])
                )
                self._interpreter.invoke()
                results.append(
                    self._interpreter.get_tensor(self._output["index"])[0].astype(np.float32)
                )
        return np.stack(results)


def is_tflite(model_path: str) -> bool:
    return Path(model_path).suffix.lower() == ".tflite"


def load_model(model_path: str):
    """Load a .tflite or .keras model from the given path."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    if is_tflite(str(path)):
        return TFLiteModel(str(path))

    import tensorflow as tf

    return tf.keras.models.load_model(str(path))
