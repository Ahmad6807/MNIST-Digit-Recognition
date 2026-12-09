"""Export the trained Keras CNN to a small TFLite file for the web app."""
import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_DIR = PROJECT_ROOT / "models"


def export(model_path: Path, output_path: Path) -> int:
    import tensorflow as tf

    print(f"Loading {model_path} ...")
    model = tf.keras.models.load_model(str(model_path))

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(tflite_model)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved {output_path} ({size_mb:.2f} MB)")
    return int(size_mb * 1024 * 1024)


def check_accuracy(tflite_path: Path, model_path: Path, samples: int = 2000) -> float:
    """Compare TFLite predictions with Keras predictions on test digits."""
    import tensorflow as tf
    from src.data_loader import load_mnist
    from src.preprocess import normalize, reshape_for_cnn

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x = reshape_for_cnn(normalize(x_test[:samples]))
    y = y_test[:samples]

    model = tf.keras.models.load_model(str(model_path))
    keras_pred = np.argmax(model.predict(x, verbose=0), axis=1)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    tflite_pred = []
    for image in x:
        interpreter.set_tensor(input_detail["index"], image[None, ...].astype(input_detail["dtype"]))
        interpreter.invoke()
        tflite_pred.append(int(np.argmax(interpreter.get_tensor(output_detail["index"])[0])))
    tflite_pred = np.array(tflite_pred)

    tflite_acc = float(np.mean(tflite_pred == y))
    keras_acc = float(np.mean(keras_pred == y))
    print(f"Keras accuracy on {samples} test digits:   {keras_acc:.4f}")
    print(f"TFLite accuracy on {samples} test digits:  {tflite_acc:.4f}")
    return tflite_acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the MNIST CNN to TFLite")
    parser.add_argument("--model", default=str(MODEL_DIR / "best_cnn_model.keras"))
    parser.add_argument("--output", default=str(MODEL_DIR / "mnist_cnn.tflite"))
    parser.add_argument("--skip-check", action="store_true", help="Skip the accuracy check")
    parser.add_argument("--samples", type=int, default=2000)
    args = parser.parse_args()

    model_path = Path(args.model)
    output_path = Path(args.output)
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    export(model_path, output_path)
    if not args.skip_check:
        check_accuracy(output_path, model_path, samples=args.samples)


if __name__ == "__main__":
    main()
