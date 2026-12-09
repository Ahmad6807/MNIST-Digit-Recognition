# MNIST Digit Recognition Classifier

A machine learning pipeline for classifying handwritten digits (0-9) using the MNIST dataset, with both CLI and Gradio web inference interfaces.

## Project Goal

Achieve **≥ 99.0% test accuracy** on the MNIST test set using a Convolutional Neural Network, with a reproducible pipeline for inference on new handwritten digit images.

## Dataset

- **Source:** [MNIST](http://yann.lecun.com/exdb/mnist/) (Modified National Institute of Standards and Technology)
- **Size:** 70,000 grayscale images (28×28 pixels), 60K training + 10K test
- **Loading:** TensorFlow `tf.keras.datasets.mnist` (default) or Kaggle CSV
- **License:** [Yann LeCun / NIST](http://yann.lecun.com/exdb/mnist/)

## Setup

### Prerequisites

- Python 3.10–3.12 (Python 3.12 recommended; TensorFlow does not currently provide a stable package for Python 3.14)
- 8 GB RAM (minimum)
- GPU recommended for training (NVIDIA T4 or equivalent), CPU supported (~3h)

### Installation

```bash
git clone <repository-url>
cd mnist-digit-recognition

python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows

python -m pip install --upgrade pip
pip install -r requirements.txt      # Web app and CLI inference only
pip install -r requirements-dev.txt  # Also training, evaluation and tests
```

The versions are pinned, so an install gives the same packages that were tested.
`requirements.txt` has no TensorFlow. The web app uses the small TFLite model and
the `ai-edge-litert` runtime, which keeps the deploy package small.

If installation reports that no TensorFlow distribution is available, check
`python --version` and use Python 3.10, 3.11, or 3.12 to create the environment.
The environment's default Python may be newer than TensorFlow supports.

## Usage

### 1. Train the CNN

Full training (50 epochs, batch size 128):

```bash
python src/train.py
```

Options:
```bash
python src/train.py --dry-run           # Quick test: 2000 samples, 3 epochs
python src/train.py --epochs 30         # Override epochs
python src/train.py --batch-size 64     # Override batch size
```

**Expected training time:** ~1hr on GPU (T4), ~3hr on CPU.

### 2. Train Baseline Model (for comparison)

```bash
python scripts/train_baseline.py
python scripts/train_baseline.py --cv-folds 3   # Faster tuning
```

### 3. Evaluate

```bash
python src/evaluate.py --model models/best_cnn_model.keras
```

Generates:
- `reports/evaluation_metrics.json` — test accuracy and per-class metrics
- `reports/confusion_matrix.png` — heatmap
- `reports/error_examples.png` — 20 misclassified samples
- `reports/comparison_table.md` — CNN against the baseline model

### 4. Export the small web model

```bash
python scripts/export_model.py
```

Writes `models/mnist_cnn.tflite` (about 1.6 MB) and prints the TFLite accuracy
next to the Keras accuracy. The web app uses this file when it exists.

### 5. CLI Inference

```bash
python src/predict.py path/to/digit.png
python src/predict.py path/to/digit.png --model models/best_cnn_model.keras
python src/predict.py path/to/digit.png --all   # Show all class probabilities
```

### 6. Web App (Gradio)

```bash
python src/app.py
```

Opens at `http://localhost:7860` with:
- **Draw tab:** Sketchpad to draw digits with mouse/touch
- **Upload tab:** Upload PNG/JPG images
- **Results:** Predicted digit, confidence bar (color-coded), all probabilities
- **Accessibility:** Type a digit 0-9 for synthetic prediction
- **Error handling:** Empty input, invalid files, model failures

The model loads on the first prediction, not at start-up. This keeps the cold
start short on serverless hosts.

### 7. Docker

The image uses the small TFLite model. Export it first:

```bash
python scripts/export_model.py
docker build -t mnist-digit-recognition .
docker run -p 7860:7860 mnist-digit-recognition
```

## Project Structure

```
mnist-digit-recognition/
├── .github/workflows/ci.yml # Tests and project checks on push and pull request
├── assets/
│   └── accessibility/       # Pre-stored digit templates for accessibility
├── data/                    # Raw & processed data (gitignored)
├── logs/                    # TensorBoard logs, training metrics CSV
├── models/                  # CNN checkpoint (.keras) and web model (.tflite)
├── notebooks/
│   └── EDA.ipynb            # Exploratory Data Analysis
├── reports/                 # Measured metrics, figures, comparison table
├── scripts/
│   ├── export_model.py      # Convert the CNN to TFLite
│   ├── generate_accessibility_templates.py
│   ├── train_baseline.py    # Logistic Regression baseline training
│   └── validate_project.py  # Project structure checks
├── src/
│   ├── __init__.py
│   ├── app.py               # Gradio web application
│   ├── baseline_model.py    # Logistic Regression classifier
│   ├── cnn_model.py         # CNN architecture definition
│   ├── config_loader.py     # YAML configuration loader
│   ├── data_loader.py       # MNIST dataset loading & validation
│   ├── evaluate.py          # Test evaluation & metrics
│   ├── model_runtime.py     # Keras and TFLite model loader
│   ├── predict.py           # CLI inference tool
│   ├── preprocess.py        # Preprocessing pipeline
│   └── train.py             # Training orchestrator
├── tests/                   # Unit tests for every module
├── app.py                   # Root ASGI entrypoint for Vercel
├── config.yaml              # Centralized configuration
├── conftest.py              # Pytest configuration
├── Dockerfile               # Container image for the web app
├── LICENSE                  # MIT license for this code
├── requirements.txt         # Pinned runtime dependencies
├── requirements-dev.txt     # Pinned training and test dependencies
└── README.md
```

### Deploy on Vercel

The Gradio interface is exposed as an ASGI application in `src/app.py`, and the
root `app.py` re-exports it for the Vercel Python runtime. Only the runtime
files go to the function: `config.yaml`, `src/`, `assets/` and
`models/mnist_cnn.tflite`. The Keras checkpoint, tests, notebooks and data are
excluded by `vercel.json` and `.vercelignore`.

```bash
vercel deploy --prod
```

## Architecture

### CNN Architecture (1.6M params)

| Layer | Type | Output Shape | Params |
|-------|------|-------------|--------|
| input | Input | (28, 28, 1) | 0 |
| conv1 | Conv2D (32, 3×3, ReLU) | (28, 28, 32) | 320 |
| conv2 | Conv2D (64, 3×3, ReLU) | (28, 28, 64) | 18,496 |
| pool1 | MaxPooling2D (2×2) | (14, 14, 64) | 0 |
| dropout_conv | Dropout (0.25) | (14, 14, 64) | 0 |
| flatten | Flatten | (12,544) | 0 |
| dense1 | Dense (128, ReLU) | (128) | 1,605,760 |
| dropout_dense | Dropout (0.5) | (128) | 0 |
| output | Dense (10, Softmax) | (10) | 1,290 |

**Total:** 1,625,866 trainable parameters

### Data Flow

```
Raw (uint8) → Normalize [0,1] → Reshape (28,28,1) → One-hot encode
→ Model.fit() → ModelCheckpoint (.keras) → Evaluate
```

### Inference Flow (CLI & Web share same preprocessing)

```
Image → Grayscale → Auto-invert → Crop to ink box → Center digit
→ Resize 28×28 → Normalize → Predict → Result
```

The crop and center step makes a photo or a drawing look like the MNIST
training images. A digit with a large border or an off-center digit still lands
in the middle of the 28×28 frame.

## Results

These numbers come from the files in `reports/`, not from estimates.

| Model | Accuracy | Train Time | Inference Time | Model Size |
|-------|----------|------------|----------------|------------|
| Logistic Regression (baseline) | 92.15% (validation) | 82.5s (CPU) | 0.007s for 10K images | ~6 MB |
| CNN (Keras) | **99.26% (test)** | ~12min (GPU) | < 50ms per image | 19 MB |
| CNN (TFLite, web app) | 99.26% (test) | — | < 50ms per image | 1.6 MB |

The TFLite export matches the Keras model on the test digits. See
`reports/evaluation_metrics.json` and `reports/comparison_table.md`.

## Performance

- **Inference:** < 50ms on CPU, < 5ms on GPU (single image)
- **Training:** < 1hr on NVIDIA T4, < 3hr on CPU
- **Web model size:** 1.6 MB (TFLite)

## Reproducibility

- All random seeds fixed (Python, NumPy, TensorFlow)
- Data splits are deterministic (stratified, seed=42)
- Exact versions pinned in `requirements.txt` and `requirements-dev.txt`
- TensorFlow deterministic ops enabled (`TF_DETERMINISTIC_OPS=1`)
- CI runs the tests and the project checks on every push and pull request

## Configuration

All training and inference parameters are in `config.yaml`. Key sections:

- `data.source`: "tf" or "csv"
- `preprocessing.augmentation.enabled`: Toggle data augmentation
- `training`: Epochs, batch size, callbacks
- `inference.model_path`: Keras model for the CLI
- `inference.web_model_path`: Small TFLite model for the web app
- `inference.invert_threshold`, `inference.ink_threshold`: Image preparation
- `web`: Gradio host, port, file size limits

## Testing

```bash
pytest tests/ -v
python scripts/validate_project.py
```

Runs unit tests for data loading, preprocessing, model architecture, training,
evaluation, inference and the model loader.

## License

The code in this repository is available under the [MIT License](LICENSE).

This project uses the MNIST dataset which is available under the terms of the [Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/) (CC BY-SA 4.0) by Yann LeCun and Corinna Cortes.

## Future Work

- ONNX model export
- Batch inference for multiple images
- Model switching (CNN vs baseline) in web UI
