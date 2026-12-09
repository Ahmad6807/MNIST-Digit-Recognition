"""Train the Logistic Regression baseline used for CNN comparison."""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_model import train_baseline
from src.config_loader import load_config
from src.data_loader import load_mnist
from src.preprocess import preprocess_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MNIST Logistic Regression baseline")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--cv-folds", type=int, default=5, help="Cross-validation folds")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})

    print("Loading MNIST dataset...")
    data = load_mnist(
        source=data_cfg.get("source", "tf"),
        csv_train_path=data_cfg.get("csv_train_path"),
        csv_test_path=data_cfg.get("csv_test_path"),
        cache_dir=data_cfg.get("cache_dir"),
    )

    print("Preprocessing data...")
    processed = preprocess_pipeline(
        data["x_train"], data["y_train"],
        data["x_test"], data["y_test"],
        val_size=data_cfg.get("val_size", 10000),
    )

    train_baseline(
        processed["x_train_flat"], processed["y_train"],
        processed["x_val_flat"], processed["y_val"],
        cv_folds=args.cv_folds,
    )


if __name__ == "__main__":
    main()
