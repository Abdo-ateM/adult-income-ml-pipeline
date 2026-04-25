import json
import logging
from pathlib import Path

import joblib

from src.data_processing import load_adult_dataset, split_features_target
from src.evaluate import save_confusion_matrix, train_test_evaluate
from src.train import build_models, build_preprocessor, run_cross_validation


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    logger.info("Starting pipeline...")

    root = Path(__file__).resolve().parent
    train_path = root / "data" / "raw" / "adult.data"
    test_path = root / "data" / "raw" / "adult.test"

    logger.info("Loading dataset...")
    df = load_adult_dataset(str(train_path), str(test_path))
    X, y = split_features_target(df)

    logger.info("Building preprocessing pipeline...")
    preprocessor = build_preprocessor(X)
    log_model, rf_model = build_models(preprocessor)

    logger.info("Running cross validation...")
    log_mean, log_std = run_cross_validation(log_model, X, y)
    rf_mean, rf_std = run_cross_validation(rf_model, X, y)

    print(f"Logistic Regression CV Accuracy: {log_mean:.4f} ± {log_std:.4f}")
    print(f"Random Forest CV Accuracy: {rf_mean:.4f} ± {rf_std:.4f}")

    logger.info("Training final model...")
    X_test, y_test, y_pred, metrics = train_test_evaluate(rf_model, X, y)
    print(metrics["report"])

    output_dir = root / "outputs"
    output_dir.mkdir(exist_ok=True)

    logger.info("Saving metrics...")
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    logger.info("Saving model...")
    joblib.dump(rf_model, output_dir / "model.joblib")

    logger.info("Saving confusion matrix...")
    save_confusion_matrix(
        rf_model,
        X_test,
        y_test,
        out_path=output_dir / "confusion_matrix.png",
        title="Random Forest - Confusion Matrix",
    )


if __name__ == "__main__":
    main()
