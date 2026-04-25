from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


def train_test_evaluate(model, X, y, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, pos_label=">50K"),
        "precision": precision_score(y_test, y_pred, pos_label=">50K"),
        "recall": recall_score(y_test, y_pred, pos_label=">50K"),
        "report": classification_report(y_test, y_pred),
    }

    return X_test, y_test, y_pred, metrics


def save_confusion_matrix(
    model,
    X_test,
    y_test,
    out_path="outputs/confusion_matrix.png",
    title="Confusion Matrix",
):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()

    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        ax=ax,
    )

    ax.set_title(title)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
