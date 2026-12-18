
from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "reports" / "figures"


def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a trained model and save its confusion matrix."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n{model_name} Evaluation")
    print("=" * 40)

    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Visualize confusion matrix
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["negative", "positive"],
        cmap="Blues"
    )

    display.ax_.set_title(f"{model_name} - Confusion Matrix")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        FIGURES_DIR / f"{filename}_confusion_matrix.png",
        bbox_inches="tight"
    )

    plt.close()

    return accuracy
