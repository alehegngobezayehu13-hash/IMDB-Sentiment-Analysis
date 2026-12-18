from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(model, X_test, y_test):
    """Evaluate a trained model using test data."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nModel Evaluation Results")
    print("=" * 40)

    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

        # Create confusion matrix visualization
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["negative", "positive"],
        cmap="Blues"
    )

    display.ax_.set_title("Logistic Regression - Confusion Matrix")

    # Save visualization
    BASE_DIR = Path(__file__).resolve().parent.parent
    FIGURES_DIR = BASE_DIR / "reports" / "figures"

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        FIGURES_DIR / "logistic_regression_confusion_matrix.png",
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    return accuracy
