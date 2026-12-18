
from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.metrics import precision_score, recall_score, f1_score


BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "reports" / "figures"


def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a trained model and save its confusion matrix."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred, pos_label="positive", zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label="positive", zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label="positive", zero_division=0)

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

    return {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}



def plot_model_comparison(results):
    """Compare model accuracy scores."""

    model_names = list(results.keys())

    accuracies = [
        results[name]["accuracy"]
        for name in model_names
    ]

    plt.figure(figsize=(9, 5))

    bars = plt.bar(model_names, accuracies)

    plt.title("Machine Learning Model Comparison")
    plt.xlabel("Machine Learning Models")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)

    for bar, accuracy in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{accuracy:.4f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        FIGURES_DIR / "model_comparison.png",
        bbox_inches="tight"
    )

    plt.close()

