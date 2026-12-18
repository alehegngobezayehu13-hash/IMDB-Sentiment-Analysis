import joblib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.evaluate import evaluate_model, plot_model_comparison
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "IMDB Dataset.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"


def load_data():
    """Load and validate the IMDb movie review dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {"review", "sentiment"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset must contain 'review' and 'sentiment' columns."
        )

    df = df.dropna(subset=["review", "sentiment"])

    df["sentiment"] = df["sentiment"].str.lower().str.strip()

    df = df[df["sentiment"].isin(["positive", "negative"])]

    return df


def split_data(df):
    X = df["review"]
    y = df["sentiment"]

    # Separate training data from the remaining data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # Divide remaining data into validation and testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def create_models():
    """Create three machine learning pipelines."""

    models = {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2)
            )),
            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),

        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2)
            )),
            ("classifier", MultinomialNB())
        ]),

        "Random Forest": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2)
            )),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                max_depth=30,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ))
        ])
    }

    return models




if __name__ == "__main__":
    # Load dataset
    data = load_data()

    # Split dataset into training, validation, and testing
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(data)

    print("Dataset loaded successfully!")
    print(f"Total reviews: {len(data)}")
    print(f"Training reviews: {len(X_train)}")
    print(f"Validation reviews: {len(X_val)}")
    print(f"Testing reviews: {len(X_test)}")

    # Create machine learning models
    models = create_models()

    results = {}

    best_model = None
    best_model_name = None
    best_f1 = -1

    # Train and compare models using validation data
    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        # Train the model
        model.fit(X_train, y_train)

        # Evaluate using validation data
        metrics = evaluate_model(
            model, X_val, y_val, model_name
        )

        results[model_name] = metrics

        # Select the best model using validation F1-score
        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_model = model
            best_model_name = model_name

    # Evaluate the selected model using test data
    print("\nFINAL TEST SET EVALUATION")
    print("=" * 40)

    test_metrics = evaluate_model(
        best_model,
        X_test,
        y_test,
        best_model_name
    )

    print(f"\nFinal Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Final Test Precision: {test_metrics['precision']:.4f}")
    print(f"Final Test Recall: {test_metrics['recall']:.4f}")
    print(f"Final Test F1-score: {test_metrics['f1_score']:.4f}")

    # Display validation model comparison
    print("\nVALIDATION MODEL COMPARISON")
    print("=" * 75)

    print(
        f"{'Model':<22}"
        f"{'Accuracy':<13}"
        f"{'Precision':<13}"
        f"{'Recall':<13}"
        f"{'F1-score':<13}"
    )

    print("-" * 75)

    for name, metrics in sorted(
        results.items(),
        key=lambda item: item[1]["f1_score"],
        reverse=True
    ):
        print(
            f"{name:<22}"
            f"{metrics['accuracy']:<13.4f}"
            f"{metrics['precision']:<13.4f}"
            f"{metrics['recall']:<13.4f}"
            f"{metrics['f1_score']:<13.4f}"
        )

    # Plot validation model comparison
    plot_model_comparison(results)

    # Save the best-performing model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)

    print("\nBEST MODEL")
    print("=" * 40)
    print(f"Model: {best_model_name}")
    print(f"Validation F1-score: {best_f1:.4f}")
    print(f"Test F1-score: {test_metrics['f1_score']:.4f}")
    print(f"Saved to: {MODEL_PATH}")

