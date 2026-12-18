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
    """Split reviews and labels into training and testing sets."""

    X = df["review"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def create_models():
    """Create three machine learning pipelines."""

    models = {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                stop_words="english"
            )),
            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),

        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                stop_words="english"
            )),
            ("classifier", MultinomialNB())
        ]),

        "Random Forest": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words="english"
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
    data = load_data()

    X_train, X_test, y_train, y_test = split_data(data)

    print("Dataset loaded successfully!")
    print(f"Total reviews: {len(data)}")
    print(f"Training reviews: {len(X_train)}")
    print(f"Testing reviews: {len(X_test)}")

    models = create_models()

    results = {}

    best_model = None
    best_model_name = None
    best_f1 = -1

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        print(f"{model_name} training completed!")

        metrics = evaluate_model(
        model,
        X_test,
        y_test,
        model_name
    )

    results[model_name] = metrics

    if metrics["f1_score"] > best_f1:
        best_f1 = metrics["f1_score"]
        best_model = model
        best_model_name = model_name

    print("\nMODEL COMPARISON")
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

    plot_model_comparison(results)

    # Save the best-performing model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)

    print("\nBEST MODEL")
    print("=" * 40)
    print(f"Model: {best_model_name}")
    print(f"F1-score: {best_f1:.4f}")
    print(f"Saved to: {MODEL_PATH}")
