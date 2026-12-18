from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.evaluate import evaluate_model


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "IMDB Dataset.csv"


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


def create_model():
    """Create a TF-IDF and Logistic Regression pipeline."""

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english"
        )),

        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    return model

if __name__ == "__main__":
    data = load_data()

    X_train, X_test, y_train, y_test = split_data(data)

    print("Dataset loaded successfully!")
    print(f"Total reviews: {len(data)}")
    print(f"Training reviews: {len(X_train)}")
    print(f"Testing reviews: {len(X_test)}")

    print("\nTraining sentiment distribution:")
    print(y_train.value_counts())

    print("\nTesting sentiment distribution:")
    print(y_test.value_counts())

    model = create_model()

    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)

    print("Training completed!")
    evaluate_model(model, X_test, y_test)