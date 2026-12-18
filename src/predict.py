from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run src.train first."
        )

    return joblib.load(MODEL_PATH)


def predict_sentiment(review):
    if not isinstance(review, str):
        raise TypeError("Review must be a string.")

    if not review.strip():
        raise ValueError("Review cannot be empty.")

    model = load_model()

    prediction = model.predict([review])[0]
    probabilities = model.predict_proba([review])[0]

    confidence = max(probabilities)

    return {
        "sentiment": prediction,
        "confidence": confidence
    }


if __name__ == "__main__":
    review = input("Enter a movie review: ")

    result = predict_sentiment(review)

    print("\nPrediction Results")
    print("=" * 30)
    print(f"Review: {review}")
    print(f"Sentiment: {result['sentiment'].upper()}")
    print(f"Confidence: {result['confidence']:.2%}")