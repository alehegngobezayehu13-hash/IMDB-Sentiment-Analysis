import pytest
from src.predict import predict_sentiment


def test_positive_review_prediction():
    review = (
        "This movie was fantastic. "
        "The acting was excellent and the story was beautiful."
    )

    result = predict_sentiment(review)

    assert result["sentiment"] == "positive"


def test_negative_review_prediction():
    review = (
        "This was a terrible movie. "
        "The acting was boring and the story made no sense."
    )

    result = predict_sentiment(review)

    assert result["sentiment"] == "negative"


def test_prediction_confidence():
    review = "This movie was absolutely wonderful."

    result = predict_sentiment(review)

    assert 0 <= result["confidence"] <= 1


def test_prediction_result_structure():
    result = predict_sentiment("An enjoyable movie.")

    assert "sentiment" in result
    assert "confidence" in result

def test_empty_review():
    with pytest.raises(ValueError):
        predict_sentiment("")


def test_whitespace_review():
    with pytest.raises(ValueError):
        predict_sentiment("     ")


def test_invalid_review_type():
    with pytest.raises(TypeError):
        predict_sentiment(123)
