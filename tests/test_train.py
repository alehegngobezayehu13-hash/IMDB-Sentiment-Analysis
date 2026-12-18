
import pandas as pd

from src.train import load_data, split_data


def test_load_data():
    data = load_data()

    assert not data.empty
    assert "review" in data.columns
    assert "sentiment" in data.columns

    assert data["review"].notna().all()
    assert data["sentiment"].isin(["positive", "negative"]).all()


def test_split_data():
    data = pd.DataFrame({
        "review": [
            f"Review number {i}" for i in range(100)
        ],
        "sentiment": [
            "positive" if i % 2 == 0 else "negative"
            for i in range(100)
        ]
    })

    X_train, X_test, y_train, y_test = split_data(data)

    assert len(X_train) == 80
    assert len(X_test) == 20

    assert len(y_train) == 80
    assert len(y_test) == 20

    assert set(y_train.unique()) == {"positive", "negative"}
    assert set(y_test.unique()) == {"positive", "negative"}
