# IMDb Movie Review Sentiment Analysis

A machine learning project that classifies IMDb movie reviews as **positive** or **negative** using Natural Language Processing (NLP).

## Project Overview

This project explores how machine learning algorithms can understand the sentiment expressed in movie reviews.

It compares three machine learning models:

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest

The best-performing model is selected using validation F1-score and evaluated on a separate test dataset.

## Dataset

The project uses the IMDb 50K Movie Reviews Dataset.

- 50,000 movie reviews
- 25,000 positive reviews
- 25,000 negative reviews
- Columns: `review` and `sentiment`

Dataset source: [IMDb Dataset on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

Download the dataset and place `IMDB Dataset.csv` inside `data/raw/`.

## Project Structure

```text
IMDB-Sentiment-Analysis/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_model_training.ipynb
│   
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── reports/
│   └── figures/
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Joblib
- Pytest
- Jupyter Notebook

## Installation

Clone the repository:

```bash
git clone https://github.com/alehegngobezayehu13-hash/IMDB-Sentiment-Analysis.git
cd IMDB-Sentiment-Analysis
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset and place it in `data/raw/`.

## Model Training

Run:

```bash
python -m src.train
```

The training process:

1. Loads and prepares the dataset.
2. Splits the data into training, validation, and testing sets (70/15/15).
3. Trains three machine learning models.
4. Compares their validation performance.
5. Selects the best model using F1-score.
6. Evaluates the selected model on the test set.
7. Saves the trained model in `models/best_model.joblib`.

## Making Predictions

Run:

```bash
python -m src.predict
```

Enter a movie review when prompted. The program returns the predicted sentiment and model confidence.

## Running Tests

Run the automated tests:

```bash
python -m pytest -v
```

## Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Actual model performance results will be documented here after the final training run.

## Future Improvements

- Experiment with advanced NLP techniques.
- Explore deep learning models.
- Build a web interface for interactive predictions.
- Improve model performance through hyperparameter tuning.

## License

This project is licensed under the MIT License.