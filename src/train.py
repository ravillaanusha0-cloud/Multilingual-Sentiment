
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


# Small English-only demonstration dataset.
# Each sentence appears only once to avoid train/test leakage.
SAMPLE_DATA = [
    ("Excellent battery life and fast charging", "positive"),
    ("Camera quality is amazing for the price", "positive"),
    ("Smooth display and great performance", "positive"),
    ("Love this phone, best value in segment", "positive"),
    ("Super fast delivery and crisp screen", "positive"),
    ("Good sound and sturdy build quality", "positive"),

    ("Average phone, nothing special", "neutral"),
    ("Okay for basic calls and messaging", "neutral"),
    ("Decent screen but average battery", "neutral"),
    ("Neither great nor terrible overall", "neutral"),
    ("Standard performance for daily tasks", "neutral"),
    ("Works fine but packaging was plain", "neutral"),

    ("Battery drains in three hours, very bad", "negative"),
    ("Phone overheats and lags constantly", "negative"),
    ("Terrible camera and cheap plastic body", "negative"),
    ("Worst customer service and broken screen", "negative"),
    ("Stopped charging after two days", "negative"),
    ("Speaker distorted and software crashes", "negative"),
]


def train_and_benchmark():
    """Train baseline sentiment models and save the best model and metrics."""

    df = pd.DataFrame(SAMPLE_DATA, columns=["text", "label"])

    # Keep identical examples from leaking across train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=1 / 3,
        stratify=df["label"],
        random_state=42,
    )

    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
        ),
        "naive_bayes": MultinomialNB(),
        "linear_svm": LinearSVC(
            class_weight="balanced",
        ),
    }

    results = {}
    best_name = None
    best_f1 = -1.0
    best_pipeline = None

    for name, classifier in candidates.items():
        pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=3000,
                ),
            ),
            ("classifier", classifier),
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = float(accuracy_score(y_test, predictions))
        macro_f1 = float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        )

        results[name] = {
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
        }

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_pipeline = pipeline

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, MODEL_PATH)

    summary = {
        "best_model": best_name,
        "dataset": {
            "total_samples": len(df),
            "unique_samples": int(df["text"].nunique()),
            "languages": ["English"],
            "note": (
                "Small demonstration dataset. "
                "Metrics are preliminary and do not establish "
                "multilingual performance."
            ),
        },
        "benchmarks": results,
    }

    METRICS_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary


if __name__ == "__main__":
    print(json.dumps(train_and_benchmark(), indent=2))
