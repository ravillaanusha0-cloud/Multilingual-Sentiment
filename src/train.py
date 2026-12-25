import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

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
] * 8  # 144 stratified rows for fast CI/demo training

def train_and_benchmark():
    df = pd.DataFrame(SAMPLE_DATA, columns=["text", "label"])
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, stratify=df["label"], random_state=42
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=500, class_weight="balanced"),
        "naive_bayes": MultinomialNB(),
        "linear_svm": LinearSVC(class_weight="balanced"),
    }

    results = {}
    best_name, best_f1, best_pipe = None, -1.0, None

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro"))
        results[name] = {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_pipe = pipe

    art_dir = Path(__file__).resolve().parent.parent / "artifacts"
    art_dir.mkdir(exist_ok=True)
    joblib.dump(best_pipe, art_dir / "model.joblib")
    summary = {"best_model": best_name, "benchmarks": results}
    (art_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

if __name__ == "__main__":
    print(json.dumps(train_and_benchmark(), indent=2))
