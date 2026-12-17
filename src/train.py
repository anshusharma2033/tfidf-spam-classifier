"""Train, evaluate, and persist the TF-IDF spam classification pipeline."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "SMSSpamCollection"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "spam_classifier.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python -m src.download_data` first."
        )

    # UCI file is tab-separated: label<TAB>message.
    data = pd.read_csv(path, sep="\\t", header=None, names=["label", "text"], encoding="utf-8")
    data = data.dropna(subset=["label", "text"])
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["text"] = data["text"].astype(str).str.strip()
    data = data[data["label"].isin(["ham", "spam"])]
    data = data[data["text"].str.len() > 0]

    if data.empty or data["label"].nunique() != 2:
        raise ValueError("Dataset must contain non-empty ham and spam examples.")

    return data


def main() -> None:
    data = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=0.20,
        random_state=42,
        stratify=data["label"],
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    max_features=10_000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_spam": float(precision_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "recall_spam": float(recall_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "f1_spam": float(f1_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "confusion_matrix_labels_ham_spam": confusion_matrix(
            y_test, predictions, labels=["ham", "spam"]
        ).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "model": "TfidfVectorizer(1,2) + MultinomialNB(alpha=0.5)",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file first so an interrupted training run does not
    # leave a partially written model artifact.
    temporary_model = MODEL_PATH.with_suffix(".tmp")
    joblib.dump(pipeline, temporary_model)
    os.replace(temporary_model, MODEL_PATH)

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Model saved: {MODEL_PATH}")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))


if __name__ == "__main__":
    main()
