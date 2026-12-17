
"""API tests using a temporary fitted model artifact."""

import joblib

from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import src.main as api


def build_test_model():
    """Create a small fitted model for testing."""
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("classifier", MultinomialNB()),
        ]
    )

    model.fit(
        [
            "free prize claim now",
            "win cash offer",
            "see you tomorrow",
            "are we meeting today",
        ],
        ["spam", "spam", "ham", "ham"],
    )

    return model


def setup_test_model(tmp_path, monkeypatch):
    """Save a temporary model and configure the API to use it."""
    artifact = tmp_path / "test_model.joblib"
    joblib.dump(build_test_model(), artifact)
    monkeypatch.setattr(api, "MODEL_PATH", artifact)


def test_health_and_prediction(tmp_path, monkeypatch):
    """Test health endpoint and single text prediction."""
    setup_test_model(tmp_path, monkeypatch)

    with TestClient(api.app) as client:
        health_response = client.get("/health")

        assert health_response.status_code == 200
        assert health_response.json()["status"] == "ok"

        response = client.post(
            "/predict",
            json={"text": "win a free cash prize"},
        )

        assert response.status_code == 200

        result = response.json()

        assert result["label"] in {"spam", "ham"}
        assert 0.0 <= result["confidence"] <= 1.0


def test_blank_text_rejected(tmp_path, monkeypatch):
    """Test that blank text is rejected."""
    setup_test_model(tmp_path, monkeypatch)

    with TestClient(api.app) as client:
        response = client.post(
            "/predict",
            json={"text": "   "},
        )

        assert response.status_code == 422


def test_batch_prediction(tmp_path, monkeypatch):
    """Test prediction for multiple messages."""
    setup_test_model(tmp_path, monkeypatch)

    with TestClient(api.app) as client:
        response = client.post(
            "/predict/batch",
            json={
                "texts": [
                    "free prize claim now",
                    "see you tomorrow",
                ]
            },
        )

        assert response.status_code == 200

        results = response.json()["predictions"]

        assert len(results) == 2

        for result in results:
            assert result["label"] in {"spam", "ham"}
            assert 0.0 <= result["confidence"] <= 1.0


def test_missing_text_rejected(tmp_path, monkeypatch):
    """Test that missing text field is rejected."""
    setup_test_model(tmp_path, monkeypatch)

    with TestClient(api.app) as client:
        response = client.post("/predict", json={})

        assert response.status_code == 422


def test_invalid_text_type_rejected(tmp_path, monkeypatch):
    """Test that non-string text is rejected."""
    setup_test_model(tmp_path, monkeypatch)

    with TestClient(api.app) as client:
        response = client.post(
            "/predict",
            json={"text": 12345},
        )

        assert response.status_code == 422


def test_batch_with_empty_text_rejected(tmp_path, monkeypatch):
    """Test that a batch containing blank text is rejected."""
    setup_test_model(tmp_path, monkeypatch)

    with TestClient(api.app) as client:
        response = client.post(
            "/predict/batch",
            json={
                "texts": [
                    "free prize claim",
                    "   ",
                ]
            },
        )

        assert response.status_code == 422