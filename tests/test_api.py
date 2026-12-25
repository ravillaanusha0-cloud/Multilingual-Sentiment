
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert "Multilingual Sentiment" in response.json()["message"]


def test_predict_positive():
    response = client.post(
        "/predict",
        json={"text": "Amazing battery life and smooth display"},
    )

    assert response.status_code == 200
    assert response.json()["label"] in [
        "positive",
        "neutral",
        "negative",
    ]
    assert response.json()["latency_ms"] >= 0


def test_predict_negative():
    response = client.post(
        "/predict",
        json={"text": "Terrible overheating and worst battery"},
    )

    assert response.status_code == 200
    assert response.json()["label"] in [
        "positive",
        "neutral",
        "negative",
    ]


def test_predict_invalid_short_text():
    response = client.post(
        "/predict",
        json={"text": "a"},
    )

    assert response.status_code == 422


def test_predict_missing_text():
    response = client.post(
        "/predict",
        json={},
    )

    assert response.status_code == 422
