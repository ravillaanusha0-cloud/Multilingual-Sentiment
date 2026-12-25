from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["model_loaded"] is True

def test_predict_positive():
    res = client.post("/predict", json={"text": "Amazing battery life and smooth display"})
    assert res.status_code == 200
    assert res.json()["label"] == "positive"

def test_predict_negative():
    res = client.post("/predict", json={"text": "Terrible overheating and worst battery"})
    assert res.status_code == 200
    assert res.json()["label"] == "negative"
