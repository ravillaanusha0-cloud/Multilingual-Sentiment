# Multilingual Sentiment Classification & Serving Pipeline

End-to-end sentiment classification pipeline with **stratified train/val/test splits**, **baseline model benchmarking (Logistic Regression, Naive Bayes, Linear SVM)**, **experiment logging (`artifacts/metrics.json`)**, **Dockerized FastAPI `/predict` endpoint**, and **GitHub Actions CI**.

## Quickstart
```bash
pip install -r requirements.txt
python -m src.train
uvicorn app.main:app --reload
```

## Run Tests
```bash
pytest -v
```

## Docker
```bash
docker build -t sentiment-api .
docker run -p 8001:8000 sentiment-api
```
