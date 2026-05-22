# mtcars-fastapi-api

A FastAPI service that trains a linear regression model on the mtcars dataset and serves MPG predictions, containerized with Podman and deployed to Google Cloud Run.

## Repo Structure

```
mtcars-fastapi-api/
├── README.md
├── mtcars.csv
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── app/
│   └── main.py            ← FastAPI application
├── models/
│   └── model.pkl          ← trained model artifact
├── scripts/
│   └── train_model.py     ← training script
└── tests/
    └── test_api.py        ← pytest tests
```

## Prerequisites

- Python 3.11+
- [Podman](https://podman.io/)

## Setup

```bash
git clone <repo-url>
cd mtcars-fastapi-api
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the Model

```bash
python scripts/train_model.py
```

This reads `mtcars.csv`, fits a `LinearRegression` model on `wt` and `hp`, and saves the artifact to `models/model.pkl`.

## Run Locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

The API will be available at `http://localhost:8080`.

## Run with Podman

```bash
podman build -t mtcars-fastapi .
podman run --rm -p 8080:8080 mtcars-fastapi
```

## API Reference

### GET /health

Always returns 200.

```json
{"status": "ok"}
```

### GET /ready

Returns 200 if `models/model.pkl` is loaded; returns HTTP 503 otherwise.

```json
{"status": "ready"}
```

### POST /predict

Accepts `wt` (weight, 1000 lbs) and `hp` (horsepower) and returns the predicted fuel efficiency.

**Request**

```json
{"wt": 2.62, "hp": 110}
```

**Response**

```json
{"predicted_mpg": 22.41}
```

| Status | Condition |
|--------|-----------|
| 200 | Prediction successful |
| 422 | Missing or invalid fields |
| 503 | Model not loaded |

## Testing

Make sure the model is trained first (`python scripts/train_model.py`), then run:

```bash
pytest tests/
```

## Deployment

The API is deployed to Google Cloud Run.

**Deployed URL:** `https://mtcars-fastapi-1010508609944.us-central1.run.app`

Example request against the deployed service:

```bash
curl -X POST https://mtcars-fastapi-1010508609944.us-central1.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"wt": 2.62, "hp": 110}'
```
