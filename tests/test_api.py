import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_predict(client: TestClient) -> None:
    response = client.post("/predict", json={"wt": 2.62, "hp": 110})
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["predicted_mpg"], float)


def test_predict_missing_field(client: TestClient) -> None:
    response = client.post("/predict", json={"hp": 110})
    assert response.status_code == 422
