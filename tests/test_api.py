"""HTTP-level tests. Skipped automatically where FastAPI / httpx are not installed."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("sqlalchemy")
from fastapi.testclient import TestClient  # noqa: E402

from src.serving.app import create_app  # noqa: E402
from src.serving.online_features import InMemoryFeatureStore  # noqa: E402
from src.serving.settings import Settings  # noqa: E402

BODY = {"transaction_id": "API-1", "customer_id": "C1", "payee_id": "P1", "amount_inr": 500, "txn_type": "P2P",
        "timestamp": "2026-03-02T10:00:00"}


@pytest.fixture
def client(toy_engine, tmp_path):
    settings = Settings(database_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", api_key="secret-key")
    with TestClient(create_app(settings, engine=toy_engine, store=InMemoryFeatureStore())) as c:
        yield c


H = {"X-API-Key": "secret-key"}


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True


def test_requires_api_key(client):
    assert client.post("/v1/transactions", json=BODY).status_code == 401
    assert client.post("/v1/transactions", json=BODY, headers={"X-API-Key": "wrong"}).status_code == 401


def test_score_then_fetch_then_duplicate(client):
    r = client.post("/v1/transactions", json=BODY, headers=H)
    assert r.status_code == 200 and r.json()["risk_category"] in {"Low", "Medium", "High", "Critical"}
    assert client.get("/v1/transactions/API-1", headers=H).json()["transaction_id"] == "API-1"
    assert client.post("/v1/transactions", json=BODY, headers=H).status_code == 409
    assert client.get("/v1/transactions/NOPE", headers=H).status_code == 404


def test_validation_errors_return_422(client):
    assert client.post("/v1/transactions", json={**BODY, "amount_inr": -1}, headers=H).status_code == 422
    assert client.post("/v1/transactions", json={**BODY, "txn_type": "WIRE"}, headers=H).status_code == 422


def test_stats_endpoint(client):
    client.post("/v1/transactions", json=BODY, headers=H)
    s = client.get("/v1/stats", headers=H).json()
    assert s["total_transactions"] == 1


def test_websocket_rejects_bad_key(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/alerts?api_key=bad"):
            pass
