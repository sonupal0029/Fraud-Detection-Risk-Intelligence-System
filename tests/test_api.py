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
    settings = Settings(database_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", api_key="secret-key",
                        audit_log_path=str(tmp_path / "audit.jsonl"))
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


# ---------------------------------------------------------------------------------- Phase 11: security (needs FastAPI)
import json  # noqa: E402

from src.security.audit import verify  # noqa: E402
from src.security.auth import generate_key  # noqa: E402


@pytest.fixture
def secured(toy_engine, tmp_path):
    k_an, e_an = generate_key("asha", "analyst")
    k_sc, e_sc = generate_key("gateway", "scorer")
    k_ro, e_ro = generate_key("auditor", "readonly")
    settings = Settings(database_url=f"sqlite:///{(tmp_path / 's.db').as_posix()}", api_keys=f"{e_an};{e_sc};{e_ro}",
                        audit_log_path=str(tmp_path / "audit.jsonl"), audit_hmac_key="test-hmac-key-0123456789",
                        max_body_bytes=2048)
    with TestClient(create_app(settings, engine=toy_engine, store=InMemoryFeatureStore())) as c:
        yield c, {"analyst": {"X-API-Key": k_an}, "scorer": {"X-API-Key": k_sc}, "readonly": {"X-API-Key": k_ro}}, tmp_path / "audit.jsonl"


def test_roles_are_enforced(secured):
    c, h, _ = secured
    assert c.post("/v1/transactions", json=BODY).status_code == 401                       # no key
    assert c.post("/v1/transactions", json=BODY, headers=h["readonly"]).status_code == 403
    assert c.post("/v1/transactions", json=BODY, headers=h["scorer"]).status_code == 200
    assert c.get("/v1/alerts", headers=h["scorer"]).status_code == 403                    # the payment system cannot read alerts
    assert c.get("/v1/alerts", headers=h["readonly"]).status_code == 200
    assert c.post("/v1/investigations/API-1/decision", headers=h["readonly"],
                  json={"decision": "escalate", "reviewer": "x", "notes": "not allowed"}).status_code == 403


def test_decision_reviewer_comes_from_the_key_and_is_audited(secured):
    c, h, audit_path = secured
    c.post("/v1/transactions", json=BODY, headers=h["scorer"])
    r = c.post("/v1/investigations/API-1", headers=h["analyst"])
    if r.status_code != 200:
        pytest.skip("toy engine produced no investigable alert for this body")
    d = c.post("/v1/investigations/API-1/decision", headers=h["analyst"],
               json={"decision": "escalate", "reviewer": "Somebody Else", "notes": "needs a senior look"})
    assert d.status_code == 200 and d.json()["review"]["reviewer"] == "asha"             # impersonation attempt ignored
    ok, msg = verify(audit_path, "test-hmac-key-0123456789")
    actions = [json.loads(line)["action"] for line in audit_path.read_text().splitlines()]
    assert ok and "decision_submitted" in actions and "decision_recorded" in actions


def test_failed_logins_are_throttled_and_audited(secured):
    c, h, audit_path = secured
    codes = [c.get("/v1/stats", headers={"X-API-Key": f"guess-{i}"}).status_code for i in range(12)]
    assert 401 in codes and 429 in codes
    assert c.get("/v1/stats", headers=h["analyst"]).status_code == 429                    # same address is locked out for a while
    assert "auth_failure" in audit_path.read_text()


def test_security_headers_and_body_limit(secured):
    c, h, _ = secured
    r = c.get("/health")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"
    big = dict(BODY, transaction_id="x" * 5000)
    assert c.post("/v1/transactions", json=big, headers=h["scorer"]).status_code == 413


def test_production_refuses_weak_configuration(toy_engine, tmp_path):
    from src.common.exceptions import ConfigError
    with pytest.raises(ConfigError, match="Refusing to start"):
        create_app(Settings(env="production", api_key="old"), engine=toy_engine, store=InMemoryFeatureStore())
