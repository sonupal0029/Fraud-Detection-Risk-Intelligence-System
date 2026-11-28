"""Scoring service and request validation (no web server or database needed)."""
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from src.common.exceptions import DuplicateTransactionError
from src.serving.online_features import InMemoryFeatureStore
from src.serving.schemas import TransactionIn
from src.serving.service import ScoringService


class FakeRepo:
    """Dictionary-backed stand-in for the SQL repository."""
    def __init__(self):
        self.rows, self.alerts = {}, []

    def exists(self, tid):
        return tid in self.rows

    def save(self, record, create_alert):
        if record["transaction_id"] in self.rows:
            raise DuplicateTransactionError("dup")
        self.rows[record["transaction_id"]] = record
        if create_alert:
            self.alerts.append(record["transaction_id"])


T0 = datetime(2026, 3, 2, 10, 0)


def make_txn(i, minutes=0, amount=500.0, **kw):
    base = {"transaction_id": f"TXN{i}", "customer_id": "C1", "timestamp": T0 + timedelta(minutes=minutes),
            "amount_inr": amount, "txn_type": "P2P", "payee_id": "P1", "device_id": "D1", "city": "Pune",
            "merchant_category": "p2p_transfer"}
    return {**base, **kw}


@pytest.fixture
def service(toy_engine):
    return ScoringService(toy_engine, InMemoryFeatureStore(), FakeRepo(), "High", "test+platt")


def test_process_returns_complete_record_and_updates_state(service):
    rec = service.process(make_txn(1))
    for key in ["fraud_probability", "risk_score", "risk_category", "recommended_action", "model_version", "latency_ms"]:
        assert key in rec
    assert 0 <= rec["fraud_probability"] <= 1 and 0 <= rec["risk_score"] <= 100
    assert service.store.get_state("C1", 0.0).count == 1          # history grew after scoring


def test_second_transaction_sees_the_first_in_its_features(service):
    service.process(make_txn(1, minutes=0))
    rec = service.process(make_txn(2, minutes=10))
    assert rec["features"]["cust_txn_count_prior"] == 1 and rec["features"]["txn_count_last_1h"] == 1


def test_duplicate_is_rejected_and_does_not_corrupt_history(service):
    service.process(make_txn(1))
    with pytest.raises(DuplicateTransactionError):
        service.process(make_txn(1, minutes=5))
    assert service.store.get_state("C1", 0.0).count == 1


def test_new_device_after_history_is_flagged_in_features(service):
    for i in range(4):
        service.process(make_txn(i, minutes=i * 5))
    rec = service.process(make_txn(99, minutes=60, device_id="NEW", amount=9000.0))
    assert rec["features"]["is_new_device"] == 1 and rec["features"]["amount_to_avg_ratio"] > 10


def test_store_failure_does_not_fail_the_request(toy_engine):
    class BrokenStore(InMemoryFeatureStore):
        def update(self, *a, **k):
            raise ConnectionError("redis down")
    svc = ScoringService(toy_engine, BrokenStore(), FakeRepo(), "High", "t")
    assert svc.process(make_txn(1))["transaction_id"] == "TXN1"


def test_actions_never_auto_block(service):
    for i in range(30):
        rec = service.process(make_txn(i, minutes=i, amount=9_000_000.0, device_id=f"X{i}", payee_id=f"Y{i}"))
        assert "block" not in rec["recommended_action"].lower() or "recommend" in rec["recommended_action"].lower()


# ------------------------------------------------------------------ request validation
GOOD = {"transaction_id": "T-1", "customer_id": "C1", "payee_id": "P1", "amount_inr": 250.5, "txn_type": "P2P"}


def test_valid_request_gets_defaults():
    t = TransactionIn(**GOOD).to_txn()
    assert t["device_id"] == "UNKNOWN" and t["city"] == "UNKNOWN" and t["merchant_category"] == "p2p_transfer"


@pytest.mark.parametrize("bad", [
    {"amount_inr": 0}, {"amount_inr": -5}, {"amount_inr": float("nan")}, {"amount_inr": 1e9},
    {"txn_type": "WIRE"}, {"transaction_id": ""}, {"customer_id": "bad id!"}, {"unexpected": 1},
    {"timestamp": "2999-01-01T00:00:00"},
])
def test_invalid_requests_are_rejected(bad):
    with pytest.raises(ValidationError):
        TransactionIn(**{**GOOD, **bad})


def test_timezone_aware_timestamp_is_converted_to_ist():
    t = TransactionIn(**GOOD, timestamp="2026-03-02T04:30:00+00:00").to_txn()
    assert t["timestamp"] == datetime(2026, 3, 2, 10, 0)
