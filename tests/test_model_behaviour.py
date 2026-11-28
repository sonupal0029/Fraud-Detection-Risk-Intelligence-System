"""Behaviour of the REAL trained engine through the real scoring service.

These tests need models/upi/risk_engine.joblib (created by Phases 3-5), so they are skipped on a fresh checkout / CI.
They assert properties that should survive retraining (ordering, valid ranges, determinism, guard rails),
never exact scores: an exact-score test would just break on every retrain.
"""
from datetime import datetime, timedelta

import joblib
import pytest

from src.common.config import load_config
from src.risk.engine import CATEGORIES
from src.serving.online_features import InMemoryFeatureStore
from src.serving.repository_memory import InMemoryRepository
from src.serving.service import ScoringService

CFG = load_config()
ENGINE_PATH = CFG["paths"]["models_dir"] / "upi" / "risk_engine.joblib"
pytestmark = pytest.mark.skipif(not ENGINE_PATH.exists(), reason="trained engine not available (run Phases 3-5)")
T0 = datetime(2026, 3, 2, 11, 0)


@pytest.fixture(scope="module")
def engine():
    return joblib.load(ENGINE_PATH)


def new_service(engine, rules=True):
    return ScoringService(engine, InMemoryFeatureStore(), InMemoryRepository(), "High", "real",
                          CFG["features"]["min_history_txns"], CFG["features"]["max_gap_seconds"],
                          safety_rules=CFG.get("safety_rules") if rules else None)


def tx(i, t, amount=450.0, payee="PAYEE_A", device="DEV_1", city="Pune", cust="C1"):
    return dict(transaction_id=f"T{i}", customer_id=cust, timestamp=t, amount_inr=amount, txn_type="P2P",
                payee_id=payee, device_id=device, city=city, merchant_category="p2p_transfer")


def steady_customer(svc):
    for i in range(14):
        svc.process(tx(i, T0 + timedelta(hours=7 * i), amount=300 + 25 * (i % 5)))
    return T0 + timedelta(hours=7 * 14)


def test_ordering_benign_below_burst_below_takeover(engine):
    s = new_service(engine); t = steady_customer(s)
    benign = s.process(tx(100, t))
    s = new_service(engine); t = steady_customer(s)
    for k in range(8):
        burst = s.process(tx(200 + k, t + timedelta(seconds=15 * k), amount=480, payee=f"NEW{k}", device="DEV_NEW"))
    s = new_service(engine); t = steady_customer(s)
    takeover = s.process(tx(300, t.replace(hour=3), amount=9000, payee="NEWP", device="DEV_X", city="Delhi"))
    assert benign["risk_score"] < burst["risk_score"] < takeover["risk_score"]
    assert benign["risk_category"] == "Low" and CATEGORIES.index(takeover["risk_category"]) >= CATEGORIES.index("High")


@pytest.mark.parametrize("amount", [0.01, 1.0, 350.0, 5e4, 1e6, 1e7])
def test_outputs_are_always_valid(engine, amount):
    s = new_service(engine); t = steady_customer(s)
    o = s.process(tx(400, t, amount=amount))
    assert 0.0 <= o["fraud_probability"] <= 1.0 and 0.0 <= o["risk_score"] <= 100.0 and 0.0 <= o["anomaly_percentile"] <= 1.0
    assert o["risk_category"] in CATEGORIES and o["recommended_action"] and o["latency_ms"] >= 0


def test_extreme_amount_is_never_waved_through(engine):
    """Phase 11 finding: the ML model alone gave ~0 probability to a 28,000x amount from a familiar device/payee/city."""
    s = new_service(engine); t = steady_customer(s)
    o = s.process(tx(500, t, amount=1e7))
    assert CATEGORIES.index(o["risk_category"]) >= CATEGORIES.index("High") and o["is_alert"]
    assert any(sig.startswith("RULE:") for sig in o["top_signals"])


def test_same_input_same_output(engine):
    outs = []
    for _ in range(2):
        s = new_service(engine); t = steady_customer(s)
        outs.append(s.process(tx(600, t, amount=777.0, device="DEV_Q")))
    drop = {"scored_at", "latency_ms"}
    assert {k: v for k, v in outs[0].items() if k not in drop} == {k: v for k, v in outs[1].items() if k not in drop}


def test_first_ever_transaction_is_handled(engine):
    s = new_service(engine)
    o = s.process(tx(700, T0, amount=5000, payee="NEWP", device="DEV_Z"))
    assert o["risk_category"] in CATEGORIES and o["confidence"] in {"Low", "Medium", "High"}


def test_burst_is_not_hidden_by_a_backdated_event(engine):
    """Late-event poisoning must not blind velocity features (see tests/test_robustness.py)."""
    s = new_service(engine); t = steady_customer(s)
    s.process(tx(800, datetime(1999, 1, 1)))
    f = None
    for k in range(5):
        s.process(tx(801 + k, t + timedelta(seconds=10 * k), amount=480, payee=f"NEW{k}", device="DEV_NEW"))
    f = s.repo.rows["T805"]["features"]
    assert f["time_since_last_txn_sec"] == 10.0 and f["txn_count_last_1h"] >= 4
