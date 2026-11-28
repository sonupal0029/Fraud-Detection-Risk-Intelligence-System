"""Tests for calibration metrics, the risk score mapping and the engine contract."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from src.risk.calibration import (IsotonicProb, PlattProb, RawProb, StackedProb, brier, ece, log_loss_,
                                  oof_log_loss, reliability_table)
from src.risk.engine import ACTIONS, CATEGORIES, RiskEngine

RISK_CFG = {"anchor_probability": 0.9, "category_cuts": [40, 70, 90], "max_reference_rows": 5000,
            "explain_min_rarity": 0.05, "top_signals": 3}


def test_metrics_hand_computed():
    y, p = np.array([1, 0, 0, 0]), np.array([0.5, 0.5, 0.5, 0.5])
    assert brier(y, p) == pytest.approx(0.25)
    assert log_loss_(y, p) == pytest.approx(np.log(2))
    assert ece(np.array([0, 1] * 1000), np.full(2000, 0.5)) == pytest.approx(0.0)


def test_reliability_table_covers_every_row():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    rows = reliability_table((rng.random(1000) < p).astype(int), p)
    assert sum(r["n"] for r in rows) == 1000


def test_calibrators_fix_an_overconfident_score():
    rng = np.random.default_rng(1)
    z = rng.normal(size=40_000)
    y = (rng.random(40_000) < 1 / (1 + np.exp(-(z - 4)))).astype(int)      # true fraud probability is small
    raw = 1 / (1 + np.exp(-(z + 1)))                                          # score is wildly overconfident
    F = np.column_stack([raw, rng.random(40_000)])
    assert oof_log_loss(PlattProb, F, y) < 0.5 * oof_log_loss(RawProb, F, y)
    assert oof_log_loss(IsotonicProb, F, y) < oof_log_loss(RawProb, F, y)


def test_stacker_uses_the_anomaly_signal_when_it_is_informative():
    rng = np.random.default_rng(2)
    y = (rng.random(20_000) < 0.02).astype(int)
    raw = np.clip(rng.beta(1, 30, 20_000) + 0.05 * y, 0, 1)                   # weak supervised signal
    anom = np.clip(rng.random(20_000) * 0.8 + 0.2 * y, 0, 1)                  # anomaly pct informative
    F = np.column_stack([raw, anom])
    assert oof_log_loss(StackedProb, F, y) < oof_log_loss(PlattProb, F, y)


@pytest.fixture(scope="module")
def engine_and_data():
    rng = np.random.default_rng(3)
    n = 6000
    X = pd.DataFrame({"amount_to_avg_ratio": rng.lognormal(0, 0.3, n), "is_new_device": (rng.random(n) < 0.03).astype(int),
                      "txn_count_last_1h": rng.poisson(0.3, n), "is_cold_start": (rng.random(n) < 0.1).astype(int)})
    y = ((X["is_new_device"] == 1) & (X["amount_to_avg_ratio"] > 1.3)).astype(int).to_numpy().copy()
    y[rng.random(n) < 0.002] = 1
    rf = RandomForestClassifier(100, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(X, y)
    iso = IsolationForest(random_state=0).fit(X.to_numpy())
    ref = -iso.score_samples(X[y == 0].to_numpy())
    pct = np.searchsorted(np.sort(ref), -iso.score_samples(X.to_numpy()), side="right") / len(ref)
    F = np.column_stack([rf.predict_proba(X)[:, 1], pct])
    prob = PlattProb().fit(F, y)
    eng = RiskEngine.assemble(rf, iso, prob, "platt", ref, X[y == 0], float(y.mean()), 50.0, RISK_CFG)
    return eng, X, y


def test_risk_score_is_anchored_and_monotone(engine_and_data):
    eng, _, _ = engine_and_data
    p = np.array([eng.base_rate / 10, eng.base_rate, 0.5, 0.9, 0.999])
    s = eng.risk_score(p)
    assert s[0] == 0 and s[1] == pytest.approx(0, abs=1e-9) and s[3] == pytest.approx(100) and s[4] == 100
    assert (np.diff(s) >= 0).all()


def test_engine_output_contract(engine_and_data):
    eng, X, y = engine_and_data
    out = eng.score(X.head(500), np.full(500, 1000.0))
    assert len(out) == 500 and not out[["fraud_probability", "risk_score"]].isna().any().any()
    assert out["risk_score"].between(0, 100).all() and out["fraud_probability"].between(0, 1).all()
    assert set(out["risk_category"]) <= set(CATEGORIES)
    # category must follow score monotonically
    order = {c: i for i, c in enumerate(CATEGORIES)}
    assert (out.assign(k=out["risk_category"].map(order)).sort_values("risk_score")["k"].diff().dropna() >= 0).all()
    assert all(a in ACTIONS.values() for a in out["recommended_action"])


def test_engine_never_auto_blocks_and_explains_flagged_rows(engine_and_data):
    eng, X, y = engine_and_data
    out = eng.score(X, np.full(len(X), 1000.0))
    crit = out[out["risk_category"] == "Critical"]
    assert len(crit) > 0
    assert all("human" in a.lower() or "analyst" in a.lower() for a in crit["recommended_action"])
    flagged = out[out["risk_category"] != "Low"]
    assert all(len(s) >= 1 for s in flagged["top_signals"])                  # always something to show
    assert all(s == [] for s in out[out["risk_category"] == "Low"]["top_signals"])


def test_engine_rejects_missing_columns(engine_and_data):
    eng, X, _ = engine_and_data
    from src.common.exceptions import DataValidationError
    with pytest.raises(DataValidationError):
        eng.score(X.drop(columns=["is_new_device"]), np.ones(len(X)))


def test_expected_loss_and_review_flag(engine_and_data):
    eng, X, _ = engine_and_data
    out = eng.score(X.head(50), np.full(50, 10.0))
    assert np.allclose(out["expected_loss"], out["fraud_probability"] * 10.0)
    assert (out["review_worthwhile"] == (out["expected_loss"] >= 50.0)).all()
