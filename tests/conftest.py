"""Shared fixtures."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from src.features.engineering import FEATURE_COLUMNS
from src.risk.calibration import PlattProb
from src.risk.engine import RiskEngine

RISK_CFG = {"anchor_probability": 0.9, "category_cuts": [40, 70, 90], "max_reference_rows": 5000,
            "explain_min_rarity": 0.05, "top_signals": 3}


@pytest.fixture(scope="session")
def toy_engine():
    """A small but real RiskEngine over the project's feature columns, trained on random data."""
    rng = np.random.default_rng(7)
    n = 6000
    X = pd.DataFrame({c: rng.normal(size=n) for c in FEATURE_COLUMNS})
    for flag in ["is_new_device", "is_new_payee", "is_new_city", "is_cold_start", "is_night"]:
        X[flag] = (rng.random(n) < 0.05).astype(int)
    X["amount_to_avg_ratio"] = rng.lognormal(0, 0.3, n)
    y = ((X["is_new_device"] == 1) & (X["amount_to_avg_ratio"] > 1.2)).astype(int).to_numpy().copy()
    rf = RandomForestClassifier(60, min_samples_leaf=3, random_state=0).fit(X, y)
    iso = IsolationForest(random_state=0).fit(X.to_numpy())
    ref = -iso.score_samples(X[y == 0].to_numpy())
    pct = np.searchsorted(np.sort(ref), -iso.score_samples(X.to_numpy()), side="right") / len(ref)
    prob = PlattProb().fit(np.column_stack([rf.predict_proba(X)[:, 1], pct]), y)
    return RiskEngine.assemble(rf, iso, prob, "platt", ref, X[y == 0], float(y.mean()), 50.0, RISK_CFG)
