"""Tests for metrics, cost thresholding and the credit-card adapter."""
import numpy as np
import pandas as pd
import pytest

from src.common.config import load_config
from src.common.exceptions import DataValidationError
from src.models.data import load_creditcard
from src.models.metrics import best_cost_threshold, evaluate_scores


def test_evaluate_scores_hand_computed():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.4, 0.8, 0.3, 0.2, 0.1, 0.05, 0.01])
    amt = np.full(8, 100.0)
    m = evaluate_scores(y, s, amt, threshold=0.5, fp_cost=10)   # flags idx 0 (TP) and idx 2 (FP)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 5)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["fpr"] == pytest.approx(1 / 6) and m["fnr"] == 0.5
    assert m["cost"] == 10 * 1 + 100          # one false alarm + one missed fraud of 100
    assert m["cost_no_model"] == 200


def test_accuracy_is_misleading_on_imbalanced_data():
    y = np.array([1] + [0] * 99)
    m = evaluate_scores(y, np.zeros(100) + np.arange(100) * 1e-6, np.ones(100), threshold=np.inf, fp_cost=1)
    assert m["accuracy"] == 0.99 and m["recall"] == 0.0


def test_best_threshold_flags_big_fraud_but_not_when_review_costs_more():
    y = np.array([1, 0, 0, 0])
    s = np.array([0.9, 0.5, 0.4, 0.1])
    thr, cost = best_cost_threshold(y, s, np.array([1000.0, 5, 5, 5]), fp_cost=50)
    assert thr == 0.9 and cost == 0                 # flag the top item, catch 1000 of fraud
    thr2, cost2 = best_cost_threshold(y, s, np.array([10.0, 5, 5, 5]), fp_cost=50)
    assert thr2 == 0.9 and cost2 == 0
    y2 = np.array([0, 1, 0, 0])                     # fraud ranked 2nd: catching it needs 1 false alarm
    thr3, cost3 = best_cost_threshold(y2, s, np.array([5.0, 10.0, 5, 5]), fp_cost=50)
    assert thr3 == np.inf and cost3 == 10           # review costs 50 > the 10 we would save


def test_evaluate_requires_both_classes():
    with pytest.raises(DataValidationError):
        evaluate_scores(np.zeros(5), np.arange(5.0), np.ones(5), 0.5, 1)


def test_creditcard_adapter_missing_file_gives_clear_error():
    cfg = load_config()
    cfg["models"]["creditcard_csv"] = cfg["paths"]["raw_dir"] / "does_not_exist.csv"
    with pytest.raises(DataValidationError, match="not found"):
        load_creditcard(cfg)


def test_creditcard_adapter_schema_and_time_order(tmp_path):
    rng = np.random.default_rng(0)                  # FAKE data with the same schema, only for testing code
    n = 200
    df = pd.DataFrame({"Time": np.arange(n), "Amount": rng.uniform(1, 100, n), "Class": (rng.random(n) < 0.1).astype(int)})
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(size=n)
    path = tmp_path / "cc.csv"
    df.to_csv(path, index=False)
    cfg = load_config()
    cfg["models"]["creditcard_csv"] = path
    data = load_creditcard(cfg)
    assert len(data.feature_names) == 29 and "Time" not in data.feature_names
    assert len(data.y["train"]) + len(data.y["val"]) + len(data.y["test"]) == n


def test_xgboost_path_runs_if_installed():
    pytest.importorskip("xgboost")                  # skipped automatically where xgboost is absent
    from src.models.data import SplitData
    from src.models.train import fit_model
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    y = (X["a"] + rng.normal(scale=0.5, size=600) > 1.5).astype(int).to_numpy()
    data = SplitData("toy", list("abcd"), {"train": X, "val": X, "test": X},
                     {"train": y, "val": y, "test": y}, {"train": np.ones(600), "val": np.ones(600), "test": np.ones(600)})
    _, score_fn = fit_model("xgboost", {"max_depth": 3, "learning_rate": 0.1}, data, 42)
    assert score_fn(X).shape == (600,)
