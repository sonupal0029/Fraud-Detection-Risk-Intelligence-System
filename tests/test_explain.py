"""Tests for the Shapley explainer: the mathematical properties, not just 'it runs'."""
import itertools
import math

import numpy as np
import pandas as pd
import pytest

from src.explain.shapley import ShapleyExplainer, deletion_check, global_importance, top_contributions

NAMES = ["a", "b", "c", "d"]


def _bg(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, 4)), columns=NAMES)


def f_interact(X):                      # a and b interact; c is linear; d is IGNORED
    return (X["a"] * X["b"] + 2 * X["c"]).to_numpy()


def exact_shapley(f, x, bg):
    """Brute force over all subsets, averaging over every background row (the ground truth)."""
    d = len(NAMES)
    phi = np.zeros(d)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        for r in range(d):
            for S in itertools.combinations(others, r):
                w = math.factorial(r) * math.factorial(d - r - 1) / math.factorial(d)
                with_j, without_j = bg.copy(), bg.copy()
                for k in S:
                    with_j[NAMES[k]] = x[k]; without_j[NAMES[k]] = x[k]
                with_j[NAMES[j]] = x[j]
                phi[j] += w * (f(with_j) - f(without_j)).mean()
    return phi


def test_efficiency_holds_exactly():
    bg = _bg()
    ex = ShapleyExplainer(f_interact, bg, n_permutations=16, seed=1)
    X = _bg(5, seed=9)
    e = ex.explain(X)
    assert e.additivity_error() < 1e-9


def test_dummy_feature_gets_zero():
    bg = _bg()
    e = ShapleyExplainer(f_interact, bg, n_permutations=32, seed=2).explain(_bg(5, seed=3))
    assert np.abs(e.values[:, NAMES.index("d")]).max() < 1e-12


def test_converges_to_exact_shapley():
    bg = _bg(60)
    x = np.array([1.5, -2.0, 0.7, 3.0])
    truth = exact_shapley(f_interact, x, bg)
    ex = ShapleyExplainer(f_interact, bg, n_permutations=6000, seed=4)
    got = ex.explain(pd.DataFrame([x], columns=NAMES)).values[0]
    # Monte Carlo with one background row per order: unbiased, so it should be close with many orders.
    assert np.allclose(got, truth, atol=0.15), (got, truth)


def test_linear_model_matches_closed_form():
    w = np.array([1.0, -2.0, 0.5, 0.0])
    f = lambda X: X.to_numpy() @ w
    bg = _bg(400)
    x = np.array([2.0, 1.0, -1.0, 5.0])
    got = ShapleyExplainer(f, bg, n_permutations=4000, seed=5).explain(pd.DataFrame([x], columns=NAMES)).values[0]
    assert np.allclose(got, w * (x - bg.mean().to_numpy()), atol=0.12)


def test_symmetry_two_identical_roles():
    f = lambda X: (X["a"] + X["b"]).to_numpy()
    bg = pd.DataFrame(np.zeros((50, 4)), columns=NAMES)
    e = ShapleyExplainer(f, bg, n_permutations=200, seed=6).explain(pd.DataFrame([[1, 1, 0, 0]], columns=NAMES))
    assert e.values[0, 0] == pytest.approx(e.values[0, 1], abs=1e-9)


def test_empty_background_rejected():
    from src.common.exceptions import FraudPlatformError
    with pytest.raises(FraudPlatformError):
        ShapleyExplainer(f_interact, pd.DataFrame(columns=NAMES))


def test_top_contributions_and_global():
    bg = _bg()
    X = pd.DataFrame([[3.0, 3.0, 0.0, 0.0]], columns=NAMES)
    e = ShapleyExplainer(f_interact, bg, n_permutations=64, seed=7).explain(X)
    top = top_contributions(e, 0, X, k=2)
    assert top[0]["feature"] in ("a", "b") and top[0]["direction"] == "raises"
    assert "d" not in [t["feature"] for t in top_contributions(e, 0, X, k=4)]
    assert list(global_importance(e).index)[-1] == "d"


def test_deletion_check_top_beats_random():
    bg = _bg()
    X = pd.DataFrame(np.tile([0.0, 0.0, 4.0, 0.0], (30, 1)), columns=NAMES) + _bg(30, seed=11) * 0.1
    e = ShapleyExplainer(f_interact, bg, n_permutations=32, seed=8).explain(X)
    chk = deletion_check(f_interact, X, e, bg, k=1)
    assert chk["mean_drop_top_features"] > chk["mean_drop_random_features"]


def test_works_on_real_engine_model(toy_engine):
    names = toy_engine.feature_names
    rng = np.random.default_rng(0)
    bg = pd.DataFrame(rng.normal(size=(100, len(names))), columns=names)
    predict = lambda X: toy_engine.sup_model.predict_proba(X[names])[:, 1]
    e = ShapleyExplainer(predict, bg, n_permutations=8, seed=0).explain(bg.iloc[:3])
    assert e.additivity_error() < 1e-9 and e.values.shape == (3, len(names))


def test_shap_backend_matches_builtin_when_installed(toy_engine):
    pytest.importorskip("shap")
    names = toy_engine.feature_names
    rng = np.random.default_rng(1)
    bg = pd.DataFrame(rng.normal(size=(60, len(names))), columns=names)
    predict = lambda X: toy_engine.sup_model.predict_proba(X[names])[:, 1]
    X = bg.iloc[:3]
    a = ShapleyExplainer(predict, bg, backend="shap", model=toy_engine.sup_model).explain(X)
    b = ShapleyExplainer(predict, bg, n_permutations=400, seed=0).explain(X)
    assert np.allclose(a.values, b.values, atol=0.05)


def test_deletion_check_handles_integer_flag_columns():
    bg = _bg().assign(d=lambda df: (df["d"] > 0).astype(int))
    X = bg.iloc[:10].copy()
    e = ShapleyExplainer(f_interact, bg, n_permutations=8, seed=0).explain(X)
    chk = deletion_check(f_interact, X, e, bg, k=2)
    assert chk["n"] == 10
