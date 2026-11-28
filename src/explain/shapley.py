"""Shapley-value feature attributions (the idea behind SHAP), implemented from scratch.

WHY BUILD IT: so you can explain it in an interview. The optional `shap` library is used as a
cross-check when installed (see backend="shap"), but the default backend needs only numpy/pandas.

THE IDEA
  A "coalition" is a subset of features whose values we KNOW; the rest are "unknown" and are filled
  in with values from a background (normal) transaction. The Shapley value of feature j is its average
  marginal contribution over all orders in which features could be revealed:
        phi_j = E_over_orders [ f(known + j) - f(known) ]
  Exact computation needs 2^d coalitions (d=20 -> ~1M per transaction), so we sample random orders
  (Monte Carlo permutation sampling). Antithetic pairs (an order and its reverse) reduce the noise.

PROPERTIES YOU CAN TEST
  Efficiency:  base_value + sum(phi) == f(x)      (holds EXACTLY per sample, by construction)
  Dummy:       a feature the model ignores gets phi == 0
  Symmetry:    two features that play the same role get equal values (in expectation)

WHAT IT IS NOT: a causal statement. phi_j says "how much this feature's value moved the model's output
away from the background average", given the background you chose. Correlated features share credit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.common.exceptions import FraudPlatformError


@dataclass
class Explanation:
    values: np.ndarray            # (n, d) contributions, in the units of the explained function (probability)
    base_values: np.ndarray       # (n,) what the model says on average for the background
    predictions: np.ndarray       # (n,) f(x)
    feature_names: list[str]
    backend: str
    n_permutations: int | None = None

    def additivity_error(self) -> float:
        return float(np.max(np.abs(self.base_values + self.values.sum(axis=1) - self.predictions)))


class ShapleyExplainer:
    def __init__(self, predict_fn: Callable[[pd.DataFrame], np.ndarray], background: pd.DataFrame,
                 n_permutations: int = 64, seed: int = 0, backend: str = "builtin", model=None) -> None:
        if len(background) == 0:
            raise FraudPlatformError("Background data is empty; Shapley values need reference rows.")
        if backend not in ("builtin", "shap"):
            raise FraudPlatformError("backend must be 'builtin' or 'shap'")
        if backend == "shap" and model is None:
            raise FraudPlatformError("backend='shap' needs the fitted tree model (model=...).")
        self.predict_fn, self.background = predict_fn, background.reset_index(drop=True)
        self.feature_names = list(background.columns)
        self.n_permutations, self.backend, self.model = max(2, n_permutations + n_permutations % 2), backend, model
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ public
    def explain(self, X: pd.DataFrame) -> Explanation:
        X = X[self.feature_names].reset_index(drop=True)
        if self.backend == "shap":
            return self._explain_shap(X)
        n, d = X.shape
        values, base, pred = np.zeros((n, d)), np.zeros(n), np.zeros(n)
        for i in range(n):
            values[i], base[i], pred[i] = self._explain_one(X.iloc[i].to_numpy(dtype=float))
        return Explanation(values, base, pred, self.feature_names, "builtin", self.n_permutations)

    # ------------------------------------------------------------------ builtin Monte Carlo
    def _explain_one(self, x: np.ndarray):
        d, P = len(x), self.n_permutations
        bg = self.background.to_numpy(dtype=float)
        half = P // 2
        orders = np.array([self.rng.permutation(d) for _ in range(half)])
        orders = np.vstack([orders, orders[:, ::-1]])                          # antithetic partners
        z = bg[self.rng.integers(0, len(bg), size=P)]                          # one background row per order
        # Build every intermediate point of every order, then call the model ONCE (much faster than a loop).
        points = np.empty((P, d + 1, d))
        for p in range(P):
            cur = z[p].copy()
            points[p, 0] = cur
            for step, j in enumerate(orders[p], start=1):
                cur[j] = x[j]
                points[p, step] = cur
        f = np.asarray(self.predict_fn(pd.DataFrame(points.reshape(-1, d), columns=self.feature_names)), dtype=float)
        f = f.reshape(P, d + 1)
        phi = np.zeros(d)
        for p in range(P):
            phi[orders[p]] += np.diff(f[p])                                    # marginal gain of each revealed feature
        return phi / P, float(f[:, 0].mean()), float(f[0, -1])                 # f[:, -1] == f(x) for every order

    # ------------------------------------------------------------------ optional: the real `shap` library
    def _explain_shap(self, X: pd.DataFrame) -> Explanation:
        try:
            import shap
        except ImportError as exc:                                              # pragma: no cover
            raise FraudPlatformError("pip install shap to use backend='shap'") from exc
        explainer = shap.TreeExplainer(self.model, data=self.background, feature_perturbation="interventional",
                                       model_output="probability")            # same question the builtin backend answers
        sv = explainer.shap_values(X, check_additivity=False)
        if isinstance(sv, list):                                                # older shap: one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                                                        # newer shap: (n, d, classes)
            sv = sv[:, :, 1]
        base = np.full(len(X), float(np.ravel(explainer.expected_value)[-1]))
        return Explanation(sv, base, np.asarray(self.predict_fn(X), dtype=float), self.feature_names, "shap")


# ---------------------------------------------------------------------- reading the result
def top_contributions(expl: Explanation, row: int, X: pd.DataFrame, k: int = 5, min_abs: float = 0.005) -> list[dict]:
    """The k features that moved this transaction's score most, in plain data (for APIs and reports)."""
    order = np.argsort(-np.abs(expl.values[row]))[:k]
    out = []
    for j in order:
        c = float(expl.values[row, j])
        if abs(c) < min_abs:
            continue
        out.append({"feature": expl.feature_names[j], "value": float(X.iloc[row, j]),
                    "contribution": round(c, 4), "direction": "raises" if c > 0 else "lowers"})
    return out


def global_importance(expl: Explanation) -> pd.Series:
    """Mean |phi| per feature over many transactions: 'which features matter most overall'."""
    return pd.Series(np.abs(expl.values).mean(axis=0), index=expl.feature_names).sort_values(ascending=False)


def deletion_check(predict_fn, X: pd.DataFrame, expl: Explanation, background: pd.DataFrame,
                   k: int = 3, seed: int = 0) -> dict:
    """Faithfulness test: if the explanation is right, neutralising the TOP-k features must lower the score
    more than neutralising k RANDOM features. 'Neutralise' = replace with the background median."""
    rng = np.random.default_rng(seed)
    med = background.median()
    X = X[expl.feature_names].reset_index(drop=True).astype(float)   # flags are ints; medians can be fractions
    base = np.asarray(predict_fn(X), dtype=float)
    top_x, rand_x = X.copy(), X.copy()
    for i in range(len(X)):
        top = np.argsort(-expl.values[i])[:k]                     # features pushing the score UP the most
        rnd = rng.choice(len(expl.feature_names), size=k, replace=False)
        for j in top:
            top_x.iat[i, j] = med.iloc[j]
        for j in rnd:
            rand_x.iat[i, j] = med.iloc[j]
    drop_top = base - np.asarray(predict_fn(top_x), dtype=float)
    drop_rand = base - np.asarray(predict_fn(rand_x), dtype=float)
    return {"n": len(X), "k": k, "mean_drop_top_features": float(drop_top.mean()),
            "mean_drop_random_features": float(drop_rand.mean()),
            "top_beats_random_share": float((drop_top > drop_rand).mean())}
