"""Turn raw model scores into trustworthy probabilities, and measure how trustworthy they are.

A "70% fraud" score should mean about 7 in 10 such transactions really are fraud. Models
trained with class weights (as ours are) do NOT satisfy this: they over-predict fraud on
purpose, so their raw outputs must be recalibrated before anyone treats them as probabilities.

Every candidate takes a 2-column matrix F:
    F[:, 0] = raw supervised score (0..1)     F[:, 1] = anomaly percentile (0..1)
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-6


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class RawProb:
    """No calibration: the raw score is used as-is (the thing we are trying to improve on)."""
    name = "raw"

    def fit(self, F, y):
        return self

    def predict(self, F):
        return np.clip(F[:, 0], EPS, 1 - EPS)


class PlattProb:
    """Platt scaling: a logistic curve fitted on the raw score's log-odds (2 parameters, stable)."""
    name = "platt"

    def fit(self, F, y):
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=100.0, max_iter=1000)).fit(logit(F[:, [0]]), y)
        return self

    def predict(self, F):
        return np.clip(self.m.predict_proba(logit(F[:, [0]]))[:, 1], EPS, 1 - EPS)


class IsotonicProb:
    """Isotonic regression: a free-form monotone step function. Flexible, but data-hungry."""
    name = "isotonic"

    def fit(self, F, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(F[:, 0], y)
        return self

    def predict(self, F):
        return np.clip(self.m.predict(F[:, 0]), EPS, 1 - EPS)


class StackedProb:
    """Learned combination of supervised log-odds and anomaly percentile (no hand-picked weights)."""
    name = "stacked"

    @staticmethod
    def _features(F):
        return np.column_stack([logit(F[:, 0]), logit(np.clip(F[:, 1], 1e-4, 1 - 1e-4))])

    def fit(self, F, y):
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=100.0, max_iter=1000)).fit(self._features(F), y)
        return self

    def predict(self, F):
        return np.clip(self.m.predict_proba(self._features(F))[:, 1], EPS, 1 - EPS)


CANDIDATES = [RawProb, PlattProb, IsotonicProb, StackedProb]


# ---------------------------------------------------------------- metrics
def brier(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss_(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


_TAIL_EDGES = (0.0, 0.90, 0.97, 0.99, 0.995, 1.0)   # fine bins at the risky end, where the decisions are


def reliability_table(y, p, edges=_TAIL_EDGES):
    """Group transactions by predicted risk (quantile bins, riskiest bins narrow) and compare
    average predicted probability with the observed fraud rate in each bin."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    n = len(p)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = order[int(round(lo * n)):int(round(hi * n))]
        if len(idx):
            rows.append({"bin": f"{lo:.3f}-{hi:.3f}", "n": len(idx), "mean_predicted": float(p[idx].mean()),
                         "observed_rate": float(y[idx].mean()), "frauds": int(y[idx].sum())})
    return rows


def ece(y, p, edges=_TAIL_EDGES) -> float:
    """Expected calibration error over the tail-focused bins (count-weighted |predicted - observed|)."""
    rows = reliability_table(y, p, edges)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] / n * abs(r["mean_predicted"] - r["observed_rate"]) for r in rows))


def oof_log_loss(candidate_cls, F, y, n_splits: int = 5, seed: int = 42) -> float:
    """Cross-validated log loss, so a flexible calibrator is not rewarded for memorising."""
    y = np.asarray(y)
    n_splits = max(2, min(n_splits, int(y.sum()), int((y == 0).sum())))
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(F, y):
        oof[te] = candidate_cls().fit(F[tr], y[tr]).predict(F[te])
    return log_loss_(y, oof)
