"""Combine supervised and unsupervised signals with a LEARNED stacker, not hand-picked weights.

Why not 0.7*supervised + 0.3*anomaly? Those numbers would be arbitrary. A small logistic
regression on a few transformed scores learns the weights from labelled validation data.
Out-of-fold predictions keep validation threshold-picking honest.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def log_error(e: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Reconstruction errors are heavy-tailed; on a log scale they behave."""
    return np.log(np.asarray(e, dtype=float) + eps)


def make_stacker(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def oof_scores(F: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Out-of-fold stacker probabilities for the labelled validation set."""
    n_splits = max(2, min(n_splits, int(y.sum()), int((y == 0).sum())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(make_stacker(), F, y, cv=cv, method="predict_proba")[:, 1]
