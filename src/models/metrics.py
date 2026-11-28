"""Fraud-appropriate evaluation: threshold metrics, PR-AUC, and business-cost thresholding."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common.exceptions import DataValidationError


def _check(y_true: np.ndarray, scores: np.ndarray) -> None:
    if len(y_true) != len(scores):
        raise DataValidationError("y_true and scores must have the same length.")
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        raise DataValidationError("Need both fraud and legitimate rows to evaluate.")


def best_cost_threshold(y_true, scores, amounts, fp_cost: float) -> tuple[float, float]:
    """Pick the score threshold with the lowest total business cost.

    cost = fp_cost * (false alarms) + (sum of amounts of frauds we did NOT flag)
    Transactions with score >= threshold are flagged. Returns (threshold, cost).
    A threshold of +inf means "flag nothing" was cheapest.
    """
    y, s, a = np.asarray(y_true), np.asarray(scores, dtype=float), np.asarray(amounts, dtype=float)
    _check(y, s)
    order = np.argsort(-s, kind="stable")
    s_o, y_o, a_o = s[order], y[order], a[order]
    n = len(s_o)

    flagged_frauds = np.cumsum(y_o)                      # frauds among the top-k flagged
    false_alarms = np.arange(1, n + 1) - flagged_frauds
    total_fraud_amount = float((y * a).sum())
    cost = fp_cost * false_alarms + (total_fraud_amount - np.cumsum(y_o * a_o))

    boundary = np.append(s_o[:-1] != s_o[1:], True)      # only cut between different scores
    candidates = np.flatnonzero(boundary)
    best = candidates[np.argmin(cost[candidates])]
    if total_fraud_amount <= cost[best]:
        return float("inf"), total_fraud_amount
    return float(s_o[best]), float(cost[best])


def evaluate_scores(y_true, scores, amounts, threshold: float, fp_cost: float) -> dict:
    """All headline metrics at one threshold."""
    y, s, a = np.asarray(y_true), np.asarray(scores, dtype=float), np.asarray(amounts, dtype=float)
    _check(y, s)
    pred = s >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    cost = fp_cost * fp + float((a * ((pred == 0) & (y == 1))).sum())
    no_model_cost = float((a * (y == 1)).sum())
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "precision": precision, "recall": recall, "f1": f1,
        "fpr": fp / (fp + tn), "fnr": fn / (fn + tp),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(y),
        "flag_rate_pct": 100 * float(pred.mean()),
        "cost": cost, "cost_no_model": no_model_cost,
        "cost_saving_pct": 100 * (1 - cost / no_model_cost) if no_model_cost else 0.0,
    }


def bootstrap_pr_auc_ci(y_true, scores, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    """95% bootstrap interval for PR-AUC. With few frauds this is wide, and that is the point."""
    y, s = np.asarray(y_true), np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() > 0:
            vals.append(average_precision_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
