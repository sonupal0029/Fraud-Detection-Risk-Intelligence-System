"""When to retrain, and whether a retrained model is allowed to replace the champion.

Two separate questions:
  1. SHOULD we retrain?     -> triggers (drift, model age, enough new labels). Triggers start a review.
  2. MAY the challenger replace the champion?  -> a statistical gate on a fresh holdout. No gate, no promotion.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import average_precision_score


def retrain_decision(drift_summary: dict, model_age_days: float, new_labelled_rows: int, new_fraud_rows: int,
                     cfg: dict, min_new_rows: int = 2000, min_new_fraud: int = 30) -> dict:
    reasons = []
    if drift_summary["major_share"] >= cfg["feature_alert_share"]:
        reasons.append(f"{drift_summary['major']} of {drift_summary['features']} features show major drift "
                       f"(worst: {drift_summary['worst_feature']}, PSI {drift_summary['worst_psi']:.2f})")
    if model_age_days > cfg["max_model_age_days"]:
        reasons.append(f"model is {model_age_days:.0f} days old (limit {cfg['max_model_age_days']})")
    enough = new_labelled_rows >= min_new_rows and new_fraud_rows >= min_new_fraud
    return {"trigger": bool(reasons), "reasons": reasons, "enough_new_labels": enough,
            "action": ("retrain challenger" if reasons and enough else
                       "triggered but too few new labels: collect more / label the backlog first" if reasons else "no action")}


def paired_bootstrap_gain(y, champ_scores, chall_scores, n_boot: int = 300, seed: int = 0) -> dict:
    """PR-AUC(challenger) - PR-AUC(champion) on the SAME holdout, resampled together (paired).
    Pairing matters: both models face identical rows each time, so luck on easy samples cancels out."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    point = average_precision_score(y, chall_scores) - average_precision_score(y, champ_scores)
    diffs, n = [], len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y[idx], np.asarray(chall_scores)[idx])
                     - average_precision_score(y[idx], np.asarray(champ_scores)[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"gain": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_boot_used": len(diffs)}


def promotion_gate(gain: dict, champ_cost: float, chall_cost: float, min_ci_low: float = 0.0,
                   challenger_pr_auc: float | None = None, min_pr_auc: float = 0.0) -> dict:
    """Challenger must be better with statistical confidence AND no worse on business cost."""
    reasons = []
    if gain["ci_low"] <= min_ci_low:
        reasons.append(f"PR-AUC gain {gain['gain']:+.4f} not significant (95% CI [{gain['ci_low']:+.4f}, {gain['ci_high']:+.4f}] "
                       f"includes {min_ci_low})")
    if chall_cost > champ_cost:
        reasons.append(f"business cost is higher ({chall_cost:,.0f} vs {champ_cost:,.0f})")
    if challenger_pr_auc is not None and challenger_pr_auc < min_pr_auc:
        reasons.append(f"absolute PR-AUC {challenger_pr_auc:.3f} below floor {min_pr_auc}")
    return {"passed": not reasons, "reasons": reasons, "gain": gain, "champion_cost": champ_cost,
            "challenger_cost": chall_cost, "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
