"""Data and prediction drift detection (what Evidently automates), implemented so you understand it.

Drift = the data the model sees in production no longer looks like the data it was trained on.
It is label-FREE: fraud labels arrive late (chargebacks take weeks), so drift is your early warning.

Measures
  PSI (Population Stability Index): sum((cur% - ref%) * ln(cur% / ref%)) over bins taken from the REFERENCE.
        < 0.10 stable | 0.10-0.25 moderate | >= 0.25 major  (industry rules of thumb, not laws)
  KS statistic: largest gap between the two cumulative distributions (0 = identical, 1 = disjoint).
  Why not just a p-value? With 100k rows even a trivial shift is "significant". Effect size (PSI / KS) is
  what tells you whether the shift is big enough to matter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.common.exceptions import DataValidationError

EPS = 1e-4


SCORE_EDGES = np.array([-np.inf, 0.005, 0.02, 0.05, 0.1, 0.3, 0.5, 0.8, np.inf])   # fixed bins for fraud probabilities


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, edges: np.ndarray | None = None) -> float:
    ref, cur = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        raise DataValidationError("PSI needs non-empty reference and current samples.")
    uniq = np.unique(ref)
    if edges is not None:                                          # caller-chosen bins (e.g. SCORE_EDGES)
        pass
    elif len(uniq) <= bins:                                          # flags / low-cardinality: one bin per value
        edges = np.concatenate([[-np.inf], (uniq[:-1] + uniq[1:]) / 2, [np.inf]])   # cut halfway between values
    else:
        # Deciles COLLAPSE on zero-heavy data (most rows identical), which hides drift entirely (PSI = 0).
        # Fix: if one value dominates, give it a bin of its own and cut the remaining values into quantile bins.
        vals, counts = np.unique(ref, return_counts=True)
        mode, mode_share = vals[counts.argmax()], counts.max() / len(ref)
        if mode_share > 0.5 / bins and (ref != mode).sum() >= 20:
            rest = np.quantile(ref[ref != mode], np.linspace(0, 1, bins + 1)[1:-1])
            edges = np.unique(np.concatenate([[-np.inf, mode, np.nextafter(mode, np.inf)], rest, [np.inf]]))
        else:
            edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0] / len(ref)
    c = np.histogram(cur, bins=edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)           # avoid log(0) for empty bins
    return float(np.sum((c - r) * np.log(c / r)))


def score_psi(reference_scores, current_scores) -> float:
    """PSI of fraud probabilities using FIXED probability bins. Quantile bins are useless here: with ~0.5% fraud
    nearly every score is ~0, so deciles collapse into one bin and PSI is always 0."""
    return psi(reference_scores, current_scores, edges=SCORE_EDGES)


def alert_rate_shift(reference_scores, current_scores, threshold: float) -> dict:
    """Share of transactions flagged at the production threshold, reference vs current.
    For rare-event models this is a MORE sensitive and more interpretable prediction-drift signal than PSI."""
    r, c = float((np.asarray(reference_scores) >= threshold).mean()), float((np.asarray(current_scores) >= threshold).mean())
    return {"ref_rate": r, "cur_rate": c, "ratio": c / r if r > 0 else float("inf")}


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features: list[str],
                 psi_warn: float = 0.10, psi_alert: float = 0.25, min_rows: int = 500) -> pd.DataFrame:
    """One row per feature: PSI, KS, status. Raises if either sample is too small to judge."""
    if len(reference) < min_rows or len(current) < min_rows:
        raise DataValidationError(f"Need >= {min_rows} rows in both samples to judge drift "
                                  f"(reference={len(reference)}, current={len(current)}).")
    rows = []
    for f in features:
        r, c = reference[f].to_numpy(dtype=float), current[f].to_numpy(dtype=float)
        p = psi(r, c)
        rows.append({"feature": f, "psi": p, "ks": float(ks_2samp(r, c).statistic),
                     "ref_mean": float(r.mean()), "cur_mean": float(c.mean()),
                     "status": "major" if p >= psi_alert else "moderate" if p >= psi_warn else "stable"})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def summarize(report: pd.DataFrame) -> dict:
    n = len(report)
    return {"features": n, "major": int((report["status"] == "major").sum()),
            "moderate": int((report["status"] == "moderate").sum()),
            "major_share": float((report["status"] == "major").mean()) if n else 0.0,
            "worst_feature": report.iloc[0]["feature"] if n else None,
            "worst_psi": float(report.iloc[0]["psi"]) if n else 0.0}


def evidently_html(reference: pd.DataFrame, current: pd.DataFrame, path) -> bool:  # pragma: no cover - optional
    """Write an Evidently HTML drift dashboard if the library is installed. Returns True on success."""
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        return False
    rep = Report(metrics=[DataDriftPreset()])
    rep.run(reference_data=reference, current_data=current)
    rep.save_html(str(path))
    return True
