"""Train, tune and compare fraud models, then select one by business cost.

Run:  python -m src.models.train --dataset upi
      python -m src.models.train --dataset creditcard      (needs data/raw/creditcard.csv)

Protocol (this is what keeps the numbers honest):
  1. Fit on TRAIN.            2. Tune hyperparameters and pick the threshold on VAL.
  3. Report on TEST, once.    4. Select the model by VAL cost, never by test results.
"""
from __future__ import annotations

import argparse
import itertools
import json
from typing import Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.config import load_config
from src.common.exceptions import FraudPlatformError
from src.common.logger import get_logger
from src.models.data import SplitData, load_dataset
from src.models.metrics import best_cost_threshold, bootstrap_pr_auc_ci, evaluate_scores

try:                                    # XGBoost is optional at import time; skipped if not installed
    from xgboost import XGBClassifier
except ImportError:                     # pragma: no cover
    XGBClassifier = None

logger = get_logger(__name__)
ALL_MODELS = ["logistic_regression", "random_forest", "xgboost", "isolation_forest"]


def _grid(**options) -> list[dict]:
    keys = list(options)
    return [dict(zip(keys, combo)) for combo in itertools.product(*options.values())]


def fit_model(name: str, params: dict, data: SplitData, seed: int) -> tuple[object, Callable]:
    """Fit one model on TRAIN and return (estimator, score_fn). Higher score = more suspicious."""
    X_tr, y_tr = data.X["train"], data.y["train"]
    n_pos, n_neg = int(y_tr.sum()), int((y_tr == 0).sum())

    if name == "logistic_regression":
        est = make_pipeline(StandardScaler(), LogisticRegression(
            C=params["C"], class_weight="balanced", max_iter=2000, random_state=seed))
        est.fit(X_tr, y_tr)
        return est, lambda X: est.predict_proba(X)[:, 1]

    if name == "random_forest":
        est = RandomForestClassifier(
            n_estimators=200, max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        est.fit(X_tr, y_tr)
        return est, lambda X: est.predict_proba(X)[:, 1]

    if name == "xgboost":
        if XGBClassifier is None:
            raise FraudPlatformError("xgboost is not installed (pip install xgboost).")
        est = XGBClassifier(
            n_estimators=500, learning_rate=params["learning_rate"], max_depth=params["max_depth"],
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=n_neg / max(n_pos, 1),
            eval_metric="aucpr", early_stopping_rounds=30, tree_method="hist", n_jobs=-1, random_state=seed)
        est.fit(X_tr, y_tr, eval_set=[(data.X["val"], data.y["val"])], verbose=False)
        return est, lambda X: est.predict_proba(X)[:, 1]

    if name == "isolation_forest":                      # unsupervised: labels are never used to fit
        est = IsolationForest(n_estimators=200, max_samples=params["max_samples"],
                              contamination="auto", n_jobs=-1, random_state=seed)
        est.fit(X_tr.to_numpy())
        return est, lambda X: -est.score_samples(np.asarray(X))   # flip: higher = more anomalous

    raise FraudPlatformError(f"Unknown model: {name}")


def param_grid(name: str) -> list[dict]:
    return {
        "logistic_regression": _grid(C=[0.01, 0.1, 1.0, 10.0]),
        "random_forest": _grid(max_depth=[8, None], min_samples_leaf=[1, 5]),
        "xgboost": _grid(max_depth=[3, 5], learning_rate=[0.05, 0.1]),
        "isolation_forest": _grid(max_samples=[256, 1024]),
    }[name]


def run(dataset: str, model_names: list[str], config_path: str | None = None) -> pd.DataFrame:
    cfg = load_config(config_path)
    seed, fp_cost = cfg["models"]["random_state"], cfg["models"]["fp_cost"][dataset]
    data = load_dataset(dataset, cfg)
    y_val, y_te = data.y["val"], data.y["test"]
    baseline_acc = 1 - y_te.mean()
    logger.info("Test accuracy of 'always legitimate' = %.4f (the trap: it catches 0 fraud)", baseline_acc)

    model_dir = cfg["paths"]["models_dir"] / dataset
    report_dir = cfg["paths"]["reports_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}
    for name in model_names:
        if name == "xgboost" and XGBClassifier is None:
            logger.warning("Skipping xgboost: package not installed.")
            continue
        # ---- tune on validation PR-AUC ----
        best = None
        for params in param_grid(name):
            est, score_fn = fit_model(name, params, data, seed)
            val_pr = average_precision_score(y_val, score_fn(data.X["val"]))
            logger.info("%s %s -> val PR-AUC %.4f", name, params, val_pr)
            if best is None or val_pr > best[0]:
                best = (val_pr, params, est, score_fn)
        val_pr, params, est, score_fn = best

        # ---- threshold from validation cost; evaluate on test once ----
        val_scores = score_fn(data.X["val"])
        threshold, val_cost = best_cost_threshold(y_val, val_scores, data.amount["val"], fp_cost)
        test_scores = score_fn(data.X["test"])
        m = evaluate_scores(y_te, test_scores, data.amount["test"], threshold, fp_cost)
        lo, hi = bootstrap_pr_auc_ci(y_te, test_scores, cfg["models"]["bootstrap_samples"], seed)
        val_m = evaluate_scores(y_val, val_scores, data.amount["val"], threshold, fp_cost)
        row = {"model": name, "best_params": json.dumps(params, default=str), "threshold": threshold,
               "val_pr_auc": val_pr, "val_cost": val_cost, "val_cost_saving_pct": val_m["cost_saving_pct"],
               **{f"test_{k}": v for k, v in m.items()}, "test_pr_auc_ci_low": lo, "test_pr_auc_ci_high": hi}
        rows.append(row)
        joblib.dump({"model": est, "threshold": threshold, "features": data.feature_names, "params": params},
                    model_dir / f"{name}.joblib")
        p, r, _ = precision_recall_curve(y_te, test_scores)
        curves[name] = (r, p, m["pr_auc"])
        logger.info("%s TEST: PR-AUC %.4f [%.3f-%.3f] | precision %.3f recall %.3f | cost saving %.1f%%",
                    name, m["pr_auc"], lo, hi, m["precision"], m["recall"], m["cost_saving_pct"])

    if not rows:
        raise FraudPlatformError("No models were trained.")
    results = pd.DataFrame(rows)
    results.to_csv(report_dir / f"model_comparison_{dataset}.csv", index=False)

    selected = results.sort_values("val_cost").iloc[0]["model"]    # selection uses VALIDATION only
    (model_dir / "selection.json").write_text(json.dumps({
        "dataset": dataset, "selected_model": selected, "rule": "lowest validation business cost",
        "fp_cost_assumption": fp_cost}, indent=2), encoding="utf-8")
    logger.info("Selected model (lowest validation cost): %s", selected)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (r, p, ap) in curves.items():
        ax.plot(r, p, label=f"{name} (AP={ap:.3f})")
    ax.axhline(y_te.mean(), ls="--", color="grey", label=f"random baseline ({y_te.mean():.4f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(f"Precision-Recall curves, test set ({dataset})")
    ax.legend(); fig.tight_layout()
    (report_dir / "figures").mkdir(exist_ok=True)
    fig.savefig(report_dir / "figures" / f"pr_curves_{dataset}.png", dpi=120)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare fraud models.")
    parser.add_argument("--dataset", choices=["upi", "creditcard"], default="upi")
    parser.add_argument("--models", default=",".join(ALL_MODELS), help="Comma-separated subset.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        run(args.dataset, [m.strip() for m in args.models.split(",")], args.config)
    except FraudPlatformError as exc:
        logger.error("%s", exc)
        raise SystemExit(1)
    except Exception:
        logger.exception("Training failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
