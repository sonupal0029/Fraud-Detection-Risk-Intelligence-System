"""Build, evaluate and save the risk engine.

Run:  python -m src.risk.build_engine --dataset upi
Needs Phase 3 outputs (models/<dataset>/selection.json, random_forest/xgboost, isolation_forest).

Choosing how to turn scores into probabilities is itself decided by data: each candidate is
scored by cross-validated log loss on VALIDATION data, and the winner is judged on TEST.
"""
from __future__ import annotations

import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.exceptions import FraudPlatformError
from src.common.logger import get_logger
from src.models.data import load_dataset
from src.models.metrics import average_precision_score
from src.risk.calibration import CANDIDATES, brier, ece, log_loss_, oof_log_loss, reliability_table
from src.risk.engine import CATEGORIES, RiskEngine

logger = get_logger(__name__)


def band_table(out: pd.DataFrame, y: np.ndarray, amount: np.ndarray) -> pd.DataFrame:
    """What does each risk category actually contain? This is the audit of the bands."""
    df = out.assign(is_fraud=y, amount=amount)
    total_fraud = max(int(y.sum()), 1)
    rows = []
    for cat in CATEGORIES:
        part = df[df["risk_category"] == cat]
        rows.append({"category": cat, "transactions": len(part), "share_of_traffic_pct": 100 * len(part) / len(df),
                     "frauds": int(part["is_fraud"].sum()),
                     "fraud_rate_pct": 100 * part["is_fraud"].mean() if len(part) else np.nan,
                     "share_of_all_frauds_pct": 100 * part["is_fraud"].sum() / total_fraud,
                     "fraud_amount": float((part["amount"] * part["is_fraud"]).sum())})
    return pd.DataFrame(rows)


def run(dataset: str, config_path: str | None = None) -> RiskEngine:
    cfg = load_config(config_path)
    seed, fp_cost = cfg["models"]["random_state"], cfg["models"]["fp_cost"][dataset]
    data = load_dataset(dataset, cfg)
    model_dir, report_dir = cfg["paths"]["models_dir"] / dataset, cfg["paths"]["reports_dir"]
    for path in (model_dir / "selection.json", model_dir / "isolation_forest.joblib"):
        if not path.exists():
            raise FraudPlatformError(f"{path} not found. Run Phase 3 first: python -m src.models.train --dataset {dataset}")
    selected = json.loads((model_dir / "selection.json").read_text())["selected_model"]
    sup_model = joblib.load(model_dir / f"{selected}.joblib")["model"]
    iforest = joblib.load(model_dir / "isolation_forest.joblib")["model"]
    logger.info("Supervised model: %s | anomaly model: isolation_forest (no PyTorch needed to serve)", selected)

    y_val, y_te = data.y["val"], data.y["test"]
    # anomaly percentile reference = NORMAL validation rows (out-of-sample for the forest)
    val_normal = data.X["val"][y_val == 0]
    ref_scores = -iforest.score_samples(val_normal.to_numpy())
    ref_sorted = np.sort(ref_scores)
    pct = lambda X: np.searchsorted(ref_sorted, -iforest.score_samples(X.to_numpy()), side="right") / len(ref_sorted)
    F = {p: np.column_stack([sup_model.predict_proba(data.X[p])[:, 1], pct(data.X[p])]) for p in ("val", "test")}

    # ---- pick the probability model by cross-validated log loss on validation ----
    rows, fitted = [], {}
    for cls in CANDIDATES:
        cv_ll = oof_log_loss(cls, F["val"], y_val, seed=seed)
        model = cls().fit(F["val"], y_val)
        p_te = model.predict(F["test"])
        rows.append({"candidate": cls.name, "val_cv_log_loss": cv_ll, "test_log_loss": log_loss_(y_te, p_te),
                     "test_brier": brier(y_te, p_te), "test_ece_tail": ece(y_te, p_te),
                     "test_pr_auc": float(average_precision_score(y_te, p_te)),
                     "test_mean_predicted_pct": 100 * float(p_te.mean()), "test_observed_fraud_pct": 100 * float(y_te.mean())})
        fitted[cls.name] = (model, p_te)
    calib = pd.DataFrame(rows)
    chosen = calib.sort_values("val_cv_log_loss").iloc[0]["candidate"]
    report_dir.mkdir(exist_ok=True)
    calib.to_csv(report_dir / f"calibration_{dataset}.csv", index=False)
    logger.info("Calibration comparison:\n%s", calib.round(5).to_string())
    logger.info("Chosen probability model (lowest validation CV log loss): %s", chosen)

    # ---- assemble the engine and audit it on TEST ----
    engine = RiskEngine.assemble(sup_model, iforest, fitted[chosen][0], chosen, ref_sorted,
                                 data.X["train"][data.y["train"] == 0], float(data.y["train"].mean()), fp_cost,
                                 cfg["risk"], seed)
    out = engine.score(data.X["test"], data.amount["test"])
    bands = band_table(out, y_te, data.amount["test"])
    bands.to_csv(report_dir / f"risk_bands_{dataset}.csv", index=False)
    logger.info("Risk bands on TEST:\n%s", bands.round(3).to_string())

    flagged = out[out["risk_category"] != "Low"].assign(is_fraud=y_te[out["risk_category"] != "Low"])
    conf = flagged.groupby("confidence")["is_fraud"].agg(["count", "sum", "mean"]).rename(
        columns={"count": "flagged", "sum": "frauds", "mean": "fraud_rate"})
    logger.info("Among flagged (Medium+) transactions, by confidence label:\n%s", conf.round(3).to_string())

    sample = out.assign(is_fraud=y_te, amount=data.amount["test"]).sort_values("risk_score", ascending=False).head(15)
    sample["top_signals"] = sample["top_signals"].apply(" | ".join)
    sample.to_csv(report_dir / f"risk_samples_{dataset}.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (_, p_te) in fitted.items():
        t = [r for r in reliability_table(y_te, p_te) if r["observed_rate"] > 0]
        ax.plot([r["mean_predicted"] for r in t], [r["observed_rate"] for r in t], "o-", label=name)
    ax.plot([1e-4, 1], [1e-4, 1], "--", color="grey", label="perfect calibration")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraud rate")
    ax.set_title(f"Reliability on test ({dataset}); bins with 0 frauds omitted"); ax.legend()
    fig.tight_layout(); (report_dir / "figures").mkdir(exist_ok=True)
    fig.savefig(report_dir / "figures" / f"reliability_{dataset}.png", dpi=120)

    joblib.dump(engine, model_dir / "risk_engine.joblib")
    logger.info("Saved engine to %s", model_dir / "risk_engine.joblib")
    return engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the fraud risk engine.")
    parser.add_argument("--dataset", choices=["upi", "creditcard"], default="upi")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        run(args.dataset, args.config)
    except FraudPlatformError as exc:
        logger.error("%s", exc)
        raise SystemExit(1)
    except Exception:
        logger.exception("Engine build failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
