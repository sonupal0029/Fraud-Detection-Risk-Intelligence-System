"""Phase 4: unsupervised anomaly signals, their comparison, and supervised+unsupervised fusion.

Run:  python -m src.models.run_phase4 --dataset upi
      python -m src.models.run_phase4 --dataset creditcard

Needs Phase 3 to have been run first (it reuses the saved supervised and Isolation Forest models).
Signals compared: Isolation Forest (Phase 3), PCA reconstruction (a LINEAR autoencoder baseline),
and the neural Autoencoder (needs PyTorch).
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
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from src.common.config import load_config
from src.common.exceptions import FraudPlatformError
from src.common.logger import get_logger
from src.models import autoencoder as ae
from src.models.data import load_dataset
from src.models.fusion import log_error, logit, make_stacker, oof_scores
from src.models.metrics import best_cost_threshold, bootstrap_pr_auc_ci, evaluate_scores
from src.models.preprocessing import AEPreprocessor

logger = get_logger(__name__)
KEEP = ["pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "fnr", "flag_rate_pct", "cost_saving_pct",
        "tp", "fp", "fn", "tn"]


def _score_pack(val: np.ndarray, test: np.ndarray) -> dict:
    return {"val": np.asarray(val, dtype=float), "test": np.asarray(test, dtype=float)}


def build_signals(data, cfg, dataset: str, wanted: list[str]) -> dict[str, dict]:
    """Return {signal_name: {'val': scores, 'test': scores}}; higher always means more suspicious."""
    seed, acfg = cfg["models"]["random_state"], cfg["autoencoder"]
    model_dir = cfg["paths"]["models_dir"] / dataset
    signals: dict[str, dict] = {}

    normal_tr = data.X["train"][data.y["train"] == 0]       # labels only select the normal rows
    normal_val = data.X["val"][data.y["val"] == 0]
    pre = AEPreprocessor().fit(normal_tr)
    Z = {"train": pre.transform(normal_tr), "val_normal": pre.transform(normal_val),
         "val": pre.transform(data.X["val"]), "test": pre.transform(data.X["test"])}

    if "iforest" in wanted:
        art = joblib.load(model_dir / "isolation_forest.joblib")
        est = art["model"]
        signals["iforest"] = _score_pack(*[-est.score_samples(data.X[p].to_numpy()) for p in ("val", "test")])

    if "pca" in wanted:                                     # linear autoencoder: no non-linearity
        pca = PCA(n_components=acfg["latent_dim"], random_state=seed).fit(Z["train"])
        err = lambda A: ((A - pca.inverse_transform(pca.transform(A))) ** 2).mean(axis=1)
        signals["pca"] = _score_pack(err(Z["val"]), err(Z["test"]))

    if "autoencoder" in wanted:
        if not ae.torch_available():
            logger.warning("PyTorch not installed: skipping the neural autoencoder.")
        else:
            model, history = ae.train_autoencoder(
                Z["train"], Z["val_normal"], acfg["hidden_dims"], acfg["latent_dim"], acfg["epochs"],
                acfg["batch_size"], acfg["learning_rate"], acfg["weight_decay"], acfg["patience"], seed)
            logger.info("Autoencoder trained for %d epochs; best val loss %.5f", len(history),
                        min(h["val_loss"] for h in history))
            import torch
            model_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_dir / "autoencoder.pt")
            joblib.dump({"preprocessor": pre, "hidden_dims": acfg["hidden_dims"], "latent_dim": acfg["latent_dim"],
                         "features": data.feature_names}, model_dir / "autoencoder_meta.joblib")
            signals["autoencoder"] = _score_pack(ae.reconstruction_error(model, Z["val"]),
                                                 ae.reconstruction_error(model, Z["test"]))
            signals["autoencoder"]["history"] = history
    return signals


def compare_unsupervised(signals, data, cfg, dataset) -> pd.DataFrame:
    fp_cost, n_boot, seed = cfg["models"]["fp_cost"][dataset], cfg["models"]["bootstrap_samples"], cfg["models"]["random_state"]
    q = cfg["autoencoder"]["alarm_percentile"]
    y_val, y_te = data.y["val"], data.y["test"]
    rows = []
    for name, s in signals.items():
        lo, hi = bootstrap_pr_auc_ci(y_te, s["test"], n_boot, seed)
        thresholds = {
            f"p{q} of normal val errors (no fraud labels)": float(np.percentile(s["val"][y_val == 0], q)),
            "min val cost (uses fraud labels)": best_cost_threshold(y_val, s["val"], data.amount["val"], fp_cost)[0],
        }
        for tname, thr in thresholds.items():
            m = evaluate_scores(y_te, s["test"], data.amount["test"], thr, fp_cost)
            rows.append({"signal": name, "threshold_rule": tname, **{k: m[k] for k in KEEP},
                         "pr_auc_ci_low": lo, "pr_auc_ci_high": hi})
    return pd.DataFrame(rows)


def fuse_and_evaluate(sup, signals, fuse_with, data, cfg, dataset) -> tuple[pd.DataFrame, dict]:
    fp_cost, n_boot, seed = cfg["models"]["fp_cost"][dataset], cfg["models"]["bootstrap_samples"], cfg["models"]["random_state"]
    y_val, y_te = data.y["val"], data.y["test"]
    rows = []

    def add(name, val_scores, test_scores, extra=None):
        thr, _ = best_cost_threshold(y_val, val_scores, data.amount["val"], fp_cost)
        m = evaluate_scores(y_te, test_scores, data.amount["test"], thr, fp_cost)
        lo, hi = bootstrap_pr_auc_ci(y_te, test_scores, n_boot, seed)
        rows.append({"approach": name, **{k: m[k] for k in KEEP}, "pr_auc_ci_low": lo, "pr_auc_ci_high": hi})
        return thr

    thr_sup = add("supervised only", sup["val"], sup["test"])

    def feats(part, names):
        cols = [logit(sup[part])]
        for n in names:
            cols.append(signals[n][part] if n == "iforest" else log_error(signals[n][part]))
        return np.column_stack(cols)

    for names in ([fuse_with], [fuse_with, "iforest"] if "iforest" in signals and fuse_with != "iforest" else []):
        if not names:
            continue
        F_val, F_test = feats("val", names), feats("test", names)
        oof = oof_scores(F_val, y_val, seed=seed)            # honest validation scores for the threshold
        stacker = make_stacker().fit(F_val, y_val)
        add("supervised + " + " + ".join(names), oof, stacker.predict_proba(F_test)[:, 1])
        coefs = stacker[-1].coef_[0]
        logger.info("Stacker weights (standardised inputs) for %s: %s", names, np.round(coefs, 3).tolist())

    # complementarity: frauds the supervised model misses that the unsupervised signal still flags
    s = signals[fuse_with]
    q_thr = float(np.percentile(s["val"][y_val == 0], cfg["autoencoder"]["alarm_percentile"]))
    fraud = y_te == 1
    sup_miss = fraud & (sup["test"] < thr_sup)
    comp = {"frauds_in_test": int(fraud.sum()), "missed_by_supervised": int(sup_miss.sum()),
            f"of_those_flagged_by_{fuse_with}": int((sup_miss & (s["test"] >= q_thr)).sum())}
    return pd.DataFrame(rows), comp


def plot_errors(signal_scores, y, name, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    e = log_error(signal_scores)
    bins = np.linspace(np.percentile(e, 0.5), np.percentile(e, 99.9), 60)
    ax.hist(e[y == 0], bins=bins, alpha=0.6, density=True, label="Legitimate")
    ax.hist(e[y == 1], bins=bins, alpha=0.6, density=True, label="Fraud", color="#E45756")
    ax.set_xlabel(f"log {name} score"); ax.set_title(f"{name}: legitimate vs fraud (test)"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def run(dataset: str, wanted: list[str], config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    data = load_dataset(dataset, cfg)
    model_dir, report_dir = cfg["paths"]["models_dir"] / dataset, cfg["paths"]["reports_dir"]
    sel_path = model_dir / "selection.json"
    if not sel_path.exists():
        raise FraudPlatformError(f"{sel_path} not found. Run Phase 3 first: python -m src.models.train --dataset {dataset}")
    selected = json.loads(sel_path.read_text())["selected_model"]
    sup_model = joblib.load(model_dir / f"{selected}.joblib")["model"]
    sup = _score_pack(*[sup_model.predict_proba(data.X[p])[:, 1] for p in ("val", "test")])
    logger.info("Supervised signal = Phase 3 selected model: %s", selected)

    signals = build_signals(data, cfg, dataset, wanted)
    if not signals:
        raise FraudPlatformError("No unsupervised signals available.")
    comparison = compare_unsupervised(signals, data, cfg, dataset)
    report_dir.mkdir(exist_ok=True)
    comparison.to_csv(report_dir / f"phase4_unsupervised_{dataset}.csv", index=False)
    logger.info("Unsupervised comparison:\n%s", comparison.round(4).to_string())

    fuse_with = "autoencoder" if "autoencoder" in signals else ("pca" if "pca" in signals else next(iter(signals)))
    if fuse_with != "autoencoder":
        logger.warning("Fusing with '%s' because the neural autoencoder is unavailable.", fuse_with)
    fusion, comp = fuse_and_evaluate(sup, signals, fuse_with, data, cfg, dataset)
    fusion.to_csv(report_dir / f"phase4_fusion_{dataset}.csv", index=False)
    logger.info("Fusion results (test):\n%s", fusion.round(4).to_string())
    logger.info("Complementarity: %s", comp)

    (report_dir / "figures").mkdir(exist_ok=True)
    for name, s in signals.items():
        plot_errors(s["test"] if name == "iforest" else s["test"], data.y["test"], name,
                    report_dir / "figures" / f"phase4_{name}_{dataset}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: anomaly signals and fusion.")
    parser.add_argument("--dataset", choices=["upi", "creditcard"], default="upi")
    parser.add_argument("--signals", default="iforest,pca,autoencoder")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        run(args.dataset, [s.strip() for s in args.signals.split(",")], args.config)
    except FraudPlatformError as exc:
        logger.error("%s", exc)
        raise SystemExit(1)
    except Exception:
        logger.exception("Phase 4 failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
