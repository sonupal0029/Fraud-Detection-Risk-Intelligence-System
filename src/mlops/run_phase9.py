"""Phase 9 demo: registry, drift monitoring, retrain trigger, champion/challenger gate, rollback.

Run:  python -m src.mlops.run_phase9 --dataset upi

IMPORTANT: the "drift" here is SIMULATED by editing a copy of the test data (amounts scaled up, more
new-payee flags). It demonstrates that the monitoring works; it is not real production drift.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.common.config import load_config
from src.common.logger import get_logger
from src.mlops.drift import alert_rate_shift, drift_report, score_psi, summarize
from src.mlops.registry import ModelRegistry
from src.mlops.retrain import paired_bootstrap_gain, promotion_gate, retrain_decision
from src.mlops.tracking import data_fingerprint, log_run
from src.models.data import load_dataset
from src.models.metrics import best_cost_threshold, evaluate_scores

logger = get_logger(__name__)


def simulate_drift(X: pd.DataFrame, amount_scale: float = 2.5, new_payee_boost: float = 0.15, seed: int = 0) -> pd.DataFrame:
    """SIMULATED data drift: customers spend more and pay new payees more often. Keeps derived columns consistent."""
    rng = np.random.default_rng(seed)
    out = X.copy().astype(float)
    for col in ("amount_inr",):
        out[col] *= amount_scale
    if "log_amount" in out:
        out["log_amount"] = np.log1p(out["amount_inr"])
    for col in ("amount_to_avg_ratio",):
        if col in out:
            out[col] *= amount_scale
    if "is_new_payee" in out:
        flip = (out["is_new_payee"] == 0) & (rng.random(len(out)) < new_payee_boost)
        out.loc[flip, "is_new_payee"] = 1.0
    return out


def run(dataset: str) -> None:
    cfg = load_config()
    mcfg = cfg["mlops"]
    seed, fp_cost = cfg["models"]["random_state"], cfg["models"]["fp_cost"][dataset]
    data = load_dataset(dataset, cfg)
    names = data.feature_names
    registry = ModelRegistry(Path(mcfg["registry_dir"]))
    model_dir = cfg["paths"]["models_dir"] / dataset
    out = ["# Phase 9 MLOps report" + (" (SIMULATED drift on SIMULATED UPI data)" if dataset == "upi" else ""), ""]

    # ---- 1. register the current champion (the Phase 3 supervised model) ---------------------------
    selected = json.loads((model_dir / "selection.json").read_text())["selected_model"]
    champ_art = joblib.load(model_dir / f"{selected}.joblib")
    champ = champ_art["model"]
    predict_champ = lambda X: champ.predict_proba(X[names])[:, 1]
    val_scores = predict_champ(data.X["val"])
    thr, _ = best_cost_threshold(data.y["val"], val_scores, data.amount["val"], fp_cost)
    m = evaluate_scores(data.y["test"], predict_champ(data.X["test"]), data.amount["test"], thr, fp_cost)
    name = f"{dataset}_supervised"
    if registry.production_version(name) is None:
        v = registry.register(name, [model_dir / f"{selected}.joblib"], {k: float(x) for k, x in m.items()},
                              params=champ_art.get("params", {}), data_fingerprint=data_fingerprint(data.X["train"]),
                              notes="initial champion from Phase 3")
        registry.promote(name, v, {"passed": True, "reasons": ["initial deployment, baseline"]}, approved_by="initial-setup")
    champ_version = registry.production_version(name)
    log_run(Path(mcfg["runs_dir"]), f"{dataset}_monitoring", "champion-baseline", {"model": selected, "version": champ_version},
            {k: float(x) for k, x in m.items()})
    out += [f"## 1. Registry", f"Production `{name}` = v{champ_version} ({selected}); verified SHA-256 on load.",
            f"Champion TEST PR-AUC {m['pr_auc']:.4f}, cost saving {m['cost_saving_pct']:.1f}% (threshold chosen on validation).", ""]

    # ---- 2. drift monitoring: control (no real change) vs simulated drift ---------------------------
    ref = data.X["train"][names]
    control = drift_report(ref, data.X["test"][names], names, mcfg["psi_warn"], mcfg["psi_alert"], mcfg["min_rows"])
    drifted_test = simulate_drift(data.X["test"][names])
    drifted = drift_report(ref, drifted_test, names, mcfg["psi_warn"], mcfg["psi_alert"], mcfg["min_rows"])
    s_ctrl, s_drift = summarize(control), summarize(drifted)
    out += ["## 2. Drift monitoring (reference = training data)", "",
            f"Control (real test period, no tampering): {s_ctrl['major']} major, {s_ctrl['moderate']} moderate of {s_ctrl['features']} features. "
            f"Worst: `{s_ctrl['worst_feature']}` PSI {s_ctrl['worst_psi']:.3f}.",
            f"SIMULATED drift: {s_drift['major']} major, {s_drift['moderate']} moderate. Worst: `{s_drift['worst_feature']}` PSI {s_drift['worst_psi']:.2f}.", "",
            "Top drifted features under simulation:", "", "| feature | PSI | KS | ref mean | cur mean | status |", "|---|---|---|---|---|---|"]
    for _, r in drifted.head(6).iterrows():
        out.append(f"| `{r.feature}` | {r.psi:.3f} | {r.ks:.3f} | {r.ref_mean:.3g} | {r.cur_mean:.3g} | {r.status} |")
    # reference = VALIDATION scores (the model never trained on them); training scores of a forest are over-confident
    pv, pc, pt = val_scores, predict_champ(drifted_test), predict_champ(data.X["test"][names])
    ar = alert_rate_shift(pv, pc, thr)
    out += ["", f"Prediction (score) drift, fixed probability bins: control PSI {score_psi(pv, pt):.3f}, simulated drift PSI {score_psi(pv, pc):.3f}. "
                f"Mean score {pv.mean():.4f} -> {pc.mean():.4f}. "
                f"Alert rate at the validated threshold ({thr:.3f}): {ar['ref_rate']*100:.2f}% -> {ar['cur_rate']*100:.2f}% (x{ar['ratio']:.2f}); "
                "for rare-event models the alert rate is a more sensitive signal than PSI. "
                "Score drift without feature drift usually means a model or pipeline problem, not customer behaviour.", ""]

    # ---- 3. retrain trigger ------------------------------------------------------------------------
    n_new = len(drifted_test) // 2
    new_y = data.y["test"][:n_new]
    decision = retrain_decision(s_drift, model_age_days=14, new_labelled_rows=n_new, new_fraud_rows=int(new_y.sum()), cfg=mcfg)
    out += ["## 3. Retrain trigger", "", f"Decision: **{decision['action']}**"] + [f"- {r}" for r in decision["reasons"]] + [
        f"New labelled window: {n_new:,} rows, {int(new_y.sum())} frauds.",
        "(The demo trains a challenger anyway so you can see the gate work; a real pipeline would wait for more labels.)", ""]

    # ---- 4. champion vs challenger on a fresh holdout ----------------------------------------------
    # Time-ordered: first half of the (drifted) test period = newly labelled training data, second half = untouched holdout.
    X_new, y_new = drifted_test.iloc[:n_new], data.y["test"][:n_new]
    X_hold, y_hold, a_hold = drifted_test.iloc[n_new:], data.y["test"][n_new:], data.amount["test"][n_new:]
    X_aug = pd.concat([data.X["train"][names].astype(float), X_new]); y_aug = np.concatenate([data.y["train"], y_new])
    prm = champ_art.get("params", {})
    challenger = RandomForestClassifier(n_estimators=200, max_depth=prm.get("max_depth"), min_samples_leaf=prm.get("min_samples_leaf", 1),
                                        class_weight="balanced_subsample", n_jobs=-1, random_state=seed).fit(X_aug, y_aug)
    s_champ, s_chall = predict_champ(X_hold), challenger.predict_proba(X_hold[names])[:, 1]
    gain = paired_bootstrap_gain(y_hold, s_champ, s_chall, mcfg["bootstrap_samples"], seed)
    # each model's threshold is chosen on the NEW labelled window, never on the holdout
    t_champ, _ = best_cost_threshold(y_new, predict_champ(X_new), data.amount["test"][:n_new], fp_cost)
    t_chall, _ = best_cost_threshold(y_new, challenger.predict_proba(X_new[names])[:, 1], data.amount["test"][:n_new], fp_cost)
    m_champ = evaluate_scores(y_hold, s_champ, a_hold, t_champ, fp_cost)
    m_chall = evaluate_scores(y_hold, s_chall, a_hold, t_chall, fp_cost)
    gate = promotion_gate(gain, m_champ["cost"], m_chall["cost"], mcfg["min_pr_auc_gain_ci_low"], m_chall["pr_auc"])
    out += ["## 4. Champion vs challenger (fresh holdout, SIMULATED drifted period)", "",
            "| | PR-AUC | recall | precision | business cost |", "|---|---|---|---|---|",
            f"| champion v{champ_version} | {m_champ['pr_auc']:.4f} | {m_champ['recall']:.3f} | {m_champ['precision']:.3f} | {gate['champion_cost']:,.0f} |",
            f"| challenger | {m_chall['pr_auc']:.4f} | {m_chall['recall']:.3f} | {m_chall['precision']:.3f} | {gate['challenger_cost']:,.0f} |", "",
            f"Paired-bootstrap PR-AUC gain: {gain['gain']:+.4f}, 95% CI [{gain['ci_low']:+.4f}, {gain['ci_high']:+.4f}] "
            f"on {len(y_hold):,} rows ({int(y_hold.sum())} fraud).", f"**Gate: {'PASSED' if gate['passed'] else 'REJECTED'}**"] + [f"- {r}" for r in gate["reasons"]] + [""]
    tmp = Path(mcfg["registry_dir"]) / "_challenger_tmp.joblib"
    joblib.dump({"model": challenger, "threshold": t_chall, "features": names, "params": prm}, tmp)
    v2 = registry.register(name, [tmp], {k: float(x) for k, x in m_chall.items()}, params=prm,
                           data_fingerprint=data_fingerprint(X_aug), notes="challenger retrained on train + new window (simulated drift)")
    tmp.unlink()
    if gate["passed"]:
        registry.promote(name, v2, gate, approved_by="demo-reviewer (a human must approve in production)")
        out.append(f"Promoted challenger to production as v{v2}. Previous champion archived (rollback available).")
        back = registry.rollback(name, reason="demo of rollback", approved_by="demo-reviewer")
        out.append(f"Rollback demo: production restored to v{back}.")
        registry.promote(name, v2, gate, approved_by="demo-reviewer")
    else:
        out.append(f"Challenger registered as candidate v{v2} but NOT promoted; v{champ_version} keeps serving.")
    out += ["", "Audit trail:", ""] + [f"- {a['at']} {a['action']} v{a['version']}" + (f" by {a['approved_by']}" if 'approved_by' in a else "")
                                        for a in registry.audit_trail(name)]
    out += ["", "## Limits", "",
            "- Drift here is simulated; real drift is messier (seasonality, campaigns, new merchants).",
            "- Drift is not performance: a model can drift-alert yet still work, or silently degrade without a feature moving.",
            "- Real fraud labels arrive late; true performance monitoring needs a label-feedback pipeline.",
            "- A promotion here is a demo of the mechanism. Production promotion needs a named human and your risk policy."]
    p = cfg["paths"]["reports_dir"] / f"phase9_mlops_{dataset}.md"
    p.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="upi", choices=["upi", "creditcard"])
    run(ap.parse_args().dataset)
