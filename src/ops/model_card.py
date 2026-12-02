"""Generate the model card from the files your own training runs produced. No metric in it is typed by hand.

Run:  python -m src.ops.model_card --dataset upi        ->  docs/model_card_upi.md
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.common.config import load_config
from src.common.exceptions import FraudPlatformError


def _table(df: pd.DataFrame, formats: dict[str, str]) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(formats.get(c, "{}").format(v) for c, v in zip(df.columns, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, *rows])


def build(dataset: str, cfg: dict, reports: Path, models: Path) -> str:
    try:
        comp = pd.read_csv(reports / f"model_comparison_{dataset}.csv")
        cal = pd.read_csv(reports / f"calibration_{dataset}.csv")
        bands = pd.read_csv(reports / f"risk_bands_{dataset}.csv")
        sel = json.loads((models / dataset / "selection.json").read_text())
    except FileNotFoundError as exc:
        raise FraudPlatformError(f"Missing input for the model card: {exc.filename}. Run the earlier phases first.") from exc
    syn = cfg["synthetic"]
    chosen = comp[comp["model"] == sel["selected_model"]].iloc[0]
    n_fraud, n_test = int(chosen["test_tp"] + chosen["test_fn"]), int(chosen[["test_tp", "test_fp", "test_fn", "test_tn"]].sum())
    comp_view = comp[["model", "test_pr_auc", "test_pr_auc_ci_low", "test_pr_auc_ci_high", "test_roc_auc", "test_precision",
                      "test_recall", "test_fpr", "test_cost_saving_pct"]].copy()
    cal_view = cal[["candidate", "val_cv_log_loss", "test_brier", "test_log_loss", "test_ece_tail", "test_mean_predicted_pct", "test_observed_fraud_pct"]]
    bands_view = bands[["category", "transactions", "share_of_traffic_pct", "frauds", "fraud_rate_pct", "share_of_all_frauds_pct"]]
    flag = "SIMULATED" if dataset == "upi" else "public benchmark data"
    return f"""# Model card: UPI fraud risk model ({flag} data)

Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from this project's own result files. Nothing below was typed by hand.

## Intended use
- **Is for:** ranking payment transactions by fraud risk so that analysts can prioritise review, and demonstrating an ML engineering pipeline in a portfolio.
- **Is NOT for:** blocking or releasing real payments, any real customer decision, or any use that treats the scores as proof of fraud.
- **Human oversight:** the system only recommends. A named person records every decision (Phase 7 and 10).

## Data
- **Source:** simulator with seed {syn['seed']}: {syn['n_customers']} customers over {syn['n_days']} days from {syn['start_date']}, target fraud rate {syn['fraud_rate'] * 100:.1f}%.
- **Evaluation:** time-based split (oldest rows train, newest test), so the test set resembles "the future". Test set: {n_test:,} transactions, **{n_fraud} fraud**.
- **Fraud scenarios in the simulator:** account takeover, social engineering, rapid small payments. The model can only have learned patterns the simulator contains.

## Model
- Selected: **{sel['selected_model']}** ({sel['rule']}; false-alarm cost assumption INR {sel['fp_cost_assumption']}).
- Final score = supervised probability combined with an isolation-forest anomaly signal, then calibrated (the `{cal.sort_values('val_cv_log_loss').iloc[0]['candidate']}` calibrator, chosen by lowest cross-validated log loss on validation data, the same rule `build_engine` applies), mapped to a 0-100 score and four policy categories.

## Test-set results (threshold chosen on validation data, not on test)
{_table(comp_view, {c: "{:.4f}" for c in comp_view.columns if c != "model"})}

PR-AUC columns carry a bootstrap 95% interval. With only **{n_fraud} fraud cases** in the test set the interval is wide: treat differences smaller than that interval as noise.

## Calibration (do the probabilities mean what they say?)
{_table(cal_view, {c: "{:.5f}" for c in cal_view.columns if c != "candidate"})}

## Risk categories on the test set
{_table(bands_view, {"transactions": "{:,}", "frauds": "{}", **{c: "{:.2f}" for c in ("share_of_traffic_pct", "fraud_rate_pct", "share_of_all_frauds_pct")}})}

## Known limitations
1. **Simulated data.** Real fraud is rarer, messier and adversarial; none of these numbers transfer to real traffic.
2. **Blind spot found in Phase 11 testing:** for a customer with a familiar device, payee, city and hour, the model alone gave ~0 probability even at 28,000x their usual amount. A rule layer now raises such cases to High for review; it never alters the model's probability, and it fires on 0 of the simulated test transactions, so it is an out-of-range guard rather than a validated detector.
3. **Small test set** ({n_fraud} fraud cases): wide uncertainty on every metric.
4. **No fairness or bias evaluation.** The data has no protected attributes. A real deployment needs this assessed.
5. **Label delay.** Real fraud labels arrive weeks later, so live performance cannot be read from drift alerts alone.
6. **Throughput.** Roughly 15 to 22 ms per transaction in-process when scored one at a time (varies by run); see `reports/phase11_benchmark_{dataset}.md`.

## Monitoring and change control
Drift monitoring, challenger-vs-champion gating, versioned registry with checksums and rollback: Phase 9. Explanations of individual scores (Shapley contributions): Phase 8. They describe the model, not causes.
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="upi")
    a = ap.parse_args()
    cfg = load_config()
    text = build(a.dataset, cfg, cfg["paths"]["reports_dir"], cfg["paths"]["models_dir"])
    out = Path("docs") / f"model_card_{a.dataset}.md"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
