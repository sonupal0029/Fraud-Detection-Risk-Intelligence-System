# Phase 9 MLOps report (SIMULATED drift on SIMULATED UPI data)

## 1. Registry
Production `upi_supervised` = v1 (random_forest); verified SHA-256 on load.
Champion TEST PR-AUC 0.8953, cost saving 96.5% (threshold chosen on validation).

## 2. Drift monitoring (reference = training data)

Control (real test period, no tampering): 2 major, 2 moderate of 20 features. Worst: `cust_txn_count_prior` PSI 2.293.
SIMULATED drift: 2 major, 2 moderate. Worst: `cust_txn_count_prior` PSI 2.29.

Top drifted features under simulation:

| feature | PSI | KS | ref mean | cur mean | status |
|---|---|---|---|---|---|
| `cust_txn_count_prior` | 2.293 | 0.535 | 47.4 | 125 | major |
| `is_cold_start` | 0.293 | 0.047 | 0.0472 | 0 | major |
| `day_of_week` | 0.103 | 0.154 | 3.01 | 3.55 | moderate |
| `is_weekend` | 0.103 | 0.154 | 0.287 | 0.441 | moderate |
| `amount_to_avg_ratio` | 0.073 | 0.092 | 1.06 | 1.23 | stable |
| `amount_inr` | 0.028 | 0.071 | 1.15e+03 | 1.4e+03 | stable |

Prediction (score) drift, fixed probability bins: control PSI 0.003, simulated drift PSI 0.008. Mean score 0.0041 -> 0.0022. Alert rate at the validated threshold (0.045): 0.82% -> 0.79% (x0.96); for rare-event models the alert rate is a more sensitive signal than PSI. Score drift without feature drift usually means a model or pipeline problem, not customer behaviour.

## 3. Retrain trigger

Decision: **no action**
New labelled window: 10,205 rows, 26 frauds.
(The demo trains a challenger anyway so you can see the gate work; a real pipeline would wait for more labels.)

## 4. Champion vs challenger (fresh holdout, SIMULATED drifted period)

| | PR-AUC | recall | precision | business cost |
|---|---|---|---|---|
| champion v1 | 0.8622 | 0.957 | 0.542 | 2,752 |
| challenger | 0.8621 | 0.277 | 1.000 | 177,172 |

Paired-bootstrap PR-AUC gain: -0.0000, 95% CI [-0.0331, +0.0327] on 10,206 rows (47 fraud).
**Gate: REJECTED**
- PR-AUC gain -0.0000 not significant (95% CI [-0.0331, +0.0327] includes 0.0)
- business cost is higher (177,172 vs 2,752)

Challenger registered as candidate v3 but NOT promoted; v1 keeps serving.

Audit trail:

- 2026-11-28T06:18:55+00:00 register v1
- 2026-11-28T06:18:55+00:00 promote v1 by initial-setup
- 2026-11-28T06:19:03+00:00 register v2
- 2026-11-28T06:23:23+00:00 register v3

## Limits

- Drift here is simulated; real drift is messier (seasonality, campaigns, new merchants).
- Drift is not performance: a model can drift-alert yet still work, or silently degrade without a feature moving.
- Real fraud labels arrive late; true performance monitoring needs a label-feedback pipeline.
- A promotion here is a demo of the mechanism. Production promotion needs a named human and your risk policy.