# Phase 9 MLOps report (SIMULATED drift on SIMULATED UPI data)

## 1. Registry
Production `upi_supervised` = v1 (random_forest); verified SHA-256 on load.
Champion TEST PR-AUC 0.8953, cost saving 96.5% (threshold chosen on validation).

## 2. Drift monitoring (reference = training data)

Control (real test period, no tampering): 2 major, 2 moderate of 20 features. Worst: `cust_txn_count_prior` PSI 2.293.
SIMULATED drift: 5 major, 2 moderate. Worst: `cust_txn_count_prior` PSI 2.29.

Top drifted features under simulation:

| feature | PSI | KS | ref mean | cur mean | status |
|---|---|---|---|---|---|
| `cust_txn_count_prior` | 2.293 | 0.535 | 47.4 | 125 | major |
| `amount_to_avg_ratio` | 1.690 | 0.521 | 1.06 | 2.55 | major |
| `amount_inr` | 0.728 | 0.348 | 1.15e+03 | 2.91e+03 | major |
| `log_amount` | 0.728 | 0.348 | 6.43 | 7.34 | major |
| `is_cold_start` | 0.293 | 0.047 | 0.0472 | 0 | major |
| `day_of_week` | 0.103 | 0.154 | 3.01 | 3.55 | moderate |

Prediction (score) drift, fixed probability bins: control PSI 0.003, simulated drift PSI 0.116. Mean score 0.0041 -> 0.0042. Alert rate at the validated threshold (0.045): 0.82% -> 2.41% (x2.93); for rare-event models the alert rate is a more sensitive signal than PSI. Score drift without feature drift usually means a model or pipeline problem, not customer behaviour.

## 3. Retrain trigger

Decision: **triggered but too few new labels: collect more / label the backlog first**
- 5 of 20 features show major drift (worst: cust_txn_count_prior, PSI 2.29)
New labelled window: 10,205 rows, 26 frauds.
(The demo trains a challenger anyway so you can see the gate work; a real pipeline would wait for more labels.)

## 4. Champion vs challenger (fresh holdout, SIMULATED drifted period)

| | PR-AUC | recall | precision | business cost |
|---|---|---|---|---|
| champion v1 | 0.4968 | 0.489 | 0.411 | 129,497 |
| challenger | 0.5873 | 0.149 | 1.000 | 218,558 |

Paired-bootstrap PR-AUC gain: +0.0905, 95% CI [+0.0304, +0.1482] on 10,206 rows (47 fraud).
**Gate: REJECTED**
- business cost is higher (218,558 vs 129,497)

Challenger registered as candidate v2 but NOT promoted; v1 keeps serving.

Audit trail:

- 2026-12-02T06:48:15+00:00 register v1
- 2026-12-02T06:48:15+00:00 promote v1 by initial-setup
- 2026-12-02T06:48:25+00:00 register v2

## Limits

- Drift here is simulated; real drift is messier (seasonality, campaigns, new merchants).
- Drift is not performance: a model can drift-alert yet still work, or silently degrade without a feature moving.
- Real fraud labels arrive late; true performance monitoring needs a label-feedback pipeline.
- A promotion here is a demo of the mechanism. Production promotion needs a named human and your risk policy.