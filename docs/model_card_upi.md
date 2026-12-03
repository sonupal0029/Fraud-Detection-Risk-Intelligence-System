# Model card: UPI fraud risk model (SIMULATED data)

Generated 2026-12-02 06:48 UTC from this project's own result files. Nothing below was typed by hand.

## Intended use
- **Is for:** ranking payment transactions by fraud risk so that analysts can prioritise review, and demonstrating an ML engineering pipeline in a portfolio.
- **Is NOT for:** blocking or releasing real payments, any real customer decision, or any use that treats the scores as proof of fraud.
- **Human oversight:** the system only recommends. A named person records every decision (Phase 7 and 10).

## Data
- **Source:** simulator with seed 42: 1500 customers over 60 days from 2026-01-01, target fraud rate 0.5%.
- **Evaluation:** time-based split (oldest rows train, newest test), so the test set resembles "the future". Test set: 20,411 transactions, **73 fraud**.
- **Fraud scenarios in the simulator:** account takeover, social engineering, rapid small payments. The model can only have learned patterns the simulator contains.

## Model
- Selected: **random_forest** (lowest validation business cost; false-alarm cost assumption INR 50).
- Final score = supervised probability combined with an isolation-forest anomaly signal, then calibrated (the `stacked` calibrator, chosen by lowest cross-validated log loss on validation data, the same rule `build_engine` applies), mapped to a 0-100 score and four policy categories.

## Test-set results (threshold chosen on validation data, not on test)
| model | test_pr_auc | test_pr_auc_ci_low | test_pr_auc_ci_high | test_roc_auc | test_precision | test_recall | test_fpr | test_cost_saving_pct |
|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.2624 | 0.1985 | 0.3512 | 0.9906 | 0.1422 | 0.8767 | 0.0190 | 88.2607 |
| random_forest | 0.8953 | 0.8335 | 0.9497 | 0.9786 | 0.5750 | 0.9452 | 0.0025 | 96.5206 |
| isolation_forest | 0.1396 | 0.0792 | 0.2540 | 0.9214 | 0.0211 | 0.8219 | 0.1371 | 42.3260 |

PR-AUC columns carry a bootstrap 95% interval. With only **73 fraud cases** in the test set the interval is wide: treat differences smaller than that interval as noise.

## Calibration (do the probabilities mean what they say?)
| candidate | val_cv_log_loss | test_brier | test_log_loss | test_ece_tail | test_mean_predicted_pct | test_observed_fraud_pct |
|---|---|---|---|---|---|---|
| raw | 0.00485 | 0.00157 | 0.00636 | 0.00199 | 0.19832 | 0.35765 |
| platt | 0.00372 | 0.00100 | 0.00489 | 0.00094 | 0.30101 | 0.35765 |
| isotonic | 0.00379 | 0.00111 | 0.00450 | 0.00083 | 0.27718 | 0.35765 |
| stacked | 0.00342 | 0.00094 | 0.00480 | 0.00061 | 0.32310 | 0.35765 |

## Risk categories on the test set
| category | transactions | share_of_traffic_pct | frauds | fraud_rate_pct | share_of_all_frauds_pct |
|---|---|---|---|---|---|
| Low | 20,296 | 99.44 | 6 | 0.03 | 8.22 |
| Medium | 59 | 0.29 | 14 | 23.73 | 19.18 |
| High | 17 | 0.08 | 14 | 82.35 | 19.18 |
| Critical | 39 | 0.19 | 39 | 100.00 | 53.42 |

## Known limitations
1. **Simulated data.** Real fraud is rarer, messier and adversarial; none of these numbers transfer to real traffic.
2. **Blind spot found in Phase 11 testing:** for a customer with a familiar device, payee, city and hour, the model alone gave ~0 probability even at 28,000x their usual amount. A rule layer now raises such cases to High for review; it never alters the model's probability, and it fires on 0 of the simulated test transactions, so it is an out-of-range guard rather than a validated detector.
3. **Small test set** (73 fraud cases): wide uncertainty on every metric.
4. **No fairness or bias evaluation.** The data has no protected attributes. A real deployment needs this assessed.
5. **Label delay.** Real fraud labels arrive weeks later, so live performance cannot be read from drift alerts alone.
6. **Throughput.** Roughly 15 to 22 ms per transaction in-process when scored one at a time (varies by run); see `reports/phase11_benchmark_upi.md`.

## Monitoring and change control
Drift monitoring, challenger-vs-champion gating, versioned registry with checksums and rollback: Phase 9. Explanations of individual scores (Shapley contributions): Phase 8. They describe the model, not causes.
