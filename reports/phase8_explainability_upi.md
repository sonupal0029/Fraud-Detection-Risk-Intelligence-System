# Phase 8 explainability report (upi, SIMULATED data)

Backend: `builtin` | background rows: 200 | permutations per transaction: 64
Explained quantity: the supervised model's raw fraud probability.

## Local explanations (highest-scoring test transactions)

Additivity check (base + sum(contributions) - prediction), max abs error: 2.22e-16

### Test row 3001: model probability 0.960 (true label: fraud; background average 0.000)
- `time_since_last_txn_sec` = 26 raises the score by 0.292
- `is_new_payee` = 1 raises the score by 0.153
- `amount_inr` = 47.7 raises the score by 0.113
- `txn_count_last_1h` = 5 raises the score by 0.092
- `log_amount` = 3.89 raises the score by 0.079

### Test row 2999: model probability 0.955 (true label: fraud; background average 0.000)
- `time_since_last_txn_sec` = 12 raises the score by 0.237
- `is_new_payee` = 1 raises the score by 0.187
- `amount_inr` = 32.4 raises the score by 0.143
- `log_amount` = 3.51 raises the score by 0.111
- `txn_count_last_1h` = 4 raises the score by 0.091

### Test row 11385: model probability 0.920 (true label: fraud; background average 0.000)
- `time_since_last_txn_sec` = 5 raises the score by 0.306
- `txn_count_last_1h` = 4 raises the score by 0.145
- `is_new_payee` = 1 raises the score by 0.109
- `amount_inr` = 60.2 raises the score by 0.070
- `log_amount` = 4.11 raises the score by 0.070

### Test row 11384: model probability 0.905 (true label: fraud; background average 0.000)
- `time_since_last_txn_sec` = 22 raises the score by 0.263
- `is_new_payee` = 1 raises the score by 0.178
- `txn_count_last_1h` = 3 raises the score by 0.125
- `amount_inr` = 64.8 raises the score by 0.072
- `log_amount` = 4.19 raises the score by 0.056

### Test row 11387: model probability 0.900 (true label: fraud; background average 0.002)
- `time_since_last_txn_sec` = 49 raises the score by 0.305
- `txn_count_last_1h` = 5 raises the score by 0.152
- `is_new_payee` = 1 raises the score by 0.129
- `amount_inr` = 133 raises the score by 0.073
- `log_amount` = 4.9 raises the score by 0.063

## Global importance (mean |contribution| over a 50/50 fraud / legitimate test sample)

| feature | mean abs Shapley | permutation importance (drop in PR-AUC) | impurity importance |
|---|---|---|---|
| `time_since_last_txn_sec` | 0.0378 | 0.4213 | 0.2443 |
| `is_new_payee` | 0.0231 | 0.3546 | 0.1437 |
| `amount_inr` | 0.0170 | 0.0275 | 0.1019 |
| `txn_count_last_1h` | 0.0152 | 0.0349 | 0.1028 |
| `log_amount` | 0.0151 | 0.0390 | 0.0873 |
| `cust_txn_count_prior` | 0.0142 | 0.0081 | 0.0145 |
| `amount_to_avg_ratio` | 0.0134 | 0.0868 | 0.1578 |
| `txn_type_P2P` | 0.0073 | 0.0507 | 0.0274 |
| `txn_type_P2M` | 0.0072 | 0.0179 | 0.0182 |
| `hour` | 0.0044 | 0.0159 | 0.0197 |
| `amount_sum_last_24h` | 0.0040 | 0.0092 | 0.0153 |
| `cust_avg_amount_prior` | 0.0022 | 0.0171 | 0.0188 |

Rank agreement (Spearman): Shapley vs permutation = 0.82, Shapley vs impurity = 0.92. Disagreement is normal and informative: impurity importance is biased toward features with many split points, permutation importance measures effect on accuracy, Shapley measures effect on the model's output.

## Faithfulness (deletion) check on the top-1% scored transactions

Neutralising the top-3 attributed features lowers the score by 0.129 on average, versus 0.069 for 3 random features. Top-3 beat random on 76% of 100 transactions.

## Limits you must state

- Attributions describe the MODEL, not the world: they do not prove why fraud happened.
- They depend on the background set (here: normal training transactions).
- Correlated features (e.g. new device and new payee) share credit; one alone may look smaller than it is.
- Monte Carlo estimates have sampling noise; raise `--n-perm` to reduce it.
- UPI data is SIMULATED, so these explanations show the pipeline works, not real-world fraud drivers.