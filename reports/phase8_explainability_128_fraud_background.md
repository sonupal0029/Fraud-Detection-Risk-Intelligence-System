# Phase 8 explainability report (upi, SIMULATED data)

Backend: `builtin` | background rows: 200 | permutations per transaction: 128
Background selection: fraud-only training transactions.
Explained quantity: the supervised model's raw fraud probability.

## Local explanations (highest-scoring test transactions)

Additivity check (base + sum(contributions) - prediction), max abs error: 2.22e-16

### Test row 3001: model probability 0.960 (true label: fraud; background average 0.865)
- `time_since_last_txn_sec` = 26 raises the score by 0.146
- `txn_count_last_1h` = 5 raises the score by 0.052
- `hour` = 13 lowers the score by 0.032
- `cust_txn_count_prior` = 85 lowers the score by 0.030
- `amount_sum_last_24h` = 1.19e+03 lowers the score by 0.030

### Test row 2999: model probability 0.955 (true label: fraud; background average 0.866)
- `time_since_last_txn_sec` = 12 raises the score by 0.137
- `cust_txn_count_prior` = 84 lowers the score by 0.054
- `txn_count_last_1h` = 4 raises the score by 0.042
- `amount_sum_last_24h` = 1.16e+03 lowers the score by 0.032
- `log_amount` = 3.51 raises the score by 0.030

### Test row 11385: model probability 0.920 (true label: fraud; background average 0.875)
- `time_since_last_txn_sec` = 5 raises the score by 0.091
- `txn_count_last_1h` = 4 raises the score by 0.050
- `amount_to_avg_ratio` = 0.233 lowers the score by 0.041
- `cust_avg_amount_prior` = 259 lowers the score by 0.033
- `log_amount` = 4.11 raises the score by 0.028

### Test row 11384: model probability 0.905 (true label: fraud; background average 0.872)
- `time_since_last_txn_sec` = 22 raises the score by 0.125
- `txn_count_last_1h` = 3 raises the score by 0.073
- `txn_type_P2P` = 0 lowers the score by 0.035
- `cust_avg_amount_prior` = 268 lowers the score by 0.033
- `amount_to_avg_ratio` = 0.242 lowers the score by 0.031

### Test row 11387: model probability 0.900 (true label: fraud; background average 0.862)
- `time_since_last_txn_sec` = 49 raises the score by 0.150
- `txn_count_last_1h` = 5 raises the score by 0.066
- `cust_avg_amount_prior` = 251 lowers the score by 0.047
- `txn_type_P2P` = 0 lowers the score by 0.042
- `amount_to_avg_ratio` = 0.532 lowers the score by 0.042

## Global importance (mean |contribution| over a 50/50 fraud / legitimate test sample)

| feature | mean abs Shapley | permutation importance (drop in PR-AUC) | impurity importance |
|---|---|---|---|
| `time_since_last_txn_sec` | 0.1421 | 0.4213 | 0.2443 |
| `cust_txn_count_prior` | 0.0961 | 0.0081 | 0.0145 |
| `is_new_payee` | 0.0905 | 0.3546 | 0.1437 |
| `amount_inr` | 0.0657 | 0.0275 | 0.1019 |
| `txn_count_last_1h` | 0.0623 | 0.0349 | 0.1028 |
| `log_amount` | 0.0606 | 0.0390 | 0.0873 |
| `amount_to_avg_ratio` | 0.0603 | 0.0868 | 0.1578 |
| `txn_type_P2P` | 0.0384 | 0.0507 | 0.0274 |
| `hour` | 0.0321 | 0.0159 | 0.0197 |
| `amount_sum_last_24h` | 0.0308 | 0.0092 | 0.0153 |
| `txn_type_P2M` | 0.0270 | 0.0179 | 0.0182 |
| `is_night` | 0.0230 | 0.0053 | 0.0127 |

Rank agreement (Spearman): Shapley vs permutation = 0.74, Shapley vs impurity = 0.89. Disagreement is normal and informative: impurity importance is biased toward features with many split points, permutation importance measures effect on accuracy, Shapley measures effect on the model's output.

## Faithfulness (deletion) check on the top-1% scored transactions

Neutralising the top-3 attributed features lowers the score by 0.089 on average, versus 0.021 for 3 random features. Top-3 beat random on 63% of 100 transactions.

## Limits you must state

- Attributions describe the MODEL, not the world: they do not prove why fraud happened.
- They depend on the background set (here: fraud-only training transactions).
- Correlated features (e.g. new device and new payee) share credit; one alone may look smaller than it is.
- Monte Carlo estimates have sampling noise; raise `--n-perm` to reduce it.
- UPI data is SIMULATED, so these explanations show the pipeline works, not real-world fraud drivers.