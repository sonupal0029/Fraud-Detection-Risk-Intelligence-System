# Phase 8 explainability report (upi, SIMULATED data)

Backend: `builtin` | background rows: 200 | permutations per transaction: 128
Background selection: legitimate training transactions.
Explained quantity: the supervised model's raw fraud probability.

## Local explanations (highest-scoring test transactions)

Additivity check (base + sum(contributions) - prediction), max abs error: 1.11e-16

### Test row 3001: model probability 0.960 (true label: fraud; background average 0.000)
- `time_since_last_txn_sec` = 26 raises the score by 0.264
- `is_new_payee` = 1 raises the score by 0.158
- `amount_inr` = 47.7 raises the score by 0.118
- `log_amount` = 3.89 raises the score by 0.107
- `txn_count_last_1h` = 5 raises the score by 0.099

### Test row 2999: model probability 0.955 (true label: fraud; background average 0.000)
- `time_since_last_txn_sec` = 12 raises the score by 0.268
- `is_new_payee` = 1 raises the score by 0.122
- `log_amount` = 3.51 raises the score by 0.106
- `amount_inr` = 32.4 raises the score by 0.103
- `txn_count_last_1h` = 4 raises the score by 0.087

### Test row 11385: model probability 0.920 (true label: fraud; background average 0.000)
- `time_since_last_txn_sec` = 5 raises the score by 0.293
- `is_new_payee` = 1 raises the score by 0.143
- `txn_count_last_1h` = 4 raises the score by 0.113
- `amount_inr` = 60.2 raises the score by 0.088
- `log_amount` = 4.11 raises the score by 0.072

### Test row 11384: model probability 0.905 (true label: fraud; background average 0.001)
- `time_since_last_txn_sec` = 22 raises the score by 0.272
- `is_new_payee` = 1 raises the score by 0.159
- `txn_count_last_1h` = 3 raises the score by 0.116
- `amount_inr` = 64.8 raises the score by 0.072
- `log_amount` = 4.19 raises the score by 0.072

### Test row 11387: model probability 0.900 (true label: fraud; background average 0.001)
- `time_since_last_txn_sec` = 49 raises the score by 0.256
- `is_new_payee` = 1 raises the score by 0.154
- `txn_count_last_1h` = 5 raises the score by 0.152
- `amount_inr` = 133 raises the score by 0.068
- `log_amount` = 4.9 raises the score by 0.066

## Global importance (mean |contribution| over a 50/50 fraud / legitimate test sample)

| feature | mean abs Shapley | permutation importance (drop in PR-AUC) | impurity importance |
|---|---|---|---|
| `time_since_last_txn_sec` | 0.0370 | 0.4213 | 0.2443 |
| `is_new_payee` | 0.0229 | 0.3546 | 0.1437 |
| `amount_inr` | 0.0167 | 0.0275 | 0.1019 |
| `log_amount` | 0.0152 | 0.0390 | 0.0873 |
| `txn_count_last_1h` | 0.0150 | 0.0349 | 0.1028 |
| `cust_txn_count_prior` | 0.0141 | 0.0081 | 0.0145 |
| `amount_to_avg_ratio` | 0.0137 | 0.0868 | 0.1578 |
| `txn_type_P2P` | 0.0078 | 0.0507 | 0.0274 |
| `txn_type_P2M` | 0.0073 | 0.0179 | 0.0182 |
| `hour` | 0.0042 | 0.0159 | 0.0197 |
| `amount_sum_last_24h` | 0.0041 | 0.0092 | 0.0153 |
| `cust_avg_amount_prior` | 0.0020 | 0.0171 | 0.0188 |

Rank agreement (Spearman): Shapley vs permutation = 0.83, Shapley vs impurity = 0.91. Disagreement is normal and informative: impurity importance is biased toward features with many split points, permutation importance measures effect on accuracy, Shapley measures effect on the model's output.

## Faithfulness (deletion) check on the top-1% scored transactions

Neutralising the top-3 attributed features lowers the score by 0.128 on average, versus 0.069 for 3 random features. Top-3 beat random on 77% of 100 transactions.

## Limits you must state

- Attributions describe the MODEL, not the world: they do not prove why fraud happened.
- They depend on the background set (here: normal training transactions).
- Correlated features (e.g. new device and new payee) share credit; one alone may look smaller than it is.
- Monte Carlo estimates have sampling noise; raise `--n-perm` to reduce it.
- UPI data is SIMULATED, so these explanations show the pipeline works, not real-world fraud drivers.