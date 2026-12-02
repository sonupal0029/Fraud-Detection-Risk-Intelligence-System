# Interview guide

Answer from what you built. Each answer ends with a sentence you can defend with a file in this repo.

## Problem framing
**Why not just use accuracy?** Fraud is about 0.4% of payments, so always saying "legitimate" scores 99.64%. The best model here scores 99.73%. I used PR-AUC and a business cost (INR 50 per false alarm plus the amount of missed fraud). See `reports/model_comparison_upi.csv`.

**Why PR-AUC over ROC-AUC?** ROC-AUC counts the huge legitimate class, so it looks good even for weak models (logistic regression has ROC-AUC 0.99 but PR-AUC 0.26).

**How did you pick the threshold?** On validation data by minimising business cost, then applied unchanged to the test set. The test set was never used for tuning.

## Data and features
**Why a time-based split?** A random split lets the model see future patterns and inflates results. Train on the past, test on the newest 20%.

**How do you avoid train/serve skew?** One feature definition for online and offline, plus a parity test that proves they match. Late or backdated events cannot rewrite history (`tests/test_robustness.py`).

**Your data is simulated. Does it matter?** Yes. It proves the engineering, not real-world accuracy. Real fraud is adversarial, rarer, and labels arrive weeks late. I say this in the README.

## Modelling
**Why random forest over logistic regression?** Higher PR-AUC (0.895 vs 0.262) on the same split; fraud signals interact (amount x hour x new device).

**How wide is your uncertainty?** Bootstrap 95% interval 0.83 to 0.95 with only 73 fraud cases. Differences inside the interval are not meaningful.

**What does calibration give you?** "30%" means about 30%, so scores and categories are comparable across model versions. I choose the calibrator by lowest cross-validated log loss.

**Class imbalance?** Class weights and cost-based thresholds rather than SMOTE; no synthetic rows leaking into validation.

## Explainability
**How do you explain a prediction?** Shapley values (Monte-Carlo permutation sampling with antithetic pairs). Contributions sum exactly to prediction minus baseline, and a deletion test checks that removing top features reduces the score more than removing random ones. Limitation: background data is sampled per feature independently.

## Agents and LLMs
**Where does the LLM sit?** Nowhere in the decision. The ML model owns the probability; agents use four read-only tools; a guardrail rejects explanations that contain numbers not in the evidence; a deterministic template is the default. A human decides.

**Why not let an agent block transactions?** Wrong blocks cost customers; accountability needs a named person; an agent can be manipulated by text in the data.

## MLOps
**How do you detect drift?** PSI, KS test and alert-rate shift on features and scores. Real bug: PSI always read 0 on scores that are mostly zero, because decile bins collapsed. Fix: a dedicated bin for the dominant value and fixed score bins, plus a test that fails on the old code.

**How do you roll out a new model?** Candidate in the registry, champion/challenger gate with a paired bootstrap, named approver, checksum pin, rollback. Honest gap: the registry is not wired to serving; swapping is manual.

## Security and reliability
**Real bugs testing found?** (1) reviewer impersonation: decision reviewer is now bound to the authenticated key, not the request body; (2) late events rewound a customer's last-seen time; (3) the model was blind to extreme amounts, so a post-model safety rule can raise (never lower) the category.

**Performance?** Roughly 15 to 22 ms per transaction in-process (about 45 to 65/s, varies by run). Threads were worse because of the GIL; batching cut per-transaction cost by over 100x. Not yet measured through HTTP in Docker.

## Tough questions (answer honestly)
**Is this production-ready?** No. See `docs/production_readiness.md`: simulated data, small test set, no fairness evaluation, per-process limits, dashboard has no login.

**What would you do next with real data?** Validate on delayed labels, add fairness and segment analysis, shadow-mode deployment, Kafka consumer for scale, red-team the LLM path.

## Practice assignment
Pick any number in the README and trace it back to the file and command that produced it, in under two minutes.
