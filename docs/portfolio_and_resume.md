# Portfolio and resume guide

## Resume bullets (every number is measured in this repo; keep "simulated")

- Built an end-to-end fraud detection platform on simulated UPI data: time-split evaluation, random forest selected on business cost, **PR-AUC 0.895 (95% CI 0.83 to 0.95)** on a held-out set with 73 fraud cases.
- Designed a calibrated risk engine (0-100 score, four categories); the top two categories flagged 56 transactions with 53 true frauds on the held-out set.
- Implemented Shapley-value explanations from scratch with a faithfulness (deletion) check and an optional cross-check against the `shap` library.
- Built a FastAPI scoring service with online features, idempotency, named-role API keys, rate limiting and a hash-chained audit log; benchmarked at about 22 ms per transaction in-process.
- Wrote about 220 automated tests, including online/offline feature parity, input fuzzing, concurrency and regression tests, which exposed and fixed a monitoring metric that always read zero and late events that rewound customer state.
- Built read-only investigation agents with guardrails: ML owns the probability, an LLM may only explain, and a human makes every decision.

Pick three or four bullets, not all. Put "simulated data" in the first one.

## GitHub description (one line)
Real-time fraud detection and risk intelligence platform (simulated UPI data): calibrated ML risk scoring, explainability, human-in-the-loop investigation agents, MLOps, and security hardening.

## LinkedIn post outline
1. The problem: accuracy is misleading when fraud is 0.4% of payments.
2. What you built (one sentence plus the architecture picture).
3. One real bug you found by testing, for example the drift metric that always read zero.
4. Honest limits: simulated data, not production.
5. Link to the repo.

## What not to claim
- Do not say "production-ready", "deployed in production", or "detects X% of real fraud".
- Do not quote the 0.895 PR-AUC without "simulated data" and the interval.
- Do not claim Kafka, Docker, MLflow, Evidently or LangGraph results unless you have run them yourself and kept the output.
- Do not claim the LLM improves detection; it only explains.

## Portfolio checklist
- [x] Replace the LICENSE copyright placeholder with the project owner's name
- [ ] Repo public, README renders (check the mermaid diagram on GitHub)
- [ ] 3 to 5 screenshots or a short GIF of the dashboard in `docs/` or the README
- [ ] CI badge green (push once and check the Actions tab)
- [ ] Docker Compose run once by you, with the load-test numbers saved
- [ ] `bandit` and `pip-audit` run; results recorded or issues fixed
- [ ] You can explain every number in the README without notes
