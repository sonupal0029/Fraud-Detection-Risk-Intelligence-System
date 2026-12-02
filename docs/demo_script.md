# Five-minute demo script

Setup (before the call): run the quick start, then start the web console (`python -m src.webui.server`). Have the README open.

| Time | Show | Say |
|---|---|---|
| 0:00 | README architecture diagram | "Simulated UPI payments are scored by an ML model, converted to a calibrated risk score, investigated by read-only agents, and decided by a named human. Software never blocks a payment." |
| 0:45 | README results table | "I chose the random forest on business cost and PR-AUC, not accuracy. An always-legitimate model gets 99.64% accuracy; mine gets 99.73%, so accuracy says almost nothing. PR-AUC is 0.895 with a 95% interval of 0.83 to 0.95, on only 73 fraud cases, so I don't over-read it. It is simulated data." |
| 1:45 | Web console: Check a payment, then Overview | "Risk bands on the held-out newest 20% of data. Critical is 39 transactions, all fraud; High is 17 with 14 fraud." |
| 2:30 | Web console: Alerts, open one case | "The agents gather history through read-only tools, cite policy passages, and the explanation comes from Shapley values, so the reasons add up to the score. The text is a template by default; an LLM is opt-in and is rejected if it invents numbers." |
| 3:30 | Record a decision | "The decision is tied to the authenticated analyst and written to a hash-chained audit log. If the audit write fails, the decision fails." |
| 4:15 | Models page, then `reports/phase9_mlops_upi.md` | "Model results and risk-level separation here; the MLOps report covers the checksummed registry with rollback, drift checks, and a champion/challenger gate." |
| 4:45 | Limitations slide (README) | "Not production-ready: simulated data, 73 frauds, no fairness study, per-process limits, no dashboard login. The production-readiness doc lists them." |

Backup plan if the console fails: run `python -m src.agents.demo` and show the printed investigation.

Likely follow-ups: see [interview_guide.md](interview_guide.md).
