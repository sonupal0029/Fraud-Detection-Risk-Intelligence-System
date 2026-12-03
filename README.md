
# Real-Time Fraud Detection & Risk Intelligence Platform

An end-to-end fraud detection system built as a learning and portfolio project: simulated UPI-style payments are scored in real time by machine-learning models, turned into a calibrated risk score, investigated by a small team of read-only AI agents, and finally decided by a **named human analyst**. It covers the whole lifecycle: data, models, serving, explainability, MLOps, a dashboard, security and tests.

> **Read this first.** All transaction data is **simulated**. The numbers below show that the engineering works; they say nothing about how this would perform on real fraud. The system recommends actions and **never blocks a payment**. It is **not production-ready**: see [the readiness assessment](docs/production_readiness.md) for exactly why.

## What it does

| Stage                | What happens                                                                                                                                                     | Where                                                    |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| Data                 | Simulator with three fraud scenarios (account takeover, social engineering, rapid small payments), cleaning, 20 behavioural features, **time-based** split | `src/data`, `src/features`                           |
| Models               | Logistic regression, random forest, XGBoost (optional), isolation forest; chosen by **business cost**, not accuracy                                        | `src/models`                                           |
| Deep learning        | Autoencoder and PCA anomaly detection, score fusion (PyTorch optional)                                                                                           | `src/models`                                           |
| Risk engine          | Calibrated probability → 0-100 score → Low / Medium / High / Critical, with plain-language signals                                                             | `src/risk`                                             |
| Real-time API        | FastAPI scoring service with online feature store (memory or Redis), PostgreSQL, idempotency, WebSocket alerts                                                   | `src/serving`                                          |
| Investigation agents | Five agents (investigate, analyse risk, explain, recommend, report) with read-only tools, policy retrieval and guardrails; LangGraph wiring optional             | `src/agents`                                           |
| Explainability       | From-scratch Shapley values, global and per-transaction, with faithfulness checks                                                                                | `src/explain`                                          |
| MLOps                | Checksummed model registry with rollback, drift detection (PSI, KS, alert rate), champion/challenger gate, CI                                                    | `src/mlops`, `.github`                               |
| Web console          | Browser app: check a payment, alert queue, case review and decisions, model results (no extra packages)                                                          | `src/webui` (Streamlit alternative: `src/dashboard`) |
| Security and testing | Roles, rate limits, audit chain, model pinning, hostile-input and concurrency tests                                                                              | `src/security`, `tests`                              |

## Architecture

```mermaid
flowchart LR
    C["Payment system"] -->|"HTTPS + API key"| MW["Security middleware<br/>rate limit, size cap, headers"]
    MW --> API["FastAPI service<br/>roles and audit"]
    API --> FS[("Feature store<br/>memory or Redis")]
    FS --> ML["ML models<br/>supervised + anomaly"]
    ML --> RE["Risk engine<br/>calibrated probability<br/>score and category"]
    RE --> SR["Safety rules<br/>can only raise a category"]
    SR --> DB[("PostgreSQL<br/>transactions, alerts,<br/>investigations")]
    SR -->|"High and Critical"| WS["WebSocket alerts"]
    DB --> AG["Investigation agents<br/>read-only tools + policy RAG"]
    AG --> HD{{"Analyst decision<br/>named and audited"}}
    D["Web console"] --> API
    HD --> AU[("Hash-chained<br/>audit log")]
    REG["Registry, drift,<br/>CI/CD"] -.-> ML
```

Three rules shape the design:

1. **The ML model owns the probability.** Rules may raise a category; AI text may explain a score. Neither can change the probability.
2. **Humans decide.** Agents have four read-only tools. No endpoint lets software block, approve or release a payment.
3. **Say what was and was not verified.** Every report states its limits, and simulated data is labelled as such.

## Results (simulated data)

Test set: the newest 20% of a 60-day simulation, **20,411 transactions of which 73 are fraud**. The decision threshold was chosen on validation data, never on the test set.

Source files: `reports/model_comparison_upi.csv`, `reports/risk_bands_upi.csv` (regenerate them with the commands below).

| Model                              | PR-AUC (95% bootstrap CI)           | Precision       | Recall          | False-positive rate |
| ---------------------------------- | ----------------------------------- | --------------- | --------------- | ------------------- |
| Logistic regression                | 0.2624 (0.1985 to 0.3512)           | 14.2%           | 87.7%           | 1.90%               |
| **Random forest (selected)** | **0.8953 (0.8335 to 0.9497)** | **57.5%** | **94.5%** | **0.25%**     |
| Isolation forest (unsupervised)    | 0.1396 (0.0792 to 0.2540)           | 2.1%            | 82.2%           | 13.71%              |

How to read this honestly:

- **Accuracy is a trap here.** The random forest scores 99.73% accuracy, but a model that always says "legitimate" scores 99.64%. That is why the project uses PR-AUC and a business cost (false alarms cost INR 50 each plus the amount of any missed fraud; the random forest cuts that cost by 96.5% versus having no model, under that assumption).
- **73 fraud cases is small.** The interval is wide; do not over-read differences inside it.
- **Risk categories on the same test set.** Critical: 39 transactions, all fraud. High: 17, 14 fraud. Medium: 59, 14 fraud. Low: 20,296, 6 fraud. Alerting on High and above gives 56 alerts with 53 real frauds (94.6% precision) and catches 72.6% of all fraud; Medium catches more fraud at the cost of more reviews. That trade-off is a business decision.
- **Latency varies by workload.** The benchmark on this Windows 11 machine measured 19 transactions/second with one thread and 17 transactions/second with two threads for in-process scoring. Model-only batch scoring reached 2,147 transactions/second at batch size 128. Batch scoring excludes feature engineering and storage; see the [benchmark report](reports/phase11_benchmark_upi.md).

More: [model card](docs/model_card_upi.md), [explainability report](reports/phase8_explainability_upi.md), [MLOps report](reports/phase9_mlops_upi.md).

## Quick start (Windows PowerShell, Python 3.11+)

Shortcut: `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` does all the steps below, then `scripts\run_console.ps1` opens the web console. These scripts are written for Windows.

```powershell
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python -m src.data.build_dataset                 # simulate, clean, build features, time-split
python -m src.models.train --dataset upi         # train and compare models
python -m src.risk.build_engine --dataset upi    # calibration, risk score, categories
python -m pytest -q                              # run the tests
```

Then explore:

```powershell
python -m src.agents.demo                                # five agents investigate the top alerts (offline, no LLM)
python -m src.explain.run_phase8 --dataset upi           # Shapley explanations and faithfulness checks
python -m src.mlops.run_phase9 --dataset upi             # drift monitoring and champion/challenger gate
python -m src.ops.benchmark                              # latency and throughput on your machine
python -m src.ops.model_card --dataset upi               # regenerate the model card from your results

python -m src.webui.server                               # web console at http://127.0.0.1:8501 (no extra packages)
python -m src.serving.check_transaction --examples       # or check one payment from the command line
```

## Run the API with Docker (PostgreSQL + Redis + FastAPI)

```powershell
Copy-Item .env.example .env
# Edit .env and set strong local credentials before starting.
docker compose up --build
# Open http://127.0.0.1:8000/docs
python -m src.serving.simulator --help                   # send simulated traffic
python -m src.ops.load_test --url http://127.0.0.1:8000 --api-key <key> --requests 200 --concurrency 4
```

Production-style settings (named keys with roles, audit secret, pinned model file) are described in [.env.example](.env.example) and the [deployment guide](docs/deployment.md).

## Optional pieces

| Extra   | Install                                                                 | Enables                                                                                                                                                                                                                                                       |
| ------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Serving | `python -m pip install -r requirements-serving.txt`                   | FastAPI, PostgreSQL, Redis                                                                                                                                                                                                                                    |
| Agents  | `python -m pip install -r requirements-agents.txt`                    | LangGraph wiring and optional real-LLM explanations: set `FRAUD_LLM_PROVIDER` (`anthropic`, `openai` or `groq`), `FRAUD_LLM_MODEL` and the provider's key in `.env` (never commit it). Only masked identifiers are sent; use simulated data only. |
| MLOps   | `python -m pip install -r requirements-mlops.txt`                     | MLflow, Evidently, the `shap` cross-check                                                                                                                                                                                                                   |
| PyTorch | See `requirements.txt` for the optional CPU installation instructions | Autoencoder (otherwise PCA is used)                                                                                                                                                                                                                           |

Anything optional that is missing is skipped by the tests, and the report says what was not run.

## Design decisions worth discussing

- **Time-based split**, never random: a random split lets the model learn tomorrow's patterns and overstates performance.
- **Class weights instead of SMOTE**, and thresholds from **business cost**, because fraud is rare and errors are not equally expensive.
- **Calibration** (Platt / isotonic / stacked, chosen by cross-validated log loss) so that "30%" means about 30%.
- **Online and offline features share one definition** and a parity test proves they agree; late events cannot rewrite a customer's history.
- **Agents use only allow-listed read-only tools**, mask identifiers, cite policy passages, and a guardrail rejects explanations that invent numbers. A deterministic template narrator is the default; a real LLM is opt-in and falls back to the template if it breaks the rules.
- **Fail closed** for security: production refuses to start with weak settings, and a decision is not recorded if its audit entry cannot be written.

## Testing

Latest verified full-suite run: **260 passed, 4 skipped, 12 warnings**. Skips include optional integration tests when their services or dependencies are unavailable. The Redis integration tests were also run separately with Redis enabled and passed.

The suite includes parity between online and offline features, input fuzzing, concurrency tests, security tests, and regression tests. Testing found and fixed real problems: a monitoring metric that always read zero, late events that rewound customer state, reviewer impersonation, and a model blind spot for extreme amounts. They are written up in the [security review](docs/security_review.md).

## Limitations

- Simulated data only; real fraud is rarer, adversarial and arrives with delayed labels.
- Small test set (73 fraud cases); no fairness evaluation; no real-LLM red-teaming.
- In-process benchmark throughput was 19 transactions/second with one thread and 17 with two threads on the documented machine. Production would need micro-batching, multiple processes and shared state.
- The dashboard has no login; TLS, metrics and alerting are not included.
- Full list: [production readiness](docs/production_readiness.md), [threat model](docs/threat_model.md), [runbook](docs/runbook.md).

## Documentation

[Deployment guide](docs/deployment.md) | [Demo script](docs/demo_script.md) | [Portfolio and resume guide](docs/portfolio_and_resume.md) | [Interview guide](docs/interview_guide.md) | [Security review](docs/security_review.md)

## License

MIT, see [LICENSE](LICENSE). The investigation policy in `docs/policies/` is fictional.
