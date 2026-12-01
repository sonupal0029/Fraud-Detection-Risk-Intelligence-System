# Fraud Detection & Risk Intelligence Platform: Complete Project Documentation

**Who this is for:** anyone, including people with no machine-learning background. Technical terms are explained the first time they appear and again in the [glossary](#8-glossary).

> **Important, read once.** All transactions in this project are **simulated**. They are not real bank or UPI payments. The system **recommends**; it never blocks a payment by itself. A human analyst makes every final decision. Reviewer identity is authenticated in API mode; the local Web UI has no login. The project is a learning and portfolio system and is **not production-ready** (see [Limitations](#12-limitations-and-honest-caveats)).

---

## Contents
1. [What the project does](#1-what-the-project-does)
2. [The problem, in plain words](#2-the-problem-in-plain-words)
3. [Architecture](#3-architecture)
4. [What happens to one transaction, step by step](#4-what-happens-to-one-transaction-step-by-step)
5. [**How to check whether a transaction is fraud** (4 ways)](#5-how-to-check-whether-a-transaction-is-fraud)
6. [How to read the result](#6-how-to-read-the-result)
7. [Setup from scratch](#7-setup-from-scratch)
8. [Glossary](#8-glossary)
9. [Project folder map](#9-project-folder-map)
10. [Results (simulated data)](#10-results-simulated-data)
11. [Security, testing and monitoring](#11-security-testing-and-monitoring)
12. [Limitations and honest caveats](#12-limitations-and-honest-caveats)
13. [Troubleshooting](#13-troubleshooting)
14. [FAQ](#14-faq)

---

## 1. What the project does

When someone makes a digital payment, the system answers four questions within a fraction of a second:

1. **How likely is this payment to be fraud?** (a machine-learning model gives a probability)
2. **How risky is it overall?** (a score from 0 to 100 and a category: Low, Medium, High or Critical)
3. **Why?** (plain-language reasons, for example "amount is 57 times this customer's average")
4. **What should happen next?** (approve, ask for extra verification, send to an analyst, or recommend a hold for an analyst to approve)

For risky payments it then helps a human analyst investigate: it gathers the customer's history, cites the bank's policy, explains the score, and records the analyst's decision in a tamper-evident log.

## 2. The problem, in plain words

Fraud is rare, roughly 4 in 1,000 payments in the simulated data. That makes it hard in two ways:

- **Accuracy is misleading.** A system that says "everything is legitimate" would be 99.6% accurate and catch zero fraud. So this project measures how many frauds are caught versus how many innocent customers are bothered (precision and recall), and it prices both mistakes in rupees.
- **Fraudsters change behaviour.** The model looks at behaviour that is unusual *for that customer*: a much larger amount than usual, a new device, a new payee, a strange hour, many small payments in a few minutes.

The simulator creates three kinds of fraud: **account takeover** (a thief uses the customer's account from a new device), **social engineering** (the customer is tricked into paying), and **rapid small payments** (many tiny transfers to avoid attention).

## 3. Architecture

### 3.1 The big picture

```
                         ┌─────────────────────────────────────────────┐
  Payment / bank  ─────► │  SECURITY LAYER                             │
  system or analyst      │  API key + role · rate limit · size cap     │
                         └──────────────────────┬──────────────────────┘
                                                ▼
                         ┌─────────────────────────────────────────────┐
                         │  FASTAPI SCORING SERVICE (src/serving)      │
                         │  1. validate input                          │
                         │  2. look up customer history  ───────────►  FEATURE STORE (memory or Redis)
                         │  3. build 20 behaviour features             │
                         └──────────────────────┬──────────────────────┘
                                                ▼
                         ┌─────────────────────────────────────────────┐
                         │  ML MODELS (src/models)                     │
                         │  supervised random forest  = fraud probability
                         │  isolation forest          = "is this unusual?"
                         └──────────────────────┬──────────────────────┘
                                                ▼
                         ┌─────────────────────────────────────────────┐
                         │  RISK ENGINE (src/risk)                     │
                         │  calibrated probability → score 0-100 →     │
                         │  Low / Medium / High / Critical + reasons   │
                         │  SAFETY RULES: may only RAISE a category    │
                         └───────┬─────────────────────────┬───────────┘
                                 ▼                         ▼
                    DATABASE (PostgreSQL)        REAL-TIME ALERTS (WebSocket)
                    transactions · alerts ·      for High and Critical
                    investigations
                                 ▼
                         ┌─────────────────────────────────────────────┐
                         │  INVESTIGATION AGENTS (src/agents)          │
                         │  investigate → analyse → explain →          │
                         │  recommend → report   (read-only tools)     │
                         └──────────────────────┬──────────────────────┘
                                                ▼
                         ┌─────────────────────────────────────────────┐
                         │  HUMAN ANALYST DECISION (via dashboard/API) │
                         │  named user → recorded in HASH-CHAINED      │
                         │  AUDIT LOG                                  │
                         └─────────────────────────────────────────────┘

   Around the edges:  WEB CONSOLE (src/webui)  ·  SHAPLEY EXPLAINER (src/explain)
                      MLOPS: model registry, drift checks, retraining gate, CI (src/mlops, .github)
```

### 3.2 The same thing as a diagram (renders on GitHub)

```mermaid
flowchart TB
  C["Payment system / analyst"] -->|"HTTPS + API key"| SEC["Security layer<br/>role check, rate limit, size cap"]
  SEC --> API["FastAPI scoring service<br/>validate input"]
  API <--> FS[("Feature store<br/>customer history<br/>memory or Redis")]
  API --> ML["ML models<br/>random forest + isolation forest"]
  ML --> RE["Risk engine<br/>calibrated probability<br/>score 0-100, category, reasons"]
  RE --> SR["Safety rules<br/>can only raise a category"]
  SR --> DB[("PostgreSQL<br/>transactions, alerts, investigations")]
  SR -->|"High / Critical"| WS["WebSocket alerts"]
  DB --> AG["Investigation agents<br/>read-only tools + policy lookup"]
  AG --> HD{{"Human analyst decision"}}
  HD --> AU[("Hash-chained audit log")]
  DASH["Web console"] --> API
  OPS["Model registry, drift checks,<br/>CI/CD"] -.-> ML
```

### 3.3 Four design rules (why it is built this way)

| Rule | What it means in practice |
|---|---|
| **The ML model owns the probability** | Rules may raise a category; text from an AI may explain a score. Neither may change the probability. |
| **Humans decide** | Agents have four read-only tools. No part of the software can block, approve or release a payment. |
| **Same code online and offline** | The features used to train the model and to score live payments come from one definition, and a test proves they match. |
| **Say what was and was not verified** | Reports state their limits. Simulated data is labelled as simulated everywhere. |

### 3.4 Components in a table

| Component | Job | Where |
|---|---|---|
| Data simulator + cleaning | Creates realistic UPI-style payments with labelled fraud; removes bad rows; splits by **time** | `src/data` |
| Feature engineering | 20 behaviour features (amount vs customer's average, new device/payee/city, hour, payments in last hour/24h, ...) | `src/features`, `src/serving/online_features.py` |
| Models | Logistic regression, random forest (selected), isolation forest; optional XGBoost and neural autoencoder | `src/models` |
| Risk engine | Calibration, 0-100 score, four categories, reasons, recommended action | `src/risk` |
| Safety rules | Fixed policy after the model, e.g. review any amount >= 50x average and >= INR 20,000 | `src/risk/safety_rules.py` |
| Scoring API | REST endpoints, validation, idempotency (a payment is never scored twice) | `src/serving` |
| Agents | Five-step investigation using read-only tools and a policy document | `src/agents` |
| Explainability | Shapley values: how much each feature pushed the score up or down | `src/explain` |
| MLOps | Model registry with checksums and rollback, drift monitoring, challenger-vs-champion gate | `src/mlops` |
| Web console | Check a payment, alert queue, case review, decisions, model results | `src/webui` |
| Security | Roles, rate limiting, audit chain, model-file checksum | `src/security` |

## 4. What happens to one transaction, step by step

Example: customer CUST00000 normally pays about INR 800 from device DEV00000-A in Bengaluru. At 3:10 AM a payment of INR 60,000 arrives from an unseen device in a city never used before.

| Step | What the system does | What happens in the example |
|---|---|---|
| 1. **Validate** | Rejects bad input at the door: negative amount, wrong type, odd characters, impossible dates | Passes |
| 2. **Look up history** | Reads the customer's past behaviour from the feature store | Average payment about INR 1,000; known device and city |
| 3. **Build features** | Compares this payment with that history | Amount is 57x average; new device; new payee; 3 AM |
| 4. **ML model** | Random forest gives a fraud probability; isolation forest says how unusual it is | 93.5% probability; anomaly detector agrees |
| 5. **Risk engine** | Calibrates, converts to a 0-100 score and a category, writes reasons | Score 100, **Critical** |
| 6. **Safety rules** | Fixed policy check; can only raise, never lower | Rule also fires: 57x average and >= INR 20,000 |
| 7. **Store and alert** | Saved to the database; High/Critical creates an alert (and a WebSocket message) | Alert created |
| 8. **Investigate** | Agents gather history, similar alerts and policy, then explain | Report produced |
| 9. **Human decision** | An analyst approves, escalates or dismisses | Recorded in the audit log; API mode binds the reviewer to the authenticated API principal |

The latest in-process Docker/WSL2 benchmark measured 64.84 ms mean latency (60.38 ms p50) with one thread, approximately 15 transactions/second. This benchmark excludes HTTP, database and network overhead; it is not an end-to-end API latency measurement. Results depend on the machine and workload. See `reports/phase11_benchmark_upi.md`.

## 5. How to check whether a transaction is fraud

There are four ways to use the system. Pick the one that fits. **All results are recommendations, not proof of fraud.**

| Method | Best for | Needs | Status |
|---|---|---|---|
| **A. Command line** | The quickest check of a single transaction | Python only | Verified, with tests |
| **B. Web console** | Point-and-click checking, alerts, investigations, decisions | Python only | Verified: automated tests plus real Chrome screenshots |
| **C. REST API** | Connecting another system, sending transactions | Docker (PostgreSQL + Redis) | API image and Compose stack verified; full external-client integration requires separate validation |
| **D. Simulator + dashboard** | Watching many transactions flow | API running + dashboard | Same status as C |

### Before any method: one-time setup

Open **PowerShell** in the project folder, then:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data.build_dataset                 # creates the simulated data (about 5 seconds)
python -m src.models.train --dataset upi         # trains the models (about 40 seconds)
python -m src.risk.build_engine --dataset upi    # builds the risk engine
```

If you ever see "Model not found", one of these three commands has not been run yet.

---

### Method A: Command line (simplest)

**Step 1. Get ready-to-copy examples**

```powershell
python -m src.serving.check_transaction --examples
```

It prints two commands built from one real simulated customer: a normal payment, and an odd one.

**Step 2. Run the normal payment**

```powershell
python -m src.serving.check_transaction --customer CUST00000 --payee PAY00001 --amount 824 --type P2P --device DEV00000-A --city Bengaluru --timestamp 2026-02-22T14:00:00
```

Output from the reference run:

```
Transaction CHECK0001  |  customer CUST00000  |  INR 824.00  |  P2P

  Verdict           : LOOKS LEGITIMATE (low risk)
  Risk category     : Low   (score 0 / 100)
  ML fraud probability: 0.0%
  Recommended action: Approve; no action.
  Confidence        : High
  Why:
    - (no unusual signals)
```

**Step 3. Run the suspicious payment**

```powershell
python -m src.serving.check_transaction --customer CUST00000 --payee PAY_NEW_9 --amount 60000 --type P2P --device DEV-UNSEEN-1 --city Nowhere --timestamp 2026-02-22T03:10:00
```

Output from the reference run:

```
  Verdict           : VERY SUSPICIOUS (analyst review, hold recommended)
  Risk category     : Critical   (score 100 / 100)
  ML fraud probability: 93.5%
  Recommended action: Recommend temporary hold pending analyst approval (a human must decide).
  Confidence        : High  (the anomaly detector also finds this unusual)
  Why:
    - RULE: amount is 57x this customer's average (policy: review at >= 50x and >= INR 20,000)
    - amount is 57.1x the customer's usual average [only <0.1% of normal transactions look like this]
    - unusually large amount (INR 60,000) [only <0.1% of normal transactions look like this]
    - log_amount is unusually high (value 11) [only <0.1% of normal transactions look like this]
```

**Step 4. Try your own transaction.** Change the values:

| Option | Meaning | Required |
|---|---|---|
| `--customer` | Customer id. Use ids from the simulated data (`CUST00000`, `CUST00001`, ...). An unknown id is treated as a brand-new customer. | yes |
| `--payee` | Who is being paid, e.g. `PAY00001` | yes |
| `--amount` | Amount in INR, from 0.01 to 10,000,000 | yes |
| `--type` | `P2P`, `P2M` or `BILL_PAY` | yes |
| `--device` | Device id, e.g. `DEV00000-A` | no |
| `--city` | City name | no |
| `--merchant-category` | e.g. `p2p_transfer`, `utilities` | no |
| `--timestamp` | ISO time such as `2026-02-22T03:10:00`. Default: the end of the simulated history. | no |

Invalid input (for example `--amount -5`) is refused with a clear message instead of being scored.

---

### Method B: Web console (browser)

```powershell
python -m src.webui.server
```

Wait for the initial preparation to finish. The console loads historical simulated customer data into its feature store and replays a sample of 1,500 **simulated** payments through the scoring engine. If required simulated data is missing, it is rebuilt. Install the optional agent dependencies first with `python -m pip install -r requirements-agents.txt`. Then open **http://127.0.0.1:8501**. Press `Ctrl+C` in PowerShell to stop it.

| Page | What you do there |
|---|---|
| **Check a payment** | Press **Normal payment** or **Suspicious payment** to fill the form (or type your own), then **Check this payment**. You get a 0-100 gauge, a plain verdict, the recommended action, the reasons and the facts the system noticed. |
| **Overview** | Counts of payments and alerts, payments per risk level, and the most urgent alerts. |
| **Alerts** | The High and Critical payments. Filter by level. Click one to open the case. |
| **Case panel** | Score and reasons, a bar chart of what pushed the score (Shapley values), **Run investigation** (agents prepare a report), and the **decision form** (decision, your name, a short reason). |
| **Models** | The model comparison and how well each risk level separates fraud, from the generated reports. |
| **How it works** | The steps and a plain-language glossary. |

Notes: payments you check are added to the demo session, and High/Critical ones appear under Alerts. Everything resets when you stop the server. The console has **no login**, listens only on your own machine (`127.0.0.1`) and must only be used with simulated data. The older Streamlit dashboard still exists (`python -m pip install -r requirements-dashboard.txt`, then `python -m streamlit run src/dashboard/app.py`).

---

### Method C: REST API (Docker)

> Status: the endpoints are covered by stand-in tests, and the Docker run itself was **not** executed in the development environment. Run it once yourself and keep the output before relying on it.

**Step 1. Start everything**

```powershell
copy .env.example .env          # then edit the passwords inside
docker compose up --build
```

This starts three containers: the API, PostgreSQL and Redis.

**Step 2. Confirm it is healthy**: open `http://localhost:8000/health` in a browser (should say OK), and `http://localhost:8000/docs` for the interactive API page.

**Step 3. Send a transaction**

```powershell
$headers = @{ "X-API-Key" = "change-me-too" }     # the FRAUD_API_KEY value from your .env
$body = @{
  transaction_id = "TXN900001"
  customer_id    = "CUST00000"
  payee_id       = "PAY_NEW_9"
  amount_inr     = 60000
  txn_type       = "P2P"
  device_id      = "DEV-UNSEEN-1"
  city           = "Nowhere"
  timestamp      = "2026-02-22T03:10:00"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/transactions -Headers $headers -Body $body -ContentType "application/json"
```

The answer contains `fraud_probability`, `risk_score`, `risk_category`, `top_signals`, `recommended_action` and more.

Tip on `timestamp`: the simulated customer history ends in February 2026. If you leave `timestamp` out, the API uses the current time, and the "time since last payment" feature saturates at its 7-day cap, which is less meaningful for these simulated customers. Pass a time shortly after the history, as above.

**Step 4. Other useful calls** (always with the `X-API-Key` header):

| Call | Purpose |
|---|---|
| `GET /v1/transactions/{id}` | Fetch a stored assessment |
| `GET /v1/alerts` | List open alerts |
| `GET /v1/stats` | Counts by category |
| `POST /v1/investigations/{id}` | Run the agents for one transaction |
| `POST /v1/investigations/{id}/decision` | Record the analyst's decision |
| `GET /v1/transactions/{id}/explanation` | Shapley explanation |
| `WS /ws/alerts` | Live alert stream |

Sending the same `transaction_id` twice is refused (idempotency); a different id is needed for a new transaction.

### Method D: Simulate live traffic

With the API running (Method C):

```powershell
python -m src.serving.simulator --help          # shows options; replays simulated payments into the API
python -m src.ops.load_test --url http://localhost:8000 --api-key change-me-too --requests 200 --concurrency 4
```

Then start the web console against the running API (Method B) with `$env:DASHBOARD_API_URL="http://localhost:8000"; $env:FRAUD_API_KEY="..."` to watch alerts appear (this API mode is **unrun** here).

---

## 6. How to read the result

| Field | Meaning |
|---|---|
| **fraud_probability** | The ML model's calibrated estimate. 30% means "about 3 in 10 payments that look like this were fraud in the training data". It is not certainty. |
| **risk_score (0-100)** | The probability turned into an easy scale. |
| **risk_category** | The action level, below. |
| **top_signals** | Plain-language reasons. Lines starting with `RULE:` come from the fixed safety policy. |
| **confidence** | Higher when the supervised model and the anomaly detector agree. |
| **recommended_action** | What to do next. Always a recommendation. |
| **expected_loss / review_worthwhile** | Rough rupee value of the risk versus the cost of a review. |

| Category | Recommended action |
|---|---|
| **Low** | Approve; no action |
| **Medium** | Ask for extra verification (e.g. OTP) |
| **High** | Send to a fraud analyst for manual review |
| **Critical** | Recommend a temporary hold; a human must approve it |

**A High or Critical result does not prove fraud.** In the simulated test set, High and Critical together flagged 56 transactions and 53 were real fraud (about 94.6%), so about 1 in 18 alerts was a false alarm. A Low result does not prove safety either: 6 of the 20,296 Low-rated test transactions were fraud.

## 7. Setup from scratch

Requirements: Windows 10/11, Python 3.11 or newer, PowerShell. Docker Desktop only for Method C.

```powershell
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data.build_dataset
python -m src.models.train --dataset upi
python -m src.risk.build_engine --dataset upi
python -m pytest -q                      # optional: run all tests
```

Optional extras: `requirements-serving.txt` (API), `requirements-dashboard.txt` (only for the old Streamlit dashboard), `requirements-agents.txt` (LangGraph and real-LLM text), `requirements-mlops.txt` (MLflow, Evidently).

Other commands: `python -m src.agents.demo` (agents investigate top alerts, no LLM needed), `python -m src.explain.run_phase8 --dataset upi` (explanations), `python -m src.mlops.run_phase9 --dataset upi` (drift and model gate), `python -m src.ops.benchmark` (speed on your machine).

## 8. Glossary

| Term | Plain meaning |
|---|---|
| **Fraud probability** | The model's estimate of how likely a payment is fraud |
| **Supervised model** | Learns from past examples labelled "fraud" / "not fraud" (random forest here) |
| **Anomaly detection** | Finds payments that are unusual, without needing labels (isolation forest) |
| **Feature** | A number describing the payment or the customer's behaviour, e.g. "amount divided by customer's average" |
| **Time-based split** | Train on older payments, test on newer ones, like real life. A random split would leak the future. |
| **Precision** | Of the payments flagged, how many were really fraud |
| **Recall** | Of all real fraud, how much was flagged |
| **PR-AUC** | One number (0 to 1) summarising precision vs recall; fair for rare events, unlike accuracy |
| **Calibration** | Making "30%" really mean about 30% |
| **Shapley values** | A fair way to split a prediction into per-feature contributions |
| **Drift** | The live data changing so the model gets less reliable (PSI and KS are drift measures) |
| **Idempotency** | Sending the same request twice does not create two records |
| **Audit log (hash-chained)** | A log where each entry includes a fingerprint of the previous one, so tampering is detectable |
| **Agent** | A small program step that gathers information with allowed tools; here they can read, not act |

## 9. Project folder map

```
configs/config.yaml        all settings (thresholds, costs, rules)
data/                      simulated raw and processed data (created by build_dataset)
models/upi/                trained models and the risk engine
reports/                   generated results (CSV, charts, markdown reports)
docs/                      this documentation, model card, security, runbook, guides
src/data/                  simulator, cleaning, dataset building
src/features/              feature engineering (offline)
src/models/                training and comparison
src/risk/                  calibration, risk engine, safety rules
src/serving/               API, feature store, database, check_transaction.py (CLI)
src/agents/                investigation agents, tools, guardrails
src/explain/               Shapley explanations
src/mlops/                 registry, drift, retraining gate
src/webui/                 web console (server + single-page app)
src/dashboard/             backends/logic shared by the console, plus an optional Streamlit app
src/security/              roles, rate limits, audit, integrity
src/ops/                   benchmark, load test, model card
tests/                     automated tests
docker/ , docker-compose.yml , .env.example    container setup
```

## 10. Results (simulated data)

Held-out test set: the newest 20% of a 60-day simulation, **20,411 transactions, 73 of them fraud**. The threshold was chosen on validation data. Source: `reports/model_comparison_upi.csv`.

| Model | PR-AUC (95% interval) | Precision | Recall | False-positive rate |
|---|---|---|---|---|
| Logistic regression | 0.2624 (0.1985 to 0.3512) | 14.2% | 87.7% | 1.90% |
| **Random forest (chosen)** | **0.8953 (0.8335 to 0.9497)** | **57.5%** | **94.5%** | **0.25%** |
| Isolation forest | 0.1396 (0.0792 to 0.2540) | 2.1% | 82.2% | 13.71% |

For the chosen model: 69 frauds caught, 4 missed, 51 false alarms, 20,287 correct approvals. Under the cost assumption (INR 50 per false alarm plus the amount of missed fraud) it costs INR 9,165 versus INR 263,419 with no model (96.5% lower).

Risk categories on the same test set:

| Category | Transactions | Of which fraud |
|---|---|---|
| Critical | 39 | 39 |
| High | 17 | 14 |
| Medium | 59 | 14 |
| Low | 20,296 | 6 |

With only 73 fraud cases the intervals are wide. These numbers show the engineering works on **simulated** data; they say nothing about real-world accuracy.

## 11. Security, testing and monitoring

- **Security:** named API keys with roles (scorer, readonly, analyst, admin) stored as hashes; API decisions bind the reviewer to the authenticated API principal rather than trusting a claimed reviewer name; repeated failed authentication attempts are throttled per source address; request size caps and security headers; a hash-chained audit log; the model file is pinned by checksum; production mode refuses to start with weak settings. The local Web UI has no login, so its reviewer field is not independently authenticated. Details: `docs/security_review.md`, `docs/threat_model.md`.
- **Testing:** The latest verified full test run completed with **229 passed, 5 skipped and 0 failed**. Tests cover online-vs-offline feature parity, input fuzzing, concurrency and regression cases.
- **Monitoring:** drift checks on features and scores, alert-rate shifts, and a gate that only promotes a new model if it beats the current one. Details: `reports/phase9_mlops_upi.md`.
- **Operations:** `docs/runbook.md` lists what to do when something breaks.

## 12. Limitations and honest caveats

- Simulated data only. Real fraud is rarer, more adversarial, and labels arrive weeks later.
- Only 73 fraud cases in the test set; no fairness or bias evaluation.
- **Docker:** The API, PostgreSQL and Redis Compose stack was started and verified; the API image was also used for the Phase 11 benchmark. **LLM:** A real Groq API call succeeded. **Tests:** Agent tests passed, and API backend behaviour was tested with stand-ins; this does not establish production-scale API reliability. MLflow, Evidently and the `shap` library have not been fully verified end to end in the deployment environment.
- The model registry is not wired into the serving process; switching models is a manual step.
- Rate limits and locks are per process. In the latest Docker/WSL2 in-process benchmark, throughput was 15 transactions/second with one thread and 7 transactions/second with four threads. These figures are specific to that benchmark and do not represent production API throughput. Production scaling would require load testing and an appropriate multi-process or streaming architecture with shared state.
- The web console has no login; there is no TLS, metrics or alerting setup.
- Overall verdict: **not production-ready**. See `docs/production_readiness.md`.

## 13. Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `Model not found. Run: python -m src.models.train ...` | The models are not trained yet. Run the three setup commands in section 5. |
| `ModuleNotFoundError: No module named ...` | The virtual environment is not active or a package is missing. Run `.\.venv\Scripts\Activate.ps1`, then `python -m pip install -r requirements.txt` (plus the extra file for that feature). |
| `running scripts is disabled on this system` (activating the venv) | In PowerShell run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, then activate again. |
| `Invalid transaction: amount_inr: ...` | The input broke a rule (amount must be 0.01 to 10,000,000; type must be P2P, P2M or BILL_PAY; ids use letters, digits, `_` and `-`). |
| `Transaction ... already exists` (API) | That `transaction_id` was already scored. Use a new one. |
| `401` / `403` from the API | Missing or wrong `X-API-Key`, or the key's role is not allowed for that call. |
| `429` from the API | Rate limit reached; wait a minute. |
| Web console says it cannot reach the server | Make sure `python -m src.webui.server` is still running in PowerShell and use the exact address it prints. |
| `address already in use` | Another program uses port 8501. Run `python -m src.webui.server --port 8600` and open that port. |
| Console start-up takes a while | It replays 1,500 simulated payments first. Wait for the "running" message. |
| Docker: API container exits | Run `docker compose logs api`; usually a missing `.env` value or the model files not built. |
| All results come back Low | Check that `--customer` is a real simulated id and that the amounts and times are unusual for them; try `--examples`. |
| `WinError 4551` when running tests | Windows Application Control is blocking a compiled library; see the runbook, or run in Google Colab or Docker. |

## 14. FAQ

**Does the system block payments?** No. It recommends. A human analyst approves any hold.

**Can the AI language model change a score?** No. The ML model owns the probability. A language model, if enabled, may only write the explanation, and a guardrail rejects text that contains numbers not found in the evidence. By default a fixed template writes the explanation and no language model is used.

**Is this real data?** No. Every customer, device and payment is simulated.

**Why does a "legitimate" payment sometimes get flagged?** Fraud detection trades missed fraud against false alarms. Here, about 1 in 18 High/Critical alerts was a false alarm on the test set. The threshold is a business decision.

**Can I use it on real transactions?** Not as it is. You would need real labelled data, validation on delayed labels, a fairness review, monitoring and a security review. See `docs/production_readiness.md`.

**Where do I start reading the code?** `src/serving/service.py` (the scoring path), then `src/risk/engine.py`, then `src/serving/check_transaction.py` for a minimal end-to-end example.
