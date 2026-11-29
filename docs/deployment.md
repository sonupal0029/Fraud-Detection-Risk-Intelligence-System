# Deployment guide

Each path below is labelled **verified** (run end to end in the reference environment), **unrun** (written carefully but not executed there), or **unverified** (a suggestion only).

## 1. Local, Python only (verified)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.data.build_dataset
python -m src.models.train --dataset upi
python -m src.risk.build_engine --dataset upi
python -m pytest -q
```

Rebuilding from an empty copy took about 160 seconds and reproduced the reported numbers exactly.

## 2. Streamlit dashboard (verified locally)

```powershell
pip install -r requirements-dashboard.txt
python -m streamlit run src/dashboard/app.py
```

Demo mode builds its own simulated data if `data/` is missing, then runs the trained model in-process. The dashboard has **no login**. Never expose it to the internet with real data behind it.

### Free demo hosting (unverified)
Streamlit Community Cloud can run the dashboard from a public GitHub repo:
1. Commit the trained model files (about 24 MB) or let demo mode retrain on first start (slower first load).
2. Pin versions: run `pip freeze > requirements-lock.txt` in a working venv and point the host at a requirements file that contains `-r requirements.txt` plus `streamlit`.
3. Set the main file to `src/dashboard/app.py`.
Only simulated data should ever be in this deployment.

## 3. API with Docker Compose (unrun in the reference environment)

```powershell
copy .env.example .env      # set POSTGRES_PASSWORD, FRAUD_API_KEYS, FRAUD_AUDIT_HMAC_KEY
docker compose up --build
```

Check, in order:
1. `docker compose ps`: api, postgres and redis are all running and healthy.
2. `http://localhost:8000/health` returns OK. `/docs` works only when `FRAUD_ENV` is not `production`.
3. `python -m src.serving.simulator --help`, then send a few transactions.
4. `python -m src.ops.load_test ...` (see README). **Record your own numbers**; do not reuse the in-process benchmark figures for the container.

If something fails, `docker compose logs api` is the first place to look. See the [runbook](runbook.md).

## 4. Production-style settings

Setting `FRAUD_ENV=production` makes the service refuse to start unless all of these hold: named API keys with hashed secrets, an audit HMAC key, a model checksum pin, and debug features off. The full list is in [security_review.md](security_review.md). Keep secrets in a secret manager, not in `.env` files committed to git.

## 5. Cloud (unverified suggestions)

- A single container host (any cloud's managed container service) plus managed PostgreSQL and Redis is the smallest reasonable shape.
- Put TLS termination and a WAF in front; the app itself does not terminate TLS.
- One process handles about 45 transactions per second on small hardware, and rate limits and locks are per process. For more, add a streaming consumer and shared state (the Kafka phase was deliberately left optional).
- Before real traffic: complete [production_readiness.md](production_readiness.md), especially real-data validation, fairness review and monitoring/alerting.

## What not to claim
Do not describe any of the above as "deployed in production". Say "runs locally and in Docker Compose on simulated data" (and only say Docker once you have run it yourself).
