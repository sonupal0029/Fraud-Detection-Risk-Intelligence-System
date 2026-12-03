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

## 2. Web console (verified locally)

```powershell
python -m src.webui.server                  # then open http://127.0.0.1:8501
python -m src.webui.server --port 8600      # if 8501 is busy
```

Standard library only: no extra packages. Demo mode builds its own simulated data if `data/` is missing, then scores in-process. The console has **no login** and binds to `127.0.0.1`; never expose it to a network with real data behind it. To put it in front of the real API instead (unrun here), set `DASHBOARD_API_URL` and `FRAUD_API_KEY` before starting.

### Sharing a demo (unverified)
The server is a plain Python process, so any host that can run `python -m src.webui.server --host 0.0.0.0 --port $PORT` behind HTTPS and a login proxy can serve it. Add authentication in front before sharing, commit the trained model files (about 24 MB) or let demo mode retrain, and put only simulated data in it. The older Streamlit dashboard (`src/dashboard/app.py`) remains as an optional alternative.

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
- One process handles roughly 45 to 65 transactions per second on small hardware, and rate limits and locks are per process. For more, add a streaming consumer and shared state (the Kafka phase was deliberately left optional).
- Before real traffic: complete [production_readiness.md](production_readiness.md), especially real-data validation, fairness review and monitoring/alerting.

## What not to claim
Do not describe any of the above as "deployed in production". Say "runs locally and in Docker Compose on simulated data" (and only say Docker once you have run it yourself).
