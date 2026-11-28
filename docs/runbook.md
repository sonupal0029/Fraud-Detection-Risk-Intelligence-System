# Runbook

Commands are PowerShell from the project folder with the virtual environment active.

## R1. Drift alert (Phase 9)
1. `python -m src.mlops.run_phase9 --dataset upi` and read `reports/phase9_mlops_upi.md`.
2. Check the control comparison first: drift in `cust_txn_count_prior` is expected in any time-ordered data (customer histories grow), so do not retrain for that alone.
3. Compare the **alert rate** at the production threshold with its baseline (more sensitive than PSI for rare events).
4. If drift is real, wait for enough fresh labels, train a challenger, and promote only through the registry gate with a named approver.

## R2. Roll back a bad model
**Known gap:** the registry (Phase 9) is not wired into serving. The API loads `models/upi/risk_engine.joblib` directly, so a registry rollback by itself changes nothing that is live. Treat the *engine file* as the deployable and register it, so it can be rolled back deliberately:
1. When you approve a new engine, register it (one time per release):
```powershell
python -c "from pathlib import Path; from src.mlops.registry import ModelRegistry; r = ModelRegistry(Path('models/registry')); print(r.register('upi_engine', [Path('models/upi/risk_engine.joblib')], {}, notes='release notes here'))"
```
   then promote it with `r.promote('upi_engine', <version>, {'passed': True, 'reasons': []}, approved_by='<name>')` and set `FRAUD_MODEL_SHA256` to `python -m src.security.integrity models/upi/risk_engine.joblib`.
2. To roll back:
```powershell
python -c "from pathlib import Path; from src.mlops.registry import ModelRegistry; r = ModelRegistry(Path('models/registry')); v = r.rollback('upi_engine', reason='<why>', approved_by='<name>'); print(r.artifact_path('upi_engine', v, 'risk_engine.joblib'))"
```
3. Copy the printed (checksum-verified) file over `models/upi/risk_engine.joblib`, update `FRAUD_MODEL_SHA256` to its digest, restart the API, and confirm `/ready`.

## R3. API key suspected leaked
1. Remove that entry from `FRAUD_API_KEYS`; create a replacement: `python -m src.security.auth create --name <name> --role <role>`.
2. Restart the API. Review the audit log for that principal and check integrity: `python -c "from src.security.audit import verify; print(verify('logs/audit.jsonl', '<FRAUD_AUDIT_HMAC_KEY>'))"`.

## R4. Audit verification fails
Treat as a security incident. Preserve the file, compare with the last externally stored head `(seq, hash)`, find the first bad line from the verify message, and identify who had write access to the volume. Do not repair the file in place.

## R5. Startup refuses with "does not match the pinned SHA-256"
The model file differs from the approved one. Do not override. Recompute with `python -m src.security.integrity models/upi/risk_engine.joblib` only after confirming the change was an intended, reviewed deployment.

## R6. `/ready` returns 503
The response lists which check failed (model, database, feature store). Database: `docker compose ps`, `docker compose logs postgres`. Redis down means customer history is unavailable and features degrade, so expect many cold-start style scores until it returns.

## R7. Many 429 responses
Either a real flood or a client retrying too fast. Identify the principal/address in the audit log (`rate_limited` events). Raise `FRAUD_RATE_LIMIT_PER_MIN` only after confirming capacity; remember one process scores ~45 txn/s on small hardware (`reports/phase11_benchmark_upi.md`).

## R8. Spike in late or out-of-order events
Features for a late event are computed from the events before it, and customer state never moves backwards, so scoring stays consistent. If the upstream is replaying old data on purpose, send it through the batch path instead of the live API.
