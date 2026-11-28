# Security review (Phase 11)

Scope: the code in this repository, reviewed by reading it and probing it with hostile input. Not a penetration test; no
external tooling (SAST, DAST, dependency audit) could run in the build sandbox, so those are listed as open.

Status key: **Verified** = a test I ran here proves it. **Unrun** = implemented and compiled/statically checked, but the
HTTP layer (FastAPI) is not installed in my sandbox, so run `tests/test_api.py` yourself. **Open** = not fixed.

## Findings and fixes

| ID | Sev. | Finding | Fix | Status |
|---|---|---|---|---|
| S1 | High | API auth was silently OFF when no key was set, and compose shipped a known default key | `FRAUD_ENV=production` refuses to start without named keys, an audit secret and a pinned model digest; legacy single key rejected in production | Verified (settings unit tests); startup path Unrun |
| S2 | High | One shared key: every client could do everything; no identity | Named keys with roles (`scorer`, `readonly`, `analyst`, `admin`); only SHA-256 digests configured; constant-time compare | Verified (unit); HTTP role tests written, Unrun |
| S3 | High | The reviewer name on a decision came from the request body, so any key holder could impersonate an analyst | Reviewer is taken from the authenticated key (`bind_reviewer`); a mismatching claim is audited | Verified (unit + static check of the endpoint); HTTP Unrun |
| S4 | Med | No rate limiting: key guessing and expensive endpoints (investigation, explanation) unprotected | Token-bucket limiter per address (ASGI middleware) and per principal; heavy calls cost 10x; repeated failed logins lock an address out | Verified (unit, hand-driven ASGI, real Starlette stack) |
| S5 | Med | No request-size limit | 413 on declared or streamed bodies over `FRAUD_MAX_BODY_BYTES` | Verified (also through Starlette's real `request.body()`) |
| S6 | Med | Model files loaded with `joblib` (can run code) without integrity check | Pin `FRAUD_MODEL_SHA256`; mismatch aborts before `joblib.load`; required in production | Verified |
| S7 | Med | No tamper-evident record of who did what | Hash-chained JSONL audit log (HMAC with a secret); decisions fail closed if the audit write fails | Verified (tamper, reorder, delete, truncation tests); endpoint wiring Unrun |
| S8 | Low | API docs/OpenAPI exposed in production | Disabled when `FRAUD_ENV=production` | Unrun |
| S9 | Low | No security headers | `nosniff`, `X-Frame-Options`, `no-store`, CSP, `no-referrer` | Verified |
| S10 | Low | Raw customer id in one error log line | Masked | Verified (grep + code) |
| S11 | Med | Input gaps: sub-cent amounts accepted then stored as 0.00; control and invisible characters in free text (NUL breaks PostgreSQL, newlines forge log lines); numeric timestamps read as 1970 | Schema rejects all three; interior control characters rejected, edge whitespace stripped | Verified (parametrised + 3,000-case fuzz) |
| S12 | Med | A late or backdated event rewound a customer's "last seen" time and could hide a burst; late events also counted transactions from their own future (training-serving mismatch) | State never moves backwards; windows are `[t-window, t]` | Verified: the 5 regression tests **fail on the old code** and pass on the fix |
| S13 | Med | Model blind spot: ~0 probability for an extreme amount when device/payee/city look familiar | Deterministic rule layer after the model; never edits the ML probability; reason strings start with `RULE:` | Verified on real engine; effectiveness on real fraud cannot be measured (see model card) |

## Open items (not fixed)

| ID | Item | Why it matters |
|---|---|---|
| O1 | WebSocket key may arrive as `?api_key=` (browsers cannot set headers) | Can appear in proxy logs. Header form is supported; rotate any key used this way |
| O2 | Rate limiter and per-customer locks are per process | With several workers/containers limits multiply and two workers can race on one customer. Needs Redis-side atomic updates / a shared limiter, or Kafka partitions keyed by customer |
| O3 | Dashboard has no login | Demo mode is single-user. API mode relies on the API key. Add SSO / per-user sessions |
| O4 | Dependencies are `>=` ranges, no lock file; `pip-audit` not run | Supply-chain exposure. CI steps added (unverified) |
| O5 | Redis has no password/TLS; compose uses a development database password | Fine for localhost, not for any shared environment |
| O6 | Audit log is a single-writer local file; head hash is not stored elsewhere | Deleting the newest records is undetectable without an external anchor |
| O7 | No TLS in this project | Terminate TLS at a reverse proxy; set `FRAUD_TRUST_PROXY` correctly |
| O8 | LLM prompt-injection defences (sanitising, guardrails, template default) never red-teamed against a real LLM | Treat real-LLM mode as experimental |
| O9 | No SAST/DAST/container scan run | Run `bandit`, `pip-audit`, image scan (CI steps added) |
| O10 | `joblib` pickles stay inherently trusting | The pin stops swapping, not a malicious *approved* file. Consider a safer format |
| O11 | No privacy design for real PII (retention, deletion, consent) | Data here is simulated |
| O12 | No fairness/bias evaluation | No protected attributes in the data |
