# Production-readiness assessment

## Verdict: NOT production-ready
This is a reference implementation and portfolio project on **simulated data**. Phase 11 made it substantially safer and
better tested, but the items under "Blockers" would stop a real launch. Nothing here should be read as a claim that it
can protect real payments.

Legend: **V** verified by tests/measurements I ran in the build sandbox. **U** implemented, not run here (needs your machine/Docker). **N** not done.

## Evidence summary
| Area | Status | Evidence |
|---|---|---|
| Unit and behaviour tests | V | full suite passes; includes regression tests that fail on the pre-fix code |
| Input hardening | V | parametrised hostile inputs + 3,000-case fuzz, only `ValidationError` ever raised |
| Concurrency safety (single process) | V | 12 threads x 30 transactions, no lost state updates; 16 racers on one id -> exactly one wins |
| Online/offline feature parity | V | parity tests pass; late-event handling fixed |
| Authentication, roles, audit, rate limit (logic) | V | unit tests, hand-driven ASGI, real Starlette stack |
| Same logic wired into FastAPI endpoints | U | static route-protection test passes; `tests/test_api.py` HTTP tests written but FastAPI is not installed here |
| Model integrity pin | V | wrong digest aborts before `joblib.load` |
| Latency / throughput | V (this machine) | ~15 to 22 ms p50 per transaction single-threaded (varies by run); threads do not help; batching over 100x cheaper per transaction (`reports/phase11_benchmark_upi.md`) |
| Load test against the real API | U | tool written and tested against a stub server; run it against Docker |
| Docker / Postgres / Redis / Kafka | U | never run in the sandbox |
| Real LLM mode, LangGraph | U | never run |
| Code coverage number | N | no coverage tool installed here; CI step added |
| SAST / dependency audit / container scan | N | CI steps added, not run |
| Metrics, tracing, alerting | N | only logs, `/health`, `/ready` |
| Fairness / bias evaluation | N | no protected attributes in data |
| Real-data validation | N | everything is simulated |

## Blockers before any real use
1. **Real data and real labels.** Performance on actual fraud is unknown; the model has demonstrated blind spots (see model card).
2. **Multi-process correctness.** Locks and rate limits are per process; production needs Redis-side atomic updates or Kafka partitioning by customer.
3. **Serving throughput.** ~45 txn/s per process on small hardware; needs batching/streaming consumers and horizontal scale.
4. **Registry not wired to serving.** Deploy/rollback is a manual file swap (runbook R2).
5. **Dashboard login, TLS, secrets manager, observability, privacy design** (O3, O7, O5, metrics, O11 in the security review).
6. **Independent security testing** and a dependency/container scan.
7. **Fairness assessment and a compliance review** appropriate to the jurisdiction.

## Go-live checklist (for a real project, all must be YES)
- [ ] Trained on real labelled data, with a documented split and leakage review
- [ ] Offline metrics with confidence intervals on a time-held-out set; business cost agreed with the risk team
- [ ] Rules and thresholds approved by risk/compliance; `safety_rules` values reviewed against real distributions
- [ ] `FRAUD_ENV=production` start-up passes; keys issued per person/system; audit HMAC secret in a secrets manager
- [ ] Model file digest pinned; deployment and rollback rehearsed
- [ ] Load test at 2x expected peak with p99 within SLO; 429 behaviour confirmed
- [ ] Alerting on error rate, latency, drift, alert-rate shift, audit failures
- [ ] Runbook exercised; on-call named; incident contact defined
- [ ] Penetration test / dependency and container scans clean or risk-accepted
- [ ] Fairness and privacy reviews signed off
