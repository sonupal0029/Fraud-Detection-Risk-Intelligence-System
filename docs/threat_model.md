# Threat model (STRIDE, lightweight)

**Assets:** customer transaction data; model files; analyst decisions and the audit trail; API keys; the feature store.
**Actors:** external attacker; a compromised payment-system client; a careless or malicious analyst; an insider with file access.
**Trust boundaries:** internet -> reverse proxy -> API; API -> Postgres/Redis; API -> model files on disk; API -> optional external LLM.

| Threat | Example | Control in this project | Residual risk |
|---|---|---|---|
| **S**poofing | Guess or steal an API key; claim to be another reviewer | 256-bit random keys, digests only on server, failed-login lockout, reviewer bound to the key | Stolen key works until rotated (runbook R3) |
| **T**ampering | Swap `risk_engine.joblib`; edit the audit log; poison customer state with backdated events | SHA-256 model pin; HMAC audit chain; state never rewinds | Tail-truncation of the audit log without an external head; approved-but-malicious pickle |
| **R**epudiation | "I never approved that" | Named principals, audit record before and after each decision, fail-closed if audit is down | Local file, single writer |
| **I**nformation disclosure | Leak customer ids via logs/UI/LLM prompts; leak API structure | Masked ids in logs, UI and prompts; docs off in production; generic 500 messages; `no-store` | `/ready` shows the model version; error text from the API client may be shown to analysts |
| **D**enial of service | Flood scoring; hammer 10x-cost endpoints; huge bodies; spoofed addresses to exhaust memory | Per-address and per-principal limits; heavy-call cost; body cap; bounded limiter memory | Per-process limits; at ~45 txn/s per process the model is the bottleneck, so a modest flood can saturate one worker |
| **E**levation of privilege | A scoring client approves decisions; agents block payments | Role permissions; agent tools are a 4-function read-only allowlist; no endpoint lets agents decide | Admin key is all-powerful; protect and rotate it |
| **Model-specific** | Adversary stays inside the model's blind spots; poisoned labels via analyst feedback | Rule layer for extremes; analyst labels are separate training candidates reviewed before retraining (Phase 9 gate) | Simulated data: real adversary behaviour is unknown |
