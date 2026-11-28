"""One place that answers: may this caller do this, right now?  Pure Python, no web framework.

Order of checks (cheap and safe first):
  1. throttle repeated failures per source address     -> 429  (slows key guessing)
  2. authenticate the key                              -> 401
  3. check the role's permission                       -> 403
  4. per-principal rate limit (heavier operations cost more)  -> 429
Every refusal is written to the audit log, so brute-force attempts are visible.
"""
from __future__ import annotations

from src.security.audit import AuditLog
from src.security.auth import KeyStore, Principal
from src.security.ratelimit import TokenBucketLimiter


class AccessDenied(Exception):
    def __init__(self, status: int, detail: str, retry_after: float | None = None) -> None:
        super().__init__(detail)
        self.status, self.detail, self.retry_after = status, detail, retry_after


class AccessController:
    DEV_PRINCIPAL = Principal("dev-anonymous", "admin")

    def __init__(self, keystore: KeyStore | None, limiter: TokenBucketLimiter | None = None,
                 auth_fail_limiter: TokenBucketLimiter | None = None, audit: AuditLog | None = None,
                 heavy_cost: float = 10.0) -> None:
        self.keystore, self.limiter, self.auth_fail_limiter = keystore, limiter, auth_fail_limiter
        self.audit, self.heavy_cost = audit, heavy_cost

    def _log(self, action: str, outcome: str, actor: str, ip: str | None, role: str | None = None, **detail) -> None:
        if self.audit:
            self.audit.record(action, actor, outcome, role=role, ip=ip, **detail)

    def check(self, api_key: str | None, permission: str, ip: str | None = None, heavy: bool = False) -> Principal:
        if not self.keystore or len(self.keystore) == 0:                  # development only; production refuses to start like this
            return self.DEV_PRINCIPAL
        fail_key = ip or "unknown"
        if self.auth_fail_limiter is not None:
            ok, wait = self.auth_fail_limiter.allow(fail_key, spend=False)         # already out of failures? stop early
            if not ok:
                self._log("auth_blocked", "unknown", "denied", ip)
                raise AccessDenied(429, "Too many failed attempts", wait)
        principal = self.keystore.authenticate(api_key)
        if principal is None:
            if self.auth_fail_limiter is not None:
                self.auth_fail_limiter.allow(fail_key)                              # this failure spends one token
            self._log("auth_failure", "unknown", "denied", ip, permission=permission)
            raise AccessDenied(401, "Invalid or missing API key")
        if not principal.can(permission):
            self._log("permission_denied", principal.name, "denied", ip, role=principal.role, permission=permission)
            raise AccessDenied(403, "This key is not allowed to perform this action")
        if self.limiter is not None:
            ok, wait = self.limiter.allow(principal.name, cost=self.heavy_cost if heavy else 1.0)
            if not ok:
                self._log("rate_limited", principal.name, "denied", ip, role=principal.role, permission=permission)
                raise AccessDenied(429, "Rate limit exceeded", wait)
        return principal
