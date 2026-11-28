"""Tamper-evident audit log: append-only JSON lines, each record chained to the previous one.

  hash_n = HMAC-SHA256(secret, hash_{n-1} + canonical_json(record_n))      (plain SHA-256 if no secret is set)

Editing, deleting or reordering a record breaks the chain at that point, and verify() finds it.

HONEST LIMITS
  * With NO secret, anyone who can write the file can recompute the whole chain. Set FRAUD_AUDIT_HMAC_KEY and keep
    it out of the log's reach so tampering requires the key.
  * Deleting the NEWEST records is only detectable if you stored the head hash/sequence elsewhere (verify(expected_head=...)).
  * One writer process per file. Several processes appending to one file would interleave and break the chain.
  * Never put secrets or customer identifiers in `detail`: actors are staff, resources are transaction ids.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from src.common.exceptions import FraudPlatformError

GENESIS = "0" * 64


class AuditError(FraudPlatformError):
    """The audit record could not be written. Callers performing sensitive actions should fail closed."""


def _canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _mac(secret: bytes | None, prev: str, record: dict) -> str:
    payload = prev.encode() + _canonical(record)
    return hmac.new(secret, payload, hashlib.sha256).hexdigest() if secret else hashlib.sha256(payload).hexdigest()


def _clip(value, limit: int = 200):
    return value[:limit] if isinstance(value, str) else value


class AuditLog:
    def __init__(self, path: str | Path, secret: str | None = None) -> None:
        self.path, self.secret = Path(path), (secret.encode() if secret else None)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq, self._head = 0, GENESIS
        if self.path.exists() and self.path.stat().st_size:
            last = self.path.read_text(encoding="utf-8").strip().splitlines()[-1]
            rec = json.loads(last)
            self._seq, self._head = rec["seq"], rec["hash"]

    def head(self) -> tuple[int, str]:
        """(sequence, hash) of the newest record. Store it somewhere the log writer cannot edit."""
        return self._seq, self._head

    def record(self, action: str, actor: str, outcome: str, role: str | None = None, resource: str | None = None,
               ip: str | None = None, **detail) -> dict:
        with self._lock:
            rec = {"seq": self._seq + 1, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                   "action": action, "actor": _clip(actor), "role": role, "outcome": outcome,
                   "resource": _clip(resource), "ip": ip, "detail": {k: _clip(v) for k, v in detail.items()}}
            rec["prev"] = self._head
            rec["hash"] = _mac(self.secret, self._head, {k: v for k, v in rec.items() if k != "hash"})
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")
                    f.flush()
            except OSError as exc:
                raise AuditError(f"Cannot write audit log: {exc}") from exc
            self._seq, self._head = rec["seq"], rec["hash"]
            return rec


def verify(path: str | Path, secret: str | None = None, expected_head: tuple[int, str] | None = None) -> tuple[bool, str]:
    """Returns (ok, message). Walks the whole file and recomputes every link."""
    key = secret.encode() if secret else None
    prev, seq = GENESIS, 0
    p = Path(path)
    lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    for n, line in enumerate(lines, start=1):
        try:
            rec = json.loads(line)
            stored = rec.pop("hash")
        except (ValueError, KeyError):
            return False, f"line {n}: not a valid audit record"
        if rec.get("seq") != seq + 1:
            return False, f"line {n}: sequence {rec.get('seq')} expected {seq + 1} (record deleted, duplicated or reordered)"
        if rec.get("prev") != prev:
            return False, f"line {n}: previous-hash link is broken"
        if not hmac.compare_digest(_mac(key, prev, rec), stored):
            return False, f"line {n}: record was modified (hash mismatch)"
        prev, seq = stored, seq + 1
    if expected_head and (seq, prev) != tuple(expected_head):
        return False, f"head mismatch: file ends at seq {seq}, expected {expected_head[0]} (newest records removed?)"
    return True, f"{seq} records verified"
