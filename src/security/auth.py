"""API keys with identities and roles.

WHY: one shared key means (a) every client can do everything and (b) the audit log cannot say WHO did something.
Here every key belongs to a named principal with a role, and the server (not the request body) decides who the
reviewer is.

KEY STORAGE: only the SHA-256 digest of each key is configured on the server. Keys are 256-bit random tokens, so a
fast hash is appropriate (it would NOT be for human-chosen passwords, which need a slow hash such as scrypt).

Create a key:   python -m src.security.auth create --name asha --role analyst
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass

from src.common.exceptions import ConfigError

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "scorer": frozenset({"score"}),                                      # payment system: may submit transactions only
    "readonly": frozenset({"read"}),                                     # dashboards, auditors
    "analyst": frozenset({"read", "investigate", "decide"}),             # reviews alerts and records decisions
    "admin": frozenset({"score", "read", "investigate", "decide"}),
}
_NAME = re.compile(r"^[A-Za-z0-9._-]{2,64}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
MAX_KEY_LEN = 256                                                        # never hash an attacker-sized string


@dataclass(frozen=True)
class Principal:
    name: str
    role: str

    def can(self, permission: str) -> bool:
        return permission in ROLE_PERMISSIONS.get(self.role, frozenset())


def digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class KeyStore:
    def __init__(self, entries: list[tuple[str, str, str]]) -> None:
        names = [e[0] for e in entries]
        if len(set(names)) != len(names):
            raise ConfigError("Duplicate principal names in FRAUD_API_KEYS")
        for name, role, hexdigest in entries:
            if not _NAME.match(name):
                raise ConfigError(f"Invalid principal name {name!r} (use 2-64 letters, digits, . _ -)")
            if role not in ROLE_PERMISSIONS:
                raise ConfigError(f"Unknown role {role!r} for {name}; choose from {sorted(ROLE_PERMISSIONS)}")
            if not _HEX64.match(hexdigest):
                raise ConfigError(f"Key digest for {name} must be 64 lowercase hex characters (SHA-256)")
        self._entries = list(entries)

    @classmethod
    def parse(cls, text: str | None) -> "KeyStore":
        """'name:role:sha256hex;name2:role2:sha256hex'  (whitespace around items is ignored)."""
        entries = []
        for item in (text or "").split(";"):
            item = item.strip()
            if not item:
                continue
            parts = item.split(":")
            if len(parts) != 3:
                raise ConfigError("FRAUD_API_KEYS entries must look like name:role:sha256hex")
            entries.append((parts[0].strip(), parts[1].strip(), parts[2].strip().lower()))
        return cls(entries)

    @classmethod
    def legacy(cls, key: str) -> "KeyStore":
        """The old single FRAUD_API_KEY: accepted for development only, becomes an admin."""
        return cls([("legacy-admin", "admin", digest(key))])

    def __len__(self) -> int:
        return len(self._entries)

    def authenticate(self, key: str | None) -> Principal | None:
        if not key or len(key) > MAX_KEY_LEN:
            return None
        d = digest(key)
        found = None
        for name, role, stored in self._entries:                         # no early exit: time does not reveal which entry matched
            if hmac.compare_digest(d, stored):
                found = Principal(name, role)
        return found


def bind_reviewer(decision, principal: Principal):
    """The reviewer on a decision is the AUTHENTICATED user, whatever the request body claims.
    Returns (decision, mismatch) where mismatch tells the caller the body named someone else (worth auditing)."""
    mismatch = decision.reviewer.strip().lower() != principal.name.lower()
    return decision.model_copy(update={"reviewer": principal.name}), mismatch


def generate_key(name: str, role: str) -> tuple[str, str]:
    """Returns (secret_key, env_entry). Show the secret once; store only the env entry."""
    KeyStore([(name, role, "0" * 64)])                                   # validates name and role
    key = secrets.token_urlsafe(32)
    return key, f"{name}:{role}:{digest(key)}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Create an API key for a person or system.")
    ap.add_argument("command", choices=["create"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--role", required=True, choices=sorted(ROLE_PERMISSIONS))
    a = ap.parse_args()
    key, entry = generate_key(a.name, a.role)
    print(f"API key for {a.name} ({a.role}). Shown ONCE, give it to the user over a secure channel:\n  {key}\n")
    print("Add this entry to FRAUD_API_KEYS (separate several with ';'):\n  " + entry)


if __name__ == "__main__":
    main()
