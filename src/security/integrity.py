"""Verify a model file before loading it.

WHY: joblib/pickle files can run arbitrary code when loaded. If someone swaps models/<x>/risk_engine.joblib, the
API would execute their code at startup. Pinning the SHA-256 of the file you approved turns "load whatever is on
disk" into "load exactly the file we signed off".

Digest of a file:   python -m src.security.integrity models/upi/risk_engine.joblib
"""
from __future__ import annotations

import hashlib
import hmac
import sys
from pathlib import Path

from src.common.exceptions import FraudPlatformError


class IntegrityError(FraudPlatformError):
    """A file does not match its pinned digest."""


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: str | Path, expected_sha256: str) -> None:
    actual = file_sha256(path)
    if not hmac.compare_digest(actual, expected_sha256.strip().lower()):
        raise IntegrityError(f"{Path(path).name} does not match the pinned SHA-256 (expected {expected_sha256[:12]}..., "
                             f"found {actual[:12]}...). Refusing to load it.")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(f"{file_sha256(arg)}  {arg}")
