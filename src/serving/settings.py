"""Runtime settings from environment variables (12-factor style). Secrets never live in code."""
from __future__ import annotations

import os
from dataclasses import dataclass

from src.common.config import PROJECT_ROOT
from src.common.exceptions import ConfigError

CATEGORY_ORDER = ["Low", "Medium", "High", "Critical"]


def _flag(value: str | None, default: bool = False) -> bool:
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    dataset: str = "upi"
    database_url: str = ""
    redis_url: str | None = None          # None -> in-memory feature store
    api_key: str | None = None            # None -> auth disabled (development only)
    alert_min_category: str = "High"
    warmup: bool = False                  # replay history into the feature store at startup
    # ---- Phase 11 security
    env: str = "development"              # "production" turns on fail-closed checks
    api_keys: str | None = None           # "name:role:sha256hex;..."  (see python -m src.security.auth)
    audit_log_path: str = "logs/audit.jsonl"
    audit_hmac_key: str | None = None
    model_sha256: str | None = None       # pinned digest of risk_engine.joblib
    max_body_bytes: int = 65_536
    rate_limit_per_minute: int = 600      # per client address (middleware) and per principal (access controller)
    heavy_cost: int = 10                  # an investigation / explanation counts as this many requests
    auth_failures_per_minute: int = 10
    trust_proxy: bool = False

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    def validate_for_production(self) -> None:
        """Fail closed: a production process with weak security settings refuses to start."""
        problems = []
        if not self.api_keys:
            problems.append("FRAUD_API_KEYS is not set (production needs named, role-based keys)")
        if self.api_key:
            problems.append("legacy single FRAUD_API_KEY must not be used in production")
        if not self.audit_hmac_key or len(self.audit_hmac_key) < 16:
            problems.append("FRAUD_AUDIT_HMAC_KEY must be set (at least 16 characters)")
        if not self.model_sha256:
            problems.append("FRAUD_MODEL_SHA256 must pin the approved model file")
        if problems:
            raise ConfigError("Refusing to start in production: " + "; ".join(problems))

    @classmethod
    def from_env(cls) -> "Settings":
        default_db = "sqlite:///" + (PROJECT_ROOT / "data" / "fraud_serving.db").as_posix()
        s = cls(
            dataset=os.getenv("FRAUD_DATASET", "upi"),
            database_url=os.getenv("FRAUD_DATABASE_URL", default_db),
            redis_url=os.getenv("FRAUD_REDIS_URL") or None,
            api_key=os.getenv("FRAUD_API_KEY") or None,
            alert_min_category=os.getenv("FRAUD_ALERT_MIN_CATEGORY", "High"),
            warmup=_flag(os.getenv("FRAUD_WARMUP"), False),
            env=os.getenv("FRAUD_ENV", "development").strip().lower(),
            api_keys=os.getenv("FRAUD_API_KEYS") or None,
            audit_log_path=os.getenv("FRAUD_AUDIT_LOG", "logs/audit.jsonl"),
            audit_hmac_key=os.getenv("FRAUD_AUDIT_HMAC_KEY") or None,
            model_sha256=(os.getenv("FRAUD_MODEL_SHA256") or "").strip().lower() or None,
            max_body_bytes=int(os.getenv("FRAUD_MAX_BODY_BYTES", "65536")),
            rate_limit_per_minute=int(os.getenv("FRAUD_RATE_LIMIT_PER_MIN", "600")),
            auth_failures_per_minute=int(os.getenv("FRAUD_AUTH_FAILURES_PER_MIN", "10")),
            trust_proxy=_flag(os.getenv("FRAUD_TRUST_PROXY"), False),
        )
        if s.env not in {"development", "production"}:
            raise ConfigError("FRAUD_ENV must be 'development' or 'production'")
        if s.alert_min_category not in CATEGORY_ORDER:
            raise ConfigError(f"FRAUD_ALERT_MIN_CATEGORY must be one of {CATEGORY_ORDER}")
        return s
