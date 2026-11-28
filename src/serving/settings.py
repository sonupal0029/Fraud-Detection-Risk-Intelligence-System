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
        )
        if s.alert_min_category not in CATEGORY_ORDER:
            raise ConfigError(f"FRAUD_ALERT_MIN_CATEGORY must be one of {CATEGORY_ORDER}")
        return s
