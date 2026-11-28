"""Request/response contracts. Validation happens at the door: bad input never reaches the model."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.serving.online_features import IST_OFFSET, UNKNOWN, to_naive_local

ID_PATTERN = r"^[A-Za-z0-9_\-]+$"
MAX_AMOUNT_INR = 10_000_000.0          # sanity bound; real limits come from the payment rail / bank policy


class TransactionIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    transaction_id: str = Field(min_length=1, max_length=64, pattern=ID_PATTERN)
    customer_id: str = Field(min_length=1, max_length=64, pattern=ID_PATTERN)
    payee_id: str = Field(min_length=1, max_length=64, pattern=ID_PATTERN)
    amount_inr: float = Field(gt=0, le=MAX_AMOUNT_INR, allow_inf_nan=False)
    txn_type: Literal["P2P", "P2M", "BILL_PAY"]
    timestamp: datetime | None = None
    merchant_category: str | None = Field(default=None, max_length=64)
    device_id: str | None = Field(default=None, max_length=64)
    city: str | None = Field(default=None, max_length=64)

    @field_validator("timestamp")
    @classmethod
    def not_in_the_future(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return v
        local = to_naive_local(v)
        now_local = (datetime.now(timezone.utc) + IST_OFFSET).replace(tzinfo=None)
        if local > now_local + timedelta(days=1):
            raise ValueError("timestamp is in the future")
        return local

    def to_txn(self) -> dict:
        """Normalised dict used everywhere downstream (missing optional fields become UNKNOWN)."""
        now_local = (datetime.now(timezone.utc) + IST_OFFSET).replace(tzinfo=None)
        default_cat = {"P2P": "p2p_transfer", "BILL_PAY": "utilities"}.get(self.txn_type, UNKNOWN)
        return {
            "transaction_id": self.transaction_id, "customer_id": self.customer_id,
            "timestamp": self.timestamp or now_local, "amount_inr": round(self.amount_inr, 2),
            "txn_type": self.txn_type, "payee_id": self.payee_id,
            "merchant_category": self.merchant_category or default_cat,
            "device_id": self.device_id or UNKNOWN, "city": self.city or UNKNOWN,
        }


class RiskAssessment(BaseModel):
    transaction_id: str
    fraud_probability: float
    anomaly_percentile: float
    risk_score: float
    risk_category: Literal["Low", "Medium", "High", "Critical"]
    confidence: Literal["Low", "Medium", "High"]
    confidence_notes: str
    top_signals: list[str]
    recommended_action: str
    expected_loss: float
    review_worthwhile: bool
    model_version: str
    scored_at: datetime
    latency_ms: float
