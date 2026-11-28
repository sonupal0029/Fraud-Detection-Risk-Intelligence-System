"""In-memory repository with the same interface as the SQL one. Used by tests and the offline demo."""
from __future__ import annotations

from datetime import datetime, timezone

from src.common.exceptions import DuplicateTransactionError
from src.serving.online_features import IST_OFFSET


def _now() -> datetime:
    return (datetime.now(timezone.utc) + IST_OFFSET).replace(tzinfo=None)


class InMemoryRepository:
    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}
        self.alerts: dict[str, dict] = {}
        self.investigations: dict[str, dict] = {}

    # --- transactions / alerts (same interface as TransactionRepository)
    def ping(self) -> bool:
        return True

    def exists(self, transaction_id: str) -> bool:
        return transaction_id in self.rows

    def save(self, record: dict, create_alert: bool) -> None:
        tid = record["transaction_id"]
        if tid in self.rows:
            raise DuplicateTransactionError(f"Transaction {tid} already exists")
        self.rows[tid] = dict(record)
        if create_alert:
            self.alerts[tid] = {"transaction_id": tid, "risk_category": record["risk_category"],
                                "risk_score": record["risk_score"], "status": "open", "created_at": record["scored_at"],
                                "reviewed_by": None, "reviewed_at": None}

    def get(self, transaction_id: str) -> dict | None:
        return self.rows.get(transaction_id)

    def recent_for_customer(self, customer_id: str, before, limit: int = 10) -> list[dict]:
        rows = [r for r in self.rows.values() if r["customer_id"] == customer_id and r["txn_timestamp"] < before]
        return sorted(rows, key=lambda r: r["txn_timestamp"], reverse=True)[:limit]

    def customer_alerts(self, customer_id: str, exclude_transaction_id: str) -> list[dict]:
        return [a for tid, a in self.alerts.items()
                if tid != exclude_transaction_id and self.rows[tid]["customer_id"] == customer_id]

    def update_alert_status(self, transaction_id: str, status: str, reviewer: str) -> None:
        if transaction_id in self.alerts:
            self.alerts[transaction_id].update(status=status, reviewed_by=reviewer, reviewed_at=_now())

    # --- investigations
    def save_investigation(self, report: dict) -> None:
        self.investigations[report["investigation_id"]] = report

    def get_investigation(self, investigation_id: str) -> dict | None:
        return self.investigations.get(investigation_id)
