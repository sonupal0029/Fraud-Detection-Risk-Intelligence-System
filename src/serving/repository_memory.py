
"""In-memory repository with the same interface as the SQL one.
Used by tests and the offline demo.
"""
from __future__ import annotations

from datetime import datetime, timezone

from src.common.exceptions import DuplicateTransactionError
from src.serving.online_features import IST_OFFSET


def _now() -> datetime:
    """Return current India Standard Time as a naive datetime."""
    return (datetime.now(timezone.utc) + IST_OFFSET).replace(tzinfo=None)


class InMemoryRepository:
    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}
        self.alerts: dict[str, dict] = {}
        self.investigations: dict[str, dict] = {}

    # --- Transactions and alerts

    def ping(self) -> bool:
        return True

    def exists(self, transaction_id: str) -> bool:
        return transaction_id in self.rows

    def save(self, record: dict, create_alert: bool) -> None:
        tid = record["transaction_id"]

        if tid in self.rows:
            raise DuplicateTransactionError(
                f"Transaction {tid} already exists"
            )

        self.rows[tid] = dict(record)

        if create_alert:
            self.alerts[tid] = {
                "transaction_id": tid,
                "risk_category": record["risk_category"],
                "risk_score": record["risk_score"],
                "status": "open",
                "created_at": record["scored_at"],
                "reviewed_by": None,
                "reviewed_at": None,
            }

    def get(self, transaction_id: str) -> dict | None:
        return self.rows.get(transaction_id)

    def list_alerts(
        self,
        limit: int = 50,
        status: str | None = "open",
    ) -> list[dict]:
        out = []

        for tid, alert in self.alerts.items():
            if status and alert["status"] != status:
                continue

            record = self.rows[tid]

            out.append({
                **alert,
                "customer_id": record["customer_id"],
                "amount_inr": record["amount_inr"],
                "top_signals": record.get("top_signals"),
                "recommended_action": record.get("recommended_action"),
            })

        return sorted(
            out,
            key=lambda alert: alert["created_at"],
            reverse=True,
        )[:limit]

    def stats(self) -> dict:
        """Return dashboard statistics, including reviews completed today."""
        by_cat: dict[str, dict] = {}

        # Calculate transaction counts and values by risk category.
        for record in self.rows.values():
            category = record["risk_category"]

            item = by_cat.setdefault(
                category,
                {
                    "transactions": 0,
                    "value_inr": 0.0,
                },
            )

            item["transactions"] += 1
            item["value_inr"] += float(record["amount_inr"])

        # Count alerts reviewed today in India Standard Time.
        today = _now().date()

        reviewed_today = sum(
            1
            for alert in self.alerts.values()
            if alert.get("reviewed_at") is not None
            and alert["reviewed_at"].date() == today
        )

        return {
            "total_transactions": len(self.rows),
            "by_category": by_cat,
            "open_alerts": sum(
                1
                for alert in self.alerts.values()
                if alert["status"] == "open"
            ),
            "reviewed_today": reviewed_today,
        }

    def recent_for_customer(
        self,
        customer_id: str,
        before,
        limit: int = 10,
    ) -> list[dict]:
        rows = [
            record
            for record in self.rows.values()
            if record["customer_id"] == customer_id
            and record["txn_timestamp"] < before
        ]

        return sorted(
            rows,
            key=lambda record: record["txn_timestamp"],
            reverse=True,
        )[:limit]

    def customer_alerts(
        self,
        customer_id: str,
        exclude_transaction_id: str,
    ) -> list[dict]:
        return [
            alert
            for tid, alert in self.alerts.items()
            if tid != exclude_transaction_id
            and self.rows[tid]["customer_id"] == customer_id
        ]

    def update_alert_status(
        self,
        transaction_id: str,
        status: str,
        reviewer: str,
    ) -> None:
        if transaction_id in self.alerts:
            self.alerts[transaction_id].update(
                status=status,
                reviewed_by=reviewer,
                reviewed_at=_now(),
            )

    # --- Investigations

    def save_investigation(self, report: dict) -> None:
        self.investigations[report["investigation_id"]] = report

    def get_investigation(
        self,
        investigation_id: str,
    ) -> dict | None:
        return self.investigations.get(investigation_id)
