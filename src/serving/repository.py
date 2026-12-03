
"""Persistence with SQLAlchemy: SQLite for development, PostgreSQL in Docker (same code, different URL)."""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.exc import IntegrityError

from src.common.exceptions import DuplicateTransactionError
from src.common.logger import get_logger
from src.serving.online_features import IST_OFFSET

logger = get_logger(__name__)
metadata = MetaData()


transactions = Table(
    "transactions",
    metadata,
    Column("transaction_id", String(64), primary_key=True),
    Column("customer_id", String(64), nullable=False, index=True),
    Column("txn_timestamp", DateTime, nullable=False, index=True),
    Column("amount_inr", Float, nullable=False),
    Column("txn_type", String(16), nullable=False),
    Column("payee_id", String(64)),
    Column("device_id", String(64)),
    Column("city", String(64)),
    Column("merchant_category", String(64)),
    Column("features", JSON),
    Column("fraud_probability", Float, nullable=False),
    Column("anomaly_percentile", Float),
    Column("risk_score", Float, nullable=False, index=True),
    Column("risk_category", String(16), nullable=False, index=True),
    Column("confidence", String(16)),
    Column("confidence_notes", Text),
    Column("top_signals", JSON),
    Column("recommended_action", Text),
    Column("expected_loss", Float),
    Column("review_worthwhile", Boolean),
    Column("model_version", String(64)),
    Column("scored_at", DateTime, nullable=False),
    Column("latency_ms", Float),
)


alerts = Table(
    "alerts",
    metadata,
    Column("alert_id", Integer, primary_key=True, autoincrement=True),
    Column(
        "transaction_id",
        String(64),
        ForeignKey("transactions.transaction_id"),
        nullable=False,
        unique=True,
    ),
    Column("risk_category", String(16), nullable=False),
    Column("risk_score", Float, nullable=False),
    Column("status", String(16), nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("reviewed_by", String(64)),
    Column("reviewed_at", DateTime),
)


investigations = Table(
    "investigations",
    metadata,
    Column("investigation_id", String(80), primary_key=True),
    Column(
        "transaction_id",
        String(64),
        ForeignKey("transactions.transaction_id"),
        nullable=False,
        unique=True,
    ),
    Column("created_at", DateTime, nullable=False),
    Column("status", String(32), nullable=False),
    Column("report", JSON, nullable=False),
    Column("analyst_label", Boolean),
)


class TransactionRepository:
    def __init__(self, url: str) -> None:
        kwargs = {"pool_pre_ping": True}

        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}

        self.engine = create_engine(url, **kwargs)
        metadata.create_all(self.engine)

    def ping(self) -> bool:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True

    def exists(self, transaction_id: str) -> bool:
        with self.engine.connect() as conn:
            return (
                conn.execute(
                    select(transactions.c.transaction_id).where(
                        transactions.c.transaction_id == transaction_id
                    )
                ).first()
                is not None
            )

    def save(self, record: dict, create_alert: bool) -> None:
        """Insert the scored transaction (and its alert) atomically.

        A repeated ID raises DuplicateTransactionError.
        """
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(transactions).values(**record))

                if create_alert:
                    conn.execute(
                        insert(alerts).values(
                            transaction_id=record["transaction_id"],
                            risk_category=record["risk_category"],
                            risk_score=record["risk_score"],
                            status="open",
                            created_at=record["scored_at"],
                        )
                    )

        except IntegrityError as exc:
            raise DuplicateTransactionError(
                f"Transaction {record['transaction_id']} already exists"
            ) from exc

    def get(self, transaction_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(transactions).where(
                    transactions.c.transaction_id == transaction_id
                )
            ).first()

        return dict(row._mapping) if row else None

    def recent(self, limit: int = 50) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(transactions)
                .order_by(transactions.c.scored_at.desc())
                .limit(limit)
            ).all()

        return [dict(row._mapping) for row in rows]

    def list_alerts(
        self,
        limit: int = 50,
        status: str | None = "open",
    ) -> list[dict]:
        query = (
            select(
                alerts,
                transactions.c.customer_id,
                transactions.c.amount_inr,
                transactions.c.top_signals,
                transactions.c.recommended_action,
            )
            .join(
                transactions,
                transactions.c.transaction_id == alerts.c.transaction_id,
            )
        )

        if status:
            query = query.where(alerts.c.status == status)

        with self.engine.connect() as conn:
            rows = conn.execute(
                query.order_by(alerts.c.created_at.desc()).limit(limit)
            ).all()

        return [dict(row._mapping) for row in rows]

    def stats(self) -> dict:
        """Return transaction, alert, and IST daily-review statistics."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(
                    transactions.c.risk_category,
                    func.count(),
                    func.coalesce(
                        func.sum(transactions.c.amount_inr),
                        0.0,
                    ),
                ).group_by(transactions.c.risk_category)
            ).all()

            open_alerts = conn.execute(
                select(func.count())
                .select_from(alerts)
                .where(alerts.c.status == "open")
            ).scalar_one()

            # Determine today's calendar date in India Standard Time.
            now_ist = datetime.now(timezone.utc) + IST_OFFSET

            day_start_ist = datetime.combine(
                now_ist.date(),
                time.min,
            )

            # Database review timestamps are stored as naive UTC.
            day_start_utc = day_start_ist - IST_OFFSET
            day_end_utc = day_start_utc + timedelta(days=1)

            # Use a half-open interval to exclude yesterday and future dates.
            reviewed_today = conn.execute(
                select(func.count())
                .select_from(alerts)
                .where(
                    alerts.c.reviewed_at >= day_start_utc,
                    alerts.c.reviewed_at < day_end_utc,
                )
            ).scalar_one()

        by_cat = {
            row[0]: {
                "transactions": int(row[1]),
                "value_inr": float(row[2]),
            }
            for row in rows
        }

        return {
            "total_transactions": sum(
                value["transactions"] for value in by_cat.values()
            ),
            "by_category": by_cat,
            "open_alerts": int(open_alerts),
            "reviewed_today": int(reviewed_today),
        }

    # ------------------------------------------------------------------
    # Agent support
    # ------------------------------------------------------------------

    def recent_for_customer(
        self,
        customer_id: str,
        before,
        limit: int = 10,
    ) -> list[dict]:
        query = (
            select(transactions)
            .where(
                transactions.c.customer_id == customer_id,
                transactions.c.txn_timestamp < before,
            )
            .order_by(transactions.c.txn_timestamp.desc())
            .limit(limit)
        )

        with self.engine.connect() as conn:
            rows = conn.execute(query).all()

        return [dict(row._mapping) for row in rows]

    def customer_alerts(
        self,
        customer_id: str,
        exclude_transaction_id: str,
    ) -> list[dict]:
        query = (
            select(alerts)
            .join(
                transactions,
                transactions.c.transaction_id == alerts.c.transaction_id,
            )
            .where(
                transactions.c.customer_id == customer_id,
                alerts.c.transaction_id != exclude_transaction_id,
            )
        )

        with self.engine.connect() as conn:
            rows = conn.execute(query).all()

        return [dict(row._mapping) for row in rows]

    def update_alert_status(
        self,
        transaction_id: str,
        status: str,
        reviewer: str,
    ) -> None:
        """Update an alert and record its review time as naive UTC."""
        reviewed_at_utc = datetime.now(timezone.utc).replace(tzinfo=None)

        with self.engine.begin() as conn:
            conn.execute(
                update(alerts)
                .where(alerts.c.transaction_id == transaction_id)
                .values(
                    status=status,
                    reviewed_by=reviewer,
                    reviewed_at=reviewed_at_utc,
                )
            )

    def save_investigation(self, report: dict) -> None:
        """Insert or update an investigation.

        A case is saved once when created and again when a human reviews it.
        """
        review = report.get("review")

        values = {
            "transaction_id": report["transaction_id"],
            "created_at": datetime.fromisoformat(report["created_at"]),
            "status": report["status"],
            "report": report,
            "analyst_label": (
                None if not review else review.get("confirmed_fraud")
            ),
        }

        with self.engine.begin() as conn:
            updated = conn.execute(
                update(investigations)
                .where(
                    investigations.c.investigation_id
                    == report["investigation_id"]
                )
                .values(**values)
            ).rowcount

            if not updated:
                conn.execute(
                    insert(investigations).values(
                        investigation_id=report["investigation_id"],
                        **values,
                    )
                )

    def get_investigation(
        self,
        investigation_id: str,
    ) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(investigations.c.report).where(
                    investigations.c.investigation_id == investigation_id
                )
            ).first()

        return row[0] if row else None
