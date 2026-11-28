"""Persistence with SQLAlchemy: SQLite for development, PostgreSQL in Docker (same code, different URL)."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, MetaData, String, Table, Text,
                        create_engine, func, insert, select, text, update)
from sqlalchemy.exc import IntegrityError

from src.common.exceptions import DuplicateTransactionError
from src.common.logger import get_logger

logger = get_logger(__name__)
metadata = MetaData()

transactions = Table(
    "transactions", metadata,
    Column("transaction_id", String(64), primary_key=True),          # primary key = duplicate protection
    Column("customer_id", String(64), nullable=False, index=True),
    Column("txn_timestamp", DateTime, nullable=False, index=True),
    Column("amount_inr", Float, nullable=False),
    Column("txn_type", String(16), nullable=False),
    Column("payee_id", String(64)), Column("device_id", String(64)), Column("city", String(64)),
    Column("merchant_category", String(64)),
    Column("features", JSON),                                         # exact model input, for audit / debugging
    Column("fraud_probability", Float, nullable=False),
    Column("anomaly_percentile", Float),
    Column("risk_score", Float, nullable=False, index=True),
    Column("risk_category", String(16), nullable=False, index=True),
    Column("confidence", String(16)), Column("confidence_notes", Text),
    Column("top_signals", JSON), Column("recommended_action", Text),
    Column("expected_loss", Float), Column("review_worthwhile", Boolean),
    Column("model_version", String(64)),
    Column("scored_at", DateTime, nullable=False),
    Column("latency_ms", Float),
)

alerts = Table(
    "alerts", metadata,
    Column("alert_id", Integer, primary_key=True, autoincrement=True),
    Column("transaction_id", String(64), ForeignKey("transactions.transaction_id"), nullable=False, unique=True),
    Column("risk_category", String(16), nullable=False),
    Column("risk_score", Float, nullable=False),
    Column("status", String(16), nullable=False),                    # open -> (Phase 7) approved / rejected
    Column("created_at", DateTime, nullable=False),
    Column("reviewed_by", String(64)), Column("reviewed_at", DateTime),
)

investigations = Table(
    "investigations", metadata,
    Column("investigation_id", String(80), primary_key=True),
    Column("transaction_id", String(64), ForeignKey("transactions.transaction_id"), nullable=False, unique=True),
    Column("created_at", DateTime, nullable=False),
    Column("status", String(32), nullable=False),            # pending_human_review | reviewed
    Column("report", JSON, nullable=False),                  # full structured report incl. agent execution log
    Column("analyst_label", Boolean),                         # confirmed fraud (True) / false positive (False): future training labels
)


class TransactionRepository:
    def __init__(self, url: str) -> None:
        kwargs = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}   # FastAPI uses a thread pool
        self.engine = create_engine(url, **kwargs)
        metadata.create_all(self.engine)

    def ping(self) -> bool:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True

    def exists(self, transaction_id: str) -> bool:
        with self.engine.connect() as conn:
            return conn.execute(select(transactions.c.transaction_id)
                                .where(transactions.c.transaction_id == transaction_id)).first() is not None

    def save(self, record: dict, create_alert: bool) -> None:
        """Insert the scored transaction (and its alert) atomically. A repeated ID raises DuplicateTransactionError."""
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(transactions).values(**record))
                if create_alert:
                    conn.execute(insert(alerts).values(
                        transaction_id=record["transaction_id"], risk_category=record["risk_category"],
                        risk_score=record["risk_score"], status="open", created_at=record["scored_at"]))
        except IntegrityError as exc:
            raise DuplicateTransactionError(f"Transaction {record['transaction_id']} already exists") from exc

    def get(self, transaction_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(transactions).where(transactions.c.transaction_id == transaction_id)).first()
        return dict(row._mapping) if row else None

    def recent(self, limit: int = 50) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(transactions).order_by(transactions.c.scored_at.desc()).limit(limit)).all()
        return [dict(r._mapping) for r in rows]

    def list_alerts(self, limit: int = 50, status: str | None = "open") -> list[dict]:
        q = select(alerts, transactions.c.customer_id, transactions.c.amount_inr, transactions.c.top_signals,
                   transactions.c.recommended_action).join(transactions, transactions.c.transaction_id == alerts.c.transaction_id)
        if status:
            q = q.where(alerts.c.status == status)
        with self.engine.connect() as conn:
            rows = conn.execute(q.order_by(alerts.c.created_at.desc()).limit(limit)).all()
        return [dict(r._mapping) for r in rows]

    def stats(self) -> dict:
        with self.engine.connect() as conn:
            rows = conn.execute(select(transactions.c.risk_category, func.count(),
                                       func.coalesce(func.sum(transactions.c.amount_inr), 0.0))
                                .group_by(transactions.c.risk_category)).all()
            open_alerts = conn.execute(select(func.count()).select_from(alerts).where(alerts.c.status == "open")).scalar_one()
        by_cat = {r[0]: {"transactions": int(r[1]), "value_inr": float(r[2])} for r in rows}
        return {"total_transactions": sum(v["transactions"] for v in by_cat.values()),
                "by_category": by_cat, "open_alerts": int(open_alerts)}

    # ------------------------------------------------------------------ agent support
    def recent_for_customer(self, customer_id: str, before, limit: int = 10) -> list[dict]:
        q = (select(transactions).where(transactions.c.customer_id == customer_id, transactions.c.txn_timestamp < before)
             .order_by(transactions.c.txn_timestamp.desc()).limit(limit))
        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(q).all()]

    def customer_alerts(self, customer_id: str, exclude_transaction_id: str) -> list[dict]:
        q = (select(alerts).join(transactions, transactions.c.transaction_id == alerts.c.transaction_id)
             .where(transactions.c.customer_id == customer_id, alerts.c.transaction_id != exclude_transaction_id))
        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(q).all()]

    def update_alert_status(self, transaction_id: str, status: str, reviewer: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(alerts).where(alerts.c.transaction_id == transaction_id)
                         .values(status=status, reviewed_by=reviewer, reviewed_at=datetime.utcnow()))

    def save_investigation(self, report: dict) -> None:
        """Insert or update (a case is saved once when created and again when a human reviews it)."""
        review = report.get("review")
        values = {"transaction_id": report["transaction_id"], "created_at": datetime.fromisoformat(report["created_at"]),
                  "status": report["status"], "report": report,
                  "analyst_label": None if not review else review.get("confirmed_fraud")}
        with self.engine.begin() as conn:
            updated = conn.execute(update(investigations).where(
                investigations.c.investigation_id == report["investigation_id"]).values(**values)).rowcount
            if not updated:
                conn.execute(insert(investigations).values(investigation_id=report["investigation_id"], **values))

    def get_investigation(self, investigation_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(investigations.c.report).where(
                investigations.c.investigation_id == investigation_id)).first()
        return row[0] if row else None
