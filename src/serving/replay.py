"""Warm-up and replay helpers built on the simulated raw data.

`history` = transactions BEFORE the validation/test boundary: loaded straight into the feature
store so customers have behavioural history (no scoring, no database writes).
`stream`  = transactions AFTER the boundary: replayed through the API like live traffic.
All of this is simulated data, never real bank transactions.
"""
from __future__ import annotations

import json

import pandas as pd

from src.common.config import load_config
from src.common.exceptions import FraudPlatformError
from src.common.logger import get_logger
from src.data.build_dataset import RAW_FILENAME
from src.data.validate import clean_transactions
from src.serving.online_features import UNKNOWN, FeatureStore

logger = get_logger(__name__)


def load_history_and_stream() -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    raw_path = cfg["paths"]["raw_dir"] / RAW_FILENAME
    meta_path = cfg["paths"]["processed_dir"] / "metadata.json"
    if not raw_path.exists() or not meta_path.exists():
        raise FraudPlatformError("Raw data or metadata missing. Run: python -m src.data.build_dataset")
    cutoff = pd.Timestamp(json.loads(meta_path.read_text())["cutoff_val_test"])
    df, _ = clean_transactions(pd.read_csv(raw_path))
    df = df.sort_values(["timestamp", "transaction_id"], kind="stable").reset_index(drop=True)
    return (df[df["timestamp"] < cutoff].reset_index(drop=True),
            df[df["timestamp"] >= cutoff].reset_index(drop=True))


def row_to_txn(row) -> dict:
    """A cleaned dataframe row -> the dict shape the service uses."""
    return {"transaction_id": row.transaction_id, "customer_id": row.customer_id,
            "timestamp": row.timestamp.to_pydatetime(), "amount_inr": float(row.amount_inr), "txn_type": row.txn_type,
            "payee_id": row.payee_id, "device_id": row.device_id, "city": row.city,
            "merchant_category": row.merchant_category}


def warm_up(store: FeatureStore, history: pd.DataFrame) -> int:
    """Fold historical transactions into the store in time order."""
    n = 0
    for row in history.itertuples(index=False):
        store.update(row.customer_id, row_to_txn(row))
        n += 1
    logger.info("Warm-up complete: %d historical transactions loaded", n)
    return n


def to_api_payload(row) -> dict:
    """Cleaned row -> JSON body for POST /v1/transactions (UNKNOWN values are simply omitted)."""
    payload = {"transaction_id": row.transaction_id, "customer_id": row.customer_id,
               "payee_id": row.payee_id, "amount_inr": float(row.amount_inr), "txn_type": row.txn_type,
               "timestamp": row.timestamp.isoformat(), "merchant_category": row.merchant_category}
    if row.device_id != UNKNOWN:
        payload["device_id"] = row.device_id
    if row.city != UNKNOWN:
        payload["city"] = row.city
    return payload
