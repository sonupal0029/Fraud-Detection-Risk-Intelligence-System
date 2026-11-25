"""Leak-free behavioural feature engineering.

GOLDEN RULE: features for a transaction may use ONLY information available BEFORE that
transaction happened. Anything computed from the current label or from future rows is
leakage and will make offline results look better than production will ever be.

In Phase 6 the live API must reproduce these exact definitions using Redis state;
if online and offline logic differ, you get "training-serving skew".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.logger import get_logger

logger = get_logger(__name__)

TXN_TYPES = ["P2P", "P2M", "BILL_PAY"]  # fixed list so one-hot columns never change at serving time
EPOCH = pd.Timestamp("1970-01-01")

FEATURE_COLUMNS = [
    # transaction-level
    "amount_inr", "log_amount", "hour", "day_of_week", "is_night", "is_weekend",
    *[f"txn_type_{t}" for t in TXN_TYPES],
    # behavioural, built from this customer's PAST only
    "cust_txn_count_prior", "cust_avg_amount_prior", "amount_to_avg_ratio", "is_cold_start",
    "time_since_last_txn_sec", "txn_count_last_1h", "txn_count_last_24h", "amount_sum_last_24h",
    "is_new_device", "is_new_payee", "is_new_city",
]
ID_COLUMNS = ["transaction_id", "customer_id", "timestamp"]
LABEL_COLUMN = "is_fraud"
# Analysis-only column. It reveals the answer, so it must NEVER be a model feature.
ANALYSIS_ONLY_COLUMNS = ["fraud_scenario"]


def _window_features(df: pd.DataFrame, ts_sec: np.ndarray) -> pd.DataFrame:
    """Count/sum of the customer's earlier transactions in the last 1h and 24h (current excluded)."""
    amount = df["amount_inr"].to_numpy(dtype=float)
    cnt_1h = np.zeros(len(df))
    cnt_24h = np.zeros(len(df))
    sum_24h = np.zeros(len(df))

    for _, idx in df.groupby("customer_id", sort=False).indices.items():
        t, a = ts_sec[idx], amount[idx]               # already in time order
        csum = np.concatenate([[0.0], np.cumsum(a)])
        pos = np.arange(len(idx))
        left_1h = np.searchsorted(t, t - 3600, side="left")
        left_24h = np.searchsorted(t, t - 86_400, side="left")
        cnt_1h[idx] = pos - left_1h                   # rows in [t-1h, current)
        cnt_24h[idx] = pos - left_24h
        sum_24h[idx] = csum[pos] - csum[left_24h]
    return pd.DataFrame({"txn_count_last_1h": cnt_1h, "txn_count_last_24h": cnt_24h,
                         "amount_sum_last_24h": sum_24h}, index=df.index)


def build_features(df: pd.DataFrame, min_history_txns: int = 3,
                   max_gap_seconds: int = 604_800) -> pd.DataFrame:
    """Return a copy of df (sorted by time) with all FEATURE_COLUMNS added."""
    df = df.sort_values(["timestamp", "transaction_id"], kind="stable").reset_index(drop=True)
    grp = df.groupby("customer_id", sort=False)
    ts_sec = (df["timestamp"] - EPOCH).dt.total_seconds().to_numpy()

    # --- transaction-level ---
    df["log_amount"] = np.log1p(df["amount_inr"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["is_night"] = (df["hour"] < 6).astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    for t in TXN_TYPES:
        df[f"txn_type_{t}"] = (df["txn_type"] == t).astype(int)

    # --- customer history (shifted so the current row is never included) ---
    prior_count = grp.cumcount()                                    # 0 for a customer's first txn
    prior_sum = grp["amount_inr"].cumsum() - df["amount_inr"]
    avg_prior = (prior_sum / prior_count.replace(0, np.nan))
    df["cust_txn_count_prior"] = prior_count
    df["is_cold_start"] = (prior_count < min_history_txns).astype(int)
    df["cust_avg_amount_prior"] = avg_prior.fillna(df["amount_inr"])
    ratio = df["amount_inr"] / df["cust_avg_amount_prior"]
    df["amount_to_avg_ratio"] = ratio.where(df["is_cold_start"] == 0, 1.0)  # neutral when no history

    gap = pd.Series(ts_sec, index=df.index).groupby(df["customer_id"], sort=False).diff()
    df["time_since_last_txn_sec"] = gap.fillna(max_gap_seconds).clip(upper=max_gap_seconds)

    df = df.join(_window_features(df, ts_sec))

    # --- novelty flags: first time this customer is seen using this device / payee / city ---
    has_history = prior_count > 0
    for col, flag in [("device_id", "is_new_device"), ("payee_id", "is_new_payee"), ("city", "is_new_city")]:
        first_seen = ~df.duplicated(subset=["customer_id", col], keep="first")
        known_value = df[col] != "UNKNOWN"
        df[flag] = (first_seen & has_history & known_value).astype(int)

    logger.info("Built %d features for %d rows", len(FEATURE_COLUMNS), len(df))
    return df
