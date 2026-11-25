"""Schema validation and cleaning for raw transaction data."""
from __future__ import annotations

import pandas as pd

from src.common.exceptions import DataValidationError
from src.common.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = ["transaction_id", "customer_id", "timestamp", "amount_inr", "txn_type",
                    "merchant_category", "payee_id", "device_id", "city", "is_fraud", "fraud_scenario"]
ALLOWED_TXN_TYPES = {"P2P", "P2M", "BILL_PAY"}
UNKNOWN = "UNKNOWN"


def validate_schema(df: pd.DataFrame) -> None:
    """Hard failure: without these columns nothing downstream can work."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    if df.empty:
        raise DataValidationError("Input dataframe is empty.")


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean_df, report). Every dropped or imputed row is counted, never hidden."""
    validate_schema(df)
    report: dict[str, int] = {"rows_in": len(df)}
    df = df.copy()

    # 1) Duplicates: the same event delivered twice must be counted once.
    before = len(df)
    df = df.drop_duplicates(subset="transaction_id", keep="first")
    report["duplicates_dropped"] = before - len(df)

    # 2) Types: coerce bad values to NaN/NaT so we can count them.
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["amount_inr"] = pd.to_numeric(df["amount_inr"], errors="coerce")
    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")

    # 3) Rows we cannot score or learn from are dropped (and counted).
    for name, bad in {
        "bad_timestamp": df["timestamp"].isna(),
        "missing_customer": df["customer_id"].isna(),
        "missing_amount": df["amount_inr"].isna(),
        "nonpositive_amount": df["amount_inr"].fillna(1) <= 0,
        "bad_label": ~df["is_fraud"].isin([0, 1]),
        "bad_txn_type": ~df["txn_type"].isin(ALLOWED_TXN_TYPES),
    }.items():
        report[name] = int(bad.sum())
        df = df.loc[~bad.reindex(df.index, fill_value=False)]

    # 4) Missing categories are kept as an explicit UNKNOWN value rather than guessed.
    report["city_imputed"] = int(df["city"].isna().sum())
    report["device_imputed"] = int(df["device_id"].isna().sum())
    for col in ["city", "device_id", "payee_id", "merchant_category"]:
        df[col] = df[col].fillna(UNKNOWN)
    df["fraud_scenario"] = df["fraud_scenario"].fillna("none")
    df["is_fraud"] = df["is_fraud"].astype(int)

    df = df.reset_index(drop=True)
    report["rows_out"] = len(df)
    logger.info("Cleaning report: %s", report)
    return df, report
