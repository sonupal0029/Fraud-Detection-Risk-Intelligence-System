"""Unit tests for validation, feature engineering and splitting."""
import numpy as np
import pandas as pd
import pytest

from src.common.exceptions import DataValidationError
from src.data.build_dataset import time_split
from src.data.validate import clean_transactions
from src.features.engineering import ANALYSIS_ONLY_COLUMNS, FEATURE_COLUMNS, LABEL_COLUMN, build_features


def make_df(rows):
    """rows: list of (customer, minutes_from_start, amount, device, payee, city)."""
    base = pd.Timestamp("2026-01-01 10:00:00")
    return pd.DataFrame([{
        "transaction_id": f"TXN{i:03d}", "customer_id": c, "timestamp": base + pd.Timedelta(minutes=m),
        "amount_inr": a, "txn_type": "P2P", "merchant_category": "p2p_transfer",
        "payee_id": p, "device_id": d, "city": city, "is_fraud": 0, "fraud_scenario": "none",
    } for i, (c, m, a, d, p, city) in enumerate(rows)])


def test_prior_history_excludes_current_row():
    df = build_features(make_df([("A", 0, 100, "d1", "p1", "X"), ("A", 10, 200, "d1", "p1", "X"),
                                 ("A", 20, 300, "d1", "p1", "X")]))
    assert df["cust_txn_count_prior"].tolist() == [0, 1, 2]
    assert df["cust_avg_amount_prior"].tolist() == [100, 100, 150]  # first row falls back to own amount


def test_novelty_flags_ignore_first_transaction():
    df = build_features(make_df([("A", 0, 10, "d1", "p1", "X"), ("A", 5, 10, "d2", "p2", "Y"),
                                 ("A", 9, 10, "d2", "p2", "Y")]))
    assert df["is_new_device"].tolist() == [0, 1, 0]
    assert df["is_new_payee"].tolist() == [0, 1, 0]
    assert df["is_new_city"].tolist() == [0, 1, 0]


def test_rolling_windows_exclude_current_and_future():
    df = build_features(make_df([("A", 0, 10, "d", "p", "X"), ("A", 30, 20, "d", "p", "X"),
                                 ("A", 90, 40, "d", "p", "X")]))
    assert df["txn_count_last_1h"].tolist() == [0, 1, 1]
    assert df["txn_count_last_24h"].tolist() == [0, 1, 2]
    assert df["amount_sum_last_24h"].tolist() == [0, 10, 30]


def test_features_do_not_depend_on_future_rows():
    rows = [("A", i * 15, 100 + i, "d", "p", "X") for i in range(6)]
    before = build_features(make_df(rows))
    changed = rows[:-1] + [("A", 75, 99_999, "dNEW", "pNEW", "ZZ")]  # alter only the LAST row
    after = build_features(make_df(changed))
    pd.testing.assert_frame_equal(before.loc[:4, FEATURE_COLUMNS], after.loc[:4, FEATURE_COLUMNS])


def test_label_and_analysis_columns_are_not_features():
    assert LABEL_COLUMN not in FEATURE_COLUMNS
    assert not set(ANALYSIS_ONLY_COLUMNS) & set(FEATURE_COLUMNS)


def test_clean_drops_duplicates_and_bad_rows_and_imputes():
    df = make_df([("A", 0, 100, "d", "p", "X"), ("A", 5, 50, "d", "p", np.nan),
                  ("A", 9, np.nan, "d", "p", "X"), ("A", 12, -5, "d", "p", "X")])
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)       # exact duplicate of row 0
    clean, report = clean_transactions(df)
    assert report["duplicates_dropped"] == 1
    assert report["missing_amount"] == 1 and report["nonpositive_amount"] == 1
    assert len(clean) == 2
    assert "UNKNOWN" in clean["city"].tolist()


def test_schema_validation_raises_on_missing_column():
    with pytest.raises(DataValidationError):
        clean_transactions(make_df([("A", 0, 1, "d", "p", "X")]).drop(columns=["amount_inr"]))


def test_time_split_is_chronological_and_disjoint():
    df = build_features(make_df([("A", i, 10, "d", "p", "X") for i in range(100)]))
    train, val, test, *_ = time_split(df, 0.7, 0.15)
    assert len(train) + len(val) + len(test) == len(df)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
