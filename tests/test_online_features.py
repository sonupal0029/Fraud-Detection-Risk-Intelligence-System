"""Online feature logic: toy cases, then a parity test against the offline pipeline on real simulated history."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.common.config import load_config
from src.data.build_dataset import RAW_FILENAME
from src.data.validate import clean_transactions
from src.features.engineering import FEATURE_COLUMNS, build_features
from src.serving.online_features import CustomerState, InMemoryFeatureStore, compute_features, epoch_seconds

T0 = datetime(2026, 3, 2, 10, 0, 0)   # a Monday


def txn(minutes, amount=100.0, device="d1", payee="p1", city="X", typ="P2P"):
    return {"transaction_id": f"T{minutes}", "customer_id": "A", "timestamp": T0 + timedelta(minutes=minutes),
            "amount_inr": amount, "txn_type": typ, "payee_id": payee, "device_id": device, "city": city,
            "merchant_category": "p2p_transfer"}


def run(txns):
    store, out = InMemoryFeatureStore(), []
    for t in txns:
        out.append(compute_features(t, store.get_state("A", epoch_seconds(t["timestamp"])), 3, 604_800))
        store.update("A", t)
    return pd.DataFrame(out)


def test_first_transaction_has_no_history_and_is_not_new_anything():
    f = run([txn(0)]).iloc[0]
    assert f["cust_txn_count_prior"] == 0 and f["is_cold_start"] == 1 and f["amount_to_avg_ratio"] == 1.0
    assert f["is_new_device"] == f["is_new_payee"] == f["is_new_city"] == 0
    assert f["time_since_last_txn_sec"] == 604_800


def test_history_windows_and_novelty():
    f = run([txn(0, 100), txn(30, 200), txn(90, 300, device="d2", payee="p2", city="Y")])
    assert f["cust_txn_count_prior"].tolist() == [0, 1, 2]
    assert f["txn_count_last_1h"].tolist() == [0, 1, 1]
    assert f["txn_count_last_24h"].tolist() == [0, 1, 2]
    assert f["amount_sum_last_24h"].tolist() == [0, 100, 300]
    assert f.loc[2, ["is_new_device", "is_new_payee", "is_new_city"]].tolist() == [1, 1, 1]
    assert f.loc[1, ["is_new_device", "is_new_payee", "is_new_city"]].tolist() == [0, 0, 0]


def test_unknown_values_are_never_flagged_new():
    f = run([txn(0), txn(5, device="UNKNOWN", city="UNKNOWN")])
    assert f.loc[1, "is_new_device"] == 0 and f.loc[1, "is_new_city"] == 0


def test_features_come_out_in_training_column_order_and_encode_type():
    f = run([txn(0, typ="BILL_PAY")])
    assert list(f.columns) == FEATURE_COLUMNS and f.loc[0, "txn_type_BILL_PAY"] == 1


def test_scoring_does_not_mutate_state():
    store = InMemoryFeatureStore()
    state = store.get_state("A", 0.0)
    compute_features(txn(0), state)
    assert state.count == 0 and not store.get_state("A", 0.0).recent


def test_state_dropping_events_older_than_24h():
    f = run([txn(0, 100), txn(60 * 25, 50)])
    assert f.loc[1, "txn_count_last_24h"] == 0 and f.loc[1, "cust_txn_count_prior"] == 1


@pytest.mark.skipif(not (load_config()["paths"]["raw_dir"] / RAW_FILENAME).exists(), reason="raw simulated data not built")
def test_online_features_match_offline_features_on_real_history():
    """The most important test in this phase: no training-serving skew."""
    raw = pd.read_csv(load_config()["paths"]["raw_dir"] / RAW_FILENAME)
    clean, _ = clean_transactions(raw)
    offline = build_features(clean.sort_values(["timestamp", "transaction_id"]).head(15_000).reset_index(drop=True))
    store, rows = InMemoryFeatureStore(), []
    for r in offline.itertuples(index=False):
        t = {"transaction_id": r.transaction_id, "customer_id": r.customer_id, "timestamp": r.timestamp.to_pydatetime(),
             "amount_inr": r.amount_inr, "txn_type": r.txn_type, "payee_id": r.payee_id, "device_id": r.device_id, "city": r.city}
        rows.append(compute_features(t, store.get_state(r.customer_id, epoch_seconds(t["timestamp"])), 3, 604_800))
        store.update(r.customer_id, t)
    online = pd.DataFrame(rows)
    for col in FEATURE_COLUMNS:
        np.testing.assert_allclose(online[col].to_numpy(float), offline[col].to_numpy(float), rtol=1e-6, atol=1e-6,
                                   err_msg=f"online/offline mismatch in {col}")
