"""Hostile input, late events, and concurrency. Each regression test below FAILED before the Phase 11 fixes."""
import threading
from datetime import datetime, timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from src.common.exceptions import DuplicateTransactionError
from src.serving.online_features import CustomerState, InMemoryFeatureStore, apply_event, compute_features, epoch_seconds
from src.serving.repository_memory import InMemoryRepository
from src.serving.schemas import TransactionIn
from src.serving.service import ScoringService

T0 = datetime(2026, 3, 2, 10, 0)
BASE = dict(transaction_id="T1", customer_id="C1", payee_id="P1", amount_inr=500, txn_type="P2P", timestamp=T0.isoformat())


def make(**kw):
    return TransactionIn(**{**BASE, **kw})


# ------------------------------------------------------------------ schema: hostile input is rejected at the door
@pytest.mark.parametrize("field,value", [
    ("amount_inr", float("nan")), ("amount_inr", float("inf")), ("amount_inr", -1), ("amount_inr", 0), ("amount_inr", 0.004),
    ("amount_inr", 1e300), ("amount_inr", "12abc"), ("amount_inr", [500]), ("amount_inr", None),
    ("city", "Pune\x00x"), ("city", "Pune\nFAKE LOG LINE"), ("city", "Pu​ne"), ("city", "‮enuP"),
    ("device_id", "dev\x1b[31m"), ("merchant_category", "a\tb"), ("city", "x" * 65), ("device_id", "d" * 65),
    ("customer_id", "x'; DROP TABLE transactions;--"), ("customer_id", "ĉustomer"), ("customer_id", "a b"), ("customer_id", ""),
    ("customer_id", "a" * 65), ("payee_id", "../../etc/passwd"), ("transaction_id", "<script>"), ("txn_type", "WIRE"),
    ("txn_type", None), ("timestamp", "9999-12-31T00:00:00"), ("timestamp", "not a date"), ("timestamp", 12),
])
def test_hostile_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        make(**{field: value})


def test_edge_whitespace_is_stripped_before_validation_so_it_is_harmless():
    assert make(city="Pune\r\n").to_txn()["city"] == "Pune" and make(city="  Pune ").to_txn()["city"] == "Pune"
    with pytest.raises(ValidationError):
        make(city="Pu\rne")                                                  # but in the middle it is still rejected


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        make(is_admin=True)
    with pytest.raises(ValidationError):
        make(fraud_probability=0.0)                                          # a client cannot supply model outputs


@pytest.mark.parametrize("city", ["पुणे", "St. John's", "São Paulo", "x'; DROP TABLE transactions;--", "city with spaces", "🙂 Delhi"])
def test_legitimate_free_text_is_accepted_and_stored_as_data(city):
    txn = make(city=city).to_txn()
    assert txn["city"] == city                                                # SQL-looking text is just data (queries are parameterised)
    assert make(amount_inr=0.01).to_txn()["amount_inr"] == 0.01 and make(amount_inr=0.0149).to_txn()["amount_inr"] == 0.01


def test_random_payload_fuzz_never_raises_anything_but_validation_error():
    rng = np.random.default_rng(42)
    junk = [None, "", " ", "0", "-0", 1e308, -1e308, float("nan"), True, [], {}, "a" * 500, "\x00", "🙂", "' OR 1=1 --", 2 ** 70, "2026-02-30"]
    fields = list(BASE) + ["merchant_category", "device_id", "city", "extra"]
    accepted = 0
    for _ in range(3000):
        payload = {f: (BASE.get(f) if rng.random() < 0.5 else junk[rng.integers(len(junk))]) for f in fields if rng.random() < 0.9}
        try:
            make_payload = TransactionIn(**payload)
            make_payload.to_txn()                                             # also the normalisation step must not blow up
            accepted += 1
        except ValidationError:
            pass                                                              # the only acceptable failure
    assert accepted < 3000                                                    # the fuzzer did produce bad inputs


# ------------------------------------------------------------------ late and backdated events
def _txn(minutes, amount=100.0, **kw):
    return {"transaction_id": f"T{minutes}", "customer_id": "C1", "timestamp": T0 + timedelta(minutes=minutes),
            "amount_inr": amount, "txn_type": "P2P", "payee_id": "P1", "merchant_category": "p2p_transfer",
            "device_id": "D1", "city": "Pune", **kw}


def _state(*minutes):
    st = CustomerState()
    for m in minutes:
        apply_event(st, _txn(m))
    return st


def test_backdated_event_cannot_move_last_seen_backwards():
    st = _state(0, 10, 20)
    newest = st.last_ts
    apply_event(st, {**_txn(0), "timestamp": datetime(1970, 1, 1)})        # a 1970 timestamp, from a bug or an attacker
    assert st.last_ts == newest and st.count == 4                            # still counted as an event, but time did not rewind
    nxt = compute_features(_txn(21), st)
    assert nxt["time_since_last_txn_sec"] == 60.0 and nxt["txn_count_last_1h"] == 3


def test_burst_detection_survives_a_poisoning_attempt():
    """Old behaviour: after a backdated event the next real transaction looked like it came after a 55-YEAR pause."""
    st = _state(0, 1, 2)
    apply_event(st, {**_txn(0), "timestamp": datetime(1970, 1, 1)})
    f = compute_features(_txn(3), st)
    assert f["time_since_last_txn_sec"] == 60.0                              # still a rapid follow-up
    assert f["txn_count_last_1h"] == 3                                       # the three real recent transactions


def test_late_event_does_not_see_its_own_future():
    st = _state(0, 30, 60)                                                   # events at +0, +30, +60 minutes
    f = compute_features(_txn(10), st)                                       # arrives late, belongs at +10
    assert f["txn_count_last_1h"] == 1                                       # only the +0 event happened before it
    assert f["time_since_last_txn_sec"] == 600.0                             # measured from the closest EARLIER event
    nothing_earlier = compute_features(_txn(-30), st)
    assert nothing_earlier["txn_count_last_1h"] == 0 and nothing_earlier["time_since_last_txn_sec"] == 604_800.0


def test_window_hangs_off_newest_event_not_the_late_one():
    st = _state(0, 600)                                                      # +0 and +10h
    apply_event(st, _txn(-60 * 30))                                          # arrives 30h before: older than the 24h window
    assert [round(epoch_seconds(T0) - ts) for ts, _ in st.recent if ts < epoch_seconds(T0)] == []   # not kept as 'recent'
    assert st.count == 3                                                     # but still part of the lifetime history


def test_equal_timestamps_and_ordered_streams_unchanged():
    st = _state(0, 5, 5)
    f = compute_features(_txn(5), st)
    assert f["txn_count_last_1h"] == 3 and f["time_since_last_txn_sec"] == 0.0


# ------------------------------------------------------------------ concurrency
@pytest.fixture
def service(toy_engine):
    return ScoringService(toy_engine, InMemoryFeatureStore(), InMemoryRepository(), "High", "toy")


def run_threads(fn, n):
    errors = []

    def wrapped(i):
        try:
            fn(i)
        except Exception as exc:                                              # collect, assert afterwards
            errors.append(exc)
    threads = [threading.Thread(target=wrapped, args=(i,)) for i in range(n)]
    [t.start() for t in threads]; [t.join() for t in threads]
    return errors


def test_many_threads_many_customers_no_lost_updates(service):
    per_thread, threads = 30, 12

    def work(i):
        for k in range(per_thread):
            customer = f"C{(i + k) % 4}"                                       # 4 customers shared by 12 threads
            service.process({**_txn(i * 100 + k), "transaction_id": f"T{i}-{k}", "customer_id": customer})

    assert run_threads(work, threads) == []
    assert len(service.repo.rows) == per_thread * threads
    counted = sum(service.store.get_state(f"C{c}", 0).count for c in range(4))
    assert counted == per_thread * threads                                     # every update landed exactly once


def test_concurrent_duplicate_id_exactly_one_wins(service):
    results = []

    def work(i):
        try:
            service.process({**_txn(0), "transaction_id": "SAME", "customer_id": "C1"})
            results.append("ok")
        except DuplicateTransactionError:
            results.append("duplicate")

    assert run_threads(work, 16) == []
    assert results.count("ok") == 1 and results.count("duplicate") == 15
    assert service.store.get_state("C1", 0).count == 1                         # the losers did not touch customer history
