
"""Integration regression tests for Redis-backed customer feature state.

Run these tests by setting FRAUD_TEST_REDIS_URL to a disposable Redis database.
Example: redis://localhost:6379/0
"""
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from uuid import uuid4

import pytest

from src.serving.online_features import (
    InMemoryFeatureStore,
    RedisFeatureStore,
    epoch_seconds,
)


REDIS_URL = os.getenv("FRAUD_TEST_REDIS_URL")

pytestmark = pytest.mark.skipif(
    not REDIS_URL,
    reason="Set FRAUD_TEST_REDIS_URL to run Redis integration tests",
)


def _transaction(transaction_id, timestamp):
    return {
        "transaction_id": transaction_id,
        "timestamp": timestamp,
        "amount_inr": 100.0,
        "device_id": "DEVICE_1",
        "payee_id": "PAYEE_1",
        "city": "Hyderabad",
    }


def _redis_store():
    return RedisFeatureStore(REDIS_URL)


def _customer_keys(store, customer_id):
    return [
        store._k(customer_id, part)
        for part in ("stats", "recent", "devices", "payees", "cities")
    ]


def test_redis_matches_memory_for_backdated_transactions():
    """A late event must not move last_ts backwards or extend the recent window."""
    store = _redis_store()
    memory = InMemoryFeatureStore()
    customer_id = f"REDIS_LATE_TEST_{uuid4().hex}"
    keys = _customer_keys(store, customer_id)

    try:
        store.r.delete(*keys)

        base = datetime(2026, 12, 2, 10, 0)
        events = [
            _transaction("T0", base),
            _transaction("T1", base + timedelta(minutes=10)),
            _transaction("T2", base + timedelta(minutes=20)),
            _transaction("LATE", base - timedelta(minutes=1500)),
        ]

        for event in events:
            store.update(customer_id, event)
            memory.update(customer_id, event)

        now_ts = epoch_seconds(base + timedelta(minutes=21))
        redis_state = store.get_state(customer_id, now_ts)
        memory_state = memory.get_state(customer_id, now_ts)

        assert redis_state.count == memory_state.count == 4
        assert redis_state.total == memory_state.total == 400.0
        assert redis_state.last_ts == memory_state.last_ts
        assert sorted(redis_state.recent) == sorted(memory_state.recent)
        assert redis_state.devices == memory_state.devices
        assert redis_state.payees == memory_state.payees
        assert redis_state.cities == memory_state.cities

    finally:
        store.r.delete(*keys)
        store.r.close()


def test_redis_preserves_concurrent_customer_updates():
    """Concurrent workers must not lose counts, amounts, or recent events."""
    store = _redis_store()
    customer_id = f"REDIS_CONCURRENT_TEST_{uuid4().hex}"
    keys = _customer_keys(store, customer_id)

    try:
        store.r.delete(*keys)

        base = datetime(2026, 12, 2, 10, 0)
        events = [
            _transaction(
                f"CONCURRENT_{i}",
                base + timedelta(minutes=i),
            )
            for i in range(40)
        ]

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(
                executor.map(
                    lambda event: store.update(customer_id, event),
                    events,
                )
            )

        now_ts = epoch_seconds(base + timedelta(minutes=40))
        state = store.get_state(customer_id, now_ts)

        assert state.count == 40
        assert abs(state.total - 4000.0) < 1e-8
        assert state.last_ts == epoch_seconds(base + timedelta(minutes=39))
        assert len(state.recent) == 40

    finally:
        store.r.delete(*keys)
        store.r.close()
