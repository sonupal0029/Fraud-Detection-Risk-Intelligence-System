
"""Real-time feature computation and per-customer state.

THE critical rule of this phase: `compute_features` must produce exactly the same numbers as
the offline `build_features` in src/features/engineering.py. If they differ, the model sees
inputs in production that it never saw in training ("training-serving skew"). A parity test
(tests/test_online_features.py) replays real history through both and compares every feature.

State per customer (what a bank would keep in Redis):
    count, total amount, last timestamp, events of the last 24h, and the devices / payees /
    cities seen so far.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Protocol

from src.common.logger import get_logger
from src.features.engineering import FEATURE_COLUMNS, TXN_TYPES

logger = get_logger(__name__)

UNKNOWN = "UNKNOWN"
EPOCH = datetime(1970, 1, 1)
IST_OFFSET = timedelta(hours=5, minutes=30)
DAY = 86_400.0
HOUR = 3_600.0


def to_naive_local(dt: datetime) -> datetime:
    """Our data uses naive India time. Timezone-aware inputs are converted to IST, then made naive."""
    if dt.tzinfo is not None:
        dt = (dt.astimezone(timezone.utc) + IST_OFFSET).replace(tzinfo=None)
    return dt


def epoch_seconds(dt: datetime) -> float:
    return (dt - EPOCH).total_seconds()


@dataclass
class CustomerState:
    count: int = 0
    total: float = 0.0
    last_ts: float | None = None
    recent: list = field(default_factory=list)
    devices: set = field(default_factory=set)
    payees: set = field(default_factory=set)
    cities: set = field(default_factory=set)


class FeatureStore(Protocol):
    def get_state(self, customer_id: str, now_ts: float) -> CustomerState: ...
    def update(self, customer_id: str, txn: dict) -> None: ...
    def is_warmed(self) -> bool: ...
    def mark_warmed(self) -> None: ...


# --------------------------------------------------------------------------- pure feature logic
def compute_features(
    txn: dict,
    state: CustomerState,
    min_history_txns: int = 3,
    max_gap_seconds: float = 604_800,
) -> dict:
    """Build the model's input row from ONE transaction plus the customer's PAST state."""
    ts_dt: datetime = txn["timestamp"]
    t = epoch_seconds(ts_dt)
    amount = float(txn["amount_inr"])
    hour, dow = ts_dt.hour, ts_dt.weekday()

    # Windows are [t - window, t]: an event only sees what happened BEFORE it
    # (or at the same instant), exactly like the offline batch features.
    in_1h = [(ts, a) for ts, a in state.recent if t - HOUR <= ts <= t]
    in_24h = [(ts, a) for ts, a in state.recent if t - DAY <= ts <= t]

    has_history = state.count > 0
    cold = state.count < min_history_txns
    avg_prior = state.total / state.count if has_history else amount

    if state.last_ts is None:
        gap = max_gap_seconds
    elif state.last_ts <= t:
        gap = min(t - state.last_ts, max_gap_seconds)
    else:
        # Late event: measure from the closest earlier event we still remember.
        earlier = [ts for ts, _ in state.recent if ts <= t]
        gap = min(t - max(earlier), max_gap_seconds) if earlier else max_gap_seconds

    def is_new(value: str, seen: set) -> int:
        return int(has_history and value != UNKNOWN and value not in seen)

    feats = {
        "amount_inr": amount,
        "log_amount": math.log1p(amount),
        "hour": hour,
        "day_of_week": dow,
        "is_night": int(hour < 6),
        "is_weekend": int(dow >= 5),
        **{f"txn_type_{k}": int(txn["txn_type"] == k) for k in TXN_TYPES},
        "cust_txn_count_prior": state.count,
        "cust_avg_amount_prior": avg_prior,
        "amount_to_avg_ratio": 1.0 if cold else amount / avg_prior,
        "is_cold_start": int(cold),
        "time_since_last_txn_sec": gap,
        "txn_count_last_1h": len(in_1h),
        "txn_count_last_24h": len(in_24h),
        "amount_sum_last_24h": float(sum(a for _, a in in_24h)),
        "is_new_device": is_new(txn["device_id"], state.devices),
        "is_new_payee": is_new(txn["payee_id"], state.payees),
        "is_new_city": is_new(txn["city"], state.cities),
    }

    return {k: feats[k] for k in FEATURE_COLUMNS}


def apply_event(state: CustomerState, txn: dict) -> None:
    """Fold one processed transaction into the state (in place)."""
    t = epoch_seconds(txn["timestamp"])
    amount = float(txn["amount_inr"])

    state.count += 1
    state.total += amount

    # A late or backdated event must never move last-seen backwards.
    state.last_ts = t if state.last_ts is None else max(state.last_ts, t)

    state.recent.append((t, amount))

    # The 24h window hangs off the NEWEST event, not the incoming event.
    cutoff = state.last_ts - DAY
    state.recent = [(ts, a) for ts, a in state.recent if ts >= cutoff]

    for value, seen in (
        (txn["device_id"], state.devices),
        (txn["payee_id"], state.payees),
        (txn["city"], state.cities),
    ):
        if value != UNKNOWN:
            seen.add(value)


# --------------------------------------------------------------------------- stores
class InMemoryFeatureStore:
    """Process-local state. Perfect for development and tests; lost on restart; one process only."""

    def __init__(self) -> None:
        self._data: dict[str, CustomerState] = {}

    def get_state(self, customer_id: str, now_ts: float) -> CustomerState:
        return self._data.get(customer_id, CustomerState())

    def update(self, customer_id: str, txn: dict) -> None:
        apply_event(self._data.setdefault(customer_id, CustomerState()), txn)

    def __len__(self) -> int:
        return len(self._data)

    _warmed = False

    def is_warmed(self) -> bool:
        return self._warmed

    def mark_warmed(self) -> None:
        self._warmed = True


class RedisFeatureStore:
    """Shared, persistent state in Redis, so many API workers see the same customer history.

    Keys per customer: stats (hash), recent (sorted set), devices/payees/cities (sets).
    """

    TTL_SECONDS = 90 * 86_400
    WARM_KEY = "fraud:warmup:done"

    def __init__(self, url: str) -> None:
        import redis  # imported lazily so the project runs without Redis installed

        self.r = redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=2,
            socket_connect_timeout=2,
        )

    def ping(self) -> bool:
        return bool(self.r.ping())

    def is_warmed(self) -> bool:
        """History is persisted in Redis, so loading it twice would double-count every customer."""
        return bool(self.r.exists(self.WARM_KEY))

    def mark_warmed(self) -> None:
        self.r.set(self.WARM_KEY, "1")

    @staticmethod
    def _k(customer_id: str, part: str) -> str:
        return f"fraud:cust:{customer_id}:{part}"

    def get_state(self, customer_id: str, now_ts: float) -> CustomerState:
        k = self._k
        pipe = self.r.pipeline()

        pipe.hgetall(k(customer_id, "stats"))
        pipe.zrangebyscore(
            k(customer_id, "recent"),
            now_ts - DAY,
            "+inf",
            withscores=True,
        )
        pipe.smembers(k(customer_id, "devices"))
        pipe.smembers(k(customer_id, "payees"))
        pipe.smembers(k(customer_id, "cities"))

        stats, recent, devices, payees, cities = pipe.execute()

        state = CustomerState(
            devices=set(devices),
            payees=set(payees),
            cities=set(cities),
        )

        if stats:
            state.count = int(stats["count"])
            state.total = float(stats["total"])
            state.last_ts = float(stats["last_ts"])

        for member, score in recent:
            # Member format: "<transaction_id>|<amount>"
            state.recent.append(
                (float(score), float(member.rsplit("|", 1)[1]))
            )

        return state

    def update(self, customer_id: str, txn: dict) -> None:
        """Atomically update customer state, preserving newest timestamp across workers."""
        from redis.exceptions import WatchError

        k = self._k
        t = epoch_seconds(txn["timestamp"])
        amount = float(txn["amount_inr"])

        stats_key = k(customer_id, "stats")
        recent_key = k(customer_id, "recent")

        last_error = None

        # Retry if another worker changes this customer's stats during our update.
        for _ in range(10):
            with self.r.pipeline() as pipe:
                try:
                    pipe.watch(stats_key)

                    existing_last_ts = pipe.hget(stats_key, "last_ts")

                    if existing_last_ts is None:
                        newest_ts = t
                    else:
                        newest_ts = max(float(existing_last_ts), t)

                    cutoff = newest_ts - DAY

                    pipe.multi()

                    pipe.hincrby(stats_key, "count", 1)
                    pipe.hincrbyfloat(stats_key, "total", amount)
                    pipe.hset(stats_key, "last_ts", newest_ts)

                    pipe.zadd(
                        recent_key,
                        {f"{txn['transaction_id']}|{amount}": t},
                    )

                    # Exclusive maximum removes timestamps strictly less than cutoff.
                    # This retains events exactly at the 24-hour boundary,
                    # matching apply_event().
                    pipe.zremrangebyscore(
                        recent_key,
                        "-inf",
                        f"({cutoff}",
                    )

                    for part, value in (
                        ("devices", txn["device_id"]),
                        ("payees", txn["payee_id"]),
                        ("cities", txn["city"]),
                    ):
                        if value != UNKNOWN:
                            pipe.sadd(k(customer_id, part), value)

                    for part in ("stats", "recent", "devices", "payees", "cities"):
                        pipe.expire(k(customer_id, part), self.TTL_SECONDS)

                    pipe.execute()
                    return

                except WatchError as exc:
                    last_error = exc
                    continue

        raise RuntimeError(
            "Redis customer-state update failed after 10 concurrent retries"
        ) from last_error
