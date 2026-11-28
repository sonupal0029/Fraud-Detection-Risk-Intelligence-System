"""Token-bucket rate limiter (per key), memory-bounded.

Each key owns a bucket holding up to `burst` tokens that refills at `per_minute / 60` tokens per second.
A request costs one token (or more for expensive operations). Empty bucket -> reject with a Retry-After hint.

LIMITS TO STATE IN AN INTERVIEW
  * This limiter lives in ONE process. With N uvicorn workers or N containers the effective limit is N times
    larger. A shared limiter needs Redis (or the gateway / load balancer does it).
  * The number of tracked keys is capped so spoofed source addresses cannot exhaust memory.
"""
from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from typing import Callable


class TokenBucketLimiter:
    def __init__(self, per_minute: float, burst: float | None = None, max_keys: int = 10_000,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if per_minute <= 0:
            raise ValueError("per_minute must be positive")
        self.rate = per_minute / 60.0
        self.burst = float(burst if burst is not None else max(1.0, per_minute / 6))     # default: 10 seconds' worth
        self.max_keys, self.clock = max_keys, clock
        self._buckets: OrderedDict[str, list[float]] = OrderedDict()                     # key -> [tokens, last_time]
        self._lock = threading.Lock()

    def allow(self, key: str, cost: float = 1.0, spend: bool = True) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds). spend=False only looks (used to check before counting a failure)."""
        now = self.clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = [self.burst, now]
                self._buckets[key] = bucket
                while len(self._buckets) > self.max_keys:
                    self._buckets.popitem(last=False)                                    # evict least recently used
            else:
                self._buckets.move_to_end(key)
                bucket[0] = min(self.burst, bucket[0] + (now - bucket[1]) * self.rate)
                bucket[1] = now
            if cost > self.burst:
                return False, math.inf
            if bucket[0] >= cost:
                if spend:
                    bucket[0] -= cost
                return True, 0.0
            return False, (cost - bucket[0]) / self.rate

    def tracked_keys(self) -> int:
        return len(self._buckets)
