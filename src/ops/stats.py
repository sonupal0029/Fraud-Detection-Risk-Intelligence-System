"""Small, well-tested statistics helpers shared by the benchmark and the load tester."""
from __future__ import annotations

import math


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100). Simple, no interpolation, matches how SLOs are usually read."""
    if not values:
        raise ValueError("no values")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(latencies_ms: list[float]) -> dict:
    return {"n": len(latencies_ms), "mean_ms": sum(latencies_ms) / len(latencies_ms),
            "p50_ms": percentile(latencies_ms, 50), "p95_ms": percentile(latencies_ms, 95),
            "p99_ms": percentile(latencies_ms, 99), "max_ms": max(latencies_ms)}
