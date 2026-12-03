"""Tiny HTTP load tester (standard library only). Point it at the running API.

Run:  python -m src.ops.load_test --url http://localhost:8000 --api-key <key> --requests 500 --concurrency 8
Each request posts a UNIQUE valid transaction to /v1/transactions, so idempotency (409) is not what you measure.
It reports status-code counts and latency percentiles. Rate limiting (429) is expected if you push hard: that is the
limiter working, so the report keeps it separate from real errors (5xx / connection failures).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone

from src.ops.stats import summarize
from src.common.http import validate_http_url


def build_payload(i: int, run_id: str) -> dict:
    ts = (datetime.now(timezone.utc) - timedelta(seconds=i % 3000)).replace(tzinfo=None).isoformat(timespec="seconds")
    return {"transaction_id": f"LT-{run_id}-{i}", "customer_id": f"LTCUST{i % 200:04d}", "payee_id": f"LTPAYEE{i % 37:03d}",
            "amount_inr": 100 + (i * 37) % 4000, "txn_type": "P2P", "timestamp": ts, "device_id": f"LTDEV{i % 200:04d}", "city": "Pune"}


def post(url: str, payload: dict, api_key: str | None, timeout: float) -> tuple[int, float]:
    start = time.perf_counter()
    try:
        validate_http_url(url)
    except ValueError:
        return 0, (time.perf_counter() - start) * 1000

    headers = {"Content-Type": "application/json", **({"X-API-Key": api_key} if api_key else {})}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        # URL is restricted to valid HTTP(S) schemes above.
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        exc.read()
        status = exc.code
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        status = 0                                                      # 0 = no HTTP response at all
    return status, (time.perf_counter() - start) * 1000


def run(url: str, api_key: str | None, total: int, concurrency: int, timeout: float = 10.0) -> dict:
    run_id, endpoint = uuid.uuid4().hex[:8], url.rstrip("/") + "/v1/transactions"
    counter, latencies, lock = Counter(), [], threading.Lock()
    next_i = iter(range(total))

    def worker():
        while True:
            with lock:
                i = next(next_i, None)
            if i is None:
                return
            status, ms = post(endpoint, build_payload(i, run_id), api_key, timeout)
            with lock:
                counter[status] += 1
                if status == 200:
                    latencies.append(ms)

    start = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    [t.start() for t in threads]; [t.join() for t in threads]
    wall = time.perf_counter() - start
    result = {"total": total, "concurrency": concurrency, "seconds": wall, "rps_attempted": total / wall,
              "status_counts": dict(sorted(counter.items())), "ok": counter[200],
              "rate_limited": counter[429], "client_errors": sum(v for k, v in counter.items() if 400 <= k < 500 and k != 429),
              "server_errors": sum(v for k, v in counter.items() if k >= 500), "no_response": counter[0]}
    if latencies:
        result["latency_ok_only"] = summarize(latencies)
    return result


def format_report(r: dict) -> str:
    lines = [f"{r['total']} requests, concurrency {r['concurrency']}, {r['seconds']:.1f}s ({r['rps_attempted']:.0f} req/s attempted)",
             f"status counts: {r['status_counts']}",
             f"ok={r['ok']} rate_limited(429)={r['rate_limited']} client_errors={r['client_errors']} "
             f"server_errors={r['server_errors']} no_response={r['no_response']}"]
    if "latency_ok_only" in r:
        l = r["latency_ok_only"]
        lines.append(f"latency of successful requests: p50 {l['p50_ms']:.1f} ms, p95 {l['p95_ms']:.1f} ms, p99 {l['p99_ms']:.1f} ms, max {l['max_ms']:.0f} ms")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    print(format_report(run(a.url, a.api_key, a.requests, a.concurrency)))
