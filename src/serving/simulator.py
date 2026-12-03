"""Replay simulated transactions against a running API, like live traffic.

Run:  python -m src.serving.simulator --n 200 --rate 20
      python -m src.serving.simulator --n 500 --only-fraud-bursts     (include labelled frauds)

The transactions come from OUR OWN simulator data (see Phase 2). They are not real payments.
The API must have been started with FRAUD_WARMUP=1 so customers already have history.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from collections import Counter

from src.common.logger import get_logger
from src.common.http import validate_http_url
from src.serving.replay import load_history_and_stream, to_api_payload

logger = get_logger(__name__)


def post(url: str, payload: dict, api_key: str | None, timeout: float = 10.0) -> tuple[int, dict]:
    try:
        validate_http_url(url)
    except ValueError as exc:
        return 0, {"detail": str(exc)}

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        # URL is restricted to valid HTTP(S) schemes above.
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay simulated transactions against the API.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--n", type=int, default=200, help="How many transactions to send.")
    parser.add_argument("--rate", type=float, default=20.0, help="Transactions per second (0 = as fast as possible).")
    parser.add_argument("--start", type=int, default=0, help="Offset into the replay stream.")
    parser.add_argument("--only-fraud-bursts", action="store_true",
                        help="Start the replay at the first labelled fraud so alerts appear quickly.")
    args = parser.parse_args()

    _, stream = load_history_and_stream()
    start = args.start
    if args.only_fraud_bursts:
        start = max(int(stream.index[stream["is_fraud"] == 1][0]) - 20, 0)
    batch = stream.iloc[start:start + args.n]
    logger.info("Replaying %d simulated transactions to %s", len(batch), args.url)

    results, latencies, codes = Counter(), [], Counter()
    caught = missed = 0
    for row in batch.itertuples(index=False):
        t0 = time.perf_counter()
        code, body = post(f"{args.url}/v1/transactions", to_api_payload(row), args.api_key)
        latencies.append((time.perf_counter() - t0) * 1000)
        codes[code] += 1
        if code == 200:
            results[body["risk_category"]] += 1
            if row.is_fraud == 1:
                caught += body["risk_category"] != "Low"
                missed += body["risk_category"] == "Low"
        else:
            logger.warning("HTTP %s for %s: %s", code, row.transaction_id, body)
        if args.rate > 0:
            time.sleep(max(0.0, 1.0 / args.rate - (time.perf_counter() - t0)))

    latencies.sort()
    p = lambda q: latencies[min(int(q * len(latencies)), len(latencies) - 1)] if latencies else float("nan")
    logger.info("HTTP status counts: %s", dict(codes))
    logger.info("Risk categories returned: %s", dict(results))
    logger.info("Labelled simulated frauds in this replay: flagged %d, missed %d", caught, missed)
    logger.info("Client-side round-trip latency ms: p50=%.1f p95=%.1f max=%.1f", p(0.5), p(0.95), latencies[-1] if latencies else float("nan"))


if __name__ == "__main__":
    main()
