"""In-process latency benchmark of the scoring pipeline (no network, no database).

Run:  python -m src.ops.benchmark --n 1500 --threads 4

WHAT THIS MEASURES: features + ML models + risk engine + in-memory store/repository, i.e. the model-side cost of one
transaction. WHAT IT DOES NOT: HTTP parsing, JSON, PostgreSQL / Redis round trips, network. Real API latency is
higher; measure that with src.ops.load_test against the running service. Numbers depend entirely on THIS machine.
"""
from __future__ import annotations

import argparse
import os
import platform
import threading
import time
from datetime import datetime, timedelta

import joblib
import numpy as np

from src.common.config import load_config
from src.ops.stats import summarize
from src.serving.online_features import InMemoryFeatureStore
from src.serving.repository_memory import InMemoryRepository
from src.serving.service import ScoringService


def make_txn(i: int, customer: int, t: datetime, rng) -> dict:
    return {"transaction_id": f"B{i}", "customer_id": f"CUST{customer:05d}", "timestamp": t,
            "amount_inr": float(round(rng.lognormal(6, 0.7), 2)), "txn_type": "P2P", "payee_id": f"PAYEE{rng.integers(0, 40):03d}",
            "device_id": f"DEV{customer:05d}", "city": "Pune", "merchant_category": "p2p_transfer"}


def run(n: int, threads: int, customers: int = 300, dataset: str = "upi") -> str:
    cfg = load_config()
    engine = joblib.load(cfg["paths"]["models_dir"] / dataset / "risk_engine.joblib")
    svc = ScoringService(engine, InMemoryFeatureStore(), InMemoryRepository(), "High", "bench", cfg["features"]["min_history_txns"],
                         cfg["features"]["max_gap_seconds"], safety_rules=cfg.get("safety_rules"))
    rng = np.random.default_rng(0)
    t0 = datetime(2026, 3, 2, 8, 0)
    txns = [make_txn(i, int(rng.integers(0, customers)), t0 + timedelta(seconds=30 * i), rng) for i in range(n + 100)]
    for tx in txns[:100]:                                              # warm-up: first calls pay one-off import/cache costs
        svc.process(tx)
    work = txns[100:]

    lat: list[float] = []
    start = time.perf_counter()
    for tx in work:
        a = time.perf_counter(); svc.process(tx); lat.append((time.perf_counter() - a) * 1000)
    single_wall = time.perf_counter() - start
    s1 = summarize(lat)

    svc2 = ScoringService(engine, InMemoryFeatureStore(), InMemoryRepository(), "High", "bench", cfg["features"]["min_history_txns"],
                          cfg["features"]["max_gap_seconds"], safety_rules=cfg.get("safety_rules"))
    for tx in txns[:100]:
        svc2.process(tx)
    chunks = [work[i::threads] for i in range(threads)]
    lat_mt: list[float] = []
    lock = threading.Lock()

    def worker(chunk):
        local = []
        for tx in chunk:
            a = time.perf_counter(); svc2.process({**tx, "transaction_id": "M" + tx["transaction_id"]}); local.append((time.perf_counter() - a) * 1000)
        with lock:
            lat_mt.extend(local)
    start = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(c,)) for c in chunks]
    [t.start() for t in ts]; [t.join() for t in ts]
    mt_wall = time.perf_counter() - start
    sm = summarize(lat_mt)

    # Batch scoring: the same engine called with many rows at once (what a Kafka consumer / micro-batcher could do).
    rows = [svc.repo.rows[t["transaction_id"]]["features"] for t in work[:128]]
    import pandas as pd
    Xb, amounts = pd.DataFrame(rows)[engine.feature_names], [t["amount_inr"] for t in work[:128]]
    batch_lines = ["| batch size | ms per call | ms per transaction | transactions/s |", "|---|---|---|---|"]
    for b in (1, 8, 32, 128):
        engine.score(Xb.iloc[:b], amounts[:b])
        reps = 5
        a = time.perf_counter()
        for _ in range(reps):
            engine.score(Xb.iloc[:b], amounts[:b])
        per_call = (time.perf_counter() - a) / reps * 1000
        batch_lines.append(f"| {b} | {per_call:.1f} | {per_call / b:.2f} | {1000 * b / per_call:,.0f} |")

    lines = ["# Phase 11 in-process scoring benchmark", "",
             f"Machine: {platform.platform()}, {os.cpu_count()} logical CPUs, Python {platform.python_version()}. "
             "Numbers describe THIS machine only; no network, database or HTTP included.", "",
             "| mode | transactions | throughput (txn/s) | mean ms | p50 ms | p95 ms | p99 ms | max ms |", "|---|---|---|---|---|---|---|---|",
             f"| 1 thread | {s1['n']} | {s1['n'] / single_wall:,.0f} | {s1['mean_ms']:.2f} | {s1['p50_ms']:.2f} | {s1['p95_ms']:.2f} | {s1['p99_ms']:.2f} | {s1['max_ms']:.1f} |",
             f"| {threads} threads | {sm['n']} | {sm['n'] / mt_wall:,.0f} | {sm['mean_ms']:.2f} | {sm['p50_ms']:.2f} | {sm['p95_ms']:.2f} | {sm['p99_ms']:.2f} | {sm['max_ms']:.1f} |",
             "", "Threads share the Python GIL, so scaling beyond one core needs multiple processes / containers "
             "(and a shared feature store such as Redis, which the compose file already provides).", "",
             "## Model call, one row at a time vs in batches (engine.score only, no features / storage)", "", *batch_lines, "",
             "Cost per call is nearly flat in batch size: most of the time is fixed per-call overhead of the two 200-tree "
             "scikit-learn forests, not computation. Micro-batching or a streaming consumer (Phase 6b) would raise throughput "
             "far more than adding threads. NOT implemented in this project."]
    report = "\n".join(lines)
    out = cfg["paths"]["reports_dir"] / f"phase11_benchmark_{dataset}.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    run(a.n, a.threads)
