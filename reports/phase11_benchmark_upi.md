# Phase 11 in-process scoring benchmark

Machine: Windows-11-10.0.26300-SP0, 8 logical CPUs, Python 3.13.14. Numbers describe THIS machine only; no network, database or HTTP included.

| mode | transactions | throughput (txn/s) | mean ms | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|---|---|---|
| 1 thread | 40 | 19 | 52.35 | 50.61 | 63.30 | 68.67 | 68.7 |
| 2 threads | 40 | 16 | 124.89 | 117.22 | 158.12 | 214.24 | 214.2 |

Threads share the Python GIL, so scaling beyond one core needs multiple processes / containers (and a shared feature store such as Redis, which the compose file already provides).

## Model call, one row at a time vs in batches (engine.score only, no features / storage)

| batch size | ms per call | ms per transaction | transactions/s |
|---|---|---|---|
| 1 | 50.9 | 50.95 | 20 |
| 8 | 45.6 | 5.70 | 175 |
| 32 | 60.1 | 1.88 | 532 |
| 128 | 58.0 | 0.45 | 2,208 |

Cost per call is nearly flat in batch size: most of the time is fixed per-call overhead of the two 200-tree scikit-learn forests, not computation. Micro-batching or a streaming consumer (Phase 6b) would raise throughput far more than adding threads. NOT implemented in this project.