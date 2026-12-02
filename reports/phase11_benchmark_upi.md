# Phase 11 in-process scoring benchmark

Machine: Windows-11-10.0.26300-SP0, 8 logical CPUs, Python 3.13.14. Numbers describe THIS machine only; no network, database or HTTP included.

| mode | transactions | throughput (txn/s) | mean ms | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|---|---|---|
| 1 thread | 40 | 19 | 52.75 | 49.89 | 63.38 | 67.72 | 67.7 |
| 2 threads | 40 | 15 | 130.01 | 128.14 | 200.27 | 229.80 | 229.8 |

Threads share the Python GIL, so scaling beyond one core needs multiple processes / containers (and a shared feature store such as Redis, which the compose file already provides).

## Model call, one row at a time vs in batches (engine.score only, no features / storage)

| batch size | ms per call | ms per transaction | transactions/s |
|---|---|---|---|
| 1 | 46.5 | 46.49 | 22 |
| 8 | 45.4 | 5.67 | 176 |
| 32 | 48.3 | 1.51 | 662 |
| 128 | 50.3 | 0.39 | 2,545 |

Cost per call is nearly flat in batch size: most of the time is fixed per-call overhead of the two 200-tree scikit-learn forests, not computation. Micro-batching or a streaming consumer (Phase 6b) would raise throughput far more than adding threads. NOT implemented in this project.