# Phase 11 in-process scoring benchmark

Machine: Windows-11-10.0.26300-SP0, 8 logical CPUs, Python 3.13.14. Numbers describe THIS machine only; no network, database or HTTP included.

| mode | transactions | throughput (txn/s) | mean ms | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|---|---|---|
| 1 thread | 40 | 19 | 53.76 | 51.97 | 64.20 | 67.03 | 67.0 |
| 2 threads | 40 | 15 | 132.17 | 131.82 | 181.69 | 209.27 | 209.3 |

Threads share the Python GIL, so scaling beyond one core needs multiple processes / containers (and a shared feature store such as Redis, which the compose file already provides).

## Model call, one row at a time vs in batches (engine.score only, no features / storage)

| batch size | ms per call | ms per transaction | transactions/s |
|---|---|---|---|
| 1 | 49.3 | 49.27 | 20 |
| 8 | 57.4 | 7.17 | 139 |
| 32 | 55.4 | 1.73 | 577 |
| 128 | 50.6 | 0.40 | 2,528 |

Cost per call is nearly flat in batch size: most of the time is fixed per-call overhead of the two 200-tree scikit-learn forests, not computation. Micro-batching or a streaming consumer (Phase 6b) would raise throughput far more than adding threads. NOT implemented in this project.