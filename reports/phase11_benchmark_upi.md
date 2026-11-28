# Phase 11 in-process scoring benchmark

Machine: Windows-11-10.0.26300-SP0, 8 logical CPUs, Python 3.13.14. Numbers describe THIS machine only; no network, database or HTTP included.

| mode | transactions | throughput (txn/s) | mean ms | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|---|---|---|
| 1 thread | 40 | 19 | 54.04 | 50.90 | 63.46 | 69.29 | 69.3 |
| 2 threads | 40 | 16 | 122.33 | 119.41 | 166.36 | 176.95 | 177.0 |

Threads share the Python GIL, so scaling beyond one core needs multiple processes / containers (and a shared feature store such as Redis, which the compose file already provides).

## Model call, one row at a time vs in batches (engine.score only, no features / storage)

| batch size | ms per call | ms per transaction | transactions/s |
|---|---|---|---|
| 1 | 44.3 | 44.35 | 23 |
| 8 | 44.9 | 5.61 | 178 |
| 32 | 43.9 | 1.37 | 729 |
| 128 | 43.7 | 0.34 | 2,931 |

Cost per call is nearly flat in batch size: most of the time is fixed per-call overhead of the two 200-tree scikit-learn forests, not computation. Micro-batching or a streaming consumer (Phase 6b) would raise throughput far more than adding threads. NOT implemented in this project.