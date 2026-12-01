# Phase 11 in-process scoring benchmark

Machine: Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.41, 8 logical CPUs, Python 3.13.18. Numbers describe THIS machine only; no network, database or HTTP included.

| mode | transactions | throughput (txn/s) | mean ms | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|---|---|---|
| 1 thread | 1500 | 15 | 64.84 | 60.38 | 88.38 | 114.33 | 133.2 |
| 4 threads | 1500 | 7 | 580.16 | 577.65 | 789.32 | 943.40 | 1322.3 |

Threads share the Python GIL, so scaling beyond one core needs multiple processes / containers (and a shared feature store such as Redis, which the compose file already provides).

## Model call, one row at a time vs in batches (engine.score only, no features / storage)

| batch size | ms per call | ms per transaction | transactions/s |
|---|---|---|---|
| 1 | 63.0 | 62.99 | 16 |
| 8 | 61.0 | 7.63 | 131 |
| 32 | 60.3 | 1.89 | 530 |
| 128 | 70.7 | 0.55 | 1,811 |

Cost per call is nearly flat in batch size: most of the time is fixed per-call overhead of the two 200-tree scikit-learn forests, not computation. Micro-batching or a streaming consumer (Phase 6b) would raise throughput far more than adding threads. NOT implemented in this project.