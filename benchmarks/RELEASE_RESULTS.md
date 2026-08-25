# RepoRecall v1.0.0 release evidence

RepoRecall is a C++20 hybrid retrieval engine for matching software incidents to historical fixes. This release closes the portfolio engineering loop: a frozen public corpus, native pretrained inference, leakage-aware held-out evaluation, persisted indexes, ANN comparison, and an end-to-end concurrent service benchmark.

## Evaluation scope

The benchmark contains **48 real issue/fix pairs across 6 C++ repositories**: 25 train, 5 validation, 10 chronological test, and 8 queries from a completely held-out repository. Fusion settings were selected on validation before test and repository-holdout evaluation.

This is a portfolio benchmark, not evidence of production-wide model quality. With only 10 test and 8 repository-holdout queries, the uncertainty intervals remain wide even when every query is retrieved correctly.

## Retrieval quality and in-process search

| Split | Mode | Queries | Recall@3 | MRR | p50 | p95 | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| test | bm25 | 10 | 1.000 | 1.000 | 27.5 µs | 95.0 µs | 29009 q/s |
| test | dense | 10 | 1.000 | 1.000 | 18.0 µs | 18.2 µs | 54296 q/s |
| test | hybrid | 10 | 1.000 | 1.000 | 51.7 µs | 121.0 µs | 16859 q/s |
| repo_holdout | bm25 | 8 | 1.000 | 0.938 | 38.1 µs | 184.9 µs | 16482 q/s |
| repo_holdout | dense | 8 | 1.000 | 1.000 | 18.0 µs | 18.2 µs | 54798 q/s |
| repo_holdout | hybrid | 8 | 1.000 | 1.000 | 61.1 µs | 204.6 µs | 12016 q/s |

For hybrid Recall@3, the 95% Wilson interval is [0.722, 1.000] on test and [0.676, 1.000] on repository holdout.

Dense and hybrid both achieved perfect held-out scores, so this benchmark does not support a claim that fusion improves over the pretrained dense model. It does show that the native BM25, dense, and weighted-RRF paths all preserve the expected fixes across the release splits.

## Native model, ANN, and service evidence

- Native MiniLM vectors matched the official tokenizer plus Python ONNX Runtime with maximum absolute error **8.94e-08** across 48 documents and 48 queries.
- Validation-selected HNSW (`M=16`, `efConstruction=100`, `efSearch=10`) retained exact top-3 overlap of **1.000** on test and **1.000** on repository holdout. At only 48 documents, ANN is a correctness demonstration rather than a speed claim.
- With four service workers and four concurrent clients, native MiniLM + hybrid retrieval served **39.5 requests/s** at **101.0 ms p50** and **101.9 ms p95**, with zero failed or rejected requests in the fixed matrix.
- Maximum observed service RSS was **216.7 MiB**, including the 90 MB ONNX graph and runtime state.

## Resume bullets

- Built RepoRecall, a C++20 hybrid incident-to-fix retrieval engine with custom BM25, exact cosine search, weighted reciprocal-rank fusion, memory-mapped versioned indexes, HNSW, and atomic hot reloads.
- Implemented native 384-D MiniLM inference with ONNX Runtime and WordPiece tokenization, matching the official Python pipeline within 8.94e-08 max error across 96 release items.
- Created a provenance-preserving 48-pair benchmark across six C++ repositories; achieved 1.00 Recall@3/MRR on 10 chronological-test and 8 repository-holdout queries with validation-frozen hybrid settings.
- Shipped bounded-worker HTTP and gRPC serving with health/Prometheus metrics and overload controls; measured 39.5 req/s at 101.0 ms p50 using four local workers.

## Reproduce

```bash
make resume-release
```

The command reruns parity, validation-only fusion selection, held-out retrieval, HNSW, encoder, and localhost load checks against the locally acquired release corpus. Machine-specific latency figures should be regenerated rather than copied across hardware.
