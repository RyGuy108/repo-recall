# Changelog

## 1.0.0 — 2026-08-25

- Shipped the C++20 BM25, exact dense, weighted-RRF hybrid, and optional HNSW retrieval paths.
- Added versioned persisted indexes, memory-mapped dense search, immutable snapshots, and atomic reloads.
- Added bounded-worker HTTP and gRPC services with health, Prometheus metrics, overload rejection,
  request limits, and graceful shutdown.
- Added pinned native MiniLM inference through ONNX Runtime, batched WordPiece tokenization, masked
  mean pooling, and corpus-wide Python/C++ parity checks.
- Froze a 48-pair public C++ issue/fix benchmark with chronological and repository-held-out splits,
  validation-only fusion selection, ANN comparison, confidence intervals, and a concurrent service
  load matrix.
- Added cross-platform CI, sanitizer coverage, release gates, machine-readable evidence, and a
  one-command local release workflow.
