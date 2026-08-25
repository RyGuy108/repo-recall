# Development phases

## Phase 1: reproducible corpus — implemented

- Normalize issues and fixing pull requests or commits from JSONL exports.
- Reject duplicate identifiers and invalid issue-to-fix links.
- Remove direct issue numbers, URLs, and fixing identifiers from query text.
- Use chronological train/validation/test splits within a repository.
- Mark selected repositories as a separate `repo_holdout` split.
- Persist a manifest containing source hashes and corpus counts.
- Report linked and distractor document counts and reject unsupported interchange versions.
- Support deterministic test embeddings and optional Sentence Transformers embeddings.

## Phase 2: native lexical retrieval — implemented

- C++20 corpus loader with strict schema validation.
- ASCII-aware tokenizer suitable for issue text and file names.
- Custom BM25 inverted index.
- Deterministic top-K ranking and CLI search.
- Recall@K and mean reciprocal rank evaluation.

## Phase 3: native exact dense retrieval — implemented

- Contiguous, normalized float-vector storage.
- Exact cosine similarity and bounded top-K results.
- Reciprocal-rank fusion of BM25 and dense results.
- End-to-end latency percentiles and query throughput.
- Synthetic correctness tests for dense and hybrid ranking.
- One-command BM25/dense/hybrid comparisons with per-query miss diagnostics.
- Deterministic configurable scale workloads clearly separated from quality benchmarks.

## Phase 4: systems storage and concurrency — implemented

- Explicit, versioned little-endian binary formats for BM25 and dense indexes.
- A 64-byte-aligned matrix in a read-only memory map for exact search without a vector copy.
- Parallel BM25 tokenization with deterministic single-threaded index assembly.
- Immutable index snapshots and atomic generation-checked hot reloads for concurrent readers.
- Address, undefined-behavior, and thread sanitizer build targets.
- Corruption, corpus-order, persisted-index equivalence, and concurrent reload tests.

## Phase 5: approximate retrieval and profiling — release implemented

- Optional hnswlib v0.9.0 backend with exact search retained as the default.
- One-command HNSW comparison reporting exact top-K overlap, labeled retrieval quality,
  construction time, latency percentiles, and throughput.
- Tunable graph degree, construction effort, and query effort for repeatable sweeps.
- Native correctness coverage for the optional backend.

Post-release optimization work:

- Profile scoring, top-K selection, and posting traversal before changing algorithms.
- Add optional SIMD kernels with the existing portable implementation as the fallback.

## Phase 6: native serving foundation — implemented

- Native text-to-vector query encoder with exact Python/C++ feature-hashing parity.
- Concurrent HTTP search service supporting BM25, exact dense, HNSW, and hybrid retrieval.
- Bounded connection queue and fixed worker pool with overload rejection.
- Immutable snapshot reads and atomic generation-based reloads without stopping queries.
- Plain-text request bodies and JSON responses with no runtime scripting dependency.

## Phase 7: operations and load testing — release implemented

- Loopback-only default binding and explicit safeguards for remote exposure.
- Health, Prometheus metrics, request-size limits, socket timeouts, and graceful signal shutdown.
- Dedicated socket integration tests in both Make and CMake/CTest workflows.
- Standard-library concurrent load generator with latency percentiles, throughput, and status counts.
- Multi-stage production container running as a non-root user.

Post-release production work:

- Add authentication and transport security before exposing search or reload outside a trusted
  network boundary.
- Add structured request logging and deployment-specific readiness criteria.

## Phase 8: learned native inference and RPC — release implemented

- Supervised metric-learning projection trained only on explicitly selected corpus splits.
- Actual ONNX export with a versioned manifest defining preprocessing, tensor names, dimensions,
  normalization, model digest, and a fixed parity vector.
- Pinned pretrained MiniLM ONNX model with native UTF-8/WordPiece tokenization, int64 attention
  masks, masked mean pooling, L2 normalization, real batching, and model/vocabulary digests.
- Corpus-wide parity verification against the official tokenizer and Python ONNX Runtime.
- Optional ONNX Runtime C++ encoder with true batch inference and automated Python/C++ numerical
  parity coverage.
- Transport-neutral native search service shared by the CLI, HTTP adapter, and gRPC adapter.
- Versioned Protocol Buffer contract with native gRPC Search, Health, and Reload methods and a
  native command-line client.
- Pinned, project-local optional dependencies that do not affect the default build.

Post-release model and production work:

- Train and evaluate on a substantially larger corpus than the 48-pair v1 release benchmark.
- Compare the general MiniLM baseline with a code-specialized encoder after the corpus is large
  enough to make the added model size and tokenizer complexity measurable.
- Measure whether online dynamic batching improves throughput enough to justify its queueing delay;
  offline native vector generation is already batched.
- Add authenticated TLS credentials and deployment-level authorization before remote gRPC use.
- Add structured tracing and benchmark the combined learned-inference/RPC path under load.

## Phase 9: production evaluation and observability — resume release implemented

Implemented foundation:

- Every native evaluation report includes search user/system CPU time and process peak resident
  bytes alongside p50/p95/p99 latency and throughput.
- Existing persisted-index commands report sparse/dense file sizes and build durations.
- Benchmark policy separates semantic-quality claims, synthetic systems measurements, in-process
  timings, and end-to-end service timings.
- A versioned benchmark-matrix tool records binary and input digests, sizes, dimensions, platform,
  compiler, workload settings, and BM25/dense/hybrid reports in one reproducible JSON artifact.
- A versioned public C++ corpus policy, high-confidence GitHub provenance manifests, thin-report
  filtering, digest-preserving acquisition merging, and leakage-safe split grouping are
  implemented; the expanded 18-query live pilot spans six repositories with a repository holdout.
- Weighted-RRF parameters are exposed by the native evaluator and selected by a validation-only
  tuning tool before frozen test and repository-holdout evaluation.
- Native transformer throughput and batch-latency benchmarking is implemented separately from
  precomputed-vector search timing.
- Learned-model manifests verify the ONNX file's SHA-256 digest before native inference.
- The frozen v1.0.0 benchmark contains 48 real issue/fix pairs across six C++ repositories, with 10
  chronological test and 8 repository-holdout queries.
- Release gates require clean leakage and parity audits, validation-only tuning, held-out quality,
  exact/HNSW overlap, a fixed concurrent service matrix, and explicit uncertainty/limitations.
- A machine-readable release artifact, human results page, CI workflow, and `make resume-release`
  workflow turn the benchmark into reproducible portfolio evidence.

Post-release work:

- Add OpenTelemetry-compatible request traces spanning encoding, sparse search, dense search, and
  fusion without putting a telemetry dependency in the core library.
- Add authenticated TLS deployment examples and fault-injection tests for reload and overload.
