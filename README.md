# RepoRecall

RepoRecall is a C++20 hybrid retrieval engine that matches a software incident, bug report, or
stack trace to the historical fix most likely to help. C++ owns the online path—tokenization,
MiniLM inference, indexing, ranking, and serving—while Python is limited to offline corpus
acquisition, model export, and evaluation.

**Status:** v1.0.0 resume-ready release

## What it demonstrates

- Custom BM25, exact cosine search, and weighted reciprocal-rank fusion
- Native 384-D MiniLM inference through ONNX Runtime with WordPiece tokenization and pooling
- Versioned sparse and dense indexes, memory-mapped vectors, immutable snapshots, and atomic reloads
- Optional HNSW approximate search measured against exact-search ground truth
- Bounded-worker HTTP and gRPC services with health checks, Prometheus metrics, and overload control
- Leakage-aware chronological and repository-held-out evaluation with validation-only tuning

## Quick start

Requirements: a C++20 compiler, Python 3, Make, and optionally CMake 3.20+.

```bash
make check
```

This builds the native engine, creates the deterministic offline sample, runs the C++ and Python
tests, and executes a hybrid retrieval evaluation.

```bash
./build/reporecall search \
  --documents data/sample/processed/documents.tsv \
  --document-vectors data/sample/processed/document_vectors.tsv \
  --query "duplicate request after a connection retry" \
  --mode hybrid --top-k 3
```

Equivalent CMake workflow:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

On macOS, CMake can also be invoked directly from
`/Applications/CMake.app/Contents/bin/cmake`; adding it to `PATH` is optional.

## Native service

```bash
./build/reporecall serve \
  --documents data/sample/processed/documents.tsv \
  --document-vectors data/sample/processed/document_vectors.tsv \
  --host 127.0.0.1 --port 8080 \
  --workers 4 --queue-capacity 128 \
  --mode hybrid --top-k 3
```

```bash
curl --request POST \
  --data-binary "duplicate request after a connection retry" \
  "http://127.0.0.1:8080/search?mode=hybrid&top_k=3"

curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/metrics
```

The default binding is loopback-only. The included transports do not provide authentication or
TLS; review [the service boundary](docs/SERVICE.md) before exposing them remotely.

## Optional production paths

Dependencies are downloaded into ignored project-local directories; they do not need to be added
to the shell's `PATH`.

```bash
make hnsw-check        # approximate-search integration
make pretrained-check  # pinned MiniLM + native parity
make grpc-check        # native gRPC transport
make full-check        # ONNX and gRPC in one build
```

After acquiring the frozen public corpus and model artifacts, reproduce every release gate and
regenerate machine-specific timings with:

```bash
make resume-release
```

That pipeline rebuilds the corpus, embeddings, parity evidence, persisted indexes, validation
tuning, held-out retrieval matrix, HNSW comparison, encoder benchmarks, service load matrix, and
final report. See [benchmarks/README.md](benchmarks/README.md) for acquisition and evaluation details.

## Architecture

```text
GitHub issues + fixes
        |
        v
Python acquisition, normalization, splits, and reference embeddings
        |
        v
C++20 engine: BM25 + MiniLM/cosine + weighted RRF + optional HNSW
        |
        +--> versioned persisted indexes and memory-mapped vectors
        +--> CLI evaluation
        +--> bounded HTTP and gRPC services
```

## Repository layout

```text
include/reporecall/  Public C++ interfaces
src/                 Native engine, CLI, HTTP, and gRPC implementation
tools/python/        Offline acquisition, evaluation, and release tooling
tests/               C++ and Python test suites
benchmarks/          Corpus policy, workloads, and v1.0.0 evidence
data/sample/         Deterministic offline example
docs/                Index, model, service, gRPC, and phase contracts
```
