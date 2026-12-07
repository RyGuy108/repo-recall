# RepoRecall

RepoRecall searches historical GitHub issues and fixes using a new bug report or stack trace. It ranks likely matches and returns the source records for inspection.

## How it works

Python prepares the corpus, evaluation splits, and reference embeddings offline. The C++20 engine ranks sparse matches with BM25 and dense matches with MiniLM embeddings, then combines both lists with weighted reciprocal rank fusion. The dense path supports exact cosine search and optional HNSW for approximate search. The service can reload versioned index snapshots while requests finish on the previous snapshot.

The CLI and HTTP service share the search engine. Native MiniLM inference uses ONNX Runtime, and a separate optional build adds gRPC. See the [service notes](docs/SERVICE.md) for queue limits and deployment boundaries.

## Run locally

Use a C++20 compiler, Python 3, and Make. The default check builds the engine and generates a deterministic sample with local vectors.

```bash
make check
./build/reporecall search \
  --documents data/sample/processed/documents.tsv \
  --document-vectors data/sample/processed/document_vectors.tsv \
  --query "duplicate payment after retry" \
  --mode hybrid --top-k 3
```

The deterministic sample ranks `pr:payments:205` ("Make payment retries idempotent") first for that bug report. Inspect the matching issue and fix in `data/sample/raw/issues.jsonl` and `data/sample/raw/fixes.jsonl`; the `demo/*` repositories and URLs are fictional fixtures. The sample uses hashing vectors, so its ranking and timing are a smoke test, not pretrained MiniLM evidence.

Use `make pretrained-check` for native-model parity and `make hnsw-check` to compare approximate retrieval with exact search. The [release benchmark](benchmarks/RELEASE_RESULTS.md) used 48 issue/fix pairs from six repositories. Hybrid search found the labeled fix in the top three for all 18 held-out queries. Dense search matched that result on the same small sample. See the [benchmark guide](benchmarks/README.md) to reproduce the evaluation and service timings.
