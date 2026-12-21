# RepoRecall

RepoRecall searches historical GitHub issues and fixes using a new bug report or stack trace. It ranks likely matches and returns the source records for inspection.

## See it run

These are real runs of the default dependency-free build (`make check`) on Linux against the bundled sample. The sample has 12 fictional issue/fix pairs and 64-dimension hashing vectors, so the scores are a smoke test, not MiniLM results. The ONNX and gRPC builds are not shown here.

![Python corpus prep followed by hybrid and BM25 searches for "duplicate payment after retry"](docs/images/sample-search.png)

1. **Python prep:** `tools/python/build_corpus.py` links issues to fixes, assigns train, validation, test and held-out repository splits, and writes the hashing vectors.
2. **Hybrid search:** weighted reciprocal rank fusion of BM25 and dense results ranks the payment idempotency fix first.
3. **BM25 alone:** the sparse ranking agrees on the top result but fills rank 2 with a different retry-related fix.

![BM25, dense and hybrid retrieval quality and latency on all queries and on the held-out repository](docs/images/mode-comparison.png)

1. **All queries:** on the 12 sample queries, hybrid finds the labeled fix in the top 3 for 0.917 of them.
2. **Dense on held-out repository:** the hashing vectors alone reach recall 0.75 and MRR 0.458 on the 4 held-out queries.
3. **Hybrid on held-out repository:** fusing with BM25 recovers recall 1.0 on the same 4 queries.

![HTTP service answering health, search, reload and metrics requests](docs/images/http-service.png)

1. **Startup:** the service binds to 127.0.0.1 with a fixed worker pool and a bounded queue.
2. **Search:** `POST /search` takes the bug report as the request body and returns ranked fixes from snapshot generation 1.
3. **Reload:** `POST /reload` rebuilds the index and atomically publishes generation 2.
4. **After reload:** the next request is served from generation 2.
5. **Metrics:** `GET /metrics` exposes Prometheus counters, including overload rejections (none here).

To reproduce, run `make check`, then the commands at the top of each image from the repository root.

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

Use `make pretrained-check` for native-model parity and `make hnsw-check` to compare approximate retrieval with exact search. I have since tested RepoRecall across 60 repositories in a separate run; its raw output is not checked in yet. The recorded v1.0.0 [release benchmark](benchmarks/RELEASE_RESULTS.md) used a frozen set of 48 issue/fix pairs from six repositories. Hybrid search found the labeled fix in the top three for all 18 held-out queries. Dense search matched that result on the same small sample. See the [benchmark guide](benchmarks/README.md) to reproduce the evaluation and service timings.
