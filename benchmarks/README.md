# Benchmark policy

RepoRecall separates retrieval quality from systems performance.

- Quality runs record the corpus manifest, split, mode, Recall@K, and MRR.
- Performance runs build indexes before timing and report query p50, p95, p99, throughput, search
  CPU time, and process peak resident memory.
- Exact dense search is the correctness reference for approximate indexes.
- A performance claim must name the compiler, optimization level, CPU, corpus size, vector
  dimensions, and number of concurrent clients.
- Sample-corpus timings are smoke tests, not portfolio benchmark results.
- Synthetic scale-corpus timings can support systems comparisons, but their retrieval scores cannot
  support semantic-quality claims because each query contains an identifying trace token.

Generate and run the default scale workload with `make benchmark-scale`. Override
`SYNTHETIC_DOCUMENTS`, `SYNTHETIC_QUERIES`, `SYNTHETIC_DIMENSIONS`, and
`SYNTHETIC_REPETITIONS` to create a named benchmark matrix.

Run `make benchmark-report` to produce one versioned JSON artifact containing binary and input
SHA-256 digests, input sizes, dimensions, platform, machine, compiler, and all three native mode
reports. The included sample report is only a harness smoke test; point `benchmark_matrix.py` at a
frozen real corpus before publishing quality results.

The first real-corpus policy is versioned in `corpora/github_cpp_v1.json`. The 18-query pilot proved
the acquisition and evaluation pipeline; v1.0.0 expands it to 48 issue/fix pairs, preserves source
digests and the repository holdout, checks native pretrained parity, and compares BM25, exact dense,
validation-selected hybrid retrieval, HNSW, encoder inference, and the online service.

A later author-run test covered 60 repositories. Its raw output is not checked in yet, so the pair
count, splits and scores are not listed here. Keep it separate from v1.0.0: the 48 pairs, Recall@3
and latency figures below belong to the six-repository release corpus.

See [`PILOT_RESULTS.md`](PILOT_RESULTS.md) for the explicitly caveated 18-query model-upgrade and
systems smoke results. See [`RELEASE_RESULTS.md`](RELEASE_RESULTS.md) for the gated v1.0.0 evidence,
confidence intervals, limitations, and measured resume bullets. The compact machine-readable copy
is `releases/v1.0.0.json`.

## Exact versus HNSW

Run `make hnsw-check` once to build the optional pinned hnswlib backend. Use `ann-compare` for each
point in an HNSW sweep and record all of the following:

- document and query counts, dimensions, split, top-K, and repetitions;
- `M`, `efConstruction`, and `efSearch`;
- ANN recall@K, defined as overlap with exact dense top-K rather than label relevance;
- both index build times, p50/p95/p99 query latency, throughput, and labeled Recall@K/MRR;
- compiler, optimization flags, CPU, operating system, and peak resident memory.

At minimum, hold `M` and `efConstruction` fixed while sweeping `efSearch` above top-K. Then repeat
with a second graph configuration. Exact and HNSW queries must use the same normalized vectors and
the same query order. Report warm and cold-process measurements separately if both are collected.
`tools/python/tune_hnsw.py` runs this grid on `validation`, chooses exact-top-K overlap before p95
latency, and only then repeats the frozen setting on `test` and `repo_holdout`.

## Service load testing

Start the service with persisted sparse and memory-mapped dense indexes, then use
`tools/python/load_test.py`. A reproducible service result records:

- corpus size, dimensions, retrieval mode, top-K, dense backend, and snapshot generation;
- worker count, queue capacity, request count, client concurrency, and request body;
- successful, rejected, failed, and timed-out request counts;
- p50/p95/p99 end-to-end latency and achieved requests per second;
- process CPU, peak resident memory, compiler, optimization flags, CPU, and operating system.

Sweep client concurrency across values below, equal to, and above the worker count. Overload tests
must preserve `503` responses as rejections rather than counting them as successful searches. Do
not compare these HTTP measurements directly with the in-process search benchmark; the service
numbers include socket, parsing, scheduling, JSON serialization, and client overhead.
