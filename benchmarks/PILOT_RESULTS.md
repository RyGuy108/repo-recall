# Expanded GitHub pilot results

These numbers are a pipeline and model-upgrade check, not a resume-ready quality claim. The corpus
has only 18 issue/fix pairs across six public C++ repositories: five chronological validation
queries, five chronological test queries, and three queries from the entirely held-out ONNX Runtime
repository. All results use `top_k=3`.

## Embedding sanity check

| Split | Encoder | Dense Recall@3 | Dense MRR | Hybrid Recall@3 | Hybrid MRR |
|---|---:|---:|---:|---:|---:|
| chronological test (5) | 384-D feature hashing | 0.800 | 0.800 | 0.800 | 0.800 |
| chronological test (5) | pretrained MiniLM | 1.000 | 1.000 | 1.000 | 1.000 |
| repository holdout (3) | 384-D feature hashing | 0.667 | 0.667 | 0.667 | 0.667 |
| repository holdout (3) | pretrained MiniLM | 1.000 | 1.000 | 1.000 | 1.000 |

BM25 also scores 1.000 Recall@3/MRR on this expanded pilot, so these data do not establish hybrid
superiority. They do establish that the pretrained native path corrects the dense misses made by
the same-size hashing baseline. Corpus-wide Python/C++ parity passes with maximum absolute error
`8.94e-8` and minimum cosine `0.99999988` across all 36 vectors.

Weighted RRF was selected only on validation from 15 configurations. The deterministic winner was
`rrf_k=20`, `sparse_weight=1`, `dense_weight=1`; that frozen configuration was then used on test and
repository holdout.

## Native systems smoke measurements

Measurements were collected on Apple arm64 with a Release build, Apple Clang 21, float32 ONNX
Runtime 1.29.0, and one ONNX intra-op thread.

- Exact 384-D search over 18 documents: p50 `7.29 us`, p95 `7.42 us`.
- HNSW (`M=16`, `efConstruction=200`, `efSearch=50`): exact-top-3 overlap `1.0`, p50 `9.21 us`,
  p95 `9.71 us`.
- Single-item transformer inference over the long issue texts: p50 batch latency `104.37 ms`,
  throughput `10.55 texts/s`.
- Four-item transformer batches: p50 batch latency `417.62 ms`, throughput `9.39 texts/s`.

HNSW and batching are slower at this scale/workload. That negative result is expected and is why
the portable exact path and single-query online inference remain the defaults. HNSW must be judged
on a much larger frozen corpus, and any online batching policy must include queueing delay.

The ignored run artifacts under `data/generated/github-cpp-expanded/` contain source acquisition
and merge manifests, native vectors and indexes, corpus-wide parity output, validation search
traces, and full benchmark matrices with binary/input SHA-256 digests.
