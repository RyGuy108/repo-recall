# Learned model contracts

RepoRecall supports two ONNX model contracts behind the same C++ `QueryEncoder` interface. Manifest
version 1 is the compact supervised projection baseline. Manifest version 2 is the stronger,
pretrained transformer path. Both keep preprocessing, tensor execution, normalization, ranking, and
serving native instead of calling an embedding API or wrapping a Python model server.

## Pretrained transformer — manifest version 2

The pinned baseline is `sentence-transformers/all-MiniLM-L6-v2` revision
`f7db80e231ab089dda227e0ed3850ce7b3b10116`, licensed Apache-2.0. The fetcher downloads only the
official 90.4 MB float32 ONNX graph and tokenizer/configuration artifacts. It verifies fixed byte
counts and SHA-256 digests before creating the local manifest.

```bash
make model-env
make pretrained-model
make onnx-build
make pretrained-check
```

The C++ path implements this exact pipeline:

1. clean and lowercase UTF-8 text, split BERT punctuation/CJK boundaries, and greedily apply the
   pinned 30,522-token WordPiece vocabulary;
2. truncate to 256 tokens including `[CLS]` and `[SEP]`, then dynamically pad each native batch;
3. execute the `input_ids` and `attention_mask` int64 tensors with ONNX Runtime;
4. masked-mean-pool the `token_embeddings` output and L2-normalize the 384-D sentence vector.

The version 2 manifest records model and vocabulary digests, tensor names, special-token IDs,
maximum sequence length, dimensions, pooling/normalization policy, upstream repository/revision and
license, plus reference token IDs and a Python embedding. The native loader rejects unknown
algorithms, bad digests, invalid special-token IDs, tensor-type/shape mismatches, and parity-token
drift. `verify_pretrained_parity.py` goes further by comparing every native corpus vector with the
official tokenizer and Python ONNX Runtime; the v1 release's 48 documents and 48 queries have a
maximum absolute coordinate error below `9e-8`. The fixed manifest parity text includes accented
Latin and voiced Japanese kana so Unicode normalization drift fails during native model loading.

No model file or ONNX shared library needs to be placed on the shell's `PATH`. Generated artifacts
are kept under ignored `.deps/models/`; the pinned fetch script and contract remain versioned.

## Supervised projection — manifest version 1

Python constructs the same signed FNV-1a token-and-bigram features as C++, trains a linear metric
projection with triplet loss on linked issue-to-fix pairs, and exports the projection as an ONNX
graph. This remains deliberately labeled a projection baseline, not a pretrained language model.

### Reproducible training

```bash
make model-env
make sample-model
```

The pinned Python model dependency is installed in `.venv`. `sample-model` uses only queries marked
`train`; validation, test, and repository-holdout queries do not update the weights. Generated
artifacts live under ignored `models/generated/` so the repository does not commit platform or
experiment output.

For a real corpus, call `tools/python/train_projection.py` with explicit dimensions, hyperparameters,
and one or more `--training-split` values. Keep test and repository-holdout splits out of training.

### Manifest version 1

Each model directory contains `model.onnx`, document/query vectors, and `manifest.json`. The manifest
records:

- model type and SHA-256 digest;
- input feature algorithm, dimensions, and tensor name;
- output dimensions, tensor name, and normalization guarantee;
- training split/count, seed, and optimization settings;
- a fixed text and Python reference vector for cross-runtime parity.

The C++ loader rejects unknown format versions, model/input algorithms, non-normalized outputs,
dimension mismatches, missing files, and ONNX tensor-contract mismatches. `make onnx-check` additionally
checks the C++ parity vector to within `1e-6` and exercises multi-item native batches.
`make full-check` additionally serves hybrid retrieval over gRPC with that ONNX encoder and executes
the native client against it.

## Native vector generation

```bash
./build-onnx/reporecall export-vectors \
  --documents data/sample/processed/documents.tsv \
  --queries data/sample/processed/queries.tsv \
  --document-output models/generated/sample_projection/document_vectors.tsv \
  --query-output models/generated/sample_projection/query_vectors.tsv \
  --query-encoder onnx \
  --model-manifest models/generated/sample_projection/manifest.json \
  --batch-size 32
```

The same manifest can be supplied to `search`, `serve`, or `serve-grpc` with
`--query-encoder onnx --model-manifest PATH`, provided the dense document index was built from the
matching model output.

For the pretrained encoder, replace the manifest path with
`.deps/models/all-MiniLM-L6-v2-f7db80e/manifest.json`. The encoder factory dispatches by
`model_type`, so the CLI and service configuration do not need a model-specific flag.

## Validation-only fusion selection

Weighted reciprocal-rank fusion is configurable through `--rrf-k`, `--sparse-weight`, and
`--dense-weight`. Do not choose these values on test data. The tuning tool evaluates its grid only
on `validation`, records every candidate, selects deterministically by Recall@K then MRR, and only
then runs the frozen configuration on requested held-out splits:

```bash
python3 tools/python/tune_hybrid.py \
  --binary build-onnx/reporecall \
  --documents data/generated/my-corpus/documents.tsv \
  --queries data/generated/my-corpus/queries.tsv \
  --document-vectors data/generated/my-corpus/document_vectors.tsv \
  --query-vectors data/generated/my-corpus/query_vectors.tsv \
  --top-k 3 --output benchmarks/generated/hybrid-tuning.json
```

## Evaluation boundary

The included sample and 18-query pilot remain contract smoke tests. The v1 release uses 48 labeled
pairs across six repositories and reports BM25, pretrained dense, and validation-selected hybrid
quality on 10 chronological-test and 8 repository-held-out queries alongside native inference,
search, HNSW, memory, and service measurements. This is enough for explicit portfolio evidence,
but still too small for a production-wide semantic-quality claim; the release report therefore
includes Wilson confidence intervals and avoids claiming a hybrid improvement when dense ties it.
