# Native service

RepoRecall's dependency-free service exposes the same C++ ranking core used by the CLI. It uses a
fixed worker pool, a bounded accepted-socket queue, and immutable index snapshots. Each request
holds a shared snapshot for its full search, so a reload can publish a new generation without
invalidating an in-flight query.

The dependency-free text encoder is the deterministic feature-hashing implementation used by the
sample corpus. An ONNX-enabled build can instead load either the supervised projection or pinned
pretrained-transformer manifest and run
the matching learned encoder in native C++. In either case, document and query encoders must have
the same output dimensions and preprocessing contract.

Hybrid serving accepts the same validation-frozen `--rrf-k`, `--sparse-weight`, and
`--dense-weight` settings as offline evaluation. Invalid, negative, non-finite, or jointly zero
weights are rejected at startup so online ranking cannot silently use an invalid configuration.

## Endpoints

### `POST /search?mode=hybrid&top_k=5`

Send the incident description as a UTF-8 `text/plain` body. `mode` may be `bm25`, `dense`, or
`hybrid`; `top_k` is limited to 100. A `GET` request may instead provide the URL-encoded `q`
parameter. The response contains the snapshot generation, selected mode, query, and ranked fixes.

### `GET /healthz`

Returns status, active snapshot generation, and document count. It validates process liveness and
that an initial index snapshot was loaded successfully.

### `GET /metrics`

Returns Prometheus text exposition for accepted requests, completed searches, errors, overload
rejections, reloads, in-flight requests, and cumulative request latency.

### `POST /reload`

Rebuilds or reloads the paths supplied at startup, validates them, and atomically publishes the
next generation. A failed reload leaves the previous snapshot active. Only one reload runs at a
time. The endpoint can be disabled with `--enable-reload false`.

## Safety boundary

The server binds to `127.0.0.1` by default. A non-loopback address requires
`--allow-remote true`, and remote binding is rejected while the unauthenticated reload endpoint is
enabled. This is a portfolio-grade service foundation, not a claim that authentication or TLS is
already implemented.

The parser accepts one HTTP/1.x request per connection, requires `Content-Length` for request
bodies, rejects transfer encodings, caps headers at 16 KiB, applies a configurable total request
limit, and closes every response connection. These constraints keep the native parser small and
auditable.

## gRPC adapter

The optional gRPC adapter delegates Search, Health, and Reload to the same transport-neutral
`SearchService` used by HTTP, so ranking and snapshot behavior do not diverge between transports.
The gRPC server is also loopback-only by default, applies the configured query-size limit, and
rejects remote binding unless explicitly enabled. It currently uses insecure credentials; read
[GRPC.md](GRPC.md) before changing its binding.

## Fixed load matrix

`tools/python/service_benchmark.py` starts an ONNX-enabled localhost service with persisted indexes,
replays real held-out queries below, at, and above the worker count, captures HTTP latency/statuses,
Prometheus counter deltas, artifact hashes, and observed RSS, then shuts the process down cleanly.
`make resume-release` runs the v1 matrix and feeds it into the release gates. Standalone
`load_test.py` supports the same query TSV workloads and writes a versioned JSON artifact with
`--output`.
