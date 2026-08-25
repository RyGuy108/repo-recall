# gRPC transport

RepoRecall's optional RPC layer exposes the transport-neutral C++ search service defined in
`include/reporecall/search_service.hpp`. The HTTP and gRPC adapters share snapshot loading, query
encoding, retrieval, result shaping, dimension validation, and atomic reload behavior.

## Build

```bash
make grpc-check
```

The target pins gRPC v1.83.0, clones it into ignored `.deps`, initializes only the C++ build's
required submodules, generates C++ sources from `proto/reporecall.proto`, and runs the native plus
RPC integration suites. Nothing is installed globally and no gRPC executable needs to be placed on
the shell's `PATH`. The initial source build is large; subsequent builds are incremental.

Projects that already provide compatible CMake packages can omit `REPORECALL_GRPC_SOURCE` and
configure with `-DREPORECALL_ENABLE_GRPC=ON`; CMake then resolves the installed Protobuf and gRPC
config packages.

## Contract

The `reporecall.v1.RepoRecall` service exposes:

- `Search`: query text, retrieval mode, and top-K to ranked fix metadata;
- `Health`: status, immutable snapshot generation, and document count;
- `Reload`: validates configured corpus/index paths and atomically publishes the next generation.

The native `grpc-search`, `grpc-health`, and `grpc-reload` commands provide an end-to-end client
without requiring a Python gRPC package.

## Security boundary

The server binds to `127.0.0.1` by default and uses gRPC insecure credentials. Non-loopback binding
requires `--allow-remote true`; it is rejected while reload remains enabled. Those checks reduce
accidental exposure but are not authentication or transport security.

Do not expose this server to an untrusted network. A production deployment must replace insecure
credentials with TLS or mutual TLS, authorize reload separately from search, define certificate
rotation, and add deployment-specific request and message limits.
