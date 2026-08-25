#!/usr/bin/env python3
"""Run a reproducible RepoRecall quality/performance matrix and emit one JSON report."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


MODES = ("bm25", "dense", "hybrid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/reporecall"))
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--document-vectors", type=Path, required=True)
    parser.add_argument("--query-vectors", type=Path, required=True)
    parser.add_argument("--sparse-index", type=Path)
    parser.add_argument("--mapped-dense", type=Path)
    parser.add_argument("--mode", action="append", choices=MODES)
    parser.add_argument("--split", default="all")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--rrf-k", type=float, default=60.0)
    parser.add_argument("--sparse-weight", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compiler_version() -> str:
    compiler = os.environ.get("CXX", "c++")
    try:
        result = subprocess.run(
            [compiler, "--version"], check=True, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return f"{compiler} (version unavailable)"
    lines = result.stdout.splitlines() or result.stderr.splitlines()
    return lines[0] if lines else f"{compiler} (version unavailable)"


def vector_dimensions(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        version = handle.readline().rstrip("\n")
        header = handle.readline().rstrip("\n").split("\t")
    if not version.startswith("# reporecall-vectors-v1 ") or len(header) < 2 or header[0] != "id":
        raise ValueError(f"{path}: unsupported vector header")
    return len(header) - 1


def run_mode(args: argparse.Namespace, mode: str) -> dict[str, object]:
    command = [
        str(args.binary),
        "benchmark",
        "--documents",
        str(args.documents),
        "--queries",
        str(args.queries),
        "--mode",
        mode,
        "--split",
        args.split,
        "--top-k",
        str(args.top_k),
        "--repeat",
        str(args.repeat),
        "--rrf-k",
        str(args.rrf_k),
        "--sparse-weight",
        str(args.sparse_weight),
        "--dense-weight",
        str(args.dense_weight),
    ]
    if args.sparse_index is not None:
        command.extend(("--sparse-index", str(args.sparse_index)))
    if mode != "bm25":
        command.extend(("--query-vectors", str(args.query_vectors)))
        if args.mapped_dense is not None:
            command.extend(("--mapped-dense", str(args.mapped_dense)))
        else:
            command.extend(("--document-vectors", str(args.document_vectors)))
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def build_report(args: argparse.Namespace) -> dict[str, object]:
    if args.top_k <= 0 or args.repeat <= 0:
        raise ValueError("top-k and repeat must be positive")
    if (
        not all(
            math.isfinite(value)
            for value in (args.rrf_k, args.sparse_weight, args.dense_weight)
        )
        or args.rrf_k < 0.0
        or args.sparse_weight < 0.0
        or args.dense_weight < 0.0
        or (args.sparse_weight == 0.0 and args.dense_weight == 0.0)
    ):
        raise ValueError("fusion parameters must be finite, non-negative, and not both zero")
    paths = {
        "documents": args.documents,
        "queries": args.queries,
        "document_vectors": args.document_vectors,
        "query_vectors": args.query_vectors,
    }
    if args.sparse_index is not None:
        paths["sparse_index"] = args.sparse_index
    if args.mapped_dense is not None:
        paths["mapped_dense"] = args.mapped_dense
    for name, path in {"binary": args.binary, **paths}.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} is missing: {path}")

    modes = args.mode or list(MODES)
    return {
        "format_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "binary": {
            "path": str(args.binary.resolve()),
            "sha256": sha256(args.binary),
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "compiler": compiler_version(),
        },
        "workload": {
            "split": args.split,
            "top_k": args.top_k,
            "repeat": args.repeat,
            "dimensions": vector_dimensions(args.document_vectors),
            "fusion": {
                "rrf_k": args.rrf_k,
                "sparse_weight": args.sparse_weight,
                "dense_weight": args.dense_weight,
            },
            "inputs": {
                name: {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for name, path in paths.items()
            },
        },
        "reports": [run_mode(args, mode) for mode in modes],
    }


def main() -> int:
    args = parse_args()
    try:
        report = build_report(args)
    except (FileNotFoundError, ValueError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        raise SystemExit(f"benchmark failed: {error}") from error
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
