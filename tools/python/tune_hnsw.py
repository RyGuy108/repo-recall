#!/usr/bin/env python3
"""Select HNSW settings on validation, then freeze exact/ANN comparisons on held-out splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path


class AnnTuningError(RuntimeError):
    """Raised when the validation-only HNSW sweep cannot run safely."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--document-vectors", type=Path, required=True)
    parser.add_argument("--query-vectors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-split", default="validation")
    parser.add_argument(
        "--evaluation-split", action="append", default=["test", "repo_holdout"]
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--m", type=int, action="append")
    parser.add_argument("--ef-construction", type=int, action="append")
    parser.add_argument("--ef-search", type=int, action="append")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def query_splits(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        handle.readline()
        return {row["split"] for row in csv.DictReader(handle, delimiter="\t")}


def run_point(
    arguments: argparse.Namespace,
    split: str,
    connections: int,
    construction_ef: int,
    search_ef: int,
) -> dict[str, object]:
    completed = subprocess.run(
        [
            str(arguments.binary.resolve()),
            "ann-compare",
            "--documents",
            str(arguments.documents.resolve()),
            "--queries",
            str(arguments.queries.resolve()),
            "--document-vectors",
            str(arguments.document_vectors.resolve()),
            "--query-vectors",
            str(arguments.query_vectors.resolve()),
            "--split",
            split,
            "--top-k",
            str(arguments.top_k),
            "--repeat",
            str(arguments.repeat),
            "--hnsw-m",
            str(connections),
            "--hnsw-ef-construction",
            str(construction_ef),
            "--hnsw-ef-search",
            str(search_ef),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)
    report["hnsw_m"] = connections
    report["hnsw_ef_construction"] = construction_ef
    report["hnsw_ef_search"] = search_ef
    return report


def selection_key(report: dict[str, object]) -> tuple[float, float, int, int, int]:
    hnsw = report["hnsw"]
    return (
        float(report["ann_recall_at_k"]),
        -float(hnsw["p95_us"]),
        -int(report["hnsw_m"]),
        -int(report["hnsw_ef_construction"]),
        -int(report["hnsw_ef_search"]),
    )


def main() -> None:
    arguments = parse_args()
    connections = arguments.m or [8, 16]
    construction_values = arguments.ef_construction or [100, 200]
    search_values = arguments.ef_search or [10, 50]
    if arguments.top_k <= 0 or arguments.repeat <= 0:
        raise AnnTuningError("--top-k and --repeat must be positive")
    if any(value <= 0 for value in [*connections, *construction_values, *search_values]):
        raise AnnTuningError("all HNSW settings must be positive")
    inputs = {
        name: path
        for name, path in (
            ("binary", arguments.binary),
            ("documents", arguments.documents),
            ("queries", arguments.queries),
            ("document_vectors", arguments.document_vectors),
            ("query_vectors", arguments.query_vectors),
        )
    }
    for name, path in inputs.items():
        if not path.is_file():
            raise AnnTuningError(f"missing {name}: {path}")
    splits = query_splits(arguments.queries)
    if arguments.validation_split not in splits:
        raise AnnTuningError("validation split is absent from the corpus")

    candidates = [
        run_point(arguments, arguments.validation_split, m, ef_construction, ef_search)
        for m in connections
        for ef_construction in construction_values
        for ef_search in search_values
    ]
    selected = max(candidates, key=selection_key)
    frozen = {
        split: run_point(
            arguments,
            split,
            int(selected["hnsw_m"]),
            int(selected["hnsw_ef_construction"]),
            int(selected["hnsw_ef_search"]),
        )
        for split in arguments.evaluation_split
        if split in splits and split != arguments.validation_split
    }
    report = {
        "format_version": 1,
        "policy": "select exact-overlap/latency tradeoff on validation; freeze held-out runs",
        "platform": platform.platform(),
        "validation_split": arguments.validation_split,
        "top_k": arguments.top_k,
        "repeat": arguments.repeat,
        "searched": {
            "hnsw_m": connections,
            "hnsw_ef_construction": construction_values,
            "hnsw_ef_search": search_values,
        },
        "candidates": candidates,
        "selected": selected,
        "frozen_evaluations": frozen,
        "inputs": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in inputs.items()
        },
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "selected": {
                    "hnsw_m": selected["hnsw_m"],
                    "hnsw_ef_construction": selected["hnsw_ef_construction"],
                    "hnsw_ef_search": selected["hnsw_ef_search"],
                    "ann_recall_at_k": selected["ann_recall_at_k"],
                },
                "evaluated_splits": sorted(frozen),
                "output": str(arguments.output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
