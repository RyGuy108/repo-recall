#!/usr/bin/env python3
"""Tune weighted RRF on validation only, then freeze it for held-out evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path


class TuningError(RuntimeError):
    """Raised when the validation-only tuning contract cannot be satisfied."""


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
    parser.add_argument("--dense-weight", type=float, action="append")
    parser.add_argument("--rrf-k", type=float, action="append")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def available_splits(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        version = handle.readline().rstrip("\n")
        if not version.startswith("# reporecall-queries-v"):
            raise TuningError(f"{path}: missing RepoRecall query header")
        return {row["split"] for row in csv.DictReader(handle, delimiter="\t")}


def evaluate(arguments: argparse.Namespace, split: str, rrf_k: float, dense_weight: float) -> dict:
    command = [
        str(arguments.binary.resolve()),
        "evaluate",
        "--documents",
        str(arguments.documents.resolve()),
        "--queries",
        str(arguments.queries.resolve()),
        "--document-vectors",
        str(arguments.document_vectors.resolve()),
        "--query-vectors",
        str(arguments.query_vectors.resolve()),
        "--mode",
        "hybrid",
        "--split",
        split,
        "--top-k",
        str(arguments.top_k),
        "--rrf-k",
        format(rrf_k, ".12g"),
        "--sparse-weight",
        "1",
        "--dense-weight",
        format(dense_weight, ".12g"),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(completed.stdout)


def selection_key(candidate: dict) -> tuple[float, float, float, float]:
    dense_weight = float(candidate["dense_weight"])
    balance_distance = abs(math.log(dense_weight)) if dense_weight > 0.0 else math.inf
    return (
        float(candidate["recall_at_k"]),
        float(candidate["mrr"]),
        -balance_distance,
        -float(candidate["rrf_k"]),
    )


def main() -> None:
    arguments = parse_args()
    if arguments.top_k <= 0:
        raise TuningError("--top-k must be positive")
    dense_weights = arguments.dense_weight or [0.25, 0.5, 1.0, 2.0, 4.0]
    rank_constants = arguments.rrf_k or [20.0, 60.0, 100.0]
    if any(not math.isfinite(value) or value <= 0.0 for value in dense_weights):
        raise TuningError("dense weights must be positive finite values")
    if any(not math.isfinite(value) or value < 0.0 for value in rank_constants):
        raise TuningError("RRF rank constants must be non-negative finite values")
    for path in (
        arguments.binary,
        arguments.documents,
        arguments.queries,
        arguments.document_vectors,
        arguments.query_vectors,
    ):
        if not path.is_file():
            raise TuningError(f"missing required input: {path}")

    splits = available_splits(arguments.queries)
    if arguments.validation_split not in splits:
        raise TuningError(
            f"validation split {arguments.validation_split!r} is absent from the corpus"
        )
    candidates = [
        evaluate(arguments, arguments.validation_split, rank_constant, dense_weight)
        for rank_constant in rank_constants
        for dense_weight in dense_weights
    ]
    selected = max(candidates, key=selection_key)
    selected_rrf_k = float(selected["rrf_k"])
    selected_dense_weight = float(selected["dense_weight"])
    frozen = {
        split: evaluate(arguments, split, selected_rrf_k, selected_dense_weight)
        for split in arguments.evaluation_split
        if split in splits and split != arguments.validation_split
    }

    inputs = {
        name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
        for name, path in (
            ("binary", arguments.binary),
            ("documents", arguments.documents),
            ("queries", arguments.queries),
            ("document_vectors", arguments.document_vectors),
            ("query_vectors", arguments.query_vectors),
        )
    }
    report = {
        "format_version": 1,
        "policy": "select weighted RRF on validation; evaluate held-out splits once",
        "platform": platform.platform(),
        "top_k": arguments.top_k,
        "validation_split": arguments.validation_split,
        "searched": {
            "rrf_k": rank_constants,
            "sparse_weight": [1.0],
            "dense_weight": dense_weights,
        },
        "candidates": candidates,
        "selected": {
            "rrf_k": selected_rrf_k,
            "sparse_weight": 1.0,
            "dense_weight": selected_dense_weight,
            "validation_report": selected,
        },
        "frozen_evaluations": frozen,
        "inputs": inputs,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "selected": report["selected"],
                "evaluated_splits": sorted(frozen),
                "output": str(arguments.output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
