#!/usr/bin/env python3
"""Generate a deterministic scale workload for RepoRecall retrieval benchmarks."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

from build_corpus import FORMAT_VERSION, write_tsv, write_vectors


INCIDENT_TYPES = (
    ("duplicate request after retry reconnect", "make retry execution idempotent"),
    ("parallel worker lock inversion deadlock", "enforce consistent mutex lock order"),
    ("expired cache entries retain memory", "release buffers during expiry cleanup"),
    ("timezone transition skips recurring job", "schedule using local calendar time"),
    ("webhook signature changes behind proxy", "canonicalize headers before verification"),
    ("integer overflow creates tight backoff loop", "saturate exponential retry delay"),
    ("shutdown hangs while worker sleeps", "notify condition variable on stop"),
    ("configuration remains stale after deployment", "invalidate cache on version change"),
    ("fractional currency amount loses precision", "use exact integer minor units"),
    ("canceled task returns after leader failover", "replicate cancellation tombstone"),
    ("namespaced key parser rejects separator", "preserve delimiters during validation"),
    ("queue redelivery repeats completed batch", "record completion in ledger transaction"),
)


def normalized(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        raise ValueError("cannot normalize a zero synthetic vector")
    return [value / norm for value in values]


def generate(
    output_dir: Path,
    document_count: int,
    query_count: int,
    dimensions: int,
    repository_count: int,
    seed: int,
    overwrite: bool,
) -> dict[str, object]:
    if document_count <= 0 or query_count <= 0 or dimensions <= 0 or repository_count <= 0:
        raise ValueError("documents, queries, dimensions, and repositories must be positive")
    if output_dir.exists():
        if not overwrite:
            raise ValueError(f"output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    generator = random.Random(seed)
    concept_vectors = [
        normalized([generator.gauss(0.0, 1.0) for _ in range(dimensions)])
        for _ in INCIDENT_TYPES
    ]
    document_rows: list[list[str]] = []
    document_ids: list[str] = []
    document_vectors: list[list[float]] = []
    start = datetime(2025, 1, 1, tzinfo=UTC)

    for index in range(document_count):
        concept_index = index % len(INCIDENT_TYPES)
        _, fix_phrase = INCIDENT_TYPES[concept_index]
        repository_index = index % repository_count
        identifier = f"fix:synthetic:{index}"
        repository = f"synthetic/repository-{repository_index}"
        trace_token = f"tracecode{index}"
        timestamp = (start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z")
        title = f"Resolve {fix_phrase}"
        text = (
            f"{title} {fix_phrase} in component {repository_index} for {trace_token} "
            f"with regression coverage and deterministic recovery"
        )
        document_ids.append(identifier)
        document_rows.append(
            [
                identifier,
                "commit",
                repository,
                timestamp,
                title,
                text,
                f"src/component_{repository_index}/handler_{concept_index}.cpp",
                "",
            ]
        )
        concept = concept_vectors[concept_index]
        noise = [generator.gauss(0.0, 0.35) for _ in range(dimensions)]
        document_vectors.append(
            normalized([concept[dimension] + noise[dimension] for dimension in range(dimensions)])
        )

    query_rows: list[list[str]] = []
    query_ids: list[str] = []
    query_vectors: list[list[float]] = []
    split_counts = {"train": 0, "validation": 0, "test": 0, "repo_holdout": 0}
    for index in range(query_count):
        target_index = (index * 7_919) % document_count
        concept_index = target_index % len(INCIDENT_TYPES)
        issue_phrase, _ = INCIDENT_TYPES[concept_index]
        repository_index = target_index % repository_count
        repository = f"synthetic/repository-{repository_index}"
        identifier = f"query:synthetic:{index}"
        timestamp = (start + timedelta(days=365, minutes=index)).isoformat().replace("+00:00", "Z")
        text = (
            f"{issue_phrase} observed in component {repository_index} with tracecode{target_index} "
            "during a production incident"
        )
        if repository_count > 1 and repository_index == repository_count - 1:
            split = "repo_holdout"
        elif index < math.floor(query_count * 0.70):
            split = "train"
        elif index < math.floor(query_count * 0.85):
            split = "validation"
        else:
            split = "test"
        split_counts[split] += 1
        query_ids.append(identifier)
        query_rows.append(
            [identifier, split, repository, timestamp, text, document_ids[target_index]]
        )
        target_vector = document_vectors[target_index]
        query_vectors.append(
            normalized([value + generator.gauss(0.0, 0.015) for value in target_vector])
        )

    write_tsv(
        output_dir / "documents.tsv",
        f"reporecall-documents-v{FORMAT_VERSION}",
        ["id", "kind", "repository", "timestamp", "title", "text", "files", "url"],
        document_rows,
    )
    write_tsv(
        output_dir / "queries.tsv",
        f"reporecall-queries-v{FORMAT_VERSION}",
        ["id", "split", "repository", "timestamp", "text", "relevant_ids"],
        query_rows,
    )
    write_vectors(output_dir / "document_vectors.tsv", document_ids, document_vectors)
    write_vectors(output_dir / "query_vectors.tsv", query_ids, query_vectors)

    manifest: dict[str, object] = {
        "format_version": FORMAT_VERSION,
        "synthetic": True,
        "seed": seed,
        "counts": {
            "documents": document_count,
            "queries": query_count,
            "repositories": repository_count,
            "splits": {key: value for key, value in split_counts.items() if value},
        },
        "embeddings": {
            "provider": "synthetic_clustered_vectors",
            "dimensions": dimensions,
            "normalized": True,
        },
        "limitations": [
            "Generated data is for repeatable load tests, not retrieval-quality claims.",
            "Every query contains a synthetic trace token identifying its target document.",
        ],
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=10_000)
    parser.add_argument("--queries", type=int, default=1_000)
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--repositories", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = generate(
            args.output_dir,
            args.documents,
            args.queries,
            args.dimensions,
            args.repositories,
            args.seed,
            args.overwrite,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(manifest["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

