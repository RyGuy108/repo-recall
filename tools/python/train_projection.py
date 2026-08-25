#!/usr/bin/env python3
"""Train and export RepoRecall's compact supervised projection embedding model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from build_corpus import hashing_embedding, write_vectors


MODEL_FORMAT_VERSION = 1
HASHING_ALGORITHM = "fnv1a64-token-bigram-v1"


class ProjectionError(ValueError):
    """Raised when projection training or export inputs are invalid."""


@dataclass(frozen=True)
class TrainingQuery:
    identifier: str
    split: str
    text: str
    relevant_ids: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dimensions", type=int, default=256)
    parser.add_argument("--output-dimensions", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.025)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--training-split", action="append", default=["train"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--parity-text",
        default="connection retry duplicated a payment request",
        help="Stable text stored with a reference embedding for cross-runtime parity",
    )
    return parser.parse_args()


def read_versioned_tsv(path: Path, expected_header: Sequence[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        version = handle.readline().rstrip("\n")
        if not version.startswith("# reporecall-"):
            raise ProjectionError(f"{path}: missing RepoRecall version header")
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != list(expected_header):
            raise ProjectionError(f"{path}: unexpected columns {reader.fieldnames}")
        return [dict(row) for row in reader]


def load_training_data(
    documents_path: Path, queries_path: Path
) -> tuple[list[str], list[str], list[TrainingQuery]]:
    document_rows = read_versioned_tsv(
        documents_path,
        ("id", "kind", "repository", "timestamp", "title", "text", "files", "url"),
    )
    query_rows = read_versioned_tsv(
        queries_path,
        ("id", "split", "repository", "timestamp", "text", "relevant_ids"),
    )
    document_ids = [row["id"] for row in document_rows]
    if not document_ids or len(document_ids) != len(set(document_ids)):
        raise ProjectionError("documents must contain unique, non-empty identifiers")
    known_documents = set(document_ids)
    queries: list[TrainingQuery] = []
    for row in query_rows:
        relevant_ids = tuple(value for value in row["relevant_ids"].split(",") if value)
        if not relevant_ids or not set(relevant_ids).issubset(known_documents):
            raise ProjectionError(f"query {row['id']} references an unknown document")
        queries.append(
            TrainingQuery(row["id"], row["split"], row["text"], relevant_ids)
        )
    if not queries:
        raise ProjectionError("at least one query is required")
    return document_ids, [row["text"] for row in document_rows], queries


def initialize_projection(input_dimensions: int, output_dimensions: int, seed: int) -> list[list[float]]:
    if input_dimensions <= 0 or output_dimensions <= 0:
        raise ProjectionError("input and output dimensions must be positive")
    generator = random.Random(seed)
    scale = 1.0 / math.sqrt(output_dimensions)
    return [
        [scale if generator.getrandbits(1) else -scale for _ in range(input_dimensions)]
        for _ in range(output_dimensions)
    ]


def project(vector: Sequence[float], weights: Sequence[Sequence[float]]) -> list[float]:
    projected = [sum(weight * value for weight, value in zip(row, vector)) for row in weights]
    norm = math.sqrt(sum(value * value for value in projected))
    if norm == 0.0:
        return [0.0 for _ in projected]
    return [value / norm for value in projected]


def squared_projected_distance(
    left: Sequence[float], right: Sequence[float], weights: Sequence[Sequence[float]]
) -> float:
    difference = [left_value - right_value for left_value, right_value in zip(left, right)]
    return sum(sum(weight * value for weight, value in zip(row, difference)) ** 2 for row in weights)


def train_projection(
    document_vectors: Sequence[Sequence[float]],
    queries: Sequence[TrainingQuery],
    query_vectors: Sequence[Sequence[float]],
    document_ids: Sequence[str],
    output_dimensions: int,
    epochs: int,
    learning_rate: float,
    margin: float,
    seed: int,
) -> tuple[list[list[float]], dict[str, float | int]]:
    if epochs <= 0 or learning_rate <= 0.0 or margin < 0.0:
        raise ProjectionError("epochs and learning rate must be positive; margin cannot be negative")
    input_dimensions = len(document_vectors[0])
    weights = initialize_projection(input_dimensions, output_dimensions, seed)
    document_by_id = {identifier: index for index, identifier in enumerate(document_ids)}
    generator = random.Random(seed)
    active_triplets = 0
    updates = 0

    for epoch in range(epochs):
        order = list(range(len(queries)))
        generator.shuffle(order)
        epoch_rate = learning_rate / (1.0 + 0.02 * epoch)
        for query_index in order:
            query = queries[query_index]
            query_vector = query_vectors[query_index]
            relevant = set(query.relevant_ids)
            positive_index = document_by_id[query.relevant_ids[epoch % len(query.relevant_ids)]]
            negative_candidates = [
                index for index, identifier in enumerate(document_ids) if identifier not in relevant
            ]
            if not negative_candidates:
                continue
            negative_index = min(
                negative_candidates,
                key=lambda index: squared_projected_distance(
                    query_vector, document_vectors[index], weights
                ),
            )
            positive_difference = [
                query_value - document_value
                for query_value, document_value in zip(query_vector, document_vectors[positive_index])
            ]
            negative_difference = [
                query_value - document_value
                for query_value, document_value in zip(query_vector, document_vectors[negative_index])
            ]
            positive_distance = squared_projected_distance(
                query_vector, document_vectors[positive_index], weights
            )
            negative_distance = squared_projected_distance(
                query_vector, document_vectors[negative_index], weights
            )
            active_triplets += 1
            if margin + positive_distance <= negative_distance:
                continue
            for row in weights:
                positive_projection = sum(
                    value * difference for value, difference in zip(row, positive_difference)
                )
                negative_projection = sum(
                    value * difference for value, difference in zip(row, negative_difference)
                )
                for column in range(input_dimensions):
                    gradient = 2.0 * (
                        positive_projection * positive_difference[column]
                        - negative_projection * negative_difference[column]
                    )
                    row[column] -= epoch_rate * gradient
                row_norm = math.sqrt(sum(value * value for value in row))
                if row_norm > 4.0:
                    for column in range(input_dimensions):
                        row[column] *= 4.0 / row_norm
            updates += 1

    return weights, {
        "epochs": epochs,
        "triplets": active_triplets,
        "updates": updates,
        "learning_rate": learning_rate,
        "margin": margin,
    }


def export_onnx(path: Path, weights: Sequence[Sequence[float]]) -> None:
    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError as exc:
        raise ProjectionError(
            "ONNX export requires the pinned model environment; run `make model-env`"
        ) from exc

    output_dimensions = len(weights)
    input_dimensions = len(weights[0])
    transposed = [
        weights[output][input_index]
        for input_index in range(input_dimensions)
        for output in range(output_dimensions)
    ]
    projection = helper.make_tensor(
        "projection",
        TensorProto.FLOAT,
        [input_dimensions, output_dimensions],
        transposed,
    )
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["features", "projection"], ["projected"]),
            helper.make_node("LpNormalization", ["projected"], ["embeddings"], axis=1, p=2),
        ],
        "reporecall_supervised_projection",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, input_dimensions])],
        [helper.make_tensor_value_info("embeddings", TensorProto.FLOAT, [None, output_dimensions])],
        [projection],
    )
    model = helper.make_model(
        graph,
        producer_name="reporecall",
        producer_version=str(MODEL_FORMAT_VERSION),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    try:
        document_ids, document_texts, all_queries = load_training_data(
            args.documents, args.queries
        )
        training_splits = set(args.training_split)
        training_queries = [query for query in all_queries if query.split in training_splits]
        if not training_queries:
            raise ProjectionError("no queries matched the requested training splits")
        if args.output_dir.exists():
            if not args.overwrite:
                raise ProjectionError(f"output directory already exists: {args.output_dir}")
            shutil.rmtree(args.output_dir)
        args.output_dir.mkdir(parents=True)

        document_features = [
            hashing_embedding(text, args.input_dimensions) for text in document_texts
        ]
        query_features = [
            hashing_embedding(query.text, args.input_dimensions) for query in training_queries
        ]
        weights, training_metrics = train_projection(
            document_features,
            training_queries,
            query_features,
            document_ids,
            args.output_dimensions,
            args.epochs,
            args.learning_rate,
            args.margin,
            args.seed,
        )
        model_path = args.output_dir / "model.onnx"
        export_onnx(model_path, weights)

        all_query_vectors = [
            project(hashing_embedding(query.text, args.input_dimensions), weights)
            for query in all_queries
        ]
        document_vectors = [project(vector, weights) for vector in document_features]
        write_vectors(args.output_dir / "document_vectors.tsv", document_ids, document_vectors)
        write_vectors(
            args.output_dir / "query_vectors.tsv",
            [query.identifier for query in all_queries],
            all_query_vectors,
        )
        parity_vector = project(hashing_embedding(args.parity_text, args.input_dimensions), weights)
        manifest = {
            "format_version": MODEL_FORMAT_VERSION,
            "model_type": "supervised_linear_projection",
            "model_file": model_path.name,
            "model_sha256": file_sha256(model_path),
            "input_name": "features",
            "input_dimensions": args.input_dimensions,
            "input_algorithm": HASHING_ALGORITHM,
            "output_name": "embeddings",
            "output_dimensions": args.output_dimensions,
            "output_normalized": True,
            "training_splits": sorted(training_splits),
            "training_queries": len(training_queries),
            "seed": args.seed,
            "training": training_metrics,
            "parity_text": args.parity_text,
            "parity_vector": parity_vector,
        }
        with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(json.dumps({key: manifest[key] for key in ("model_type", "input_dimensions", "output_dimensions", "training_queries", "model_sha256")}, sort_keys=True))
    except (OSError, ProjectionError) as exc:
        print(f"error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
