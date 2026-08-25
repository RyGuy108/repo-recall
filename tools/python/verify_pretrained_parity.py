#!/usr/bin/env python3
"""Verify native transformer vectors against the official tokenizer and Python ONNX runtime."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class ParityError(RuntimeError):
    """Raised when an embedding artifact violates the transformer parity contract."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--document-vectors", type=Path, required=True)
    parser.add_argument("--query-vectors", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=2e-6)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def read_texts(path: Path) -> list[tuple[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        version = handle.readline().rstrip("\n")
        if not version.startswith("# reporecall-"):
            raise ParityError(f"{path}: missing RepoRecall header")
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "id" not in reader.fieldnames or "text" not in reader.fieldnames:
            raise ParityError(f"{path}: missing id/text columns")
        return [(row["id"], row["text"]) for row in reader]


def read_vectors(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        version = handle.readline().rstrip("\n")
        if not version.startswith("# reporecall-vectors-v1 dimensions="):
            raise ParityError(f"{path}: missing vector header")
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        if len(header) < 2 or header[0] != "id":
            raise ParityError(f"{path}: invalid vector columns")
        return {
            row[0]: np.asarray(row[1:], dtype=np.float32)
            for row in reader
            if row
        }


def reference_vector(
    session: ort.InferenceSession, tokenizer: Tokenizer, text: str
) -> np.ndarray:
    encoded = tokenizer.encode(text)
    identifiers = np.asarray([encoded.ids], dtype=np.int64)
    attention_mask = np.asarray([encoded.attention_mask], dtype=np.int64)
    tokens = session.run(
        ["token_embeddings"],
        {"input_ids": identifiers, "attention_mask": attention_mask},
    )[0]
    expanded_mask = attention_mask[..., None].astype(np.float32)
    vector = (tokens * expanded_mask).sum(axis=1) / expanded_mask.sum(axis=1)
    vector /= np.linalg.norm(vector, axis=1, keepdims=True)
    return vector[0]


def compare(
    label: str,
    items: list[tuple[str, str]],
    vectors: dict[str, np.ndarray],
    session: ort.InferenceSession,
    tokenizer: Tokenizer,
) -> dict[str, object]:
    if {identifier for identifier, _ in items} != set(vectors):
        raise ParityError(f"{label}: vector IDs do not match corpus IDs")
    maximum_error = 0.0
    minimum_cosine = 1.0
    worst_identifier = ""
    for identifier, text in items:
        expected = reference_vector(session, tokenizer, text)
        actual = vectors[identifier]
        if actual.shape != expected.shape:
            raise ParityError(f"{label} {identifier}: dimensions do not match")
        error = float(np.max(np.abs(expected - actual)))
        cosine = float(np.dot(expected, actual))
        if error > maximum_error:
            maximum_error = error
            worst_identifier = identifier
        minimum_cosine = min(minimum_cosine, cosine)
    return {
        "items": len(items),
        "maximum_absolute_error": maximum_error,
        "minimum_cosine": minimum_cosine,
        "worst_identifier": worst_identifier,
    }


def main() -> None:
    arguments = parse_args()
    if not math.isfinite(arguments.tolerance) or arguments.tolerance <= 0.0:
        raise ParityError("--tolerance must be a positive finite number")
    manifest = json.loads(
        (arguments.model_dir / "manifest.json").read_text(encoding="utf-8")
    )
    tokenizer = Tokenizer.from_file(str(arguments.model_dir / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=int(manifest["maximum_sequence_length"]))
    session = ort.InferenceSession(
        str(arguments.model_dir / str(manifest["model_file"])),
        providers=["CPUExecutionProvider"],
    )
    report = {
        "format_version": 1,
        "tolerance": arguments.tolerance,
        "documents": compare(
            "documents",
            read_texts(arguments.documents),
            read_vectors(arguments.document_vectors),
            session,
            tokenizer,
        ),
        "queries": compare(
            "queries",
            read_texts(arguments.queries),
            read_vectors(arguments.query_vectors),
            session,
            tokenizer,
        ),
    }
    maximum_error = max(
        float(report["documents"]["maximum_absolute_error"]),
        float(report["queries"]["maximum_absolute_error"]),
    )
    report["passed"] = maximum_error <= arguments.tolerance
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    if not report["passed"]:
        raise ParityError(
            f"maximum native/reference error {maximum_error} exceeds {arguments.tolerance}"
        )


if __name__ == "__main__":
    main()
