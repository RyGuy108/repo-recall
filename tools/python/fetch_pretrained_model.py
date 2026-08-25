#!/usr/bin/env python3
"""Fetch and package RepoRecall's pinned pretrained MiniLM ONNX encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path


MODEL_REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "f7db80e231ab089dda227e0ed3850ce7b3b10116"
MODEL_LICENSE = "Apache-2.0"
PARITY_TEXT = (
    "WorkerPool deadlocks after retry_timeout; Café では ガ; "
    "std::mutex remains locked in scheduler.cc"
)
MAXIMUM_SEQUENCE_LENGTH = 256


class PretrainedModelError(RuntimeError):
    """Raised when a pinned model artifact or its runtime contract is invalid."""


@dataclass(frozen=True)
class Artifact:
    remote_path: str
    local_name: str
    sha256: str
    size: int


ARTIFACTS = (
    Artifact(
        "onnx/model.onnx",
        "model.onnx",
        "c01c3fb6f89996e15c1cb92ea3fa9cc3c76e9f385ed0b88ca71aebfad2be1547",
        90_430_986,
    ),
    Artifact(
        "vocab.txt",
        "vocab.txt",
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        231_508,
    ),
    Artifact(
        "tokenizer.json",
        "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        466_247,
    ),
    Artifact(
        "config.json",
        "config.json",
        "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
        612,
    ),
    Artifact(
        "1_Pooling/config.json",
        "pooling.json",
        "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
        190,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".deps/models/all-MiniLM-L6-v2-f7db80e"),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify existing artifacts and rebuild the manifest without network access",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Replace an existing artifact only when its pinned digest is wrong",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(path: Path, artifact: Artifact) -> None:
    if not path.is_file():
        raise PretrainedModelError(f"missing pinned artifact: {path}")
    size = path.stat().st_size
    if size != artifact.size:
        raise PretrainedModelError(
            f"{path}: expected {artifact.size} bytes, received {size}"
        )
    digest = sha256_file(path)
    if digest != artifact.sha256:
        raise PretrainedModelError(
            f"{path}: expected SHA-256 {artifact.sha256}, received {digest}"
        )


def tls_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download_artifact(output: Path, artifact: Artifact, repair: bool) -> None:
    destination = output / artifact.local_name
    if destination.exists():
        try:
            verify_artifact(destination, artifact)
            return
        except PretrainedModelError:
            if not repair:
                raise

    url = (
        f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/"
        f"{artifact.remote_path}?download=true"
    )
    partial = output / f".{artifact.local_name}.{os.getpid()}.partial"
    request = urllib.request.Request(
        url, headers={"User-Agent": "RepoRecall model fetcher/1"}
    )
    try:
        with urllib.request.urlopen(request, context=tls_context(), timeout=60) as response:
            with partial.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
        verify_artifact(partial, artifact)
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def validate_upstream_contract(output: Path) -> None:
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    pooling = json.loads((output / "pooling.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "bert" or config.get("hidden_size") != 384:
        raise PretrainedModelError("upstream model architecture no longer matches MiniLM")
    if config.get("max_position_embeddings") != 512:
        raise PretrainedModelError("upstream maximum position count changed")
    if pooling.get("pooling_mode_mean_tokens") is not True:
        raise PretrainedModelError("upstream sentence pooling is no longer masked mean pooling")
    if any(
        pooling.get(name) is True
        for name in (
            "pooling_mode_cls_token",
            "pooling_mode_max_tokens",
            "pooling_mode_mean_sqrt_len_tokens",
        )
    ):
        raise PretrainedModelError("upstream pooling enables an unsupported extra mode")


def reference_embedding(output: Path) -> tuple[list[int], list[float]]:
    try:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise PretrainedModelError(
            "reference generation requires the pinned model environment; run `make model-env`"
        ) from exc

    tokenizer = Tokenizer.from_file(str(output / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=MAXIMUM_SEQUENCE_LENGTH)
    encoded = tokenizer.encode(PARITY_TEXT)
    token_ids = list(encoded.ids)
    attention_mask = list(encoded.attention_mask)
    session = ort.InferenceSession(
        str(output / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    available_inputs = {value.name for value in session.get_inputs()}
    available_outputs = {value.name for value in session.get_outputs()}
    if available_inputs != {"input_ids", "attention_mask"}:
        raise PretrainedModelError(f"unexpected ONNX inputs: {sorted(available_inputs)}")
    if "token_embeddings" not in available_outputs:
        raise PretrainedModelError(f"unexpected ONNX outputs: {sorted(available_outputs)}")

    identifiers = np.asarray([token_ids], dtype=np.int64)
    mask = np.asarray([attention_mask], dtype=np.int64)
    token_embeddings = session.run(
        ["token_embeddings"],
        {"input_ids": identifiers, "attention_mask": mask},
    )[0]
    expanded_mask = mask[..., None].astype(np.float32)
    embedding = (token_embeddings * expanded_mask).sum(axis=1) / expanded_mask.sum(
        axis=1
    )
    embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
    return token_ids, [float(value) for value in embedding[0]]


def write_manifest(output: Path, token_ids: list[int], embedding: list[float]) -> Path:
    manifest = {
        "format_version": 2,
        "model_type": "pretrained_bert_mean_pooling",
        "model_file": "model.onnx",
        "model_sha256": ARTIFACTS[0].sha256,
        "vocabulary_file": "vocab.txt",
        "vocabulary_sha256": ARTIFACTS[1].sha256,
        "tokenizer_algorithm": "bert-wordpiece-uncased-v1",
        "input_ids_name": "input_ids",
        "attention_mask_name": "attention_mask",
        "output_name": "token_embeddings",
        "maximum_sequence_length": MAXIMUM_SEQUENCE_LENGTH,
        "output_dimensions": 384,
        "pad_token_id": 0,
        "unknown_token_id": 100,
        "classification_token_id": 101,
        "separator_token_id": 102,
        "output_normalized": True,
        "pooling": "attention-mask-mean-v1",
        "source_repository": MODEL_REPOSITORY,
        "source_revision": MODEL_REVISION,
        "source_license": MODEL_LICENSE,
        "parity_text": PARITY_TEXT,
        "parity_token_ids": token_ids,
        "parity_vector": embedding,
    }
    path = output / "manifest.json"
    temporary = output / f".manifest.{os.getpid()}.partial"
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def main() -> None:
    arguments = parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    for artifact in ARTIFACTS:
        if arguments.offline:
            verify_artifact(arguments.output / artifact.local_name, artifact)
        else:
            download_artifact(arguments.output, artifact, arguments.repair)
    validate_upstream_contract(arguments.output)
    token_ids, embedding = reference_embedding(arguments.output)
    manifest = write_manifest(arguments.output, token_ids, embedding)
    print(
        json.dumps(
            {
                "model": MODEL_REPOSITORY,
                "revision": MODEL_REVISION,
                "manifest": str(manifest),
                "dimensions": len(embedding),
                "parity_tokens": len(token_ids),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
