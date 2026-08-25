#!/usr/bin/env python3
"""Build a versioned RepoRecall corpus from normalized issue and fix JSONL files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence


FORMAT_VERSION = 1
GITHUB_LINK_PATTERN = re.compile(
    r"https?://github\.com/[^\s/]+/[^\s/]+/(?:issues|pull)/\d+", re.IGNORECASE
)


class CorpusError(ValueError):
    """Raised when the source corpus violates the RepoRecall contract."""


@dataclass(frozen=True)
class Issue:
    identifier: str
    repository: str
    number: int
    title: str
    body: str
    created_at: str
    linked_fix_ids: tuple[str, ...]


@dataclass(frozen=True)
class Fix:
    identifier: str
    repository: str
    kind: str
    number: int | None
    title: str
    body: str
    created_at: str
    files: tuple[str, ...]
    url: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issues", type=Path, required=True, help="Normalized issues JSONL")
    parser.add_argument("--fixes", type=Path, required=True, help="Normalized fixes JSONL")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--holdout-repository",
        action="append",
        default=[],
        help="Repository assigned entirely to repo_holdout; may be repeated",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument(
        "--embedding-provider",
        choices=("none", "hashing", "sentence-transformers"),
        default="none",
    )
    parser.add_argument("--embedding-dimensions", type=int, default=256)
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise CorpusError(f"{path}:{line_number}: each line must be a JSON object")
            records.append(value)
    return records


def required_string(record: dict[str, object], key: str, source: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CorpusError(f"{source}: {key!r} must be a non-empty string")
    return value.strip()


def optional_string(record: dict[str, object], key: str) -> str:
    value = record.get(key, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise CorpusError(f"{key!r} must be a string when present")
    return value.strip()


def string_list(record: dict[str, object], key: str, source: str) -> tuple[str, ...]:
    value = record.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CorpusError(f"{source}: {key!r} must be a list of strings")
    return tuple(item.strip() for item in value if item.strip())


def integer(record: dict[str, object], key: str, source: str) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CorpusError(f"{source}: {key!r} must be a positive integer")
    return value


def optional_integer(record: dict[str, object], key: str, source: str) -> int | None:
    value = record.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CorpusError(f"{source}: {key!r} must be a positive integer when present")
    return value


def validated_timestamp(value: str, source: str) -> str:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise CorpusError(f"{source}: invalid ISO-8601 timestamp {value!r}") from exc
    return value


def parse_issues(records: Iterable[dict[str, object]]) -> list[Issue]:
    issues: list[Issue] = []
    seen: set[str] = set()
    for index, record in enumerate(records, start=1):
        source = f"issue record {index}"
        identifier = required_string(record, "id", source)
        if identifier in seen:
            raise CorpusError(f"duplicate issue id: {identifier}")
        seen.add(identifier)
        linked = string_list(record, "linked_fix_ids", source)
        if not linked:
            raise CorpusError(f"{source}: at least one linked_fix_id is required")
        issues.append(
            Issue(
                identifier=identifier,
                repository=required_string(record, "repository", source),
                number=integer(record, "number", source),
                title=required_string(record, "title", source),
                body=optional_string(record, "body"),
                created_at=validated_timestamp(required_string(record, "created_at", source), source),
                linked_fix_ids=linked,
            )
        )
    return issues


def parse_fixes(records: Iterable[dict[str, object]]) -> list[Fix]:
    fixes: list[Fix] = []
    seen: set[str] = set()
    for index, record in enumerate(records, start=1):
        source = f"fix record {index}"
        identifier = required_string(record, "id", source)
        if identifier in seen:
            raise CorpusError(f"duplicate fix id: {identifier}")
        seen.add(identifier)
        fixes.append(
            Fix(
                identifier=identifier,
                repository=required_string(record, "repository", source),
                kind=required_string(record, "kind", source),
                number=optional_integer(record, "number", source),
                title=required_string(record, "title", source),
                body=optional_string(record, "body"),
                created_at=validated_timestamp(required_string(record, "created_at", source), source),
                files=string_list(record, "files", source),
                url=optional_string(record, "url"),
            )
        )
    return fixes


def normalize_text(*parts: str) -> str:
    joined = " ".join(part for part in parts if part)
    return " ".join(joined.replace("\r", " ").replace("\n", " ").split())


def sanitize_query(issue: Issue, linked_fixes: Sequence[Fix]) -> str:
    text = normalize_text(issue.title, issue.body)
    text = GITHUB_LINK_PATTERN.sub(" ", text)
    text = re.sub(rf"(?i)(?:#|GH-)\s*{issue.number}\b", " ", text)

    leak_tokens = {issue.identifier}
    for fix in linked_fixes:
        leak_tokens.add(fix.identifier)
        if fix.number is not None:
            text = re.sub(rf"(?i)(?:#|GH-)\s*{fix.number}\b", " ", text)
        if fix.url:
            text = text.replace(fix.url, " ")

    for token in sorted(leak_tokens, key=len, reverse=True):
        text = re.sub(re.escape(token), " ", text, flags=re.IGNORECASE)
    return normalize_text(text)


def assign_splits(
    issues: Sequence[Issue],
    holdout_repositories: set[str],
    train_ratio: float,
    validation_ratio: float,
) -> dict[str, str]:
    if not 0.0 < train_ratio < 1.0:
        raise CorpusError("train_ratio must be between zero and one")
    if not 0.0 <= validation_ratio < 1.0:
        raise CorpusError("validation_ratio must be between zero and one")
    if train_ratio + validation_ratio >= 1.0:
        raise CorpusError("train_ratio + validation_ratio must be less than one")

    by_repository: dict[str, list[Issue]] = defaultdict(list)
    for issue in issues:
        by_repository[issue.repository].append(issue)

    assignments: dict[str, str] = {}
    for repository, group in sorted(by_repository.items()):
        ordered = sorted(group, key=lambda item: (item.created_at, item.identifier))
        if repository in holdout_repositories:
            assignments.update({issue.identifier: "repo_holdout" for issue in ordered})
            continue

        parent = list(range(len(ordered)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        first_issue_by_fix: dict[str, int] = {}
        first_issue_by_text: dict[str, int] = {}
        for index, issue in enumerate(ordered):
            for fix_id in issue.linked_fix_ids:
                previous = first_issue_by_fix.setdefault(fix_id, index)
                union(index, previous)
            normalized_source = normalize_text(issue.title, issue.body).casefold()
            if normalized_source:
                previous = first_issue_by_text.setdefault(normalized_source, index)
                union(index, previous)

        components: dict[int, list[Issue]] = defaultdict(list)
        for index, issue in enumerate(ordered):
            components[find(index)].append(issue)
        ordered_groups = sorted(
            (
                sorted(component, key=lambda item: (item.created_at, item.identifier))
                for component in components.values()
            ),
            key=lambda component: (component[0].created_at, component[0].identifier),
        )

        count = len(ordered_groups)
        if count == 1:
            train_count, validation_count = 1, 0
        elif count == 2:
            train_count, validation_count = 1, 0
        else:
            train_count = max(1, math.floor(count * train_ratio))
            validation_count = max(1, math.floor(count * validation_ratio))
            if train_count + validation_count >= count:
                train_count = count - 2
                validation_count = 1

        for position, component in enumerate(ordered_groups):
            if position < train_count:
                split = "train"
            elif position < train_count + validation_count:
                split = "validation"
            else:
                split = "test"
            for issue in component:
                assignments[issue.identifier] = split
    return assignments


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    token: list[str] = []
    previous = ""
    for character in text:
        is_lower = "a" <= character <= "z"
        is_upper = "A" <= character <= "Z"
        is_digit = "0" <= character <= "9"
        if not (is_lower or is_upper or is_digit):
            if token:
                tokens.append("".join(token))
                token = []
            previous = ""
            continue
        if is_upper and previous and "a" <= previous <= "z" and token:
            tokens.append("".join(token))
            token = []
        token.append(character.lower())
        previous = character
    if token:
        tokens.append("".join(token))
    return tokens


def fnv1a_64(value: str) -> int:
    result = 14695981039346656037
    for byte in value.encode("utf-8"):
        result ^= byte
        result = (result * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return result


def hashing_embedding(text: str, dimensions: int) -> list[float]:
    if dimensions <= 0:
        raise CorpusError("embedding dimensions must be positive")
    vector = [0.0] * dimensions
    terms = tokenize(text)
    features = list(terms)
    features.extend(f"{left}::{right}" for left, right in zip(terms, terms[1:]))
    for feature in features:
        digest = fnv1a_64(feature)
        bucket = digest % dimensions
        sign = 1.0 if digest & (1 << 63) else -1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        return [value / norm for value in vector]
    if text:
        vector[fnv1a_64(text) % dimensions] = 1.0
    return vector


def sentence_transformer_embeddings(texts: Sequence[str], model_name: str) -> list[list[float]]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise CorpusError(
            "sentence-transformers is not installed; install it or use --embedding-provider hashing"
        ) from exc
    model = SentenceTransformer(model_name)
    encoded = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=True)
    return [[float(value) for value in row] for row in encoded]


def write_tsv(path: Path, version_header: str, header: Sequence[str], rows: Iterable[Sequence[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(f"# {version_header}\n")
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_vectors(path: Path, identifiers: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
    if len(identifiers) != len(vectors):
        raise CorpusError("vector identifier and value counts differ")
    dimensions = len(vectors[0]) if vectors else 0
    if any(len(vector) != dimensions for vector in vectors):
        raise CorpusError("all embeddings must have the same dimensions")
    rows = ([identifier, *(format(value, ".9g") for value in vector)] for identifier, vector in zip(identifiers, vectors))
    write_tsv(
        path,
        f"reporecall-vectors-v{FORMAT_VERSION} dimensions={dimensions}",
        ["id", *(f"v{index}" for index in range(dimensions))],
        rows,
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_corpus(args: argparse.Namespace) -> dict[str, object]:
    issues = parse_issues(read_jsonl(args.issues))
    fixes = parse_fixes(read_jsonl(args.fixes))
    fix_by_id = {fix.identifier: fix for fix in fixes}

    for issue in issues:
        for fix_id in issue.linked_fix_ids:
            fix = fix_by_id.get(fix_id)
            if fix is None:
                raise CorpusError(f"issue {issue.identifier} links to unknown fix {fix_id}")
            if fix.repository != issue.repository:
                raise CorpusError(
                    f"issue {issue.identifier} and fix {fix_id} belong to different repositories"
                )

    if args.output_dir.exists():
        if not args.overwrite:
            raise CorpusError(f"output directory already exists: {args.output_dir}")
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)

    assignments = assign_splits(
        issues,
        set(args.holdout_repository),
        args.train_ratio,
        args.validation_ratio,
    )

    ordered_fixes = sorted(fixes, key=lambda item: item.identifier)
    query_rows: list[list[str]] = []
    query_texts: list[str] = []
    ordered_issues = sorted(issues, key=lambda item: item.identifier)
    for issue in ordered_issues:
        linked_fixes = [fix_by_id[fix_id] for fix_id in issue.linked_fix_ids]
        query_text = sanitize_query(issue, linked_fixes)
        if not query_text:
            raise CorpusError(f"issue {issue.identifier} has no text after leakage removal")
        query_texts.append(query_text)
        query_rows.append(
            [
                issue.identifier,
                assignments[issue.identifier],
                issue.repository,
                issue.created_at,
                query_text,
                ",".join(issue.linked_fix_ids),
            ]
        )

    document_texts = [normalize_text(fix.title, fix.body, " ".join(fix.files)) for fix in ordered_fixes]
    write_tsv(
        args.output_dir / "documents.tsv",
        f"reporecall-documents-v{FORMAT_VERSION}",
        ["id", "kind", "repository", "timestamp", "title", "text", "files", "url"],
        (
            [
                fix.identifier,
                fix.kind,
                fix.repository,
                fix.created_at,
                normalize_text(fix.title),
                text,
                ",".join(fix.files),
                fix.url,
            ]
            for fix, text in zip(ordered_fixes, document_texts)
        ),
    )
    write_tsv(
        args.output_dir / "queries.tsv",
        f"reporecall-queries-v{FORMAT_VERSION}",
        ["id", "split", "repository", "timestamp", "text", "relevant_ids"],
        query_rows,
    )

    embedding_dimensions: int | None = None
    if args.embedding_provider != "none":
        if args.embedding_provider == "hashing":
            document_vectors = [hashing_embedding(text, args.embedding_dimensions) for text in document_texts]
            query_vectors = [hashing_embedding(text, args.embedding_dimensions) for text in query_texts]
        else:
            all_vectors = sentence_transformer_embeddings(
                [*document_texts, *query_texts], args.embedding_model
            )
            document_vectors = all_vectors[: len(document_texts)]
            query_vectors = all_vectors[len(document_texts) :]
        embedding_dimensions = len(document_vectors[0]) if document_vectors else 0
        write_vectors(
            args.output_dir / "document_vectors.tsv",
            [fix.identifier for fix in ordered_fixes],
            document_vectors,
        )
        write_vectors(
            args.output_dir / "query_vectors.tsv",
            [issue.identifier for issue in ordered_issues],
            query_vectors,
        )

    split_counts = Counter(assignments.values())
    linked_document_ids = {
        fix_id for issue in ordered_issues for fix_id in issue.linked_fix_ids
    }
    splits_by_fix: dict[str, set[str]] = defaultdict(set)
    splits_by_query_text: dict[str, set[str]] = defaultdict(set)
    for issue, query_text in zip(ordered_issues, query_texts):
        split = assignments[issue.identifier]
        for fix_id in issue.linked_fix_ids:
            splits_by_fix[fix_id].add(split)
        splits_by_query_text[query_text.casefold()].add(split)
    cross_split_fixes = sorted(
        fix_id for fix_id, splits in splits_by_fix.items() if len(splits) > 1
    )
    cross_split_queries = sorted(
        text for text, splits in splits_by_query_text.items() if len(splits) > 1
    )
    if cross_split_fixes or cross_split_queries:
        raise CorpusError(
            "split leakage audit failed: "
            f"{len(cross_split_fixes)} fixes and {len(cross_split_queries)} exact queries cross splits"
        )
    manifest: dict[str, object] = {
        "format_version": FORMAT_VERSION,
        "sources": {
            "issues": {"path": args.issues.name, "sha256": file_sha256(args.issues)},
            "fixes": {"path": args.fixes.name, "sha256": file_sha256(args.fixes)},
        },
        "counts": {
            "documents": len(ordered_fixes),
            "linked_documents": len(linked_document_ids),
            "distractor_documents": len(ordered_fixes) - len(linked_document_ids),
            "queries": len(ordered_issues),
            "repositories": len({issue.repository for issue in issues}),
            "splits": dict(sorted(split_counts.items())),
        },
        "split_policy": {
            "kind": "chronological_grouped_with_repository_holdout",
            "train_ratio": args.train_ratio,
            "validation_ratio": args.validation_ratio,
            "holdout_repositories": sorted(set(args.holdout_repository)),
            "grouped_by": ["linked_fix", "exact_source_query"],
        },
        "leakage_audit": {
            "cross_split_fixes": len(cross_split_fixes),
            "cross_split_exact_queries": len(cross_split_queries),
        },
        "embeddings": {
            "provider": args.embedding_provider,
            "model": args.embedding_model if args.embedding_provider == "sentence-transformers" else None,
            "algorithm": "fnv1a64-token-bigram-v1" if args.embedding_provider == "hashing" else None,
            "dimensions": embedding_dimensions,
            "normalized": args.embedding_provider != "none",
        },
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def main() -> int:
    args = parse_args()
    try:
        manifest = build_corpus(args)
    except (CorpusError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(manifest["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
