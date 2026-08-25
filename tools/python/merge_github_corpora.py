#!/usr/bin/env python3
"""Merge independently acquired GitHub JSONL batches without losing provenance."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from build_corpus import file_sha256, read_jsonl


class MergeError(RuntimeError):
    """Raised when source acquisitions cannot be merged safely."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issues", type=Path, action="append", required=True)
    parser.add_argument("--fixes", type=Path, action="append", required=True)
    parser.add_argument("--acquisition", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def merge_records(paths: list[Path], label: str) -> list[dict[str, object]]:
    records_by_id: dict[str, dict[str, object]] = {}
    for path in paths:
        for record in read_jsonl(path):
            identifier = record.get("id")
            if not isinstance(identifier, str) or not identifier:
                raise MergeError(f"{path}: {label} record is missing a string id")
            previous = records_by_id.get(identifier)
            if previous is not None and previous != record:
                raise MergeError(f"conflicting {label} record: {identifier}")
            records_by_id[identifier] = record
    return [records_by_id[key] for key in sorted(records_by_id)]


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def main() -> None:
    arguments = parse_args()
    all_inputs = [*arguments.issues, *arguments.fixes, *arguments.acquisition]
    for path in all_inputs:
        if not path.is_file():
            raise MergeError(f"missing source artifact: {path}")
    if arguments.output_dir.exists():
        if not arguments.overwrite:
            raise MergeError(f"output directory already exists: {arguments.output_dir}")
        shutil.rmtree(arguments.output_dir)
    arguments.output_dir.mkdir(parents=True)

    issues = merge_records(arguments.issues, "issue")
    fixes = merge_records(arguments.fixes, "fix")
    known_fixes = {str(record["id"]) for record in fixes}
    for issue in issues:
        linked = issue.get("linked_fix_ids")
        if not isinstance(linked, list) or not linked or not set(linked).issubset(known_fixes):
            raise MergeError(f"issue {issue.get('id')} references an unknown merged fix")

    issues_path = arguments.output_dir / "issues.jsonl"
    fixes_path = arguments.output_dir / "fixes.jsonl"
    write_jsonl(issues_path, issues)
    write_jsonl(fixes_path, fixes)
    manifest = {
        "format_version": 1,
        "kind": "merged_github_acquisitions",
        "counts": {"issues": len(issues), "fixes": len(fixes)},
        "sources": {
            "issues": [
                {"path": str(path), "sha256": file_sha256(path)}
                for path in arguments.issues
            ],
            "fixes": [
                {"path": str(path), "sha256": file_sha256(path)}
                for path in arguments.fixes
            ],
            "acquisition_manifests": [
                {"path": str(path), "sha256": file_sha256(path)}
                for path in arguments.acquisition
            ],
        },
        "outputs": {
            "issues.jsonl": {"sha256": file_sha256(issues_path)},
            "fixes.jsonl": {"sha256": file_sha256(fixes_path)},
        },
    }
    (arguments.output_dir / "merge-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
