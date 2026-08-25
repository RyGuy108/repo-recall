from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = PROJECT_ROOT / "tools" / "python" / "build_corpus.py"
SPEC = importlib.util.spec_from_file_location("build_corpus", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {MODULE_PATH}")
build_corpus = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_corpus
SPEC.loader.exec_module(build_corpus)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


class CorpusBuilderTests(unittest.TestCase):
    def test_query_sanitization_removes_direct_answer_leakage(self) -> None:
        issue = build_corpus.Issue(
            identifier="issue:demo:10",
            repository="demo/repo",
            number=10,
            title="Failure fixed by #91",
            body="Details at https://github.com/demo/repo/pull/91 and issue:demo:10",
            created_at="2026-01-01T00:00:00Z",
            linked_fix_ids=("pr:demo:91",),
        )
        fix = build_corpus.Fix(
            identifier="pr:demo:91",
            repository="demo/repo",
            kind="pull_request",
            number=91,
            title="Fix",
            body="Body",
            created_at="2026-01-02T00:00:00Z",
            files=(),
            url="https://github.com/demo/repo/pull/91",
        )
        sanitized = build_corpus.sanitize_query(issue, [fix])
        self.assertNotIn("#91", sanitized)
        self.assertNotIn("github.com", sanitized)
        self.assertNotIn("issue:demo:10", sanitized)

    def test_split_assignment_is_chronological_and_holds_out_repository(self) -> None:
        records = []
        for number in range(1, 5):
            records.append(
                {
                    "id": f"issue:a:{number}",
                    "repository": "demo/a",
                    "number": number,
                    "title": f"Issue {number}",
                    "body": "body",
                    "created_at": f"2026-0{number}-01T00:00:00Z",
                    "linked_fix_ids": [f"fix:a:{number}"],
                }
            )
        records.append(
            {
                "id": "issue:b:1",
                "repository": "demo/b",
                "number": 1,
                "title": "Held out",
                "body": "body",
                "created_at": "2026-01-01T00:00:00Z",
                "linked_fix_ids": ["fix:b:1"],
            }
        )
        issues = build_corpus.parse_issues(records)
        splits = build_corpus.assign_splits(issues, {"demo/b"}, 0.70, 0.15)
        self.assertEqual(splits["issue:a:1"], "train")
        self.assertEqual(splits["issue:a:3"], "validation")
        self.assertEqual(splits["issue:a:4"], "test")
        self.assertEqual(splits["issue:b:1"], "repo_holdout")

    def test_split_assignment_keeps_shared_fixes_together(self) -> None:
        records = []
        for number, fix_id in ((1, "fix:shared"), (2, "fix:shared"), (3, "fix:three"), (4, "fix:four")):
            records.append(
                {
                    "id": f"issue:demo:{number}",
                    "repository": "demo/project",
                    "number": number,
                    "title": f"Issue {number}",
                    "body": f"distinct body {number}",
                    "created_at": f"2026-0{number}-01T00:00:00Z",
                    "linked_fix_ids": [fix_id],
                }
            )
        issues = build_corpus.parse_issues(records)
        splits = build_corpus.assign_splits(issues, set(), 0.70, 0.15)
        self.assertEqual(splits["issue:demo:1"], splits["issue:demo:2"])
        memberships: dict[str, set[str]] = {}
        for issue in issues:
            for fix_id in issue.linked_fix_ids:
                memberships.setdefault(fix_id, set()).add(splits[issue.identifier])
        self.assertTrue(all(len(values) == 1 for values in memberships.values()))

    def test_sample_build_is_complete_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "corpus"
            arguments = argparse.Namespace(
                issues=PROJECT_ROOT / "data" / "sample" / "raw" / "issues.jsonl",
                fixes=PROJECT_ROOT / "data" / "sample" / "raw" / "fixes.jsonl",
                output_dir=output,
                holdout_repository=["demo/scheduler"],
                train_ratio=0.70,
                validation_ratio=0.15,
                embedding_provider="hashing",
                embedding_dimensions=32,
                embedding_model="unused",
                overwrite=False,
            )
            manifest = build_corpus.build_corpus(arguments)
            self.assertEqual(manifest["counts"]["documents"], 12)
            self.assertEqual(manifest["counts"]["queries"], 12)
            self.assertEqual(manifest["counts"]["splits"]["repo_holdout"], 4)
            self.assertEqual(manifest["leakage_audit"]["cross_split_fixes"], 0)
            self.assertEqual(manifest["leakage_audit"]["cross_split_exact_queries"], 0)
            self.assertTrue((output / "document_vectors.tsv").is_file())
            self.assertTrue((output / "query_vectors.tsv").is_file())

            queries = read_tsv(output / "queries.tsv")
            self.assertEqual(len(queries), 12)
            self.assertTrue(all(query["relevant_ids"] for query in queries))
            self.assertEqual(
                {query["split"] for query in queries if query["repository"] == "demo/scheduler"},
                {"repo_holdout"},
            )

            first_manifest = (output / "manifest.json").read_bytes()
            arguments.overwrite = True
            build_corpus.build_corpus(arguments)
            self.assertEqual(first_manifest, (output / "manifest.json").read_bytes())

    def test_unknown_fix_is_rejected(self) -> None:
        issue = {
            "id": "issue:demo:1",
            "repository": "demo/repo",
            "number": 1,
            "title": "Issue",
            "body": "body",
            "created_at": "2026-01-01T00:00:00Z",
            "linked_fix_ids": ["missing"],
        }
        fix = {
            "id": "fix:demo:2",
            "repository": "demo/repo",
            "kind": "commit",
            "title": "Fix",
            "body": "body",
            "created_at": "2026-01-02T00:00:00Z",
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            issues_path = root / "issues.jsonl"
            fixes_path = root / "fixes.jsonl"
            issues_path.write_text(json.dumps(issue) + "\n", encoding="utf-8")
            fixes_path.write_text(json.dumps(fix) + "\n", encoding="utf-8")
            arguments = argparse.Namespace(
                issues=issues_path,
                fixes=fixes_path,
                output_dir=root / "output",
                holdout_repository=[],
                train_ratio=0.70,
                validation_ratio=0.15,
                embedding_provider="none",
                embedding_dimensions=32,
                embedding_model="unused",
                overwrite=False,
            )
            with self.assertRaisesRegex(build_corpus.CorpusError, "unknown fix"):
                build_corpus.build_corpus(arguments)


if __name__ == "__main__":
    unittest.main()
