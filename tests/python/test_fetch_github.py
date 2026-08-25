from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = PROJECT_ROOT / "tools" / "python" / "fetch_github.py"
SPEC = importlib.util.spec_from_file_location("fetch_github", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {MODULE_PATH}")
fetch_github = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fetch_github
SPEC.loader.exec_module(fetch_github)


class GitHubAcquisitionTests(unittest.TestCase):
    def test_optional_header_integer_is_defensive(self) -> None:
        self.assertEqual(fetch_github.optional_header_integer("42"), 42)
        self.assertIsNone(fetch_github.optional_header_integer("unknown"))
        self.assertIsNone(fetch_github.optional_header_integer(None))

    def test_next_link_parses_pagination_header(self) -> None:
        header = (
            '<https://api.github.com/items?page=2>; rel="next", '
            '<https://api.github.com/items?page=4>; rel="last"'
        )
        self.assertEqual(fetch_github.next_link(header), "https://api.github.com/items?page=2")

    def test_timeline_extracts_same_repository_pull_and_closing_commit(self) -> None:
        events = [
            {
                "event": "cross-referenced",
                "source": {
                    "issue": {
                        "number": 41,
                        "repository_url": "https://api.github.com/repos/demo/project",
                        "pull_request": {"url": "https://api.github.com/repos/demo/project/pulls/41"},
                    }
                },
            },
            {
                "event": "cross-referenced",
                "source": {
                    "issue": {
                        "number": 99,
                        "repository_url": "https://api.github.com/repos/other/project",
                        "pull_request": {"url": "ignored"},
                    }
                },
            },
            {"event": "closed", "commit_id": "abc123"},
        ]
        pulls, commits = fetch_github.extract_timeline_references(events, "demo/project")
        self.assertEqual(pulls, {41})
        self.assertEqual(commits, {"abc123"})

    def test_pull_must_close_issue_or_match_merge_commit(self) -> None:
        self.assertTrue(
            fetch_github.pull_closes_issue(
                {"title": "Fixes #17", "body": "", "merge_commit_sha": "different"},
                17,
                {"closing-sha"},
            )
        )
        self.assertTrue(
            fetch_github.pull_closes_issue(
                {"title": "Improve parser", "body": "", "merge_commit_sha": "closing-sha"},
                17,
                {"closing-sha"},
            )
        )
        self.assertFalse(
            fetch_github.pull_closes_issue(
                {"title": "Related to #17", "body": "", "merge_commit_sha": "different"},
                17,
                {"closing-sha"},
            )
        )

    def test_closing_references_reject_other_repositories(self) -> None:
        text = "Fixes #12; resolves demo/project#13; closes other/project#14"
        self.assertEqual(
            fetch_github.extract_closing_issue_numbers(text, "demo/project"),
            {12, 13},
        )

    def test_closing_pull_collection_uses_explicit_links(self) -> None:
        class FakeClient:
            def paginate_items(self, path, parameters, item_key):
                self.search = (path, parameters, item_key)
                yield {
                    "number": 40,
                    "title": "Respect parser input boundaries",
                    "body": "Fixes #4",
                    "updated_at": "2026-01-02T00:00:00Z",
                    "closed_at": "2026-01-02T00:00:00Z",
                    "html_url": "https://github.com/demo/project/pull/40",
                    "pull_request": {"merged_at": "2026-01-02T00:00:00Z"},
                }

            def get(self, path, parameters=None):
                del parameters
                self.issue_path = path
                return (
                    {
                        "number": 4,
                        "title": "Parser reads beyond a bounded input buffer",
                        "body": "A detailed reproducer and expected behavior. " + "x" * 80,
                        "state_reason": "completed",
                        "created_at": "2026-01-01T00:00:00Z",
                    },
                    None,
                )

        client = FakeClient()
        issues, fixes, stats = fetch_github.collect_repository(
            client,
            "demo/project",
            max_issues=10,
            max_pairs=5,
            min_issue_characters=40,
            discovery="closing-pulls",
        )
        self.assertEqual([issue["number"] for issue in issues], [4])
        self.assertEqual([fix["id"] for fix in fixes], ["pr:demo/project:40"])
        self.assertEqual(fixes[0]["files"], [])
        self.assertEqual(stats["issues_captured"], 1)
        self.assertIn("linked:issue", client.search[1]["q"])
        self.assertTrue(client.issue_path.endswith("/issues/4"))

    def test_closing_pull_collection_skips_existing_before_fetch(self) -> None:
        class FakeClient:
            def paginate_items(self, path, parameters, item_key):
                del path, parameters, item_key
                yield {
                    "number": 40,
                    "title": "Fix parser",
                    "body": "Fixes #4",
                    "closed_at": "2026-01-02T00:00:00Z",
                    "pull_request": {"merged_at": "2026-01-02T00:00:00Z"},
                }

            def get(self, path, parameters=None):
                raise AssertionError((path, parameters))

        issues, fixes, stats = fetch_github.collect_repository(
            FakeClient(),
            "demo/project",
            max_issues=10,
            discovery="closing-pulls",
            excluded_issue_ids={"issue:demo/project:4"},
        )
        self.assertEqual(issues, [])
        self.assertEqual(fixes, [])
        self.assertEqual(stats["skipped_existing"], 1)

    def test_collection_filters_low_quality_issues_and_records_provenance_counts(self) -> None:
        class FakeClient:
            def paginate(self, path: str, parameters: dict[str, object] | None = None):
                del parameters
                if path.endswith("/issues"):
                    yield {
                        "number": 1,
                        "title": "A pull request",
                        "body": "ignored",
                        "pull_request": {},
                    }
                    yield {
                        "number": 2,
                        "title": "Closed without a fix",
                        "body": "x" * 100,
                        "state_reason": "not_planned",
                    }
                    yield {
                        "number": 3,
                        "title": "Too short",
                        "body": "tiny",
                        "state_reason": "completed",
                    }
                    yield {
                        "number": 4,
                        "title": "Parser reads beyond a bounded input buffer",
                        "body": "A detailed reproducer and expected behavior. " + "x" * 80,
                        "state_reason": "completed",
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                elif path.endswith("/issues/4/timeline"):
                    yield {
                        "event": "cross-referenced",
                        "source": {
                            "issue": {
                                "number": 40,
                                "repository_url": "https://api.github.com/repos/demo/project",
                                "pull_request": {},
                            }
                        },
                    }
                elif path.endswith("/pulls/40/files"):
                    yield {"filename": "src/parser.cpp"}

            def get(self, path: str, parameters: dict[str, object] | None = None):
                del parameters
                if path.endswith("/pulls/40"):
                    return (
                        {
                            "title": "Fixes #4 by respecting the input length",
                            "body": "Add a boundary check.",
                            "merged_at": "2026-01-02T00:00:00Z",
                            "updated_at": "2026-01-02T00:00:00Z",
                            "merge_commit_sha": "abc",
                            "html_url": "https://github.com/demo/project/pull/40",
                        },
                        None,
                    )
                raise AssertionError(path)

        issues, fixes, stats = fetch_github.collect_repository(
            FakeClient(), "demo/project", max_issues=10, max_pairs=5, min_issue_characters=40
        )
        self.assertEqual([issue["number"] for issue in issues], [4])
        self.assertEqual([fix["id"] for fix in fixes], ["pr:demo/project:40"])
        self.assertEqual(stats["issues_considered"], 3)
        self.assertEqual(stats["issues_captured"], 1)
        self.assertEqual(stats["skipped_not_completed"], 1)
        self.assertEqual(stats["skipped_short"], 1)
        self.assertEqual(stats["pull_request_fixes"], 1)


if __name__ == "__main__":
    unittest.main()
