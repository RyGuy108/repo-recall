#!/usr/bin/env python3
"""Fetch high-confidence GitHub issue-to-fix pairs into RepoRecall's normalized JSONL schema."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from datetime import datetime, timezone
from typing import Iterable, Iterator


API_ROOT = "https://api.github.com"
API_VERSION = "2026-03-10"
CLOSING_REFERENCE = re.compile(
    r"(?i)\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?[ \t]+"
    r"(?:(?P<repository>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?#(?P<number>\d+)\b"
)


class FetchError(RuntimeError):
    """Raised when GitHub acquisition cannot safely continue."""


class GitHubClient:
    def __init__(self, token: str | None) -> None:
        self.headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "RepoRecall-corpus-builder/0.1",
        }
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        verify_paths = ssl.get_default_verify_paths()
        fallback_ca_bundle = Path("/etc/ssl/cert.pem")
        if verify_paths.cafile is None and fallback_ca_bundle.is_file():
            self.ssl_context = ssl.create_default_context(cafile=str(fallback_ca_bundle))
        else:
            self.ssl_context = ssl.create_default_context()
        self.authenticated = bool(token)
        self.request_count = 0
        self.rate_limit_remaining: int | None = None
        self.rate_limit_limit: int | None = None
        self.rate_limit_reset: str | None = None

    def get(self, path_or_url: str, parameters: dict[str, object] | None = None) -> tuple[object, str | None]:
        if path_or_url.startswith("https://"):
            url = path_or_url
        else:
            url = API_ROOT + path_or_url
        if parameters:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(parameters)
        request = urllib.request.Request(url, headers=self.headers)
        self.request_count += 1
        try:
            with urllib.request.urlopen(request, timeout=30, context=self.ssl_context) as response:
                self.rate_limit_remaining = optional_header_integer(
                    response.headers.get("X-RateLimit-Remaining")
                )
                self.rate_limit_limit = optional_header_integer(
                    response.headers.get("X-RateLimit-Limit")
                )
                self.rate_limit_reset = response.headers.get("X-RateLimit-Reset")
                payload = json.loads(response.read().decode("utf-8"))
                return payload, next_link(response.headers.get("Link"))
        except urllib.error.HTTPError as exc:
            remaining = exc.headers.get("X-RateLimit-Remaining", "unknown")
            reset = exc.headers.get("X-RateLimit-Reset", "unknown")
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("message", exc.reason)
            except (json.JSONDecodeError, UnicodeDecodeError):
                detail = exc.reason
            raise FetchError(
                f"GitHub API returned {exc.code}: {detail}; rate-limit remaining={remaining}, reset={reset}"
            ) from exc
        except urllib.error.URLError as exc:
            raise FetchError(f"GitHub request failed: {exc.reason}") from exc

    def paginate(self, path: str, parameters: dict[str, object] | None = None) -> Iterator[dict[str, object]]:
        next_url: str | None = path
        next_parameters = parameters
        while next_url:
            payload, next_url = self.get(next_url, next_parameters)
            next_parameters = None
            if not isinstance(payload, list):
                raise FetchError("expected a paginated GitHub response to be a list")
            for item in payload:
                if isinstance(item, dict):
                    yield item

    def paginate_items(
        self,
        path: str,
        parameters: dict[str, object],
        item_key: str,
    ) -> Iterator[dict[str, object]]:
        next_url: str | None = path
        next_parameters: dict[str, object] | None = parameters
        while next_url:
            payload, next_url = self.get(next_url, next_parameters)
            next_parameters = None
            items = payload.get(item_key) if isinstance(payload, dict) else None
            if not isinstance(items, list):
                raise FetchError(f"expected GitHub response field {item_key!r} to be a list")
            for item in items:
                if isinstance(item, dict):
                    yield item


def optional_header_integer(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def next_link(header: str | None) -> str | None:
    if not header:
        return None
    for section in header.split(","):
        url_part, *attributes = section.split(";")
        if any('rel="next"' in attribute for attribute in attributes):
            return url_part.strip().removeprefix("<").removesuffix(">")
    return None


def parse_repository(value: str) -> tuple[str, str]:
    parts = value.strip().split("/")
    if len(parts) != 2 or not all(parts):
        raise FetchError(f"repository must have owner/name form: {value!r}")
    return parts[0], parts[1]


def extract_timeline_references(
    events: Iterable[dict[str, object]], repository: str
) -> tuple[set[int], set[str]]:
    pull_numbers: set[int] = set()
    closing_commits: set[str] = set()
    expected_repository_url = f"{API_ROOT}/repos/{repository}"
    for event in events:
        event_kind = event.get("event")
        commit_id = event.get("commit_id")
        if event_kind == "closed" and isinstance(commit_id, str) and commit_id:
            closing_commits.add(commit_id)
        if event_kind != "cross-referenced":
            continue
        source = event.get("source")
        source_issue = source.get("issue") if isinstance(source, dict) else None
        if not isinstance(source_issue, dict) or not isinstance(source_issue.get("pull_request"), dict):
            continue
        repository_url = source_issue.get("repository_url")
        if repository_url != expected_repository_url:
            continue
        number = source_issue.get("number")
        if isinstance(number, int) and not isinstance(number, bool) and number > 0:
            pull_numbers.add(number)
    return pull_numbers, closing_commits


def extract_closing_issue_numbers(text: str, repository: str) -> set[int]:
    """Return same-repository issues targeted by GitHub closing-keyword syntax."""
    numbers: set[int] = set()
    for match in CLOSING_REFERENCE.finditer(text):
        referenced_repository = match.group("repository")
        if referenced_repository is not None and referenced_repository.casefold() != repository.casefold():
            continue
        numbers.add(int(match.group("number")))
    return numbers


def pull_closes_issue(
    pull: dict[str, object],
    issue_number: int,
    closing_commits: set[str],
    repository: str = "",
) -> bool:
    merge_commit_sha = pull.get("merge_commit_sha")
    if isinstance(merge_commit_sha, str) and merge_commit_sha in closing_commits:
        return True
    text = " ".join(
        value for value in (pull.get("title"), pull.get("body")) if isinstance(value, str)
    )
    if repository:
        return issue_number in extract_closing_issue_numbers(text, repository)
    return any(int(match.group("number")) == issue_number for match in CLOSING_REFERENCE.finditer(text))


def fetch_pull(client: GitHubClient, repository: str, number: int) -> dict[str, object]:
    pull_payload, _ = client.get(f"/repos/{repository}/pulls/{number}")
    if not isinstance(pull_payload, dict):
        raise FetchError(f"unexpected pull request response for {repository}#{number}")
    return pull_payload


def normalize_pull_fix(
    client: GitHubClient,
    repository: str,
    number: int,
    pull_payload: dict[str, object],
) -> dict[str, object]:
    files = [
        item.get("filename")
        for item in client.paginate(
            f"/repos/{repository}/pulls/{number}/files", {"per_page": 100}
        )
        if isinstance(item.get("filename"), str)
    ]
    return {
        "id": f"pr:{repository}:{number}",
        "repository": repository,
        "kind": "pull_request",
        "number": number,
        "title": pull_payload.get("title") or f"Pull request {number}",
        "body": pull_payload.get("body") or "",
        "created_at": pull_payload.get("merged_at") or pull_payload.get("updated_at"),
        "files": files,
        "url": pull_payload.get("html_url") or "",
    }


def normalize_search_pull_fix(
    repository: str,
    pull_payload: dict[str, object],
) -> dict[str, object]:
    """Normalize a Search API pull result without spending a request on its file list."""
    number = pull_payload.get("number")
    if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
        raise FetchError(f"search result for {repository} has an invalid pull request number")
    pull_details = pull_payload.get("pull_request")
    pull_details = pull_details if isinstance(pull_details, dict) else {}
    return {
        "id": f"pr:{repository}:{number}",
        "repository": repository,
        "kind": "pull_request",
        "number": number,
        "title": pull_payload.get("title") or f"Pull request {number}",
        "body": pull_payload.get("body") or "",
        "created_at": (
            pull_details.get("merged_at")
            or pull_payload.get("closed_at")
            or pull_payload.get("updated_at")
        ),
        "files": [],
        "url": pull_payload.get("html_url") or "",
    }


def collect_repository_from_closing_pulls(
    client: GitHubClient,
    repository: str,
    max_candidates: int,
    max_pairs: int | None,
    min_issue_characters: int,
    include_not_planned: bool,
    excluded_issue_ids: set[str],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """Discover issue/fix pairs from merged PRs with explicit closing references."""
    issues_by_id: dict[str, dict[str, object]] = {}
    fixes_by_id: dict[str, dict[str, object]] = {}
    stats: dict[str, object] = {
        "repository": repository,
        "pulls_considered": 0,
        "issues_considered": 0,
        "issues_captured": 0,
        "skipped_not_completed": 0,
        "skipped_short": 0,
        "skipped_without_strong_link": 0,
        "skipped_pull_references": 0,
        "skipped_existing": 0,
        "pull_request_fixes": 0,
        "direct_commit_fixes": 0,
        "discovery": "closing-pulls",
    }
    candidates = client.paginate_items(
        "/search/issues",
        {
            "q": f"repo:{repository} is:pr is:merged linked:issue",
            "sort": "updated",
            "order": "desc",
            "per_page": 100,
        },
        "items",
    )
    for pull_payload in candidates:
        stats["pulls_considered"] = int(stats["pulls_considered"]) + 1
        if int(stats["pulls_considered"]) > max_candidates:
            break
        pull_number = pull_payload.get("number")
        if not isinstance(pull_number, int) or isinstance(pull_number, bool):
            continue
        text = " ".join(
            value for value in (pull_payload.get("title"), pull_payload.get("body"))
            if isinstance(value, str)
        )
        issue_numbers = extract_closing_issue_numbers(text, repository)
        if not issue_numbers:
            stats["skipped_without_strong_link"] = int(stats["skipped_without_strong_link"]) + 1
            continue

        fix = normalize_search_pull_fix(repository, pull_payload)
        captured_for_pull = 0
        for issue_number in sorted(issue_numbers):
            if issue_number == pull_number:
                stats["skipped_pull_references"] = int(stats["skipped_pull_references"]) + 1
                continue
            issue_id = f"issue:{repository}:{issue_number}"
            if issue_id in excluded_issue_ids:
                stats["skipped_existing"] = int(stats["skipped_existing"]) + 1
                continue
            if issue_id in issues_by_id:
                linked = issues_by_id[issue_id]["linked_fix_ids"]
                if isinstance(linked, list) and str(fix["id"]) not in linked:
                    linked.append(str(fix["id"]))
                    fixes_by_id[str(fix["id"])] = fix
                    captured_for_pull += 1
                continue

            source_issue, _ = client.get(f"/repos/{repository}/issues/{issue_number}")
            stats["issues_considered"] = int(stats["issues_considered"]) + 1
            if not isinstance(source_issue, dict) or "pull_request" in source_issue:
                stats["skipped_pull_references"] = int(stats["skipped_pull_references"]) + 1
                continue
            state_reason = source_issue.get("state_reason")
            if not include_not_planned and isinstance(state_reason, str) and state_reason != "completed":
                stats["skipped_not_completed"] = int(stats["skipped_not_completed"]) + 1
                continue
            issue_text = " ".join(
                value.strip()
                for value in (source_issue.get("title"), source_issue.get("body"))
                if isinstance(value, str) and value.strip()
            )
            if len(issue_text) < min_issue_characters:
                stats["skipped_short"] = int(stats["skipped_short"]) + 1
                continue
            issues_by_id[issue_id] = {
                "id": issue_id,
                "repository": repository,
                "number": issue_number,
                "title": source_issue.get("title") or f"Issue {issue_number}",
                "body": source_issue.get("body") or "",
                "created_at": source_issue.get("created_at"),
                "linked_fix_ids": [str(fix["id"])],
            }
            fixes_by_id[str(fix["id"])] = fix
            captured_for_pull += 1
            print(f"{repository}#{issue_number}: captured PR #{pull_number}", file=sys.stderr)
            if max_pairs is not None and len(issues_by_id) >= max_pairs:
                break
        if captured_for_pull:
            stats["pull_request_fixes"] = int(stats["pull_request_fixes"]) + 1
        if max_pairs is not None and len(issues_by_id) >= max_pairs:
            break

    stats["issues_captured"] = len(issues_by_id)
    stats["unique_fixes"] = len(fixes_by_id)
    return list(issues_by_id.values()), list(fixes_by_id.values()), stats


def fetch_commit_fix(client: GitHubClient, repository: str, sha: str) -> dict[str, object]:
    payload, _ = client.get(f"/repos/{repository}/commits/{sha}")
    if not isinstance(payload, dict):
        raise FetchError(f"unexpected commit response for {repository}@{sha}")
    commit = payload.get("commit")
    commit = commit if isinstance(commit, dict) else {}
    message = commit.get("message") if isinstance(commit.get("message"), str) else sha
    title, _, body = message.partition("\n")
    committer = commit.get("committer") if isinstance(commit.get("committer"), dict) else {}
    author = commit.get("author") if isinstance(commit.get("author"), dict) else {}
    files = payload.get("files") if isinstance(payload.get("files"), list) else []
    return {
        "id": f"commit:{repository}:{sha[:12]}",
        "repository": repository,
        "kind": "commit",
        "title": title,
        "body": body.strip(),
        "created_at": committer.get("date") or author.get("date"),
        "files": [
            item.get("filename")
            for item in files
            if isinstance(item, dict) and isinstance(item.get("filename"), str)
        ],
        "url": payload.get("html_url") or "",
    }


def collect_repository(
    client: GitHubClient,
    repository: str,
    max_issues: int,
    max_pairs: int | None = None,
    min_issue_characters: int = 80,
    include_not_planned: bool = False,
    discovery: str = "all-closed",
    excluded_issue_ids: set[str] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    excluded_issue_ids = excluded_issue_ids or set()
    if discovery == "closing-pulls":
        return collect_repository_from_closing_pulls(
            client,
            repository,
            max_issues,
            max_pairs,
            min_issue_characters,
            include_not_planned,
            excluded_issue_ids,
        )
    issues: list[dict[str, object]] = []
    fixes_by_id: dict[str, dict[str, object]] = {}
    stats: dict[str, object] = {
        "repository": repository,
        "issues_considered": 0,
        "issues_captured": 0,
        "skipped_not_completed": 0,
        "skipped_short": 0,
        "skipped_without_strong_link": 0,
        "pull_request_fixes": 0,
        "direct_commit_fixes": 0,
        "discovery": discovery,
    }
    if discovery == "linked-pulls":
        closed_issues = client.paginate_items(
            "/search/issues",
            {
                "q": f"repo:{repository} is:issue is:closed linked:pr reason:completed",
                "sort": "updated",
                "order": "desc",
                "per_page": 100,
            },
            "items",
        )
    elif discovery == "all-closed":
        closed_issues = client.paginate(
            f"/repos/{repository}/issues",
            {"state": "closed", "sort": "updated", "direction": "desc", "per_page": 100},
        )
    else:
        raise FetchError(f"unsupported issue discovery mode: {discovery}")
    considered = 0
    for source_issue in closed_issues:
        if "pull_request" in source_issue:
            continue
        considered += 1
        if considered > max_issues:
            break
        stats["issues_considered"] = considered
        number = source_issue.get("number")
        if not isinstance(number, int) or isinstance(number, bool):
            continue
        state_reason = source_issue.get("state_reason")
        if not include_not_planned and isinstance(state_reason, str) and state_reason != "completed":
            stats["skipped_not_completed"] = int(stats["skipped_not_completed"]) + 1
            continue
        issue_text = " ".join(
            value.strip()
            for value in (source_issue.get("title"), source_issue.get("body"))
            if isinstance(value, str) and value.strip()
        )
        if len(issue_text) < min_issue_characters:
            stats["skipped_short"] = int(stats["skipped_short"]) + 1
            continue
        timeline = list(
            client.paginate(
                f"/repos/{repository}/issues/{number}/timeline", {"per_page": 100}
            )
        )
        pull_numbers, closing_commits = extract_timeline_references(timeline, repository)

        linked_fix_ids: list[str] = []
        matched_merge_commits: set[str] = set()
        for pull_number in sorted(pull_numbers):
            pull_payload = fetch_pull(client, repository, pull_number)
            if pull_payload.get("merged_at") is None:
                continue
            if not pull_closes_issue(pull_payload, number, closing_commits, repository):
                continue
            fix = normalize_pull_fix(client, repository, pull_number, pull_payload)
            fixes_by_id[str(fix["id"])] = fix
            linked_fix_ids.append(str(fix["id"]))
            stats["pull_request_fixes"] = int(stats["pull_request_fixes"]) + 1
            merge_sha = pull_payload.get("merge_commit_sha")
            if isinstance(merge_sha, str):
                matched_merge_commits.add(merge_sha)

        if not linked_fix_ids:
            for sha in sorted(closing_commits - matched_merge_commits):
                fix = fetch_commit_fix(client, repository, sha)
                fixes_by_id[str(fix["id"])] = fix
                linked_fix_ids.append(str(fix["id"]))
                stats["direct_commit_fixes"] = int(stats["direct_commit_fixes"]) + 1

        if not linked_fix_ids:
            stats["skipped_without_strong_link"] = int(stats["skipped_without_strong_link"]) + 1
            continue
        issues.append(
            {
                "id": f"issue:{repository}:{number}",
                "repository": repository,
                "number": number,
                "title": source_issue.get("title") or f"Issue {number}",
                "body": source_issue.get("body") or "",
                "created_at": source_issue.get("created_at"),
                "linked_fix_ids": linked_fix_ids,
            }
        )
        print(
            f"{repository}#{number}: captured {len(linked_fix_ids)} fix(es)",
            file=sys.stderr,
        )
        if max_pairs is not None and len(issues) >= max_pairs:
            break
    stats["issues_captured"] = len(issues)
    stats["unique_fixes"] = len(fixes_by_id)
    return issues, list(fixes_by_id.values()), stats


def write_jsonl(path: Path, records: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", action="append", required=True, help="owner/name; repeatable")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-issues", type=int, default=250, help="closed issues considered per repository")
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=100,
        help="high-confidence issue/fix query pairs captured per repository",
    )
    parser.add_argument(
        "--min-issue-characters",
        type=int,
        default=80,
        help="minimum combined issue title/body length",
    )
    parser.add_argument(
        "--include-not-planned",
        action="store_true",
        help="include issues GitHub marked as closed without completion",
    )
    parser.add_argument(
        "--discovery",
        choices=("closing-pulls", "linked-pulls", "all-closed"),
        default="closing-pulls",
        help="candidate discovery policy; closing-pulls is high precision and request efficient",
    )
    parser.add_argument("--token-env", default="GITHUB_TOKEN")
    parser.add_argument(
        "--exclude-issues",
        action="append",
        type=Path,
        default=[],
        help="existing normalized issues JSONL to skip without another API request; repeatable",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        repositories = ["/".join(parse_repository(value)) for value in args.repository]
        if args.max_issues <= 0:
            raise FetchError("--max-issues must be positive")
        if args.max_pairs <= 0:
            raise FetchError("--max-pairs must be positive")
        if args.min_issue_characters < 0:
            raise FetchError("--min-issue-characters cannot be negative")
        if args.output_dir.exists():
            if not args.overwrite:
                raise FetchError(f"output directory already exists: {args.output_dir}")
            shutil.rmtree(args.output_dir)
        args.output_dir.mkdir(parents=True)

        client = GitHubClient(os.environ.get(args.token_env))
        excluded_issue_ids: set[str] = set()
        for exclusion_path in args.exclude_issues:
            with exclusion_path.open("r", encoding="utf-8") as handle:
                for line_number, raw_line in enumerate(handle, start=1):
                    if not raw_line.strip():
                        continue
                    try:
                        record = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        raise FetchError(
                            f"{exclusion_path}:{line_number}: invalid exclusion JSON"
                        ) from exc
                    identifier = record.get("id") if isinstance(record, dict) else None
                    if not isinstance(identifier, str):
                        raise FetchError(
                            f"{exclusion_path}:{line_number}: exclusion record needs a string id"
                        )
                    excluded_issue_ids.add(identifier)
        all_issues: list[dict[str, object]] = []
        all_fixes: dict[str, dict[str, object]] = {}
        repository_stats: list[dict[str, object]] = []
        for repository in repositories:
            issues, fixes, stats = collect_repository(
                client,
                repository,
                args.max_issues,
                args.max_pairs,
                args.min_issue_characters,
                args.include_not_planned,
                args.discovery,
                excluded_issue_ids,
            )
            all_issues.extend(issues)
            all_fixes.update({str(fix["id"]): fix for fix in fixes})
            repository_stats.append(stats)

        issues_path = args.output_dir / "issues.jsonl"
        fixes_path = args.output_dir / "fixes.jsonl"
        write_jsonl(issues_path, sorted(all_issues, key=lambda item: str(item["id"])))
        write_jsonl(fixes_path, sorted(all_fixes.values(), key=lambda item: str(item["id"])))
        acquisition = {
            "format_version": 1,
            "source": "github_rest",
            "api_root": API_ROOT,
            "api_version": API_VERSION,
            "retrieved_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "authenticated": client.authenticated,
            "selection": {
                "repositories": repositories,
                "max_closed_issues_considered_per_repository": args.max_issues,
                "max_pairs_per_repository": args.max_pairs,
                "min_issue_characters": args.min_issue_characters,
                "include_not_planned": args.include_not_planned,
                "discovery": args.discovery,
                "excluded_issue_ids": len(excluded_issue_ids),
                "exclusion_sources": [
                    {
                        "path": str(path),
                        "sha256": file_sha256(path),
                    }
                    for path in args.exclude_issues
                ],
                "accepted_linkage": (
                    ["merged_pull_closing_syntax_pr_search"]
                    if args.discovery == "closing-pulls"
                    else [
                        "merged_pull_closing_syntax",
                        "merged_pull_closing_commit",
                        "direct_closing_commit",
                    ]
                ),
            },
            "counts": {
                "issues": len(all_issues),
                "fixes": len(all_fixes),
                "requests": client.request_count,
            },
            "rate_limit": {
                "limit": client.rate_limit_limit,
                "remaining": client.rate_limit_remaining,
                "reset_epoch": client.rate_limit_reset,
            },
            "repositories": repository_stats,
            "files": {
                "issues.jsonl": {"sha256": file_sha256(issues_path)},
                "fixes.jsonl": {"sha256": file_sha256(fixes_path)},
            },
        }
        with (args.output_dir / "acquisition.json").open("w", encoding="utf-8") as handle:
            json.dump(acquisition, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(json.dumps({"issues": len(all_issues), "fixes": len(all_fixes)}, sort_keys=True))
        return 0
    except (FetchError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
