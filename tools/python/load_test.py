#!/usr/bin/env python3
"""Run a bounded concurrent load test against a RepoRecall HTTP service."""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Result:
    status: int
    latency_microseconds: float
    response_bytes: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--query",
        default="duplicate request after a connection retry causes repeated processing",
    )
    parser.add_argument("--queries", type=Path, help="RepoRecall query TSV workload")
    parser.add_argument("--split", default="all", help="query split used with --queries")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    position = probability * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def execute(host: str, port: int, path: str, query: bytes) -> Result:
    started = time.perf_counter_ns()
    connection = http.client.HTTPConnection(host, port, timeout=10)
    try:
        connection.request(
            "POST",
            path,
            body=query,
            headers={"Content-Type": "text/plain; charset=utf-8"},
        )
        response = connection.getresponse()
        body = response.read()
        status = response.status
    except (OSError, http.client.HTTPException):
        status = 0
        body = b""
    finally:
        connection.close()
    elapsed = (time.perf_counter_ns() - started) / 1000.0
    return Result(status=status, latency_microseconds=elapsed, response_bytes=len(body))


def read_queries(path: Path, split: str) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        version = handle.readline().rstrip("\n")
        if version != "# reporecall-queries-v1":
            raise ValueError(f"{path}: unsupported query format")
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or not {"split", "text"}.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing split/text columns")
        queries = [
            row["text"]
            for row in reader
            if row["text"] and (split == "all" or row["split"] == split)
        ]
    if not queries:
        raise ValueError(f"{path}: no queries match split {split}")
    return queries


def run_load(
    url: str,
    requests: int,
    concurrency: int,
    mode: str,
    top_k: int,
    queries: list[str],
    warmup: int = 2,
) -> dict[str, object]:
    if requests <= 0 or concurrency <= 0 or top_k <= 0 or warmup < 0 or not queries:
        raise ValueError("requests, concurrency, top-k, and queries must be positive")
    parsed = urlsplit(url)
    if parsed.scheme != "http" or not parsed.hostname:
        raise ValueError("url must be an http URL")
    port = parsed.port or 80
    base_path = parsed.path.rstrip("/")
    path = f"{base_path}/search?mode={mode}&top_k={top_k}"
    encoded_queries = [query.encode("utf-8") for query in queries]

    for index in range(warmup):
        execute(parsed.hostname, port, path, encoded_queries[index % len(encoded_queries)])

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                execute,
                parsed.hostname,
                port,
                path,
                encoded_queries[index % len(encoded_queries)],
            )
            for index in range(requests)
        ]
        results = [future.result() for future in as_completed(futures)]
    duration = time.perf_counter() - started

    latencies = sorted(result.latency_microseconds for result in results)
    statuses: dict[str, int] = {}
    for result in results:
        key = str(result.status)
        statuses[key] = statuses.get(key, 0) + 1
    return {
        "format_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "url": url,
        "requests": requests,
        "concurrency": concurrency,
        "mode": mode,
        "top_k": top_k,
        "warmup_requests": warmup,
        "unique_queries": len(queries),
        "duration_seconds": duration,
        "requests_per_second": requests / duration,
        "p50_microseconds": percentile(latencies, 0.50),
        "p95_microseconds": percentile(latencies, 0.95),
        "p99_microseconds": percentile(latencies, 0.99),
        "response_bytes": sum(result.response_bytes for result in results),
        "statuses": statuses,
    }


def main() -> int:
    args = parse_args()
    try:
        queries = read_queries(args.queries, args.split) if args.queries else [args.query]
        output = run_load(
            args.url,
            args.requests,
            args.concurrency,
            args.mode,
            args.top_k,
            queries,
            args.warmup,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"load test failed: {error}") from error
    encoded = json.dumps(output, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if output["statuses"] == {"200": args.requests} else 1


if __name__ == "__main__":
    raise SystemExit(main())
