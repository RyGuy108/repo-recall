#!/usr/bin/env python3
"""Start RepoRecall and record a reproducible end-to-end HTTP load matrix."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import platform
import select
import signal
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from load_test import read_queries, run_load


class ServiceBenchmarkError(RuntimeError):
    """Raised when the benchmark service or workload is invalid."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--sparse-index", type=Path, required=True)
    parser.add_argument("--mapped-dense", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", action="append", default=[])
    parser.add_argument("--concurrency", action="append", type=int, default=[])
    parser.add_argument("--requests-per-point", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--queue-capacity", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--rrf-k", type=float, default=20.0)
    parser.add_argument("--sparse-weight", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=0.5)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def get_text(port: int, path: str) -> tuple[int, str]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8")
    finally:
        connection.close()


def parse_metrics(text: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.rpartition(" ")
        if not separator:
            continue
        try:
            metrics[name] = float(value)
        except ValueError:
            continue
    return metrics


def resident_bytes(process_id: int) -> int | None:
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(process_id)],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return int(result.stdout.strip()) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wait_until_ready(process: subprocess.Popen[str], timeout: float = 30.0) -> dict[str, object]:
    if process.stdout is None:
        raise ServiceBenchmarkError("service stdout was not captured")
    readable, _, _ = select.select([process.stdout], [], [], timeout)
    if not readable:
        raise ServiceBenchmarkError("service did not become ready before the timeout")
    line = process.stdout.readline()
    if process.poll() is not None:
        raise ServiceBenchmarkError("service exited during startup")
    try:
        ready = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ServiceBenchmarkError(f"invalid service readiness record: {line!r}") from exc
    if not isinstance(ready, dict) or ready.get("status") != "ready":
        raise ServiceBenchmarkError(f"unexpected service readiness record: {ready!r}")
    return ready


def main() -> None:
    arguments = parse_args()
    inputs = {
        "binary": arguments.binary,
        "documents": arguments.documents,
        "queries": arguments.queries,
        "sparse_index": arguments.sparse_index,
        "mapped_dense": arguments.mapped_dense,
        "model_manifest": arguments.model_manifest,
    }
    for label, path in inputs.items():
        if not path.is_file():
            raise ServiceBenchmarkError(f"missing {label}: {path}")
    concurrencies = arguments.concurrency or [1, 2, 4, 8]
    splits = arguments.split or ["test", "repo_holdout"]
    if (
        arguments.requests_per_point <= 0
        or arguments.warmup < 0
        or arguments.workers <= 0
        or arguments.queue_capacity <= 0
        or arguments.top_k <= 0
        or any(value <= 0 for value in concurrencies)
    ):
        raise ServiceBenchmarkError("counts and concurrency values must be positive")
    workload_queries: list[str] = []
    for split in splits:
        workload_queries.extend(read_queries(arguments.queries, split))

    port = available_port()
    command = [
        str(arguments.binary),
        "serve",
        "--documents",
        str(arguments.documents),
        "--sparse-index",
        str(arguments.sparse_index),
        "--mapped-dense",
        str(arguments.mapped_dense),
        "--query-encoder",
        "onnx",
        "--model-manifest",
        str(arguments.model_manifest),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        str(arguments.workers),
        "--queue-capacity",
        str(arguments.queue_capacity),
        "--mode",
        "hybrid",
        "--top-k",
        str(arguments.top_k),
        "--rrf-k",
        str(arguments.rrf_k),
        "--sparse-weight",
        str(arguments.sparse_weight),
        "--dense-weight",
        str(arguments.dense_weight),
        "--enable-reload",
        "false",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stderr = ""
    try:
        ready = wait_until_ready(process)
        status, metrics_text = get_text(port, "/metrics")
        if status != 200:
            raise ServiceBenchmarkError(f"metrics endpoint returned {status}")
        metrics_before = parse_metrics(metrics_text)
        rss_samples = [value for value in [resident_bytes(process.pid)] if value is not None]
        matrix: list[dict[str, object]] = []
        url = f"http://127.0.0.1:{port}"
        for concurrency in concurrencies:
            result = run_load(
                url,
                arguments.requests_per_point,
                concurrency,
                "hybrid",
                arguments.top_k,
                workload_queries,
                arguments.warmup,
            )
            matrix.append(result)
            rss = resident_bytes(process.pid)
            if rss is not None:
                rss_samples.append(rss)
        status, metrics_text = get_text(port, "/metrics")
        if status != 200:
            raise ServiceBenchmarkError(f"metrics endpoint returned {status}")
        metrics_after = parse_metrics(metrics_text)
        metrics_delta = {
            name: metrics_after.get(name, 0.0) - metrics_before.get(name, 0.0)
            for name in sorted(set(metrics_before) | set(metrics_after))
        }
        if any(result["statuses"] != {"200": arguments.requests_per_point} for result in matrix):
            raise ServiceBenchmarkError("one or more load points returned unsuccessful requests")

        report = {
            "format_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
            },
            "inputs": {
                label: {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for label, path in inputs.items()
            },
            "service": {
                "ready": ready,
                "workers": arguments.workers,
                "queue_capacity": arguments.queue_capacity,
                "mode": "hybrid",
                "top_k": arguments.top_k,
                "fusion": {
                    "rrf_k": arguments.rrf_k,
                    "sparse_weight": arguments.sparse_weight,
                    "dense_weight": arguments.dense_weight,
                },
                "maximum_observed_resident_bytes": max(rss_samples) if rss_samples else None,
            },
            "workload": {
                "splits": splits,
                "unique_queries": len(workload_queries),
                "requests_per_point": arguments.requests_per_point,
                "warmup_per_point": arguments.warmup,
                "concurrencies": concurrencies,
            },
            "matrix": matrix,
            "metrics_before": metrics_before,
            "metrics_after": metrics_after,
            "metrics_delta": metrics_delta,
        }
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
        arguments.output.write_text(encoded, encoding="utf-8")
        print(encoded, end="")
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if process.stderr is not None:
            stderr = process.stderr.read()
            process.stderr.close()
        if process.stdout is not None:
            process.stdout.close()
        if process.returncode not in (0, -signal.SIGTERM):
            raise ServiceBenchmarkError(
                f"service exited with {process.returncode}: {stderr[-2000:]}"
            )


if __name__ == "__main__":
    main()
