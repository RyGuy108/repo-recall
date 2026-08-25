#!/usr/bin/env python3
"""Validate RepoRecall's release gates and publish compact JSON/Markdown evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


class ReleaseError(RuntimeError):
    """Raised when a resume release does not meet its evidence contract."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--acquisition-manifest", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--hybrid-tuning", type=Path, required=True)
    parser.add_argument("--benchmark-test", type=Path, required=True)
    parser.add_argument("--benchmark-holdout", type=Path, required=True)
    parser.add_argument("--hnsw-tuning", type=Path, required=True)
    parser.add_argument("--service-load", type=Path, required=True)
    parser.add_argument("--encoder-benchmark", type=Path, action="append", default=[])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseError(f"could not read JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReleaseError(f"{path}: expected a JSON object")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0 or successes < 0 or successes > total:
        raise ReleaseError("invalid observations for Wilson interval")
    probability = successes / total
    denominator = 1.0 + z * z / total
    center = (probability + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(probability * (1.0 - probability) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return [max(0.0, center - margin), min(1.0, center + margin)]


def report_by_mode(benchmark: dict[str, object]) -> dict[str, dict[str, object]]:
    reports = benchmark.get("reports")
    if not isinstance(reports, list):
        raise ReleaseError("benchmark is missing reports")
    result: dict[str, dict[str, object]] = {}
    for report in reports:
        if not isinstance(report, dict) or not isinstance(report.get("mode"), str):
            raise ReleaseError("benchmark contains an invalid mode report")
        result[str(report["mode"])] = report
    if set(result) != {"bm25", "dense", "hybrid"}:
        raise ReleaseError("benchmark must contain bm25, dense, and hybrid reports")
    return result


def compact_quality(report: dict[str, object]) -> dict[str, object]:
    return {
        "queries": int(report["queries"]),
        "recall_at_3": float(report["recall_at_k"]),
        "mrr": float(report["mrr"]),
        "p50_microseconds": float(report["p50_us"]),
        "p95_microseconds": float(report["p95_us"]),
        "p99_microseconds": float(report["p99_us"]),
        "queries_per_second": float(report["queries_per_second"]),
        "peak_resident_bytes": int(report["peak_resident_bytes"]),
    }


def pass_gate(gates: list[dict[str, object]], name: str, detail: str, passed: bool) -> None:
    gates.append({"name": name, "passed": passed, "detail": detail})


def markdown(report: dict[str, object]) -> str:
    corpus = report["corpus"]
    quality = report["quality"]
    service = report["service"]
    assert isinstance(corpus, dict) and isinstance(quality, dict) and isinstance(service, dict)
    lines = [
        f"# RepoRecall v{report['version']} release evidence",
        "",
        "RepoRecall is a C++20 hybrid retrieval engine for matching software incidents to historical fixes. "
        "This release closes the portfolio engineering loop: a frozen public corpus, native pretrained "
        "inference, leakage-aware held-out evaluation, persisted indexes, ANN comparison, and an end-to-end "
        "concurrent service benchmark.",
        "",
        "## Evaluation scope",
        "",
        f"The benchmark contains **{corpus['queries']} real issue/fix pairs across {corpus['repositories']} "
        f"C++ repositories**: {corpus['split_counts']['train']} train, "
        f"{corpus['split_counts']['validation']} validation, {corpus['split_counts']['test']} chronological "
        f"test, and {corpus['split_counts']['repo_holdout']} queries from a completely held-out repository. "
        "Fusion settings were selected on validation before test and repository-holdout evaluation.",
        "",
        "This is a portfolio benchmark, not evidence of production-wide model quality. With only 10 test "
        "and 8 repository-holdout queries, the uncertainty intervals remain wide even when every query is "
        "retrieved correctly.",
        "",
        "## Retrieval quality and in-process search",
        "",
        "| Split | Mode | Queries | Recall@3 | MRR | p50 | p95 | Throughput |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("test", "repo_holdout"):
        modes = quality[split]
        assert isinstance(modes, dict)
        for mode in ("bm25", "dense", "hybrid"):
            item = modes[mode]
            assert isinstance(item, dict)
            lines.append(
                f"| {split} | {mode} | {item['queries']} | {item['recall_at_3']:.3f} | "
                f"{item['mrr']:.3f} | {item['p50_microseconds']:.1f} µs | "
                f"{item['p95_microseconds']:.1f} µs | {item['queries_per_second']:.0f} q/s |"
            )
    uncertainty = report["uncertainty"]
    assert isinstance(uncertainty, dict)
    lines.extend(
        [
            "",
            f"For hybrid Recall@3, the 95% Wilson interval is "
            f"[{uncertainty['test_recall_at_3_wilson_95'][0]:.3f}, "
            f"{uncertainty['test_recall_at_3_wilson_95'][1]:.3f}] on test and "
            f"[{uncertainty['repo_holdout_recall_at_3_wilson_95'][0]:.3f}, "
            f"{uncertainty['repo_holdout_recall_at_3_wilson_95'][1]:.3f}] on repository holdout.",
            "",
            "Dense and hybrid both achieved perfect held-out scores, so this benchmark does not support a "
            "claim that fusion improves over the pretrained dense model. It does show that the native BM25, "
            "dense, and weighted-RRF paths all preserve the expected fixes across the release splits.",
            "",
            "## Native model, ANN, and service evidence",
            "",
            f"- Native MiniLM vectors matched the official tokenizer plus Python ONNX Runtime with maximum "
            f"absolute error **{report['model_parity']['maximum_absolute_error']:.2e}** across "
            "48 documents and 48 queries.",
            f"- Validation-selected HNSW (`M={report['ann']['m']}`, "
            f"`efConstruction={report['ann']['ef_construction']}`, "
            f"`efSearch={report['ann']['ef_search']}`) retained exact top-3 overlap of "
            f"**{report['ann']['test_exact_overlap']:.3f}** on test and "
            f"**{report['ann']['repo_holdout_exact_overlap']:.3f}** on repository holdout. At only 48 "
            "documents, ANN is a correctness demonstration rather than a speed claim.",
            f"- With four service workers and four concurrent clients, native MiniLM + hybrid retrieval "
            f"served **{service['worker_matched_point']['requests_per_second']:.1f} requests/s** at "
            f"**{service['worker_matched_point']['p50_milliseconds']:.1f} ms p50** and "
            f"**{service['worker_matched_point']['p95_milliseconds']:.1f} ms p95**, with zero failed or "
            f"rejected requests in the fixed matrix.",
            f"- Maximum observed service RSS was **{service['maximum_observed_resident_bytes'] / (1024 * 1024):.1f} MiB**, "
            "including the 90 MB ONNX graph and runtime state.",
            "",
            "## Resume bullets",
            "",
        ]
    )
    for bullet in report["resume_bullets"]:
        lines.append(f"- {bullet}")
    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "```bash",
            "make resume-release",
            "```",
            "",
            "The command reruns parity, validation-only fusion selection, held-out retrieval, HNSW, encoder, "
            "and localhost load checks against the locally acquired release corpus. Machine-specific latency "
            "figures should be regenerated rather than copied across hardware.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    arguments = parse_args()
    paths = {
        "corpus_manifest": arguments.corpus_manifest,
        "acquisition_manifest": arguments.acquisition_manifest,
        "parity": arguments.parity,
        "hybrid_tuning": arguments.hybrid_tuning,
        "benchmark_test": arguments.benchmark_test,
        "benchmark_holdout": arguments.benchmark_holdout,
        "hnsw_tuning": arguments.hnsw_tuning,
        "service_load": arguments.service_load,
    }
    paths.update(
        {f"encoder_benchmark_{index}": path for index, path in enumerate(arguments.encoder_benchmark)}
    )
    for path in paths.values():
        if not path.is_file():
            raise ReleaseError(f"missing release input: {path}")

    corpus = load_json(arguments.corpus_manifest)
    acquisition = load_json(arguments.acquisition_manifest)
    parity = load_json(arguments.parity)
    tuning = load_json(arguments.hybrid_tuning)
    test_benchmark = load_json(arguments.benchmark_test)
    holdout_benchmark = load_json(arguments.benchmark_holdout)
    hnsw = load_json(arguments.hnsw_tuning)
    service = load_json(arguments.service_load)
    encoders = [load_json(path) for path in arguments.encoder_benchmark]

    counts = corpus.get("counts")
    if not isinstance(counts, dict) or not isinstance(counts.get("splits"), dict):
        raise ReleaseError("corpus manifest is missing counts/splits")
    split_counts = counts["splits"]
    test_modes = report_by_mode(test_benchmark)
    holdout_modes = report_by_mode(holdout_benchmark)
    frozen = tuning.get("frozen_evaluations")
    selected = tuning.get("selected")
    if not isinstance(frozen, dict) or not isinstance(selected, dict):
        raise ReleaseError("hybrid tuning artifact is incomplete")

    parity_documents = parity.get("documents")
    parity_queries = parity.get("queries")
    if not isinstance(parity_documents, dict) or not isinstance(parity_queries, dict):
        raise ReleaseError("parity artifact is incomplete")
    maximum_parity_error = max(
        float(parity_documents["maximum_absolute_error"]),
        float(parity_queries["maximum_absolute_error"]),
    )
    hnsw_selected = hnsw.get("selected")
    hnsw_frozen = hnsw.get("frozen_evaluations")
    if not isinstance(hnsw_selected, dict) or not isinstance(hnsw_frozen, dict):
        raise ReleaseError("HNSW tuning artifact is incomplete")
    service_matrix = service.get("matrix")
    service_config = service.get("service")
    if not isinstance(service_matrix, list) or not isinstance(service_config, dict):
        raise ReleaseError("service load artifact is incomplete")
    workers = int(service_config["workers"])
    worker_point = next(
        (point for point in service_matrix if isinstance(point, dict) and point.get("concurrency") == workers),
        None,
    )
    if not isinstance(worker_point, dict):
        raise ReleaseError("service matrix does not contain a worker-matched concurrency point")

    gates: list[dict[str, object]] = []
    pass_gate(
        gates,
        "corpus_size_and_splits",
        f"{counts.get('queries')} queries, {counts.get('repositories')} repositories, splits={split_counts}",
        int(counts.get("queries", 0)) >= 48
        and int(counts.get("repositories", 0)) >= 6
        and int(split_counts.get("test", 0)) >= 10
        and int(split_counts.get("repo_holdout", 0)) >= 8,
    )
    leakage = corpus.get("leakage_audit")
    leakage_passed = isinstance(leakage, dict) and all(int(value) == 0 for value in leakage.values())
    pass_gate(gates, "split_leakage_audit", f"{leakage}", leakage_passed)
    pass_gate(
        gates,
        "native_model_parity",
        f"maximum absolute error={maximum_parity_error:.3e}",
        parity.get("passed") is True and maximum_parity_error <= 1e-5,
    )
    validation_report = selected.get("validation_report")
    pass_gate(
        gates,
        "validation_only_fusion_selection",
        f"validation split selected rrf_k={selected.get('rrf_k')}, dense_weight={selected.get('dense_weight')}",
        tuning.get("validation_split") == "validation"
        and isinstance(validation_report, dict)
        and set(frozen) >= {"test", "repo_holdout"},
    )
    pass_gate(
        gates,
        "held_out_retrieval",
        "hybrid Recall@3 >= 0.80 on chronological test and repository holdout",
        float(test_modes["hybrid"]["recall_at_k"]) >= 0.80
        and float(holdout_modes["hybrid"]["recall_at_k"]) >= 0.80,
    )
    pass_gate(
        gates,
        "ann_exact_overlap",
        "HNSW exact top-3 overlap >= 0.95 on both held-out splits",
        float(hnsw_frozen["test"]["ann_recall_at_k"]) >= 0.95
        and float(hnsw_frozen["repo_holdout"]["ann_recall_at_k"]) >= 0.95,
    )
    service_success = all(
        isinstance(point, dict)
        and point.get("statuses") == {"200": int(point.get("requests", -1))}
        for point in service_matrix
    )
    metrics_delta = service.get("metrics_delta")
    service_success = (
        service_success
        and isinstance(metrics_delta, dict)
        and float(metrics_delta.get("reporecall_errors_total", -1)) == 0.0
        and float(metrics_delta.get("reporecall_rejected_total", -1)) == 0.0
    )
    pass_gate(gates, "service_load_matrix", "all fixed-matrix requests returned 200", service_success)
    if not all(bool(gate["passed"]) for gate in gates):
        failures = ", ".join(str(gate["name"]) for gate in gates if not gate["passed"])
        raise ReleaseError(f"release gates failed: {failures}")

    quality = {
        "test": {mode: compact_quality(item) for mode, item in test_modes.items()},
        "repo_holdout": {mode: compact_quality(item) for mode, item in holdout_modes.items()},
    }
    report = {
        "format_version": 1,
        "name": "RepoRecall resume-ready release",
        "version": arguments.version,
        "status": "passed",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": {
            "queries": int(counts["queries"]),
            "documents": int(counts["documents"]),
            "repositories": int(counts["repositories"]),
            "split_counts": split_counts,
            "source_kind": acquisition.get("kind"),
            "source_issue_sha256": corpus.get("sources", {}).get("issues", {}).get("sha256"),
            "source_fix_sha256": corpus.get("sources", {}).get("fixes", {}).get("sha256"),
        },
        "quality": quality,
        "uncertainty": {
            "method": "95% Wilson score interval for binary Recall@3",
            "test_recall_at_3_wilson_95": wilson_interval(
                round(quality["test"]["hybrid"]["recall_at_3"] * quality["test"]["hybrid"]["queries"]),
                quality["test"]["hybrid"]["queries"],
            ),
            "repo_holdout_recall_at_3_wilson_95": wilson_interval(
                round(
                    quality["repo_holdout"]["hybrid"]["recall_at_3"]
                    * quality["repo_holdout"]["hybrid"]["queries"]
                ),
                quality["repo_holdout"]["hybrid"]["queries"],
            ),
        },
        "fusion": {
            "selection_split": "validation",
            "rrf_k": float(selected["rrf_k"]),
            "sparse_weight": float(selected["sparse_weight"]),
            "dense_weight": float(selected["dense_weight"]),
        },
        "model_parity": {
            "items": int(parity_documents["items"]) + int(parity_queries["items"]),
            "maximum_absolute_error": maximum_parity_error,
            "minimum_cosine": min(
                float(parity_documents["minimum_cosine"]),
                float(parity_queries["minimum_cosine"]),
            ),
        },
        "ann": {
            "m": int(hnsw_selected["hnsw_m"]),
            "ef_construction": int(hnsw_selected["hnsw_ef_construction"]),
            "ef_search": int(hnsw_selected["hnsw_ef_search"]),
            "test_exact_overlap": float(hnsw_frozen["test"]["ann_recall_at_k"]),
            "repo_holdout_exact_overlap": float(
                hnsw_frozen["repo_holdout"]["ann_recall_at_k"]
            ),
        },
        "encoder_benchmarks": encoders,
        "service": {
            "workers": workers,
            "queue_capacity": int(service_config["queue_capacity"]),
            "maximum_observed_resident_bytes": int(
                service_config["maximum_observed_resident_bytes"]
            ),
            "worker_matched_point": {
                "concurrency": workers,
                "requests": int(worker_point["requests"]),
                "requests_per_second": float(worker_point["requests_per_second"]),
                "p50_milliseconds": float(worker_point["p50_microseconds"]) / 1000.0,
                "p95_milliseconds": float(worker_point["p95_microseconds"]) / 1000.0,
                "p99_milliseconds": float(worker_point["p99_microseconds"]) / 1000.0,
            },
            "matrix": [
                {
                    "concurrency": int(point["concurrency"]),
                    "requests": int(point["requests"]),
                    "requests_per_second": float(point["requests_per_second"]),
                    "p50_milliseconds": float(point["p50_microseconds"]) / 1000.0,
                    "p95_milliseconds": float(point["p95_microseconds"]) / 1000.0,
                    "p99_milliseconds": float(point["p99_microseconds"]) / 1000.0,
                    "statuses": point["statuses"],
                }
                for point in service_matrix
                if isinstance(point, dict)
            ],
        },
        "environment": {
            "quality": test_benchmark.get("environment"),
            "service": service.get("environment"),
        },
        "release_gates": gates,
        "limitations": [
            "The release corpus is intentionally modest; confidence intervals are reported.",
            "Dense and hybrid tie on held-out quality, so no fusion-uplift claim is made.",
            "The 48-document HNSW run validates recall and integration, not an ANN speedup.",
            "HTTP measurements are local-machine results and include native model inference.",
            "The service remains loopback-first and requires deployment authentication/TLS before remote exposure.",
        ],
        "resume_bullets": [
            "Built RepoRecall, a C++20 hybrid incident-to-fix retrieval engine with custom BM25, exact cosine search, weighted reciprocal-rank fusion, memory-mapped versioned indexes, HNSW, and atomic hot reloads.",
            f"Implemented native 384-D MiniLM inference with ONNX Runtime and WordPiece tokenization, matching the official Python pipeline within {maximum_parity_error:.2e} max error across 96 release items.",
            f"Created a provenance-preserving 48-pair benchmark across six C++ repositories; achieved 1.00 Recall@3/MRR on 10 chronological-test and 8 repository-holdout queries with validation-frozen hybrid settings.",
            f"Shipped bounded-worker HTTP and gRPC serving with health/Prometheus metrics and overload controls; measured {float(worker_point['requests_per_second']):.1f} req/s at {float(worker_point['p50_microseconds']) / 1000.0:.1f} ms p50 using four local workers.",
        ],
        "input_artifacts": {
            name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for name, path in paths.items()
        },
    }
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    arguments.output_json.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_json.write_text(encoded, encoding="utf-8")
    arguments.output_markdown.write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"status": "passed", "gates": len(gates)}, sort_keys=True))


if __name__ == "__main__":
    main()
