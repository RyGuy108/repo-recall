from __future__ import annotations

import json
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("REPORECALL_BINARY", PROJECT_ROOT / "build" / "reporecall"))
PROCESSED = PROJECT_ROOT / "data" / "sample" / "processed"
BUILD_CORPUS_PATH = PROJECT_ROOT / "tools" / "python" / "build_corpus.py"
BUILD_CORPUS_SPEC = importlib.util.spec_from_file_location("reporecall_build_corpus", BUILD_CORPUS_PATH)
if BUILD_CORPUS_SPEC is None or BUILD_CORPUS_SPEC.loader is None:
    raise RuntimeError(f"cannot load {BUILD_CORPUS_PATH}")
BUILD_CORPUS = importlib.util.module_from_spec(BUILD_CORPUS_SPEC)
sys.modules[BUILD_CORPUS_SPEC.name] = BUILD_CORPUS
BUILD_CORPUS_SPEC.loader.exec_module(BUILD_CORPUS)


class NativeCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BINARY.is_file():
            raise RuntimeError("build/reporecall is required; run the tests through `make check`")

    def run_cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(BINARY), *arguments],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_stats_is_machine_readable(self) -> None:
        result = self.run_cli("stats", "--documents", str(PROCESSED / "documents.tsv"))
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["documents"], 12)
        self.assertGreater(payload["vocabulary"], 50)

    def test_native_and_python_hashing_embeddings_match(self) -> None:
        text = "HTTP retryHandler src/payment_service.cpp"
        result = self.run_cli("embed", "--query", text, "--dimensions", "16")
        self.assertEqual(result.returncode, 0, result.stderr)
        native = json.loads(result.stdout)["vector"]
        python = BUILD_CORPUS.hashing_embedding(text, 16)
        self.assertEqual(len(native), len(python))
        for native_value, python_value in zip(native, python):
            self.assertAlmostEqual(native_value, python_value, places=6)

    def test_hybrid_query_uses_precomputed_vector(self) -> None:
        result = self.run_cli(
            "search",
            "--documents",
            str(PROCESSED / "documents.tsv"),
            "--queries",
            str(PROCESSED / "queries.tsv"),
            "--query-id",
            "issue:payments:101",
            "--document-vectors",
            str(PROCESSED / "document_vectors.tsv"),
            "--query-vectors",
            str(PROCESSED / "query_vectors.tsv"),
            "--mode",
            "hybrid",
            "--top-k",
            "3",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["query_id"], "issue:payments:101")
        self.assertEqual(payload["mode"], "hybrid")
        self.assertEqual(len(payload["results"]), 3)

    def test_ad_hoc_hybrid_query_uses_native_encoder(self) -> None:
        result = self.run_cli(
            "search",
            "--documents",
            str(PROCESSED / "documents.tsv"),
            "--document-vectors",
            str(PROCESSED / "document_vectors.tsv"),
            "--query",
            "duplicate request after a connection retry",
            "--mode",
            "hybrid",
            "--top-k",
            "3",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["mode"], "hybrid")
        self.assertEqual(len(payload["results"]), 3)

    def test_invalid_mode_fails_without_crashing(self) -> None:
        result = self.run_cli(
            "search",
            "--documents",
            str(PROCESSED / "documents.tsv"),
            "--query",
            "retry failure",
            "--mode",
            "invalid",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown retrieval mode", result.stderr)

    def test_remote_service_binding_requires_explicit_safety_options(self) -> None:
        result = self.run_cli(
            "serve",
            "--documents",
            str(PROCESSED / "documents.tsv"),
            "--host",
            "0.0.0.0",
            "--mode",
            "bm25",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--allow-remote true", result.stderr)

    def test_compare_reports_failures_for_each_mode(self) -> None:
        result = self.run_cli(
            "compare",
            "--documents",
            str(PROCESSED / "documents.tsv"),
            "--queries",
            str(PROCESSED / "queries.tsv"),
            "--document-vectors",
            str(PROCESSED / "document_vectors.tsv"),
            "--query-vectors",
            str(PROCESSED / "query_vectors.tsv"),
            "--top-k",
            "3",
            "--details",
            "true",
            "--failures-only",
            "true",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual([report["mode"] for report in payload["reports"]], ["bm25", "dense", "hybrid"])
        self.assertEqual(payload["reports"][0]["diagnostics"], [])
        self.assertGreater(len(payload["reports"][1]["diagnostics"]), 0)

    def test_persisted_indexes_match_in_memory_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            sparse = Path(temporary_directory) / "sample.rrbm25"
            dense = Path(temporary_directory) / "sample.rrdense"
            build = self.run_cli(
                "build-index",
                "--documents",
                str(PROCESSED / "documents.tsv"),
                "--document-vectors",
                str(PROCESSED / "document_vectors.tsv"),
                "--sparse-output",
                str(sparse),
                "--dense-output",
                str(dense),
                "--threads",
                "2",
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            build_payload = json.loads(build.stdout)
            self.assertGreater(build_payload["sparse_bytes"], 0)
            self.assertGreater(build_payload["dense_bytes"], 0)

            common = (
                "evaluate",
                "--documents",
                str(PROCESSED / "documents.tsv"),
                "--queries",
                str(PROCESSED / "queries.tsv"),
                "--query-vectors",
                str(PROCESSED / "query_vectors.tsv"),
                "--mode",
                "hybrid",
                "--top-k",
                "3",
            )
            persisted = self.run_cli(
                *common,
                "--sparse-index",
                str(sparse),
                "--mapped-dense",
                str(dense),
            )
            in_memory = self.run_cli(
                *common,
                "--document-vectors",
                str(PROCESSED / "document_vectors.tsv"),
            )
            self.assertEqual(persisted.returncode, 0, persisted.stderr)
            self.assertEqual(in_memory.returncode, 0, in_memory.stderr)
            persisted_payload = json.loads(persisted.stdout)
            memory_payload = json.loads(in_memory.stdout)
            self.assertEqual(persisted_payload["recall_at_k"], memory_payload["recall_at_k"])
            self.assertEqual(persisted_payload["mrr"], memory_payload["mrr"])


if __name__ == "__main__":
    unittest.main()
