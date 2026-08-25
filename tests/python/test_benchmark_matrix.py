from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("REPORECALL_BINARY", PROJECT_ROOT / "build" / "reporecall"))
PROCESSED = PROJECT_ROOT / "data" / "sample" / "processed"
SCRIPT = PROJECT_ROOT / "tools" / "python" / "benchmark_matrix.py"


class BenchmarkMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BINARY.is_file():
            raise RuntimeError("native binary is required; run the tests through `make check`")

    def test_report_captures_environment_inputs_and_modes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="reporecall-benchmark-test-") as temporary:
            output = Path(temporary) / "report.json"
            result = subprocess.run(
                [
                    "python3",
                    str(SCRIPT),
                    "--binary",
                    str(BINARY),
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
                    "--repeat",
                    "1",
                    "--output",
                    str(output),
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding="utf-8")))
            self.assertEqual(report["format_version"], 1)
            self.assertEqual(report["workload"]["dimensions"], 64)
            self.assertEqual(
                report["workload"]["fusion"],
                {"rrf_k": 60.0, "sparse_weight": 1.0, "dense_weight": 1.0},
            )
            self.assertEqual(
                [mode["mode"] for mode in report["reports"]],
                ["bm25", "dense", "hybrid"],
            )
            for mode in report["reports"]:
                self.assertIn("peak_resident_bytes", mode)
                self.assertIn("user_cpu_seconds", mode)
            self.assertEqual(len(report["binary"]["sha256"]), 64)
            self.assertIn("compiler", report["environment"])


if __name__ == "__main__":
    unittest.main()
