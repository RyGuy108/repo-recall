from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("REPORECALL_BINARY", PROJECT_ROOT / "build-onnx" / "reporecall"))
MANIFEST = Path(
    os.environ.get(
        "REPORECALL_ONNX_MANIFEST",
        PROJECT_ROOT / "models" / "generated" / "sample_projection" / "manifest.json",
    )
)
PROCESSED = PROJECT_ROOT / "data" / "sample" / "processed"
RUN_ONNX_TESTS = os.environ.get("REPORECALL_RUN_ONNX_TESTS") == "1"


@unittest.skipUnless(RUN_ONNX_TESTS, "set REPORECALL_RUN_ONNX_TESTS=1")
class OnnxIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        if not BINARY.is_file():
            self.fail(f"ONNX-enabled native binary is missing: {BINARY}")
        if not MANIFEST.is_file():
            self.fail(f"model manifest is missing: {MANIFEST}")
        self.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def run_json(self, *arguments: str) -> dict[str, object]:
        result = subprocess.run(
            [str(BINARY), *arguments],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    def test_python_and_cpp_embeddings_match(self) -> None:
        result = self.run_json(
            "embed",
            "--query-encoder",
            "onnx",
            "--model-manifest",
            str(MANIFEST),
            "--query",
            str(self.manifest["parity_text"]),
        )
        actual = result["vector"]
        expected = self.manifest["parity_vector"]
        self.assertEqual(result["dimensions"], self.manifest["output_dimensions"])
        self.assertEqual(len(actual), len(expected))
        maximum_error = max(
            abs(float(left) - float(right)) for left, right in zip(actual, expected)
        )
        self.assertLess(maximum_error, 1e-6)
        self.assertAlmostEqual(
            math.sqrt(sum(float(value) ** 2 for value in actual)), 1.0, places=5
        )

    def test_batch_export_writes_native_vectors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="reporecall-onnx-test-") as temporary:
            document_output = Path(temporary) / "documents.tsv"
            query_output = Path(temporary) / "queries.tsv"
            result = self.run_json(
                "export-vectors",
                "--documents",
                str(PROCESSED / "documents.tsv"),
                "--queries",
                str(PROCESSED / "queries.tsv"),
                "--document-output",
                str(document_output),
                "--query-output",
                str(query_output),
                "--query-encoder",
                "onnx",
                "--model-manifest",
                str(MANIFEST),
                "--batch-size",
                "4",
            )
            self.assertEqual(result["batch_size"], 4)
            self.assertEqual(result["dimensions"], self.manifest["output_dimensions"])
            self.assertEqual(len(document_output.read_text(encoding="utf-8").splitlines()), 14)
            self.assertEqual(len(query_output.read_text(encoding="utf-8").splitlines()), 14)


if __name__ == "__main__":
    unittest.main()
