from __future__ import annotations

import json
import os
import select
import signal
import socket
import subprocess
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("REPORECALL_BINARY", PROJECT_ROOT / "build-grpc" / "reporecall"))
PROCESSED = PROJECT_ROOT / "data" / "sample" / "processed"
RUN_GRPC_TESTS = os.environ.get("REPORECALL_RUN_GRPC_TESTS") == "1"
MODEL_MANIFEST_VALUE = os.environ.get("REPORECALL_GRPC_MODEL_MANIFEST")
MODEL_MANIFEST = Path(MODEL_MANIFEST_VALUE) if MODEL_MANIFEST_VALUE else None


def available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@unittest.skipUnless(RUN_GRPC_TESTS, "set REPORECALL_RUN_GRPC_TESTS=1")
class GrpcIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        if not BINARY.is_file():
            self.fail(f"gRPC-enabled native binary is missing: {BINARY}")
        self.port = available_port()
        self.target = f"127.0.0.1:{self.port}"
        self.mode = "hybrid" if MODEL_MANIFEST is not None else "bm25"
        server_arguments = [
            str(BINARY),
            "serve-grpc",
            "--documents",
            str(PROCESSED / "documents.tsv"),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--workers",
            "2",
            "--max-request-bytes",
            "128",
            "--mode",
            self.mode,
            "--top-k",
            "3",
        ]
        if MODEL_MANIFEST is not None:
            if not MODEL_MANIFEST.is_file():
                self.fail(f"gRPC model manifest is missing: {MODEL_MANIFEST}")
            server_arguments.extend(
                (
                    "--document-vectors",
                    str(MODEL_MANIFEST.parent / "document_vectors.tsv"),
                    "--query-encoder",
                    "onnx",
                    "--model-manifest",
                    str(MODEL_MANIFEST),
                )
            )
        self.process = subprocess.Popen(
            server_arguments,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.process.stdout is not None
        readable, _, _ = select.select([self.process.stdout], [], [], 15.0)
        if not readable:
            self.fail("gRPC service did not report readiness within fifteen seconds")
        ready_line = self.process.stdout.readline()
        if self.process.poll() is not None:
            assert self.process.stderr is not None
            self.fail(f"gRPC service exited during startup: {self.process.stderr.read()}")
        ready = json.loads(ready_line)
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["transport"], "grpc")
        self.assertEqual(ready["port"], self.port)

    def tearDown(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.process.returncode not in (0, -signal.SIGTERM):
            assert self.process.stderr is not None
            self.fail(
                f"gRPC service exited with {self.process.returncode}: {self.process.stderr.read()}"
            )
        if self.process.stdout is not None:
            self.process.stdout.close()
        if self.process.stderr is not None:
            self.process.stderr.close()

    def command(self, name: str, *arguments: str) -> dict[str, object]:
        result = subprocess.run(
            [str(BINARY), name, "--target", self.target, *arguments],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return json.loads(result.stdout)

    def test_search_health_and_reload(self) -> None:
        health = self.command("grpc-health")
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["generation"], 1)
        self.assertEqual(health["documents"], 12)

        search = self.command(
            "grpc-search",
            "--query",
            "duplicate request after a connection retry",
            "--mode",
            self.mode,
            "--top-k",
            "3",
        )
        self.assertEqual(search["generation"], 1)
        self.assertEqual(search["mode"], self.mode)
        self.assertEqual(len(search["results"]), 3)
        if MODEL_MANIFEST is None:
            self.assertEqual(search["results"][0]["id"], "pr:payments:205")
        else:
            self.assertIn("pr:payments:205", [result["id"] for result in search["results"]])

        reload_result = self.command("grpc-reload")
        self.assertEqual(reload_result["generation"], 2)
        self.assertEqual(self.command("grpc-health")["generation"], 2)

        oversized = subprocess.run(
            [
                str(BINARY),
                "grpc-search",
                "--target",
                self.target,
                "--query",
                "x" * 129,
                "--mode",
                self.mode,
                "--top-k",
                "3",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(oversized.returncode, 2)
        self.assertIn("gRPC search failed (8)", oversized.stderr)


if __name__ == "__main__":
    unittest.main()
