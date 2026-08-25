from __future__ import annotations

import http.client
import json
import os
import select
import signal
import socket
import subprocess
import time
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("REPORECALL_BINARY", PROJECT_ROOT / "build" / "reporecall"))
PROCESSED = PROJECT_ROOT / "data" / "sample" / "processed"
RUN_SERVICE_TESTS = os.environ.get("REPORECALL_RUN_SERVICE_TESTS") == "1"


def available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@unittest.skipUnless(RUN_SERVICE_TESTS, "set REPORECALL_RUN_SERVICE_TESTS=1")
class ServiceIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        if not BINARY.is_file():
            self.fail(f"native binary is missing: {BINARY}")
        self.port = available_port()
        self.process = subprocess.Popen(
            [
                str(BINARY),
                "serve",
                "--documents",
                str(PROCESSED / "documents.tsv"),
                "--document-vectors",
                str(PROCESSED / "document_vectors.tsv"),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--workers",
                "1",
                "--queue-capacity",
                "1",
                "--mode",
                "hybrid",
                "--top-k",
                "3",
            ],
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.process.stdout is not None
        readable, _, _ = select.select([self.process.stdout], [], [], 10.0)
        if not readable:
            self.fail("service did not report readiness within ten seconds")
        ready_line = self.process.stdout.readline()
        if self.process.poll() is not None:
            assert self.process.stderr is not None
            self.fail(f"service exited during startup: {self.process.stderr.read()}")
        ready = json.loads(ready_line)
        self.assertEqual(ready["status"], "ready")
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
            self.fail(f"service exited with {self.process.returncode}: {self.process.stderr.read()}")
        if self.process.stdout is not None:
            self.process.stdout.close()
        if self.process.stderr is not None:
            self.process.stderr.close()

    def request(
        self, method: str, path: str, body: str | None = None
    ) -> tuple[int, str, str]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            encoded = None if body is None else body.encode("utf-8")
            headers = {} if body is None else {"Content-Type": "text/plain; charset=utf-8"}
            connection.request(method, path, body=encoded, headers=headers)
            response = connection.getresponse()
            return response.status, response.getheader("Content-Type", ""), response.read().decode()
        finally:
            connection.close()

    def test_search_health_metrics_and_reload(self) -> None:
        status, _, body = self.request("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["generation"], 1)

        status, _, body = self.request(
            "POST",
            "/search?mode=hybrid&top_k=3",
            "duplicate request after a connection retry",
        )
        self.assertEqual(status, 200)
        search = json.loads(body)
        self.assertEqual(search["generation"], 1)
        self.assertEqual(search["mode"], "hybrid")
        self.assertEqual(len(search["results"]), 3)

        status, _, body = self.request("POST", "/reload", "")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["generation"], 2)

        status, content_type, body = self.request("GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertTrue(content_type.startswith("text/plain"))
        self.assertIn("reporecall_searches_total 1", body)
        self.assertIn("reporecall_reloads_total 1", body)

    def test_full_connection_queue_returns_503(self) -> None:
        active = socket.create_connection(("127.0.0.1", self.port), timeout=2)
        queued = None
        rejected = None
        try:
            active.sendall(b"POST /search HTTP/1.1\r\nContent-Length: 20\r\n")
            time.sleep(0.1)
            queued = socket.create_connection(("127.0.0.1", self.port), timeout=2)
            time.sleep(0.1)
            rejected = socket.create_connection(("127.0.0.1", self.port), timeout=2)
            response = rejected.recv(4096)
            self.assertIn(b"HTTP/1.1 503 Service Unavailable", response)
            self.assertIn(b"request queue is full", response)
        finally:
            active.close()
            if queued is not None:
                queued.close()
            if rejected is not None:
                rejected.close()

    def test_invalid_utf8_query_is_rejected_as_json(self) -> None:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(
                "POST",
                "/search?mode=bm25",
                body=b"\xff",
                headers={"Content-Type": "text/plain"},
            )
            response = connection.getresponse()
            body = response.read().decode("utf-8")
            self.assertEqual(response.status, 400)
            self.assertIn("valid UTF-8", json.loads(body)["error"])
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
