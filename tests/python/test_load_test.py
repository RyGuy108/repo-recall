from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = PROJECT_ROOT / "tools" / "python" / "load_test.py"
SPEC = importlib.util.spec_from_file_location("load_test", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {MODULE_PATH}")
load_test = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = load_test
SPEC.loader.exec_module(load_test)


class LoadTestUnitTests(unittest.TestCase):
    def test_percentile_interpolates(self) -> None:
        self.assertEqual(load_test.percentile([1.0, 2.0, 3.0], 0.5), 2.0)
        self.assertEqual(load_test.percentile([1.0, 3.0], 0.5), 2.0)

    def test_query_reader_filters_splits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="reporecall-load-test-") as temporary:
            path = Path(temporary) / "queries.tsv"
            path.write_text(
                "# reporecall-queries-v1\n"
                "id\tsplit\trepository\ttimestamp\ttext\trelevant_ids\n"
                "q1\ttest\tdemo/repo\t2026-01-01T00:00:00Z\tfirst query\td1\n"
                "q2\ttrain\tdemo/repo\t2026-01-02T00:00:00Z\tsecond query\td2\n",
                encoding="utf-8",
            )
            self.assertEqual(load_test.read_queries(path, "test"), ["first query"])
            self.assertEqual(len(load_test.read_queries(path, "all")), 2)


if __name__ == "__main__":
    unittest.main()
