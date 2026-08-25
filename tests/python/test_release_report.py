from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = PROJECT_ROOT / "tools" / "python" / "release_report.py"
SPEC = importlib.util.spec_from_file_location("release_report", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {MODULE_PATH}")
release_report = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = release_report
SPEC.loader.exec_module(release_report)


class ReleaseReportUnitTests(unittest.TestCase):
    def test_wilson_interval_for_perfect_small_sample_is_honest(self) -> None:
        lower, upper = release_report.wilson_interval(10, 10)
        self.assertGreater(lower, 0.70)
        self.assertLess(lower, 0.73)
        self.assertAlmostEqual(upper, 1.0)

    def test_mode_index_requires_complete_matrix(self) -> None:
        benchmark = {
            "reports": [
                {"mode": "bm25"},
                {"mode": "dense"},
                {"mode": "hybrid"},
            ]
        }
        self.assertEqual(
            set(release_report.report_by_mode(benchmark)),
            {"bm25", "dense", "hybrid"},
        )


if __name__ == "__main__":
    unittest.main()
