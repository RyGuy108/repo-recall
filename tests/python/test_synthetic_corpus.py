from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLS = PROJECT_ROOT / "tools" / "python"
sys.path.insert(0, str(TOOLS))
MODULE_PATH = TOOLS / "generate_synthetic_corpus.py"
SPEC = importlib.util.spec_from_file_location("generate_synthetic_corpus", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {MODULE_PATH}")
synthetic = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = synthetic
SPEC.loader.exec_module(synthetic)


def data_rows(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    rows = list(csv.reader(lines, delimiter="\t"))
    return rows[1:]


class SyntheticCorpusTests(unittest.TestCase):
    def test_generation_is_sized_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "synthetic"
            manifest = synthetic.generate(output, 50, 20, 16, 5, 123, False)
            self.assertEqual(manifest["counts"]["documents"], 50)
            self.assertEqual(manifest["counts"]["queries"], 20)
            self.assertEqual(len(data_rows(output / "documents.tsv")), 50)
            self.assertEqual(len(data_rows(output / "queries.tsv")), 20)
            self.assertEqual(len(data_rows(output / "document_vectors.tsv")[0]), 17)

            first_vectors = (output / "query_vectors.tsv").read_bytes()
            synthetic.generate(output, 50, 20, 16, 5, 123, True)
            self.assertEqual(first_vectors, (output / "query_vectors.tsv").read_bytes())
            loaded_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(loaded_manifest["synthetic"])

    def test_invalid_size_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "must be positive"):
                synthetic.generate(Path(temporary_directory) / "output", 0, 1, 8, 1, 42, False)


if __name__ == "__main__":
    unittest.main()

