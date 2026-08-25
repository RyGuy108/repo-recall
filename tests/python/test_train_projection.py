from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLS = PROJECT_ROOT / "tools" / "python"
sys.path.insert(0, str(TOOLS))
MODULE_PATH = TOOLS / "train_projection.py"
SPEC = importlib.util.spec_from_file_location("reporecall_train_projection", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {MODULE_PATH}")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ProjectionTrainingTests(unittest.TestCase):
    def test_projection_is_normalized_and_deterministic(self) -> None:
        weights = MODULE.initialize_projection(8, 4, 17)
        first = MODULE.project([1.0, 0.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0], weights)
        second = MODULE.project([1.0, 0.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0], weights)
        self.assertEqual(first, second)
        self.assertAlmostEqual(math.sqrt(sum(value * value for value in first)), 1.0)

    def test_training_moves_a_positive_pair_ahead_of_a_negative(self) -> None:
        documents = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        queries = [MODULE.TrainingQuery("q", "train", "query", ("positive",))]
        query_vectors = [[0.8, 0.2, 0.0]]
        weights, metrics = MODULE.train_projection(
            documents,
            queries,
            query_vectors,
            ["positive", "negative", "other"],
            output_dimensions=2,
            epochs=40,
            learning_rate=0.04,
            margin=0.2,
            seed=9,
        )
        positive = MODULE.squared_projected_distance(query_vectors[0], documents[0], weights)
        negative = MODULE.squared_projected_distance(query_vectors[0], documents[1], weights)
        self.assertLess(positive, negative)
        self.assertGreater(metrics["updates"], 0)


if __name__ == "__main__":
    unittest.main()
