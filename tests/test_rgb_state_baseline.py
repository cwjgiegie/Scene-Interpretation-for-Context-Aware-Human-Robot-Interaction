from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = Path(__file__).absolute().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rgb_state_baseline import (  # noqa: E402
    FEATURE_NAMES,
    extract_features,
    weighted_knn_predict,
)


class RgbStateBaselineTest(unittest.TestCase):
    def test_rendered_image_features_are_finite(self) -> None:
        image_path = (
            PROJECT_ROOT
            / "data"
            / "mujoco_lego_state_readiness"
            / "rgb"
            / "development"
            / "upright_ready"
            / "MJ001.png"
        )
        if not image_path.is_file():
            self.skipTest("Optional generated MuJoCo fixture is not published")
        features = extract_features(image_path)
        self.assertEqual(set(features), set(FEATURE_NAMES))
        self.assertTrue(all(math.isfinite(value) for value in features.values()))
        self.assertGreater(features["area_fraction"], 0.0)

    def test_weighted_knn_uses_nearest_feature_group(self) -> None:
        development = np.array([[0.0], [0.1], [4.9], [5.0]], dtype=np.float64)
        labels = ["near_zero", "near_zero", "near_five", "near_five"]
        predicted, confidence, neighbours = weighted_knn_predict(
            development, labels, np.array([4.8]), k=3
        )
        self.assertEqual(predicted, "near_five")
        self.assertGreater(confidence, 0.5)
        self.assertEqual(len(neighbours), 3)


if __name__ == "__main__":
    unittest.main()
