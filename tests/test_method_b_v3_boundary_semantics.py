from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = Path(__file__).absolute().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyze_method_b_v3_real_zed import colour_mask, relation_label, select_candidate  # noqa: E402


class MethodBV3BoundarySemanticsTest(unittest.TestCase):
    def test_blue_component_on_exposed_blue_board_uses_height_evidence(self) -> None:
        shape = (120, 160)
        target = np.zeros(shape, dtype=np.uint8)
        cv2.rectangle(target, (30, 20), (130, 105), 255, -1)
        image = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
        image[target > 0] = (255, 80, 20)
        cv2.circle(image, (80, 62), 12, (255, 80, 20), -1)
        raw_blue = colour_mask(image, "blue", target)
        height_mask = np.zeros(shape, dtype=np.uint8)
        cv2.circle(height_mask, (80, 62), 12, 255, -1)
        depth_m = np.full(shape, 1.0, dtype=np.float32)
        cv2.circle(depth_m, (80, 62), 12, 0.95, -1)

        candidate = select_candidate(
            image,
            depth_m,
            np.full(shape, 1.0, dtype=np.float32),
            "blue",
            raw_blue,
            height_mask,
            np.zeros(shape, dtype=np.uint8),
            target,
            (30, 20, 101, 86),
        )

        self.assertTrue(candidate.visible)
        self.assertEqual(relation_label(candidate), "inside_full")
        self.assertAlmostEqual(candidate.center_x or 0.0, 80.5, delta=3.0)
        self.assertAlmostEqual(candidate.center_y or 0.0, 62.5, delta=3.0)


if __name__ == "__main__":
    unittest.main()
