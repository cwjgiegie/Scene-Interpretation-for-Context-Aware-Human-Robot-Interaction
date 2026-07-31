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

from analyze_method_b_v7_blue_height_real_zed import select_candidate  # noqa: E402


class MethodBV7BlueHeightTest(unittest.TestCase):
    def test_only_tall_blue_component_is_selected_on_blue_board(self) -> None:
        shape = (1080, 1920)
        board_box = (731, 335, 800, 641)
        target = np.zeros(shape, dtype=np.uint8)
        cv2.rectangle(target, (731, 335), (1530, 975), 255, -1)
        raw_blue = target.copy()
        predicted_board = np.full(shape, 1.0, dtype=np.float32)
        depth = np.full(shape, 0.989, dtype=np.float32)  # baseplate stud residual: 11 mm
        cv2.circle(depth, (1120, 620), 34, 0.945, -1)  # cylinder residual: 55 mm

        candidate = select_candidate(
            np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
            depth,
            predicted_board,
            "blue",
            raw_blue,
            np.zeros(shape, dtype=np.uint8),
            np.zeros(shape, dtype=np.uint8),
            target,
            board_box,
        )

        self.assertTrue(candidate.visible)
        self.assertAlmostEqual(candidate.center_x or 0.0, 1120.0, delta=4.0)
        self.assertAlmostEqual(candidate.center_y or 0.0, 620.0, delta=4.0)


if __name__ == "__main__":
    unittest.main()
