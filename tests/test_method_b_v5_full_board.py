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

from analyze_method_b_v5_full_board_real_zed import (  # noqa: E402
    FULL_BOARD_1080_POINTS,
    calibrated_full_board_1080,
)


class MethodBV5FullBoardTest(unittest.TestCase):
    def test_hd1080_calibration_returns_complete_outer_quad(self) -> None:
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        points = np.array(
            [(round(x * 1920), round(y * 1080)) for x, y in FULL_BOARD_1080_POINTS],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(image, points, (255, 100, 20))

        board, box = calibrated_full_board_1080(image)

        self.assertIsNotNone(box)
        self.assertGreater(np.count_nonzero(board), 400_000)
        for point in points:
            self.assertEqual(int(board[point[1], point[0]]), 255)

    def test_non_hd1080_view_is_not_silently_calibrated(self) -> None:
        board, box = calibrated_full_board_1080(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertIsNone(box)
        self.assertEqual(np.count_nonzero(board), 0)


if __name__ == "__main__":
    unittest.main()
