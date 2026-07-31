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

from analyze_method_b_v4_real_zed import scaled_area_expectation, select_candidate  # noqa: E402


class MethodBV4AreaNormalisationTest(unittest.TestCase):
    def test_hd1080_board_scale_accepts_realistic_red_contour(self) -> None:
        board_box = (768, 298, 621, 506)
        minimum, maximum, ideal = scaled_area_expectation("red", board_box)
        self.assertLess(minimum, 8417.0)
        self.assertGreater(maximum, 8417.0)
        self.assertGreater(ideal, 1900.0)

        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        target = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.rectangle(target, (768, 298), (1388, 803), 255, -1)
        raw_red = np.zeros_like(target)
        cv2.rectangle(raw_red, (1000, 500), (1093, 590), 255, -1)

        candidate = select_candidate(
            image,
            np.full(image.shape[:2], 1.0, dtype=np.float32),
            None,
            "red",
            raw_red,
            np.zeros_like(target),
            np.zeros_like(target),
            target,
            board_box,
        )
        self.assertTrue(candidate.visible)
        self.assertGreater(candidate.area_px, 8000.0)


if __name__ == "__main__":
    unittest.main()
