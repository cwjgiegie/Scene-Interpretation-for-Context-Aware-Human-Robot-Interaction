from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = Path(__file__).absolute().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from method_b_noise_sensitivity import (  # noqa: E402
    fuse_noisy_geometry,
    geometry_status_from_margin,
    signed_rectangle_margin,
)


class MethodBNoiseSensitivityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bounds = {"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0}

    def test_signed_margin_is_positive_inside_and_negative_outside(self) -> None:
        self.assertAlmostEqual(signed_rectangle_margin(0.5, 0.5, self.bounds), 0.5)
        self.assertAlmostEqual(signed_rectangle_margin(1.1, 0.5, self.bounds), -0.1)

    def test_tolerance_band_returns_uncertain(self) -> None:
        self.assertEqual(geometry_status_from_margin(0.004, 0.005), "boundary_uncertain")
        self.assertEqual(geometry_status_from_margin(-0.004, 0.005), "boundary_uncertain")

    def test_outside_and_uncertain_fusion(self) -> None:
        self.assertEqual(
            fuse_noisy_geometry("upright_ready", "outside")[0],
            "outside_target_area",
        )
        self.assertEqual(
            fuse_noisy_geometry("upright_ready", "boundary_uncertain")[0],
            "occluded_or_uncertain",
        )


if __name__ == "__main__":
    unittest.main()
