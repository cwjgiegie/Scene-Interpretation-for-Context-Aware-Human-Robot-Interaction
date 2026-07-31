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

from rgbd_geometry_state_method import fuse_rgb_and_geometry  # noqa: E402


class RgbdGeometryStateMethodTest(unittest.TestCase):
    def test_outside_geometry_overrides_rgb_ready_state(self) -> None:
        state, reason = fuse_rgb_and_geometry("upright_ready", "outside")
        self.assertEqual(state, "outside_target_area")
        self.assertEqual(reason, "3d_centroid_outside_target_area")

    def test_inside_geometry_keeps_rgb_orientation(self) -> None:
        state, reason = fuse_rgb_and_geometry("upside_down", "inside")
        self.assertEqual(state, "upside_down")
        self.assertEqual(reason, "rgb_orientation_with_3d_area_confirmed")

    def test_conflicting_rgb_area_prediction_becomes_uncertain(self) -> None:
        state, reason = fuse_rgb_and_geometry("outside_target_area", "inside")
        self.assertEqual(state, "occluded_or_uncertain")
        self.assertEqual(reason, "rgb_and_3d_area_evidence_conflict")


if __name__ == "__main__":
    unittest.main()
