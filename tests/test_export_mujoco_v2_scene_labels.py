from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from export_mujoco_v2_scene_labels import (  # noqa: E402
    footprint_spatial_state,
    orientation_state,
    projected_box_points_xy,
)


class V2SceneLabelExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bounds = {"x_min": 0.33, "x_max": 0.77, "y_min": -0.16, "y_max": 0.16}

    def test_centered_upright_brick_is_fully_inside(self) -> None:
        points = projected_box_points_xy((0.55, 0.0, 0.445), (1.0, 0.0, 0.0, 0.0))
        state, fraction = footprint_spatial_state(points, self.bounds)
        self.assertEqual(state, "inside_full")
        self.assertEqual(fraction, 1.0)

    def test_mj012_like_pose_is_boundary_overlap(self) -> None:
        points = projected_box_points_xy(
            (0.55, 0.14, 0.445),
            (0.258819, 0.0, 0.0, 0.965926),
        )
        state, fraction = footprint_spatial_state(points, self.bounds)
        self.assertEqual(state, "boundary_overlap")
        self.assertLess(fraction, 1.0)

    def test_far_brick_is_outside(self) -> None:
        points = projected_box_points_xy((0.90, 0.0, 0.445), (1.0, 0.0, 0.0, 0.0))
        state, fraction = footprint_spatial_state(points, self.bounds)
        self.assertEqual(state, "outside")
        self.assertEqual(fraction, 0.0)

    def test_orientation_is_independent_from_location(self) -> None:
        self.assertEqual(orientation_state(1.0), "upright")
        self.assertEqual(orientation_state(-1.0), "upside_down")
        self.assertEqual(orientation_state(0.0), "on_side")
        self.assertEqual(orientation_state(0.6), "intermediate_or_uncertain")


if __name__ == "__main__":
    unittest.main()

