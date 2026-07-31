from __future__ import annotations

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

from analyze_method_b_v2_real_zed import (  # noqa: E402
    Candidate,
    derive_component_action,
    derive_scene_for_inventory,
    orientation_evidence,
    relation_label,
)


def candidate(
    *,
    target_fraction: float = 1.0,
    h_over_w: float = 0.6,
    height_p95: float = 50.0,
    cavities: int = 0,
    cavity_ratio: float = 0.0,
) -> Candidate:
    return Candidate(
        mask=np.zeros((4, 4), dtype=np.uint8),
        bbox=(0, 0, 10, 10),
        area_px=100.0,
        score=1.0,
        target_fraction=target_fraction,
        center_x=5.0,
        center_y=5.0,
        bbox_aspect=max(h_over_w, 1.0 / max(h_over_w, 0.01)),
        bbox_h_over_w=h_over_w,
        height_median_mm=height_p95 / 2.0,
        height_p95_mm=height_p95,
        cavity_count=cavities,
        cavity_area_ratio=cavity_ratio,
        largest_cavity_ratio=cavity_ratio,
        central_dark_ratio=0.0,
        edge_density=0.05,
        visible=True,
    )


class MethodBV2RealZedTest(unittest.TestCase):
    def test_red_tall_profile_overrides_false_hole_evidence(self) -> None:
        value, _, reason = orientation_evidence(
            candidate(
                h_over_w=1.8,
                height_p95=165.0,
                cavities=3,
                cavity_ratio=0.20,
            ),
            "red",
            "separate_clear",
        )
        self.assertEqual(value, "on_side")
        self.assertIn("vertical rectangular side profile", reason)

    def test_red_flat_large_holes_mean_upside_down(self) -> None:
        value, _, _ = orientation_evidence(
            candidate(
                h_over_w=0.58,
                height_p95=110.0,
                cavities=3,
                cavity_ratio=0.18,
            ),
            "red",
            "separate_clear",
        )
        self.assertEqual(value, "upside_down")

    def test_full_footprint_relation_thresholds(self) -> None:
        self.assertEqual(relation_label(candidate(target_fraction=0.95)), "inside_full")
        self.assertEqual(relation_label(candidate(target_fraction=0.75)), "boundary_overlap")
        self.assertEqual(relation_label(candidate(target_fraction=0.10)), "outside")

    def test_target_problem_takes_priority_over_orientation(self) -> None:
        self.assertEqual(
            derive_component_action("upside_down", "boundary_overlap"),
            "reposition_required",
        )

    def test_missing_known_component_requires_inspection(self) -> None:
        rows = [
            {
                "component_colour": "red",
                "pred_present": "yes",
                "pred_target_relation": "inside_full",
                "pred_relation_or_visibility": "separate_clear",
                "pred_orientation": "upright",
                "orientation_confidence": 0.9,
            }
        ]
        state, action, _ = derive_scene_for_inventory(rows, ("red", "yellow"))
        self.assertEqual(state, "known_component_absent")
        self.assertEqual(action, "inspect_again")

    def test_severe_stack_occlusion_stays_uncertain(self) -> None:
        rows = [
            {
                "component_colour": colour,
                "pred_present": "yes",
                "pred_target_relation": "inside_full",
                "pred_relation_or_visibility": relation,
                "pred_orientation": orientation,
                "orientation_confidence": confidence,
            }
            for colour, relation, orientation, confidence in (
                ("red", "stacked_top", "upright", 0.8),
                (
                    "yellow",
                    "stacked_middle_severe_occlusion",
                    "intermediate_or_uncertain",
                    0.4,
                ),
            )
        ]
        state, action, _ = derive_scene_for_inventory(rows, ("red", "yellow"))
        self.assertEqual(state, "stacked_components_with_orientation_uncertainty")
        self.assertEqual(action, "inspect_again")


if __name__ == "__main__":
    unittest.main()
