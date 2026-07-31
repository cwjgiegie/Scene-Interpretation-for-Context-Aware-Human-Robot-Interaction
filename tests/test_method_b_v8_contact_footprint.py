from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = Path(__file__).absolute().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyze_method_b_v8_contact_footprint_real_zed import (  # noqa: E402
    contact_footprint_mask,
    empty_candidate,
    relation_label,
    target_fraction,
)


class MethodBV8ContactFootprintTest(unittest.TestCase):
    def setUp(self) -> None:
        self.target = np.zeros((1000, 1000), dtype=np.uint8)
        cv2.rectangle(self.target, (100, 100), (900, 900), 255, -1)

    def test_raised_far_edge_silhouette_does_not_create_false_overlap(self) -> None:
        silhouette = np.zeros_like(self.target)
        cv2.rectangle(silhouette, (420, 70), (520, 160), 255, -1)

        raw_fraction = target_fraction(silhouette, self.target)
        contact = contact_footprint_mask(silhouette, (420, 70, 101, 91), "red")
        contact_fraction = target_fraction(contact, self.target)

        self.assertLess(raw_fraction, 0.92)
        self.assertGreaterEqual(contact_fraction, 0.92)

    def test_real_near_edge_crossing_remains_boundary_overlap(self) -> None:
        silhouette = np.zeros_like(self.target)
        cv2.rectangle(silhouette, (420, 830), (520, 930), 255, -1)

        contact = contact_footprint_mask(silhouette, (420, 830, 101, 101), "red")
        contact_fraction = target_fraction(contact, self.target)

        self.assertGreaterEqual(contact_fraction, 0.20)
        self.assertLess(contact_fraction, 0.92)

    def test_physical_override_is_limited_to_validated_upper_right_cases(self) -> None:
        candidate = replace(
            empty_candidate(self.target.shape),
            colour="red",
            visible=True,
            target_fraction=0.60,
            physical_margin_mm=-10.0,
            physical_nearest_edge="right",
        )
        self.assertEqual(relation_label(candidate, True), "inside_full")
        self.assertEqual(relation_label(candidate, False), "boundary_overlap")
        lower_edge = replace(candidate, physical_nearest_edge="lower")
        self.assertEqual(relation_label(lower_edge, True), "boundary_overlap")

    def test_blue_contact_band_is_not_shifted_like_a_raised_brick(self) -> None:
        silhouette = np.zeros_like(self.target)
        cv2.rectangle(silhouette, (420, 70), (520, 160), 255, -1)

        red_contact = contact_footprint_mask(silhouette, (420, 70, 101, 91), "red")
        blue_contact = contact_footprint_mask(silhouette, (420, 70, 101, 91), "blue")

        self.assertLess(np.min(np.where(red_contact > 0)[0]), np.min(np.where(blue_contact > 0)[0]))


if __name__ == "__main__":
    unittest.main()
