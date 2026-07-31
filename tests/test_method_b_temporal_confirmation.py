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

from method_b_temporal_confirmation import TemporalConfirmation  # noqa: E402


class TemporalConfirmationTest(unittest.TestCase):
    def test_three_matching_frames_confirm_state(self) -> None:
        confirmation = TemporalConfirmation(3)
        self.assertEqual(confirmation.update("upright_ready"), "occluded_or_uncertain")
        self.assertEqual(confirmation.update("upright_ready"), "occluded_or_uncertain")
        self.assertEqual(confirmation.update("upright_ready"), "upright_ready")

    def test_single_outlier_does_not_switch_confirmed_state(self) -> None:
        confirmation = TemporalConfirmation(3)
        for _ in range(3):
            confirmation.update("upright_ready")
        self.assertEqual(confirmation.update("outside_target_area"), "upright_ready")
        self.assertEqual(confirmation.update("upright_ready"), "upright_ready")

    def test_three_new_frames_switch_confirmed_state(self) -> None:
        confirmation = TemporalConfirmation(3)
        for _ in range(3):
            confirmation.update("upright_ready")
        self.assertEqual(confirmation.update("outside_target_area"), "upright_ready")
        self.assertEqual(confirmation.update("outside_target_area"), "upright_ready")
        self.assertEqual(
            confirmation.update("outside_target_area"), "outside_target_area"
        )


if __name__ == "__main__":
    unittest.main()
