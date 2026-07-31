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

from method_b_real_zed_temporal_safety import AreaAwareTemporalSafety  # noqa: E402


class AreaAwareTemporalSafetyTest(unittest.TestCase):
    def test_sustained_area_loss_requires_inspection_until_recovery(self) -> None:
        gate = AreaAwareTemporalSafety(reference_samples=3, confirmation_samples=3, low_area_ratio=0.65)
        self.assertEqual(gate.update("ready_to_use", 100.0), "inspect_again")
        self.assertEqual(gate.update("ready_to_use", 101.0), "inspect_again")
        self.assertEqual(gate.update("ready_to_use", 99.0), "inspect_again")
        self.assertEqual(gate.update("ready_to_use", 100.0), "ready_to_use")

        self.assertEqual(gate.update("ready_to_use", 50.0), "ready_to_use")
        self.assertEqual(gate.update("ready_to_use", 49.0), "ready_to_use")
        self.assertEqual(gate.update("ready_to_use", 48.0), "inspect_again")

        self.assertEqual(gate.update("ready_to_use", 100.0), "inspect_again")
        self.assertEqual(gate.update("ready_to_use", 100.0), "inspect_again")
        self.assertEqual(gate.update("ready_to_use", 100.0), "ready_to_use")


if __name__ == "__main__":
    unittest.main()
