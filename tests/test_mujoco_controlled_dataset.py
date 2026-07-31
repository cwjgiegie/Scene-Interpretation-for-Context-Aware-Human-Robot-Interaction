from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "sim" / "mujoco").exists():
    PROJECT_ROOT = Path(__file__).absolute().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate_mujoco_lego_controlled_dataset import (  # noqa: E402
    DEFAULT_LABELS,
    DEFAULT_MODEL,
    build_controlled_rows,
)
from lego_task_readiness_baseline import load_label_map, predict  # noqa: E402


class ControlledDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        external_asset = (
            PROJECT_ROOT
            / "external"
            / "mujoco_menagerie"
            / "universal_robots_ur10e"
            / "assets"
            / "base_0.obj"
        )
        if not external_asset.is_file():
            raise unittest.SkipTest(
                "Optional mujoco_menagerie UR10e assets are not published"
            )
        cls.rows = build_controlled_rows(PROJECT_ROOT / DEFAULT_MODEL)
        label_map = load_label_map(PROJECT_ROOT / DEFAULT_LABELS)
        cls.predictions, _ = predict(cls.rows, label_map, 0.6)

    def test_dataset_is_balanced(self) -> None:
        self.assertEqual(len(self.rows), 60)
        counts = Counter(row["manual_state_label"] for row in self.rows)
        self.assertEqual(set(counts.values()), {12})

    def test_held_out_split_is_balanced(self) -> None:
        held_out = [row for row in self.rows if row["split"] == "held_out"]
        self.assertEqual(len(held_out), 15)
        counts = Counter(row["manual_state_label"] for row in held_out)
        self.assertEqual(set(counts.values()), {3})

    def test_exact_pose_rules_match_ground_truth(self) -> None:
        self.assertTrue(all(row["state_match"] == "true" for row in self.predictions))
        self.assertTrue(
            all(row["decision_match"] == "true" for row in self.predictions)
        )


if __name__ == "__main__":
    unittest.main()
