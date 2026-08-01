"""Keep the portfolio claims aligned with the published frozen evidence."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load_json(relative_path: str) -> dict:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def _metric(metrics: dict, method: str, field: str) -> dict:
    for row in metrics["metric_summary"]:
        if (
            row["method"] == method
            and row["partition"] == "primary_held_out"
            and row["field"] == field
        ):
            return row
    raise AssertionError(f"Missing frozen metric: {method}/{field}")


def test_primary_zed_claims_match_frozen_metrics() -> None:
    metrics = _load_json("results/zed_held_out/final_metrics/metrics.json")
    expected = {
        ("method_a", "orientation"): (42, 22, 0.52381),
        ("method_a", "target_relation"): (42, 28, 0.666667),
        ("method_a", "action"): (42, 25, 0.595238),
        ("method_a", "all_fields_exact"): (42, 19, 0.452381),
        ("method_b", "orientation"): (42, 28, 0.666667),
        ("method_b", "target_relation"): (42, 37, 0.880952),
        ("method_b", "action"): (42, 30, 0.714286),
        ("method_b", "all_fields_exact"): (42, 26, 0.619048),
    }

    for key, (components, correct, accuracy) in expected.items():
        row = _metric(metrics, *key)
        assert row["components"] == components
        assert row["correct"] == correct
        assert math.isclose(row["accuracy"], accuracy, abs_tol=1e-6)


def test_pilot_claims_match_frozen_summaries() -> None:
    c1 = _load_json("results/c1_segmentation/frozen_test/summary.json")
    assert c1["ground_truth_objects"] == 4
    assert c1["matched_objects_iou_at_least_0_5"] == 3
    assert math.isclose(c1["object_recall"], 0.75)
    assert math.isclose(c1["matched_class_accuracy"], 1.0)
    assert math.isclose(c1["matched_mean_mask_iou"], 0.725278)

    realsense = _load_json(
        "results/realsense_d1/frozen_test_orientation/summary.json"
    )
    assert realsense["primary_components"] == 13
    assert realsense["detected_candidates"] == 13
    assert math.isclose(realsense["orientation_accuracy"], 12 / 13)
    assert math.isclose(realsense["orientation_macro_f1"], 0.9111111111111111)


def test_public_text_does_not_expose_windows_absolute_paths() -> None:
    absolute_windows_path = re.compile(r"[A-Za-z]:\\")
    checked_suffixes = {".csv", ".json", ".md", ".py", ".txt", ".yaml", ".yml"}

    leaked_paths: list[str] = []
    for path in ROOT.rglob("*"):
        ignored_parts = {
            ".git",
            ".venv",
            ".pytest_cache",
            "__pycache__",
            "reproduced",
        }
        if not path.is_file() or ignored_parts.intersection(path.parts):
            continue
        if path.suffix.lower() not in checked_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if absolute_windows_path.search(text):
            leaked_paths.append(str(path.relative_to(ROOT)))

    assert leaked_paths == []
