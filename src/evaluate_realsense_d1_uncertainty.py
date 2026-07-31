"""Evaluate the post-test RealSense D1 evidence-quality rejection diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import precision_recall_fscore_support


ROOT = Path(__file__).parents[1]
DEFAULT_PROTOCOL = ROOT / "config/realsense_d1_uncertainty_diagnostic_2026-07-31.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_mask(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Cannot read mask: {path}")
    return mask > 0


def minimum_group_gap(rows: list[dict[str, str]]) -> float | None:
    detected = [row for row in rows if row["candidate_status"] == "detected"]
    if len(detected) < 2:
        return None
    masks = [read_mask(ROOT / row["mask_path"]) for row in detected]
    distances = []
    for left in range(len(masks)):
        distance = cv2.distanceTransform((~masks[left]).astype(np.uint8), cv2.DIST_L2, 3)
        for right in range(left + 1, len(masks)):
            distances.append(float(distance[masks[right]].min()))
    return min(distances)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic: {output}")
    output.mkdir(parents=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    bounds = protocol["rules"]["area_bounds_px"]
    gap_threshold = protocol["rules"]["multi_object_minimum_gap_px"]["threshold"]

    all_rows = []
    for feature_path in args.features:
        all_rows.extend(read_csv(feature_path.resolve()))
    by_recording: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in all_rows:
        by_recording[row["recording_id"]].append(row)

    exclude_temporal = protocol.get("evaluation_scope", {}).get(
        "exclude_target_relation_not_applicable_from_static_metrics", False
    )
    predictions = []
    for recording_id, rows in sorted(by_recording.items()):
        gap = minimum_group_gap(rows)
        group_close = gap is not None and gap < gap_threshold
        for row in rows:
            reasons = []
            if row["candidate_status"] != "detected":
                reasons.append("candidate_absent")
            else:
                area = float(row["area_px"])
                lower, upper = bounds[row["component_colour"]]
                if area < lower:
                    reasons.append("area_below_train_plausibility_range")
                if area > upper:
                    reasons.append("area_above_train_plausibility_range")
            if group_close:
                reasons.append("interacting_candidate_masks")
            predicted_uncertain = bool(reasons)
            in_static_evaluation = not (
                exclude_temporal and row["target_relation"] == "not_applicable"
            )
            expected_uncertain = row["visibility"] != "clear"
            if not exclude_temporal:
                expected_uncertain = (
                    expected_uncertain
                    or row["target_relation"] == "not_applicable"
                )
            predictions.append(
                {
                    "recording_id": recording_id,
                    "component_id": row["component_id"],
                    "split": row["split"],
                    "component_colour": row["component_colour"],
                    "visibility": row["visibility"],
                    "target_relation": row["target_relation"],
                    "in_static_evaluation": in_static_evaluation,
                    "expected_uncertain": expected_uncertain,
                    "predicted_uncertain": predicted_uncertain,
                    "decision": "occluded_or_uncertain" if predicted_uncertain else "accepted",
                    "reasons": ";".join(reasons),
                    "area_px": row["area_px"],
                    "group_minimum_gap_px": "" if gap is None else round(gap, 6),
                }
            )

    evaluated = [row for row in predictions if row["in_static_evaluation"]]
    truth = [row["expected_uncertain"] for row in evaluated]
    predicted = [row["predicted_uncertain"] for row in evaluated]
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, labels=[True], average=None, zero_division=0
    )
    expected_clear = sum(not value for value in truth)
    accepted_clear = sum(not p and not t for p, t in zip(predicted, truth))
    false_accepts = [
        row for row in evaluated if row["expected_uncertain"] and not row["predicted_uncertain"]
    ]
    false_rejects = [
        row for row in evaluated if not row["expected_uncertain"] and row["predicted_uncertain"]
    ]
    summary = {
        "schema_version": "realsense_d1_uncertainty_diagnostic_v1",
        "status": protocol["status"],
        "components": len(predictions),
        "static_evaluated_components": len(evaluated),
        "deferred_temporal_components": len(predictions) - len(evaluated),
        "expected_uncertain_components": sum(truth),
        "predicted_uncertain_components": sum(predicted),
        "uncertain_precision": float(precision[0]),
        "uncertain_recall": float(recall[0]),
        "uncertain_f1": float(f1[0]),
        "clear_acceptance_rate": accepted_clear / expected_clear if expected_clear else 0.0,
        "static_scope_rejection_rate": sum(predicted) / len(evaluated),
        "false_accept_count": len(false_accepts),
        "false_reject_count": len(false_rejects),
        "scientific_limit": protocol["scientific_limit"],
    }
    fields = [
        "recording_id",
        "component_id",
        "split",
        "component_colour",
        "visibility",
        "target_relation",
        "in_static_evaluation",
        "expected_uncertain",
        "predicted_uncertain",
        "decision",
        "reasons",
        "area_px",
        "group_minimum_gap_px",
    ]
    write_csv(output / "predictions.csv", predictions, fields)
    write_csv(output / "false_accepts.csv", false_accepts, fields)
    write_csv(output / "false_rejects.csv", false_rejects, fields)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
