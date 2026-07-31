from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import mujoco

from lego_task_readiness_baseline import load_label_map, predict, write_csv
from mujoco_lego_state_demo import (
    body_id,
    classify_state,
    local_z_alignment,
    target_bounds,
    target_status,
)


DEFAULT_MODEL = Path("sim/mujoco/ur10e_lego_state_readiness_scene.xml")
DEFAULT_LABELS = Path("config/lego_state_decision_labels.csv")
DEFAULT_DATA_DIR = Path("data/mujoco_lego_state_readiness")
DEFAULT_OUTPUT_DIR = Path("evaluation/mujoco_lego_state_readiness")

STATE_TO_ACTION = {
    "upright_ready": "ready_to_use",
    "upside_down": "flip_required",
    "on_side": "rotate_or_reposition",
    "outside_target_area": "reposition_required",
    "occluded_or_uncertain": "inspect_again",
}


def quaternion_multiply(left: Iterable[float], right: Iterable[float]) -> list[float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return [
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ]


def axis_angle_quaternion(axis: tuple[float, float, float], angle_deg: float) -> list[float]:
    angle = math.radians(angle_deg) / 2.0
    scale = math.sin(angle)
    return [math.cos(angle), axis[0] * scale, axis[1] * scale, axis[2] * scale]


def orientation_quaternion(state_label: str, yaw_deg: float) -> list[float]:
    yaw = axis_angle_quaternion((0.0, 0.0, 1.0), yaw_deg)
    if state_label in {"upright_ready", "outside_target_area"}:
        tilt = axis_angle_quaternion((1.0, 0.0, 0.0), 0.0)
    elif state_label == "upside_down":
        tilt = axis_angle_quaternion((1.0, 0.0, 0.0), 180.0)
    elif state_label == "on_side":
        tilt = axis_angle_quaternion((1.0, 0.0, 0.0), 90.0)
    elif state_label == "occluded_or_uncertain":
        tilt = axis_angle_quaternion((1.0, 0.0, 0.0), 50.0)
    else:
        raise ValueError(f"Unsupported state label: {state_label}")
    return quaternion_multiply(yaw, tilt)


def inside_positions(center_x: float, center_y: float) -> list[tuple[float, float]]:
    offsets = [
        (-0.12, -0.08),
        (0.00, -0.08),
        (0.12, -0.08),
        (-0.12, 0.00),
        (0.00, 0.00),
        (0.12, 0.00),
        (-0.12, 0.08),
        (0.00, 0.08),
        (0.12, 0.08),
        (-0.20, 0.00),
        (0.20, 0.00),
        (0.00, 0.14),
    ]
    return [(center_x + dx, center_y + dy) for dx, dy in offsets]


def outside_positions(bounds: dict[str, float]) -> list[tuple[float, float]]:
    center_x = (bounds["x_min"] + bounds["x_max"]) / 2.0
    center_y = (bounds["y_min"] + bounds["y_max"]) / 2.0
    return [
        (bounds["x_max"] + 0.03, center_y),
        (bounds["x_max"] + 0.10, center_y + 0.05),
        (bounds["x_min"] - 0.03, center_y),
        (bounds["x_min"] - 0.10, center_y - 0.05),
        (center_x, bounds["y_max"] + 0.03),
        (center_x + 0.10, bounds["y_max"] + 0.08),
        (center_x, bounds["y_min"] - 0.03),
        (center_x - 0.10, bounds["y_min"] - 0.08),
        (bounds["x_max"] + 0.03, bounds["y_max"] + 0.03),
        (bounds["x_min"] - 0.03, bounds["y_max"] + 0.03),
        (bounds["x_max"] + 0.03, bounds["y_min"] - 0.03),
        (bounds["x_min"] - 0.03, bounds["y_min"] - 0.03),
    ]


def split_for_index(index: int) -> str:
    return "held_out" if index in {2, 6, 10} else "development"


def build_controlled_rows(model_path: Path) -> list[dict[str, Any]]:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    probe_body = body_id(model, "brick_probe")
    bounds = target_bounds(model, data)
    center_x = (bounds["x_min"] + bounds["x_max"]) / 2.0
    center_y = (bounds["y_min"] + bounds["y_max"]) / 2.0
    canonical_inside = inside_positions(center_x, center_y)
    canonical_outside = outside_positions(bounds)
    state_order = [
        "upright_ready",
        "upside_down",
        "on_side",
        "outside_target_area",
        "occluded_or_uncertain",
    ]
    yaw_values = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0] * 2

    rows: list[dict[str, Any]] = []
    case_number = 1
    for state_label in state_order:
        positions = canonical_outside if state_label == "outside_target_area" else canonical_inside
        for index, ((x, y), yaw_deg) in enumerate(zip(positions, yaw_values)):
            quaternion = orientation_quaternion(state_label, yaw_deg)
            object_z = {
                "upright_ready": 0.445,
                "upside_down": 0.445,
                "on_side": 0.465,
                "outside_target_area": 0.445,
                "occluded_or_uncertain": 0.475,
            }[state_label]
            model.body_pos[probe_body] = [x, y, object_z]
            model.body_quat[probe_body] = quaternion
            mujoco.mj_forward(model, data)

            world_x, world_y, world_z = (float(value) for value in data.xpos[probe_body])
            z_score = local_z_alignment(data, probe_body)
            area_status = target_status(world_x, world_y, bounds)
            observed_state = classify_state(z_score, area_status)
            confidence = 0.52 if state_label == "occluded_or_uncertain" else 0.95

            rows.append(
                {
                    "case_id": f"MJ{case_number:03d}",
                    "split": split_for_index(index),
                    "source_id": model_path.stem,
                    "frame_id": case_number - 1,
                    "time_s": 0.0,
                    "object_id": "brick_probe",
                    "object_class": "known_lego_component",
                    "observed_state_label": observed_state,
                    "target_area_status": area_status,
                    "confidence": confidence,
                    "manual_state_label": state_label,
                    "manual_recommended_action": STATE_TO_ACTION[state_label],
                    "mujoco_x_m": round(world_x, 4),
                    "mujoco_y_m": round(world_y, 4),
                    "mujoco_z_m": round(world_z, 4),
                    "mujoco_quat_w": round(float(quaternion[0]), 6),
                    "mujoco_quat_x": round(float(quaternion[1]), 6),
                    "mujoco_quat_y": round(float(quaternion[2]), 6),
                    "mujoco_quat_z": round(float(quaternion[3]), 6),
                    "yaw_deg": yaw_deg,
                    "local_z_alignment": round(z_score, 4),
                    "notes": (
                        "Controlled MuJoCo case. Ground truth comes from the exact "
                        "simulator pose; this validates the rule/data pipeline, not "
                        "real-camera perception accuracy."
                    ),
                }
            )
            case_number += 1
    return rows


def subset_summary(
    predictions: list[dict[str, Any]], split_name: str
) -> dict[str, Any]:
    subset = [row for row in predictions if row.get("split") == split_name]
    state_correct = sum(row.get("state_match") == "true" for row in subset)
    decision_correct = sum(row.get("decision_match") == "true" for row in subset)
    return {
        "rows": len(subset),
        "state_accuracy": round(state_correct / len(subset), 3) if subset else None,
        "decision_accuracy": round(decision_correct / len(subset), 3) if subset else None,
        "manual_state_counts": dict(Counter(row["manual_state_label"] for row in subset)),
        "predicted_state_counts": dict(
            Counter(row["predicted_state_label"] for row in subset)
        ),
    }


def markdown_report(summary: dict[str, Any]) -> str:
    development = summary["splits"]["development"]
    held_out = summary["splits"]["held_out"]
    return f"""# MuJoCo Controlled State-Readiness Dataset

Date generated: 2026-07-11

## Outcome

The controlled generator produced **{summary['input_rows']}** cases covering five
state-to-decision labels. It uses **{development['rows']} development cases** and
**{held_out['rows']} held-out cases**.

| Split | Cases | State accuracy | Decision accuracy |
| --- | ---: | ---: | ---: |
| Development | {development['rows']} | {development['state_accuracy']:.3f} | {development['decision_accuracy']:.3f} |
| Held-out | {held_out['rows']} | {held_out['state_accuracy']:.3f} | {held_out['decision_accuracy']:.3f} |

## What This Result Means

This is a **logic and data-pipeline self-check**. MuJoCo supplies the exact object
position and orientation, so the rules should recover the labels consistently.
The result proves that the project can:

1. create repeatable object-state cases;
2. export exact simulation ground truth;
3. convert scene state into an explainable task recommendation; and
4. evaluate development and held-out records with the same schema.

The accuracy above is **not** evidence that a real RGB or ZED perception method
has reached the same accuracy. Camera-based state estimation is the next method
stage and must be evaluated separately against manual labels.

## Label Coverage

Each label has 12 controlled cases:

- `upright_ready` -> `ready_to_use`
- `upside_down` -> `flip_required`
- `on_side` -> `rotate_or_reposition`
- `outside_target_area` -> `reposition_required`
- `occluded_or_uncertain` -> `inspect_again`

## Next Research Step

Render or record the same controlled cases as RGB images, then compare:

- Method A: single-frame RGB state estimation;
- Method B: RGB-D / exact 3D orientation evidence, later with temporal confirmation.

Both methods must output the same five labels so their errors can be compared
fairly. After the simulation method is stable, repeat a small subset using the
ZED camera in the laboratory.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a balanced controlled MuJoCo Lego state dataset."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = build_controlled_rows(args.model)
    label_map = load_label_map(args.labels)
    predictions, summary = predict(rows, label_map, args.confidence_threshold)

    split_by_case = {row["case_id"]: row["split"] for row in rows}
    for prediction, row in zip(predictions, rows):
        prediction["case_id"] = row["case_id"]
        prediction["split"] = split_by_case[row["case_id"]]

    summary["dataset_purpose"] = "rule_and_data_pipeline_self_check"
    summary["result_limit"] = (
        "Not a real-camera perception result; MuJoCo exact pose supplies the evidence."
    )
    summary["splits"] = {
        "development": subset_summary(predictions, "development"),
        "held_out": subset_summary(predictions, "held_out"),
    }

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.data_dir / "mujoco_controlled_state_cases.csv"
    prediction_path = args.output_dir / "mujoco_controlled_state_predictions.csv"
    summary_path = args.output_dir / "mujoco_controlled_state_summary.json"
    report_path = args.output_dir / "mujoco_controlled_state_report.md"

    write_csv(dataset_path, rows)
    write_csv(prediction_path, predictions)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(markdown_report(summary), encoding="utf-8")

    print(f"Saved controlled dataset: {dataset_path}")
    print(f"Saved controlled predictions: {prediction_path}")
    print(f"Saved controlled summary: {summary_path}")
    print(f"Saved readable report: {report_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
