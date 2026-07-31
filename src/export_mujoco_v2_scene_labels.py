from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import mujoco

from lego_task_readiness_baseline import write_csv
from mujoco_lego_state_demo import target_bounds


DEFAULT_MODEL = Path("sim/mujoco/ur10e_lego_state_readiness_scene.xml")
DEFAULT_CASES = Path(
    "data/mujoco_lego_state_readiness/mujoco_controlled_state_cases.csv"
)
DEFAULT_OUTPUT_DIR = Path("evaluation/mujoco_v2_scene_labels")
BRICK_HALF_EXTENTS_M = (0.06, 0.03, 0.012)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def quaternion_rotation_matrix(
    quaternion: Iterable[float],
) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = (float(value) for value in quaternion)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0:
        raise ValueError("Quaternion norm cannot be zero")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def projected_box_points_xy(
    center: tuple[float, float, float],
    quaternion: Iterable[float],
    half_extents: tuple[float, float, float] = BRICK_HALF_EXTENTS_M,
) -> list[tuple[float, float]]:
    rotation = quaternion_rotation_matrix(quaternion)
    points: list[tuple[float, float]] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                local = (
                    sx * half_extents[0],
                    sy * half_extents[1],
                    sz * half_extents[2],
                )
                world_x = center[0] + sum(rotation[0][i] * local[i] for i in range(3))
                world_y = center[1] + sum(rotation[1][i] * local[i] for i in range(3))
                points.append((world_x, world_y))
    return points


def footprint_spatial_state(
    points: list[tuple[float, float]], bounds: dict[str, float]
) -> tuple[str, float]:
    inside = [
        bounds["x_min"] <= x <= bounds["x_max"]
        and bounds["y_min"] <= y <= bounds["y_max"]
        for x, y in points
    ]
    inside_fraction = sum(inside) / len(inside)
    if all(inside):
        return "inside_full", inside_fraction

    footprint_x_min = min(x for x, _ in points)
    footprint_x_max = max(x for x, _ in points)
    footprint_y_min = min(y for _, y in points)
    footprint_y_max = max(y for _, y in points)
    separated = (
        footprint_x_max < bounds["x_min"]
        or footprint_x_min > bounds["x_max"]
        or footprint_y_max < bounds["y_min"]
        or footprint_y_min > bounds["y_max"]
    )
    if separated:
        return "outside", inside_fraction
    return "boundary_overlap", inside_fraction


def orientation_state(local_z_alignment: float) -> str:
    if local_z_alignment >= 0.75:
        return "upright"
    if local_z_alignment <= -0.75:
        return "upside_down"
    if abs(local_z_alignment) <= 0.35:
        return "on_side"
    return "intermediate_or_uncertain"


def provisional_recommendation(orientation: str, spatial: str) -> tuple[str, str]:
    if spatial == "outside":
        return "reposition_required", "full_footprint_outside_synthetic_area"
    if spatial == "boundary_overlap":
        return "reposition_required", "footprint_overlaps_synthetic_boundary"
    if orientation == "intermediate_or_uncertain":
        return "inspect_again", "orientation_not_canonical"
    if orientation == "upside_down":
        return "flip_required", "underside_facing_up"
    if orientation == "on_side":
        return "rotate_or_reposition", "side_face_supporting_object"
    return (
        "ready_pending_gripper_confirmation",
        "orientation_and_synthetic_location_ready_but_affordance_unconfirmed",
    )


def build_v2_rows(
    cases: list[dict[str, str]], bounds: dict[str, float]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in cases:
        center = (
            float(row["mujoco_x_m"]),
            float(row["mujoco_y_m"]),
            float(row["mujoco_z_m"]),
        )
        quaternion = (
            float(row["mujoco_quat_w"]),
            float(row["mujoco_quat_x"]),
            float(row["mujoco_quat_y"]),
            float(row["mujoco_quat_z"]),
        )
        points = projected_box_points_xy(center, quaternion)
        spatial, inside_fraction = footprint_spatial_state(points, bounds)
        orientation = orientation_state(float(row["local_z_alignment"]))
        recommendation, reason = provisional_recommendation(orientation, spatial)
        output.append(
            {
                "case_id": row["case_id"],
                "split": row["split"],
                "v1_combined_state": row["manual_state_label"],
                "orientation_state": orientation,
                "spatial_state_synthetic_area": spatial,
                "footprint_corner_inside_fraction": round(inside_fraction, 3),
                "visibility_state": "clear_synthetic_render",
                "affordance_state": "unknown_pending_gripper",
                "provisional_recommendation": recommendation,
                "reason_code": reason,
                "mujoco_x_m": row["mujoco_x_m"],
                "mujoco_y_m": row["mujoco_y_m"],
                "mujoco_z_m": row["mujoco_z_m"],
                "yaw_deg": row["yaw_deg"],
                "notes": (
                    "V2 audit derived from exact MuJoCo pose. Spatial state is "
                    "synthetic-only until the physical task area is confirmed."
                ),
            }
        )
    return output


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "orientation_counts": dict(Counter(row["orientation_state"] for row in rows)),
        "spatial_counts": dict(
            Counter(row["spatial_state_synthetic_area"] for row in rows)
        ),
        "affordance_counts": dict(Counter(row["affordance_state"] for row in rows)),
        "boundary_overlap_cases": [
            row["case_id"]
            for row in rows
            if row["spatial_state_synthetic_area"] == "boundary_overlap"
        ],
        "outside_orientation_counts": dict(
            Counter(
                row["orientation_state"]
                for row in rows
                if row["spatial_state_synthetic_area"] == "outside"
            )
        ),
        "important_limits": [
            "The target area is synthetic and not yet confirmed in the laboratory.",
            "All V1 outside-target cases were generated upright; V2 real data must vary orientation independently.",
            "Affordance remains unknown until the gripper and physical task are confirmed.",
        ],
    }


def report(summary: dict[str, Any]) -> str:
    boundary_cases = ", ".join(summary["boundary_overlap_cases"]) or "none"
    return f"""# MuJoCo V2 Multi-Axis Label Audit

Date generated: 2026-07-12

## Purpose

This export preserves the original V1 results and re-expresses the same 60
exact MuJoCo cases using separate orientation, spatial, visibility and
affordance fields.

## Counts

- Rows: {summary['rows']}
- Orientation: {summary['orientation_counts']}
- Synthetic spatial relation: {summary['spatial_counts']}
- Boundary-overlap cases: {boundary_cases}
- Orientations among fully outside cases: {summary['outside_orientation_counts']}

## Main Finding

The full-footprint rule exposes boundary cases hidden by the V1 centroid rule.
It also makes the V1 dataset-design limitation explicit: all generated outside
cases are upright, even though real outside objects may have any orientation.

## Interpretation Boundary

This is a schema and geometry audit, not a new camera-accuracy result. The
cyan area is synthetic. Affordance remains `unknown_pending_gripper` until the
real end effector, component set and physical task are confirmed.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export separate V2 scene labels from exact MuJoCo cases."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bounds = target_bounds(model, data)
    rows = build_v2_rows(read_csv(args.cases), bounds)
    summary = build_summary(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "mujoco_v2_scene_labels.csv", rows)
    (args.output_dir / "mujoco_v2_scene_label_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_dir / "mujoco_v2_scene_label_report.md").write_text(
        report(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

