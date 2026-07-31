from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import mujoco
from PIL import Image, ImageDraw

from lego_task_readiness_baseline import write_csv
from mujoco_lego_state_demo import target_bounds, target_status
from rgb_state_baseline import (
    STATE_TO_ACTION,
    create_error_contact_sheet,
    evaluate,
    load_font,
)


DEFAULT_RGB_PREDICTIONS = Path(
    "evaluation/mujoco_rgb_state_baseline/rgb_state_predictions.csv"
)
DEFAULT_CASES = Path(
    "data/mujoco_lego_state_readiness/mujoco_controlled_state_cases.csv"
)
DEFAULT_RGB_SUMMARY = Path(
    "evaluation/mujoco_rgb_state_baseline/rgb_state_summary.json"
)
DEFAULT_EXACT_POSE_SUMMARY = Path(
    "evaluation/mujoco_lego_state_readiness/mujoco_controlled_state_summary.json"
)
DEFAULT_MODEL = Path("sim/mujoco/ur10e_lego_state_readiness_scene.xml")
DEFAULT_OUTPUT_DIR = Path("evaluation/mujoco_rgbd_geometry_method")
DEFAULT_COMPARISON_DIR = Path("evaluation/mujoco_method_comparison")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fuse_rgb_and_geometry(rgb_state: str, target_area_status: str) -> tuple[str, str]:
    area = target_area_status.strip().lower()
    if area == "outside":
        return "outside_target_area", "3d_centroid_outside_target_area"
    if area == "inside" and rgb_state == "outside_target_area":
        return "occluded_or_uncertain", "rgb_and_3d_area_evidence_conflict"
    return rgb_state, "rgb_orientation_with_3d_area_confirmed"


def build_method_b_predictions(
    rgb_rows: list[dict[str, str]],
    case_rows: list[dict[str, str]],
    bounds: dict[str, float],
) -> list[dict[str, Any]]:
    cases = {row["case_id"]: row for row in case_rows}
    predictions: list[dict[str, Any]] = []
    for rgb_row in rgb_rows:
        case_id = rgb_row["case_id"]
        if case_id not in cases:
            raise ValueError(f"No MuJoCo ground-truth case found for {case_id}")
        case = cases[case_id]
        computed_area_status = target_status(
            float(case["mujoco_x_m"]), float(case["mujoco_y_m"]), bounds
        )
        predicted_state, reason = fuse_rgb_and_geometry(
            rgb_row["predicted_state_label"], computed_area_status
        )
        predicted_action = STATE_TO_ACTION[predicted_state]
        predictions.append(
            {
                "case_id": case_id,
                "split": rgb_row["split"],
                "image_path": rgb_row["image_path"],
                "state_label": rgb_row["state_label"],
                "method_a_rgb_state": rgb_row["predicted_state_label"],
                "target_area_status_3d": computed_area_status,
                "mujoco_x_m": case["mujoco_x_m"],
                "mujoco_y_m": case["mujoco_y_m"],
                "predicted_state_label": predicted_state,
                "state_match": str(predicted_state == rgb_row["state_label"]).lower(),
                "recommended_action": rgb_row["recommended_action"],
                "predicted_recommended_action": predicted_action,
                "decision_match": str(
                    predicted_action == rgb_row["recommended_action"]
                ).lower(),
                "reason_code": reason,
            }
        )
    return predictions


def method_b_report(summary: dict[str, Any]) -> str:
    development = summary["splits"]["development"]
    held_out = summary["splits"]["held_out"]
    return f"""# Method B - RGB With 3D Target-Geometry Evidence

Date generated: 2026-07-11

## Method

Method B keeps Method A's single-frame RGB orientation prediction and adds one
explicit spatial rule: if the component centroid is outside the declared 3D
target area, the state becomes `outside_target_area` and the recommendation
becomes `reposition_required`.

| Split | Cases | State accuracy | Decision accuracy |
| --- | ---: | ---: | ---: |
| Development | {development['rows']} | {development['state_accuracy']:.3f} | {development['decision_accuracy']:.3f} |
| Held-out | {held_out['rows']} | {held_out['state_accuracy']:.3f} | {held_out['decision_accuracy']:.3f} |

## Improvement Over Method A

- Method A held-out state accuracy: {summary['method_a_held_out_accuracy']:.3f}
- Method B held-out state accuracy: {held_out['state_accuracy']:.3f}
- Absolute improvement: {summary['absolute_improvement']:.3f}
- Correct held-out cases added: {summary['additional_correct_cases']}

The improvement comes from correcting outside-target errors with spatial
evidence. Method B does not use exact 3D orientation to replace all RGB
judgements, so the remaining RGB ambiguity is still visible.

## Evidence Boundary

The current target-area status comes from exact MuJoCo geometry. This is a
simulation-assisted method comparison, not yet a real ZED RGB-D result. In the
laboratory version, camera calibration and ZED depth must estimate the object
centroid in the target-area coordinate frame.
"""


def comparison_report(rows: list[dict[str, Any]]) -> str:
    table_rows = "\n".join(
        f"| {row['method']} | {row['input_evidence']} | "
        f"{float(row['held_out_state_accuracy']):.3f} | "
        f"{float(row['held_out_decision_accuracy']):.3f} | {row['interpretation']} |"
        for row in rows
    )
    return f"""# MuJoCo Method Comparison

Date generated: 2026-07-11

| Method | Input evidence | Held-out state accuracy | Held-out decision accuracy | Interpretation |
| --- | --- | ---: | ---: | --- |
{table_rows}

## Main Finding

Method A shows what can be inferred from one RGB frame. Method B changes only
the spatial reasoning component by adding 3D target-area evidence. The exact-
pose reference checks the upper-bound rule pipeline and is not a perception
score.

The next laboratory test should replace MuJoCo's exact target-area status with
an estimate from ZED depth plus camera-to-workspace calibration. That test will
show whether the Method B improvement survives real depth noise and occlusion.
"""


def create_comparison_chart(rows: list[dict[str, Any]], output_path: Path) -> None:
    width = 920
    height = 440
    left = 390
    right = 70
    top = 90
    row_height = 92
    bar_width = width - left - right
    colours = [(45, 135, 200), (26, 150, 105), (120, 120, 120)]
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(28)
    label_font = load_font(19)
    value_font = load_font(20)
    note_font = load_font(15)
    draw.text(
        (35, 25),
        "Held-out state accuracy: controlled MuJoCo comparison",
        fill=(25, 25, 25),
        font=title_font,
    )

    for index, (row, colour) in enumerate(zip(rows, colours)):
        y = top + index * row_height
        accuracy = float(row["held_out_state_accuracy"])
        draw.text((35, y + 12), row["method"], fill=(30, 30, 30), font=label_font)
        draw.rectangle(
            (left, y, left + bar_width, y + 46), fill=(235, 235, 235)
        )
        draw.rectangle(
            (left, y, left + int(bar_width * accuracy), y + 46), fill=colour
        )
        draw.text(
            (left + int(bar_width * accuracy) + 10, y + 10),
            f"{accuracy:.3f}",
            fill=(20, 20, 20),
            font=value_font,
        )
        draw.text(
            (left, y + 52),
            row["interpretation"],
            fill=(85, 85, 85),
            font=note_font,
        )

    draw.text(
        (35, height - 40),
        "Exact-pose reference is a logic self-check, not a camera-perception score.",
        fill=(150, 35, 35),
        font=note_font,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse single-frame RGB state with MuJoCo 3D target geometry."
    )
    parser.add_argument(
        "--rgb-predictions", type=Path, default=DEFAULT_RGB_PREDICTIONS
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--rgb-summary", type=Path, default=DEFAULT_RGB_SUMMARY)
    parser.add_argument(
        "--exact-pose-summary", type=Path, default=DEFAULT_EXACT_POSE_SUMMARY
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--comparison-dir", type=Path, default=DEFAULT_COMPARISON_DIR
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rgb_rows = read_csv(args.rgb_predictions)
    case_rows = read_csv(args.cases)
    rgb_summary = read_json(args.rgb_summary)
    exact_summary = read_json(args.exact_pose_summary)
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bounds = target_bounds(model, data)
    predictions = build_method_b_predictions(rgb_rows, case_rows, bounds)

    method_a_accuracy = float(
        rgb_summary["splits"]["held_out"]["state_accuracy"]
    )
    method_b_held_out = evaluate(predictions, "held_out")
    method_a_correct = round(
        method_a_accuracy * rgb_summary["splits"]["held_out"]["rows"]
    )
    method_b_correct = round(
        method_b_held_out["state_accuracy"] * method_b_held_out["rows"]
    )
    summary = {
        "method": "rgb_orientation_plus_exact_3d_target_geometry",
        "geometry_source": "mujoco_exact_centroid_and_target_bounds",
        "splits": {
            "development": evaluate(predictions, "development"),
            "held_out": method_b_held_out,
        },
        "method_a_held_out_accuracy": method_a_accuracy,
        "absolute_improvement": round(
            method_b_held_out["state_accuracy"] - method_a_accuracy, 3
        ),
        "additional_correct_cases": method_b_correct - method_a_correct,
        "evidence_limit": (
            "MuJoCo exact target geometry is a simulation reference; ZED depth and "
            "calibration must replace it for real laboratory evaluation."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output_dir / "rgbd_geometry_predictions.csv"
    summary_path = args.output_dir / "rgbd_geometry_summary.json"
    report_path = args.output_dir / "rgbd_geometry_report.md"
    error_sheet_path = args.output_dir / "rgbd_geometry_held_out_errors.png"
    summary["held_out_error_count"] = create_error_contact_sheet(
        predictions, error_sheet_path
    )
    write_csv(prediction_path, predictions)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(method_b_report(summary), encoding="utf-8")

    comparison_rows = [
        {
            "method": "Method A - single-frame RGB",
            "input_evidence": "rendered RGB pixels",
            "held_out_state_accuracy": method_a_accuracy,
            "held_out_decision_accuracy": rgb_summary["splits"]["held_out"]
            ["decision_accuracy"],
            "interpretation": "image baseline",
        },
        {
            "method": "Method B - RGB + 3D target geometry",
            "input_evidence": "RGB orientation + exact MuJoCo target status",
            "held_out_state_accuracy": method_b_held_out["state_accuracy"],
            "held_out_decision_accuracy": method_b_held_out["decision_accuracy"],
            "interpretation": "simulation-assisted spatial method",
        },
        {
            "method": "Exact-pose rule reference",
            "input_evidence": "exact MuJoCo position and orientation",
            "held_out_state_accuracy": exact_summary["splits"]["held_out"]
            ["state_accuracy"],
            "held_out_decision_accuracy": exact_summary["splits"]["held_out"]
            ["decision_accuracy"],
            "interpretation": "logic self-check, not perception",
        },
    ]
    args.comparison_dir.mkdir(parents=True, exist_ok=True)
    comparison_csv = args.comparison_dir / "method_comparison.csv"
    comparison_json = args.comparison_dir / "method_comparison.json"
    comparison_md = args.comparison_dir / "method_comparison_report.md"
    comparison_chart = args.comparison_dir / "method_comparison_chart.png"
    write_csv(comparison_csv, comparison_rows)
    comparison_json.write_text(
        json.dumps(comparison_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comparison_md.write_text(comparison_report(comparison_rows), encoding="utf-8")
    create_comparison_chart(comparison_rows, comparison_chart)

    print(f"Saved Method B predictions: {prediction_path}")
    print(f"Saved Method B summary: {summary_path}")
    print(f"Saved Method B report: {report_path}")
    print(f"Saved Method B held-out errors: {error_sheet_path}")
    print(f"Saved method comparison: {comparison_md}")
    print(f"Saved method comparison chart: {comparison_chart}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
