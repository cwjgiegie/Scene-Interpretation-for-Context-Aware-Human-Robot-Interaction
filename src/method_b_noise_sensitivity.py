from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from lego_task_readiness_baseline import write_csv
from mujoco_lego_state_demo import target_bounds
from rgb_state_baseline import STATE_TO_ACTION, load_font


DEFAULT_RGB_PREDICTIONS = Path(
    "evaluation/mujoco_rgb_state_baseline/rgb_state_predictions.csv"
)
DEFAULT_CASES = Path(
    "data/mujoco_lego_state_readiness/mujoco_controlled_state_cases.csv"
)
DEFAULT_MODEL = Path("sim/mujoco/ur10e_lego_state_readiness_scene.xml")
DEFAULT_OUTPUT_DIR = Path("evaluation/method_b_noise_sensitivity")

NOISE_LEVELS_MM = [0, 5, 10, 20, 30, 50]
TOLERANCE_LEVELS_MM = [0, 5, 10, 20, 30]
DEFAULT_REPEATS = 250
DEFAULT_SEED = 2_919_985
ASSUMED_SELECTION_NOISE_MM = 10


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def signed_rectangle_margin(
    x: float, y: float, bounds: dict[str, float]
) -> float:
    dx_outside = max(bounds["x_min"] - x, 0.0, x - bounds["x_max"])
    dy_outside = max(bounds["y_min"] - y, 0.0, y - bounds["y_max"])
    if dx_outside > 0.0 or dy_outside > 0.0:
        return -math.hypot(dx_outside, dy_outside)
    return min(
        x - bounds["x_min"],
        bounds["x_max"] - x,
        y - bounds["y_min"],
        bounds["y_max"] - y,
    )


def geometry_status_from_margin(margin_m: float, tolerance_m: float) -> str:
    if margin_m < -tolerance_m:
        return "outside"
    if margin_m > tolerance_m:
        return "inside"
    return "boundary_uncertain"


def fuse_noisy_geometry(rgb_state: str, geometry_status: str) -> tuple[str, str]:
    if geometry_status == "outside":
        return "outside_target_area", "noisy_3d_centroid_outside_target_area"
    if geometry_status == "boundary_uncertain":
        return "occluded_or_uncertain", "centroid_within_boundary_tolerance_band"
    if rgb_state == "outside_target_area":
        return "occluded_or_uncertain", "rgb_and_3d_area_evidence_conflict"
    return rgb_state, "rgb_orientation_with_noisy_3d_area_confirmed"


def risk_aware_score(row: dict[str, Any]) -> float:
    return round(
        5.0 * float(row["unsafe_ready_rate_on_outside"])
        + 2.0 * float(row["unnecessary_reposition_rate_on_inside"])
        + 1.0 * (1.0 - float(row["state_accuracy"]))
        + 0.25 * float(row["uncertain_rate"]),
        6,
    )


def run_configuration(
    rows: list[dict[str, Any]],
    bounds: dict[str, float],
    split: str,
    noise_mm: int,
    tolerance_mm: int,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    subset = [row for row in rows if row["split"] == split]
    noise_m = noise_mm / 1000.0
    tolerance_m = tolerance_mm / 1000.0
    split_offset = 0 if split == "development" else 1_000_000
    rng = np.random.default_rng(
        seed + split_offset + noise_mm * 10_000 + tolerance_mm * 100
    )

    total = 0
    correct_state = 0
    correct_decision = 0
    uncertain = 0
    outside_trials = 0
    inside_trials = 0
    unsafe_ready = 0
    missed_reposition = 0
    unnecessary_reposition = 0

    for row in subset:
        ground_state = row["state_label"]
        ground_action = row["recommended_action"]
        base_x = float(row["mujoco_x_m"])
        base_y = float(row["mujoco_y_m"])
        for _ in range(repeats):
            measured_x = base_x + float(rng.normal(0.0, noise_m))
            measured_y = base_y + float(rng.normal(0.0, noise_m))
            margin = signed_rectangle_margin(measured_x, measured_y, bounds)
            geometry_status = geometry_status_from_margin(margin, tolerance_m)
            predicted_state, _ = fuse_noisy_geometry(
                row["predicted_state_label"], geometry_status
            )
            predicted_action = STATE_TO_ACTION[predicted_state]

            total += 1
            correct_state += predicted_state == ground_state
            correct_decision += predicted_action == ground_action
            uncertain += predicted_state == "occluded_or_uncertain"

            if ground_state == "outside_target_area":
                outside_trials += 1
                unsafe_ready += predicted_action == "ready_to_use"
                missed_reposition += predicted_action != "reposition_required"
            else:
                inside_trials += 1
                unnecessary_reposition += predicted_action == "reposition_required"

    result = {
        "split": split,
        "noise_sigma_mm": noise_mm,
        "boundary_tolerance_mm": tolerance_mm,
        "case_count": len(subset),
        "repeats_per_case": repeats,
        "trial_count": total,
        "state_accuracy": round(correct_state / total, 4),
        "decision_accuracy": round(correct_decision / total, 4),
        "uncertain_rate": round(uncertain / total, 4),
        "outside_trial_count": outside_trials,
        "unsafe_ready_count": unsafe_ready,
        "unsafe_ready_rate_on_outside": round(
            unsafe_ready / outside_trials, 4
        )
        if outside_trials
        else 0.0,
        "missed_reposition_rate_on_outside": round(
            missed_reposition / outside_trials, 4
        )
        if outside_trials
        else 0.0,
        "inside_trial_count": inside_trials,
        "unnecessary_reposition_rate_on_inside": round(
            unnecessary_reposition / inside_trials, 4
        )
        if inside_trials
        else 0.0,
    }
    result["risk_aware_score"] = risk_aware_score(result)
    return result


def create_sensitivity_chart(rows: list[dict[str, Any]], output_path: Path) -> None:
    held_out = [row for row in rows if row["split"] == "held_out"]
    width = 1120
    height = 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(28)
    label_font = load_font(18)
    small_font = load_font(15)
    colours = {
        0: (38, 120, 190),
        5: (27, 155, 100),
        10: (235, 150, 25),
        20: (205, 75, 70),
        30: (125, 95, 170),
    }
    draw.text(
        (35, 20),
        "Method B sensitivity to 3D coordinate noise and boundary tolerance",
        fill=(25, 25, 25),
        font=title_font,
    )

    panels = [
        ("state_accuracy", "Held-out state accuracy", 85, 335, 0.55, 1.02),
        (
            "unsafe_ready_rate_on_outside",
            "Unsafe ready rate on outside-target trials",
            430,
            680,
            0.0,
            1.0,
        ),
    ]
    plot_left = 100
    plot_right = 840
    for metric, title, plot_top, plot_bottom, y_min, y_max in panels:
        draw.text((35, plot_top - 36), title, fill=(30, 30, 30), font=label_font)
        draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=(80, 80, 80), width=2)
        draw.line(
            (plot_left, plot_bottom, plot_right, plot_bottom),
            fill=(80, 80, 80),
            width=2,
        )
        for tick in range(6):
            value = y_min + (y_max - y_min) * tick / 5
            y = plot_bottom - int((value - y_min) / (y_max - y_min) * (plot_bottom - plot_top))
            draw.line((plot_left - 5, y, plot_right, y), fill=(230, 230, 230), width=1)
            draw.text((45, y - 9), f"{value:.2f}", fill=(90, 90, 90), font=small_font)

        for tolerance in TOLERANCE_LEVELS_MM:
            series = sorted(
                [row for row in held_out if row["boundary_tolerance_mm"] == tolerance],
                key=lambda row: row["noise_sigma_mm"],
            )
            points: list[tuple[int, int]] = []
            for row in series:
                x = plot_left + int(
                    row["noise_sigma_mm"] / max(NOISE_LEVELS_MM) * (plot_right - plot_left)
                )
                value = float(row[metric])
                y = plot_bottom - int(
                    (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)
                )
                points.append((x, y))
            draw.line(points, fill=colours[tolerance], width=3)
            for x, y in points:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colours[tolerance])

        for noise in NOISE_LEVELS_MM:
            x = plot_left + int(noise / max(NOISE_LEVELS_MM) * (plot_right - plot_left))
            draw.text((x - 10, plot_bottom + 8), str(noise), fill=(70, 70, 70), font=small_font)
        draw.text(
            ((plot_left + plot_right) // 2 - 60, plot_bottom + 30),
            "Noise sigma (mm)",
            fill=(50, 50, 50),
            font=small_font,
        )

    legend_x = 875
    draw.text((legend_x, 115), "Boundary tolerance", fill=(25, 25, 25), font=label_font)
    for index, tolerance in enumerate(TOLERANCE_LEVELS_MM):
        y = 155 + index * 42
        draw.line((legend_x, y, legend_x + 35, y), fill=colours[tolerance], width=4)
        draw.text(
            (legend_x + 48, y - 10),
            f"{tolerance} mm",
            fill=(45, 45, 45),
            font=small_font,
        )
    draw.text(
        (875, 430),
        "Lower unsafe-ready rate\nis preferable. More tolerance\ncan increase uncertainty.",
        fill=(130, 35, 35),
        font=small_font,
        spacing=6,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def markdown_report(summary: dict[str, Any], held_out_at_10mm: list[dict[str, Any]]) -> str:
    selected = summary["selected_configuration"]
    table = "\n".join(
        f"| {row['boundary_tolerance_mm']} | {row['state_accuracy']:.4f} | "
        f"{row['unsafe_ready_rate_on_outside']:.4f} | {row['uncertain_rate']:.4f} | "
        f"{row['risk_aware_score']:.4f} |"
        for row in sorted(held_out_at_10mm, key=lambda item: item["boundary_tolerance_mm"])
    )
    return f"""# Method B Noise And Boundary Sensitivity

Date generated: 2026-07-11

## Purpose

This experiment tests whether the Method B target-area decision remains stable
when the measured 3D component centroid contains Gaussian coordinate noise.
It simulates a future ZED measurement error; it is not a measured ZED noise
model.

## Experimental Grid

- Coordinate noise sigma: {', '.join(str(value) for value in NOISE_LEVELS_MM)} mm
- Boundary tolerance: {', '.join(str(value) for value in TOLERANCE_LEVELS_MM)} mm
- Repeats per case: {summary['repeats_per_case']}
- Random seed: {summary['random_seed']}
- Tolerance selection split: development only
- Primary reporting split: held-out

## Held-Out Results At 10 mm Simulated Noise

| Tolerance (mm) | State accuracy | Unsafe-ready rate on outside | Uncertain rate | Risk-aware score |
| ---: | ---: | ---: | ---: | ---: |
{table}

## Preliminary Selection

Using the development split at 10 mm assumed noise, the lowest defined
risk-aware score selects a **{selected['boundary_tolerance_mm']} mm** boundary
tolerance. On held-out trials at the same noise level it gives:

- state accuracy: {selected['held_out_state_accuracy']:.4f}
- decision accuracy: {selected['held_out_decision_accuracy']:.4f}
- unsafe-ready rate on outside cases: {selected['held_out_unsafe_ready_rate']:.4f}
- uncertain rate: {selected['held_out_uncertain_rate']:.4f}

## Interpretation Boundary

This result chooses a preliminary simulation tolerance only. It must not be
described as a certified safety threshold. The final tolerance should be
revisited after measuring real ZED coordinate error under the laboratory
camera setup.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Method B under simulated 3D coordinate noise."
    )
    parser.add_argument(
        "--rgb-predictions", type=Path, default=DEFAULT_RGB_PREDICTIONS
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be at least 1")
    rgb_rows = read_csv(args.rgb_predictions)
    cases = {row["case_id"]: row for row in read_csv(args.cases)}
    combined_rows: list[dict[str, Any]] = []
    for rgb_row in rgb_rows:
        case = cases[rgb_row["case_id"]]
        combined_rows.append(
            {
                **rgb_row,
                "mujoco_x_m": case["mujoco_x_m"],
                "mujoco_y_m": case["mujoco_y_m"],
            }
        )

    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bounds = target_bounds(model, data)

    grid_rows: list[dict[str, Any]] = []
    for split in ("development", "held_out"):
        for noise_mm in NOISE_LEVELS_MM:
            for tolerance_mm in TOLERANCE_LEVELS_MM:
                grid_rows.append(
                    run_configuration(
                        combined_rows,
                        bounds,
                        split,
                        noise_mm,
                        tolerance_mm,
                        args.repeats,
                        args.seed,
                    )
                )

    development_candidates = [
        row
        for row in grid_rows
        if row["split"] == "development"
        and row["noise_sigma_mm"] == ASSUMED_SELECTION_NOISE_MM
    ]
    selected_development = min(
        development_candidates,
        key=lambda row: (row["risk_aware_score"], row["boundary_tolerance_mm"]),
    )
    selected_held_out = next(
        row
        for row in grid_rows
        if row["split"] == "held_out"
        and row["noise_sigma_mm"] == ASSUMED_SELECTION_NOISE_MM
        and row["boundary_tolerance_mm"]
        == selected_development["boundary_tolerance_mm"]
    )
    held_out_at_10mm = [
        row
        for row in grid_rows
        if row["split"] == "held_out"
        and row["noise_sigma_mm"] == ASSUMED_SELECTION_NOISE_MM
    ]
    summary = {
        "experiment": "method_b_simulated_coordinate_noise_sensitivity",
        "noise_levels_mm": NOISE_LEVELS_MM,
        "boundary_tolerances_mm": TOLERANCE_LEVELS_MM,
        "repeats_per_case": args.repeats,
        "random_seed": args.seed,
        "selection_noise_sigma_mm": ASSUMED_SELECTION_NOISE_MM,
        "risk_aware_score_definition": (
            "5*unsafe_ready_rate + 2*unnecessary_reposition_rate + "
            "1*(1-state_accuracy) + 0.25*uncertain_rate"
        ),
        "selected_configuration": {
            "boundary_tolerance_mm": selected_development[
                "boundary_tolerance_mm"
            ],
            "development_risk_aware_score": selected_development[
                "risk_aware_score"
            ],
            "held_out_state_accuracy": selected_held_out["state_accuracy"],
            "held_out_decision_accuracy": selected_held_out["decision_accuracy"],
            "held_out_unsafe_ready_rate": selected_held_out[
                "unsafe_ready_rate_on_outside"
            ],
            "held_out_uncertain_rate": selected_held_out["uncertain_rate"],
        },
        "claim_limit": (
            "Preliminary simulation sensitivity only; real ZED error must be "
            "measured before selecting a laboratory threshold."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_path = args.output_dir / "noise_tolerance_grid.csv"
    summary_path = args.output_dir / "noise_sensitivity_summary.json"
    report_path = args.output_dir / "noise_sensitivity_report.md"
    chart_path = args.output_dir / "noise_sensitivity_chart.png"
    write_csv(grid_path, grid_rows)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(
        markdown_report(summary, held_out_at_10mm), encoding="utf-8"
    )
    create_sensitivity_chart(grid_rows, chart_path)

    print(f"Saved sensitivity grid: {grid_path}")
    print(f"Saved sensitivity summary: {summary_path}")
    print(f"Saved sensitivity report: {report_path}")
    print(f"Saved sensitivity chart: {chart_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
