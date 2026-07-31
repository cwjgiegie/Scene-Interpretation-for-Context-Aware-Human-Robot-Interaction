from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from lego_task_readiness_baseline import write_csv
from method_b_noise_sensitivity import (
    fuse_noisy_geometry,
    geometry_status_from_margin,
    signed_rectangle_margin,
)
from mujoco_lego_state_demo import target_bounds
from rgb_state_baseline import STATE_TO_ACTION, load_font


DEFAULT_RGB_PREDICTIONS = Path(
    "evaluation/mujoco_rgb_state_baseline/rgb_state_predictions.csv"
)
DEFAULT_CASES = Path(
    "data/mujoco_lego_state_readiness/mujoco_controlled_state_cases.csv"
)
DEFAULT_MODEL = Path("sim/mujoco/ur10e_lego_state_readiness_scene.xml")
DEFAULT_OUTPUT_DIR = Path("evaluation/method_b_temporal_confirmation")

WINDOWS = [1, 3, 5, 7]
DEFAULT_WINDOW = 3
FPS = 30.0
NOISE_SIGMA_MM = 10
BOUNDARY_TOLERANCE_MM = 5
STATIC_FRAMES = 150
TRANSITION_PRE_FRAMES = 60
TRANSITION_POST_FRAMES = 60
DEFAULT_SEED = 2_919_985


class TemporalConfirmation:
    def __init__(self, confirmation_frames: int) -> None:
        if confirmation_frames < 1:
            raise ValueError("confirmation_frames must be at least 1")
        self.confirmation_frames = confirmation_frames
        self.current_state: str | None = None
        self.candidate_state: str | None = None
        self.candidate_count = 0

    def update(self, raw_state: str) -> str:
        if self.current_state is not None and raw_state == self.current_state:
            self.candidate_state = None
            self.candidate_count = 0
            return self.current_state

        if raw_state == self.candidate_state:
            self.candidate_count += 1
        else:
            self.candidate_state = raw_state
            self.candidate_count = 1

        if self.candidate_count >= self.confirmation_frames:
            self.current_state = raw_state
            self.candidate_state = None
            self.candidate_count = 0

        return self.current_state or "occluded_or_uncertain"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def noisy_raw_state(
    row: dict[str, Any],
    bounds: dict[str, float],
    rng: np.random.Generator,
) -> tuple[str, float, str]:
    noise_m = NOISE_SIGMA_MM / 1000.0
    measured_x = float(row["mujoco_x_m"]) + float(rng.normal(0.0, noise_m))
    measured_y = float(row["mujoco_y_m"]) + float(rng.normal(0.0, noise_m))
    margin = signed_rectangle_margin(measured_x, measured_y, bounds)
    geometry_status = geometry_status_from_margin(
        margin, BOUNDARY_TOLERANCE_MM / 1000.0
    )
    state, _ = fuse_noisy_geometry(row["predicted_state_label"], geometry_status)
    return state, margin, geometry_status


def combine_rows(
    rgb_rows: list[dict[str, str]], case_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    cases = {row["case_id"]: row for row in case_rows}
    combined: list[dict[str, Any]] = []
    for row in rgb_rows:
        case = cases[row["case_id"]]
        combined.append(
            {
                **row,
                "mujoco_x_m": case["mujoco_x_m"],
                "mujoco_y_m": case["mujoco_y_m"],
            }
        )
    return combined


def representative_case(
    rows: list[dict[str, Any]], state: str, split: str = "held_out"
) -> dict[str, Any]:
    candidates = [
        row for row in rows if row["split"] == split and row["state_label"] == state
    ]
    if not candidates:
        raise ValueError(f"No representative case for {split}/{state}")
    rgb_correct = [
        row for row in candidates if row["predicted_state_label"] == state
    ]
    return rgb_correct[0] if rgb_correct else candidates[0]


def static_sequence_metrics(
    rows: list[dict[str, Any]],
    bounds: dict[str, float],
    window: int,
    seed: int,
) -> dict[str, Any]:
    total = 0
    correct = 0
    decision_correct = 0
    uncertain = 0
    outside_frames = 0
    unsafe_ready = 0
    flickers = 0
    evaluated_flicker_frames = 0
    warmup_frames = 10

    for sequence_index, row in enumerate(rows):
        rng = np.random.default_rng(seed + window * 100_000 + sequence_index)
        filter_state = TemporalConfirmation(window)
        previous: str | None = None
        for frame in range(STATIC_FRAMES):
            raw_state, _, _ = noisy_raw_state(row, bounds, rng)
            temporal_state = filter_state.update(raw_state)
            temporal_action = STATE_TO_ACTION[temporal_state]
            total += 1
            correct += temporal_state == row["state_label"]
            decision_correct += temporal_action == row["recommended_action"]
            uncertain += temporal_state == "occluded_or_uncertain"
            if row["state_label"] == "outside_target_area":
                outside_frames += 1
                unsafe_ready += temporal_action == "ready_to_use"

            if frame >= warmup_frames:
                if previous is not None:
                    evaluated_flicker_frames += 1
                    flickers += temporal_state != previous
                previous = temporal_state

    return {
        "window_frames": window,
        "static_sequence_count": len(rows),
        "static_frame_count": total,
        "static_state_accuracy": round(correct / total, 4),
        "static_decision_accuracy": round(decision_correct / total, 4),
        "static_uncertain_rate": round(uncertain / total, 4),
        "static_flicker_count": flickers,
        "static_flickers_per_1000_frames": round(
            flickers / evaluated_flicker_frames * 1000.0, 3
        )
        if evaluated_flicker_frames
        else 0.0,
        "static_unsafe_ready_rate_on_outside": round(
            unsafe_ready / outside_frames, 4
        )
        if outside_frames
        else 0.0,
    }


def transition_scenarios(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    upright = representative_case(rows, "upright_ready")
    upside = representative_case(rows, "upside_down")
    on_side = representative_case(rows, "on_side")
    outside = representative_case(rows, "outside_target_area")
    uncertain = representative_case(rows, "occluded_or_uncertain")
    return [
        {"scenario": "outside_to_ready", "before": outside, "after": upright},
        {"scenario": "ready_to_outside", "before": upright, "after": outside},
        {"scenario": "upside_down_to_ready", "before": upside, "after": upright},
        {"scenario": "on_side_to_ready", "before": on_side, "after": upright},
        {"scenario": "uncertain_to_ready", "before": uncertain, "after": upright},
    ]


def dynamic_sequence_metrics(
    scenarios: list[dict[str, Any]],
    bounds: dict[str, float],
    window: int,
    seed: int,
    keep_frame_rows: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    total = 0
    correct = 0
    decision_correct = 0
    delays: list[int] = []
    unresolved = 0
    frame_rows: list[dict[str, Any]] = []

    for sequence_index, scenario in enumerate(scenarios):
        rng = np.random.default_rng(seed + 5_000_000 + window * 100_000 + sequence_index)
        filter_state = TemporalConfirmation(window)
        first_correct_after_transition: int | None = None
        sequence = [scenario["before"]] * TRANSITION_PRE_FRAMES + [
            scenario["after"]
        ] * TRANSITION_POST_FRAMES

        for frame, row in enumerate(sequence):
            raw_state, margin, geometry_status = noisy_raw_state(row, bounds, rng)
            temporal_state = filter_state.update(raw_state)
            temporal_action = STATE_TO_ACTION[temporal_state]
            total += 1
            correct += temporal_state == row["state_label"]
            decision_correct += temporal_action == row["recommended_action"]

            if (
                frame >= TRANSITION_PRE_FRAMES
                and first_correct_after_transition is None
                and temporal_state == scenario["after"]["state_label"]
            ):
                first_correct_after_transition = frame - TRANSITION_PRE_FRAMES

            if keep_frame_rows:
                frame_rows.append(
                    {
                        "scenario": scenario["scenario"],
                        "window_frames": window,
                        "frame_id": frame,
                        "time_s": round(frame / FPS, 4),
                        "transition_frame": TRANSITION_PRE_FRAMES,
                        "ground_truth_state": row["state_label"],
                        "raw_state": raw_state,
                        "temporal_state": temporal_state,
                        "ground_truth_action": row["recommended_action"],
                        "temporal_action": temporal_action,
                        "geometry_status": geometry_status,
                        "signed_boundary_margin_mm": round(margin * 1000.0, 3),
                    }
                )

        if first_correct_after_transition is None:
            unresolved += 1
        else:
            delays.append(first_correct_after_transition)

    return (
        {
            "dynamic_sequence_count": len(scenarios),
            "dynamic_frame_count": total,
            "dynamic_state_accuracy": round(correct / total, 4),
            "dynamic_decision_accuracy": round(decision_correct / total, 4),
            "resolved_transition_count": len(delays),
            "unresolved_transition_count": unresolved,
            "mean_transition_delay_frames": round(float(np.mean(delays)), 3)
            if delays
            else None,
            "mean_transition_delay_s": round(float(np.mean(delays)) / FPS, 4)
            if delays
            else None,
            "max_transition_delay_frames": max(delays) if delays else None,
        },
        frame_rows,
    )


def create_chart(rows: list[dict[str, Any]], output_path: Path) -> None:
    width = 1040
    height = 650
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(28)
    label_font = load_font(18)
    small_font = load_font(15)
    colours = {
        "accuracy": (35, 135, 195),
        "flicker": (210, 80, 70),
        "delay": (35, 155, 105),
    }
    draw.text(
        (35, 22),
        "Temporal confirmation: stability versus response delay",
        fill=(25, 25, 25),
        font=title_font,
    )
    plot_left = 100
    plot_right = 790
    panel_specs = [
        ("static_state_accuracy", "Static-sequence state accuracy", 100, 285, 0.75, 1.0, "accuracy"),
        (
            "static_flickers_per_1000_frames",
            "Label flickers per 1000 stable frames",
            370,
            575,
            0.0,
            max(float(row["static_flickers_per_1000_frames"]) for row in rows) * 1.1 + 1.0,
            "flicker",
        ),
    ]
    for metric, title, top, bottom, y_min, y_max, colour_key in panel_specs:
        draw.text((35, top - 32), title, fill=(30, 30, 30), font=label_font)
        draw.line((plot_left, top, plot_left, bottom), fill=(70, 70, 70), width=2)
        draw.line((plot_left, bottom, plot_right, bottom), fill=(70, 70, 70), width=2)
        points: list[tuple[int, int]] = []
        for index, row in enumerate(rows):
            x = plot_left + int(index / (len(rows) - 1) * (plot_right - plot_left))
            value = float(row[metric])
            y = bottom - int((value - y_min) / (y_max - y_min) * (bottom - top))
            points.append((x, y))
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=colours[colour_key])
            draw.text((x - 8, bottom + 8), str(row["window_frames"]), fill=(60, 60, 60), font=small_font)
        draw.line(points, fill=colours[colour_key], width=4)
        draw.text((30, top - 5), f"{y_max:.2f}", fill=(90, 90, 90), font=small_font)
        draw.text((30, bottom - 10), f"{y_min:.2f}", fill=(90, 90, 90), font=small_font)

    draw.text((830, 110), "Transition delay", fill=(25, 25, 25), font=label_font)
    for index, row in enumerate(rows):
        y = 155 + index * 72
        delay = row["mean_transition_delay_s"]
        draw.text(
            (830, y),
            f"{row['window_frames']} frame: {delay:.3f} s",
            fill=colours["delay"],
            font=label_font,
        )
    draw.text(
        (830, 475),
        "Longer confirmation\ncan reduce flicker,\nbut delays response.",
        fill=(105, 45, 45),
        font=small_font,
        spacing=7,
    )
    draw.text(
        (360, 615),
        "Confirmation window (frames)",
        fill=(45, 45, 45),
        font=small_font,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def markdown_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    table = "\n".join(
        f"| {row['window_frames']} | {row['static_state_accuracy']:.4f} | "
        f"{row['static_flickers_per_1000_frames']:.3f} | "
        f"{row['dynamic_state_accuracy']:.4f} | "
        f"{row['mean_transition_delay_s']:.4f} |"
        for row in rows
    )
    selected = next(row for row in rows if row["window_frames"] == DEFAULT_WINDOW)
    return f"""# Method B Temporal Confirmation Experiment

Date generated: 2026-07-11

## Purpose

This experiment tests whether requiring the same state for several consecutive
frames reduces label flicker caused by noisy 3D coordinates, and measures the
response delay introduced by confirmation.

## Conditions

- simulated coordinate noise sigma: {NOISE_SIGMA_MM} mm
- boundary tolerance: {BOUNDARY_TOLERANCE_MM} mm
- frame rate: {FPS:.0f} fps
- confirmation windows: {', '.join(str(value) for value in WINDOWS)} frames
- static sequence length: {STATIC_FRAMES} frames per held-out case
- dynamic transitions: outside/ready, orientation correction and uncertainty resolution

| Window | Static accuracy | Flickers / 1000 frames | Dynamic accuracy | Mean transition delay (s) |
| ---: | ---: | ---: | ---: | ---: |
{table}

## Three-Frame Result

The predefined three-frame rule gives:

- static state accuracy: {selected['static_state_accuracy']:.4f}
- static flickers per 1000 frames: {selected['static_flickers_per_1000_frames']:.3f}
- dynamic state accuracy: {selected['dynamic_state_accuracy']:.4f}
- mean transition delay: {selected['mean_transition_delay_s']:.4f} s

## Interpretation Boundary

This is a deterministic simulation experiment using synthetic Gaussian noise.
It demonstrates the stability-delay trade-off but does not establish the final
real-time window. The frame rate, noise distribution and transition behaviour
must be checked with real ZED sequences.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate temporal confirmation for Method B."
    )
    parser.add_argument(
        "--rgb-predictions", type=Path, default=DEFAULT_RGB_PREDICTIONS
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    combined = combine_rows(read_csv(args.rgb_predictions), read_csv(args.cases))
    held_out = [row for row in combined if row["split"] == "held_out"]
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bounds = target_bounds(model, data)
    scenarios = transition_scenarios(combined)

    comparison_rows: list[dict[str, Any]] = []
    selected_frame_rows: list[dict[str, Any]] = []
    for window in WINDOWS:
        static_metrics = static_sequence_metrics(
            held_out, bounds, window, args.seed
        )
        dynamic_metrics, frame_rows = dynamic_sequence_metrics(
            scenarios,
            bounds,
            window,
            args.seed,
            keep_frame_rows=window == DEFAULT_WINDOW,
        )
        comparison_rows.append({**static_metrics, **dynamic_metrics})
        selected_frame_rows.extend(frame_rows)

    selected = next(
        row for row in comparison_rows if row["window_frames"] == DEFAULT_WINDOW
    )
    summary = {
        "experiment": "method_b_temporal_confirmation",
        "noise_sigma_mm": NOISE_SIGMA_MM,
        "boundary_tolerance_mm": BOUNDARY_TOLERANCE_MM,
        "fps": FPS,
        "windows": WINDOWS,
        "predefined_window_frames": DEFAULT_WINDOW,
        "predefined_window_result": selected,
        "transition_scenarios": [scenario["scenario"] for scenario in scenarios],
        "claim_limit": (
            "Synthetic-noise simulation only; final temporal window requires real "
            "ZED sequence validation."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = args.output_dir / "temporal_window_comparison.csv"
    frames_path = args.output_dir / "three_frame_dynamic_predictions.csv"
    summary_path = args.output_dir / "temporal_summary.json"
    report_path = args.output_dir / "temporal_report.md"
    chart_path = args.output_dir / "temporal_stability_delay_chart.png"
    write_csv(comparison_path, comparison_rows)
    write_csv(frames_path, selected_frame_rows)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(
        markdown_report(summary, comparison_rows), encoding="utf-8"
    )
    create_chart(comparison_rows, chart_path)

    print(f"Saved temporal comparison: {comparison_path}")
    print(f"Saved three-frame sequence rows: {frames_path}")
    print(f"Saved temporal summary: {summary_path}")
    print(f"Saved temporal report: {report_path}")
    print(f"Saved temporal chart: {chart_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
