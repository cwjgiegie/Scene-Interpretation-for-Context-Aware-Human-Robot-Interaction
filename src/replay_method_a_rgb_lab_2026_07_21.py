"""Replay a frame-wise RGB-only Method A baseline on the 2026-07-21 ZED set.

Method A intentionally uses one left RGB frame per SVO2 recording. It shares
the manually calibrated task boundary and ground truth with Method B, but it
does not retrieve depth and performs no temporal aggregation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyzed.sl as sl

from analyze_method_b_v8_contact_footprint_real_zed import (
    COLOURS,
    calibrated_full_board_1080,
    colour_mask,
    derive_component_action,
    expanded_search,
    face_evidence,
    scaled_area_expectation,
    target_fraction,
    write_csv,
)


ROOT = Path("data/lab_2026-07-21/boundary_development")
GROUND_TRUTH_DIR = ROOT / "ground_truth"
EXPERIMENT_DIRS = {
    "E1": ROOT / "experiment_1_full_footprint",
    "E2": ROOT / "experiment_2_foam_condition",
    "E3": ROOT / "experiment_3_blue_on_blue",
    "E4": ROOT / "experiment_4_orientation",
    "E5": ROOT / "experiment_5_multi_object_and_occlusion",
    "E6": ROOT / "experiment_6_difficult_conditions",
}
DEFAULT_OUTPUT = Path("evaluation/lab_2026-07-21/method_a_rgb_replay")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def rgb_orientation(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    colour: str,
) -> tuple[str, float, str]:
    """Use only RGB silhouette and top/underside texture evidence."""
    x, y, width, height = bbox
    aspect = max(width, height) / max(1.0, min(width, height))
    h_over_w = height / max(1.0, width)
    cavities, cavity_ratio, largest_cavity_ratio, _, edge_density = face_evidence(
        image_bgr, mask, bbox
    )

    if colour == "red":
        if h_over_w >= 1.35:
            return "on_side", 0.68, "RGB tall rectangular side silhouette"
        if cavities >= 2 and cavity_ratio >= 0.12:
            return "upside_down", 0.72, "RGB underside-cavity pattern"
        return "upright", 0.56, "RGB low-profile default without depth evidence"
    if colour == "yellow":
        if aspect >= 1.28:
            return "on_side", 0.60, "RGB elongated silhouette"
        return "upright", 0.52, "RGB compact silhouette; underside evidence is weak"
    if aspect >= 1.42:
        return "on_side", 0.68, "RGB elongated cylinder silhouette"
    if cavities >= 3:
        return "upright", 0.64, "RGB multiple top features"
    if cavities == 1 and largest_cavity_ratio >= 0.12:
        return "upside_down", 0.60, "RGB dominant central dark feature"
    if (edge_density or 0.0) >= 0.055:
        return "upright", 0.55, "RGB edge texture supports a top face"
    return "intermediate_or_uncertain", 0.35, "RGB evidence is insufficient"


def select_rgb_candidate(
    image_bgr: np.ndarray,
    board: np.ndarray,
    board_box: tuple[int, int, int, int],
    colour: str,
) -> dict[str, Any]:
    """Select one colour-mask contour without depth, plane or time evidence."""
    raw = colour_mask(image_bgr, colour, expanded_search(board))
    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x_board, y_board, w_board, h_board = board_box
    board_center = np.array([x_board + w_board / 2.0, y_board + h_board / 2.0])
    board_diag = float(np.hypot(w_board, h_board))
    minimum, maximum, ideal = scaled_area_expectation(colour, board_box)
    options: list[tuple[float, dict[str, Any]]] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not minimum <= area <= maximum:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if width < 7 or height < 7 or width > 0.24 * image_bgr.shape[1] or height > 0.40 * image_bgr.shape[0]:
            continue
        fill = area / max(1.0, width * height)
        if fill < 0.18:
            continue
        mask = np.zeros_like(board)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        fraction = target_fraction(mask, board)
        centre = np.array([x + width / 2.0, y + height / 2.0])
        distance = float(np.linalg.norm(centre - board_center) / max(1.0, board_diag))
        area_score = float(np.exp(-abs(np.log(max(area, 1.0) / ideal))))
        score = 2.0 * area_score + 1.2 * max(0.0, 1.0 - distance / 0.95) + 0.8 * fraction
        orientation, confidence, reason = rgb_orientation(image_bgr, mask, (x, y, width, height), colour)
        options.append((score, {
            "component_colour": colour,
            "pred_present": "yes",
            "pred_orientation": orientation,
            "orientation_confidence": round(confidence, 4),
            "candidate_score": round(score, 4),
            "target_fraction": round(fraction, 4),
            "bbox_aspect": round(max(width, height) / max(1.0, min(width, height)), 4),
            "center_x": round(float(centre[0]), 2),
            "center_y": round(float(centre[1]), 2),
            "orientation_reason": reason,
        }))

    if not options:
        return {
            "component_colour": colour,
            "pred_present": "no",
            "pred_orientation": "not_applicable",
            "orientation_confidence": 0.0,
            "candidate_score": 0.0,
            "target_fraction": 0.0,
            "bbox_aspect": "",
            "center_x": "",
            "center_y": "",
            "orientation_reason": "RGB colour candidate was not found",
            "pred_target_relation": "not_applicable",
            "pred_component_action": "inspect_again",
        }

    row = max(options, key=lambda item: item[0])[1]
    fraction = float(row["target_fraction"])
    if fraction >= 0.92:
        relation = "inside_full"
    elif fraction >= 0.20:
        relation = "boundary_overlap"
    else:
        relation = "outside"
    row["pred_target_relation"] = relation
    row["pred_component_action"] = derive_component_action(row["pred_orientation"], relation)
    return row


def analyse_recording(recording: dict[str, str]) -> list[dict[str, Any]]:
    source = EXPERIMENT_DIRS[recording["experiment"]] / recording["source_svo2"]
    init = sl.InitParameters()
    init.set_from_svo_file(str(source))
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE
    camera = sl.Camera()
    error = camera.open(init)
    if error != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Could not open {source}: {error}")
    try:
        frame_count = int(camera.get_svo_number_of_frames())
        target_frame = frame_count // 2
        runtime = sl.RuntimeParameters()
        image = sl.Mat()
        for frame_id in range(frame_count):
            if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                break
            if frame_id != target_frame:
                continue
            camera.retrieve_image(image, sl.VIEW.LEFT)
            image_bgr = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
            board, board_box = calibrated_full_board_1080(image_bgr)
            colours = tuple(recording["expected_colours"].split("|"))
            rows: list[dict[str, Any]] = []
            for colour in colours:
                if board_box is None:
                    prediction = {
                        "component_colour": colour,
                        "pred_present": "no",
                        "pred_orientation": "not_applicable",
                        "orientation_confidence": 0.0,
                        "candidate_score": 0.0,
                        "target_fraction": 0.0,
                        "bbox_aspect": "",
                        "center_x": "",
                        "center_y": "",
                        "orientation_reason": "calibrated RGB board was not found",
                        "pred_target_relation": "not_applicable",
                        "pred_component_action": "inspect_again",
                    }
                else:
                    prediction = select_rgb_candidate(image_bgr, board, board_box, colour)
                rows.append({
                    "dataset": "lab_2026_07_21",
                    "scene_id": recording["scenario_id"],
                    "run_id": source.stem,
                    "frame_id": frame_id,
                    **prediction,
                })
            return rows
        raise RuntimeError(f"Could not retrieve centre frame from {source}")
    finally:
        camera.close()


def compare_static_components(
    truth_rows: list[dict[str, str]], predictions: list[dict[str, Any]]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    index = {(row["run_id"], row["component_colour"]): row for row in predictions}
    comparisons: list[dict[str, str]] = []
    for truth in truth_rows:
        if truth["visibility_state"] != "clear" or truth["physical_orientation"] == "not_confirmed":
            continue
        prediction = index.get((Path(truth["source_svo2"]).stem, truth["component_colour"]))
        for field, expected_key, predicted_key in (
            ("orientation", "physical_orientation", "pred_orientation"),
            ("target_relation", "target_relation", "pred_target_relation"),
            ("action", "expected_component_action", "pred_component_action"),
        ):
            predicted = str(prediction[predicted_key]) if prediction else "missing_prediction"
            comparisons.append({
                "source_svo2": truth["source_svo2"],
                "experiment": truth["experiment"],
                "scenario_id": truth["scenario_id"],
                "component_colour": truth["component_colour"],
                "field": field,
                "expected": truth[expected_key],
                "predicted": predicted,
                "match": "yes" if predicted == truth[expected_key] else "no",
            })
    summary: dict[str, Any] = {"scope": "one centre RGB frame; static clear components only", "by_field": {}}
    for field in ("orientation", "target_relation", "action"):
        items = [row for row in comparisons if row["field"] == field]
        matches = sum(row["match"] == "yes" for row in items)
        summary["by_field"][field] = {
            "compared": len(items), "matches": matches,
            "accuracy": round(matches / len(items), 4) if items else None,
        }
    return comparisons, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay the RGB-only Method A baseline on lab data.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--experiments", nargs="+", choices=sorted(EXPERIMENT_DIRS))
    parser.add_argument("--run-stems", nargs="+")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    recordings = read_csv(GROUND_TRUTH_DIR / "lab_2026-07-21_recording_ground_truth.csv")
    truth = read_csv(GROUND_TRUTH_DIR / "lab_2026-07-21_component_ground_truth.csv")
    if args.experiments:
        selected = set(args.experiments)
        recordings = [row for row in recordings if row["experiment"] in selected]
        truth = [row for row in truth if row["experiment"] in selected]
    if args.run_stems:
        selected = set(args.run_stems)
        recordings = [row for row in recordings if Path(row["source_svo2"]).stem in selected]
        sources = {row["source_svo2"] for row in recordings}
        truth = [row for row in truth if row["source_svo2"] in sources]

    predictions: list[dict[str, Any]] = []
    for index, recording in enumerate(recordings, start=1):
        print(f"[{index:03d}/{len(recordings):03d}] {recording['source_svo2']}")
        predictions.extend(analyse_recording(recording))
    predictions.sort(key=lambda row: (row["run_id"], row["component_colour"]))
    comparisons, summary = compare_static_components(truth, predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "method_a_rgb_component_predictions.csv", predictions)
    write_csv(args.output_dir / "method_a_rgb_static_comparison.csv", comparisons)
    (args.output_dir / "method_a_rgb_static_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "README.md").write_text(
        "# Method A RGB-only replay\n\n"
        "One centre-frame left RGB image per SVO2. No depth retrieval and no temporal aggregation. "
        "It shares the manual board calibration and component ground truth with Method B for comparison.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
