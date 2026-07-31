from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pyzed.sl as sl

from analyze_part1_known_lego_components import find_board, fit_board_depth, write_csv


DEFAULT_INPUT_DIR = Path("data/lab_2026-07-14/part2_lego_states/svo2")
DEFAULT_MANIFEST = Path("data/lab_2026-07-14/part2_lego_states/part2_transfer_manifest.csv")
DEFAULT_OUTPUT_DIR = Path("evaluation/lab_2026-07-14/part2_lego_states")

STATE_TO_ACTION = {
    "upright_ready": "ready_to_use",
    "upside_down": "flip_required",
    "on_side": "rotate_or_reposition",
    "outside_target_area": "reposition_required",
    "occluded_or_uncertain": "inspect_again",
}

STATE_COLOURS = {
    "upright_ready": (56, 142, 60),
    "upside_down": (0, 165, 255),
    "on_side": (0, 110, 220),
    "outside_target_area": (35, 35, 220),
    "occluded_or_uncertain": (150, 80, 150),
}


def read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return {
        Path(row["source_name"]).stem: row
        for row in rows
        if row.get("record_type") == "svo2"
    }


def discover_svo(input_dir: Path) -> list[Path]:
    return sorted(input_dir.glob("*.svo2"))


def largest_contour(mask: np.ndarray, minimum_area: float = 100.0) -> tuple[np.ndarray | None, float]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [contour for contour in contours if cv2.contourArea(contour) >= minimum_area]
    if not contours:
        return None, 0.0
    contour = max(contours, key=cv2.contourArea)
    return contour, float(cv2.contourArea(contour))


def red_mask(image_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    red = (
        ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= 100)
        & (hsv[:, :, 2] >= 60)
    ).astype(np.uint8) * 255
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return red


def detect_foam(
    image_bgr: np.ndarray,
    board: np.ndarray,
    board_box: tuple[int, int, int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, float]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    dark = ((hsv[:, :, 2] < 88) & (board > 0)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    contour, area = largest_contour(dark, 1000.0)
    output = np.zeros_like(board)
    if contour is None:
        return output, None, 0.0

    x, y, width, height = cv2.boundingRect(contour)
    _, _, board_width, board_height = board_box
    width_ratio = width / max(1, board_width)
    height_ratio = height / max(1, board_height)
    # A false dark region in the no-foam scene spans almost the complete board.
    valid = (
        0.28 <= width_ratio <= 0.72
        and 0.28 <= height_ratio <= 0.78
        and area >= 12000
    )
    if not valid:
        return output, None, 0.0
    cv2.drawContours(output, [contour], -1, 255, -1)
    output = cv2.erode(output, np.ones((9, 9), np.uint8))
    return output, (x, y, width, height), area


def padded_board_search(board: np.ndarray) -> np.ndarray:
    return cv2.dilate(board, np.ones((61, 61), np.uint8))


def component_colour_areas(image_bgr: np.ndarray, target: np.ndarray) -> dict[str, int]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    masks = {
        "red": (
            ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 100)
            & (hsv[:, :, 2] >= 60)
        ),
        "yellow": (
            (hsv[:, :, 0] >= 17)
            & (hsv[:, :, 0] <= 40)
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 70)
        ),
        "blue": (
            (hsv[:, :, 0] >= 95)
            & (hsv[:, :, 0] <= 130)
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 55)
        ),
    }
    areas: dict[str, int] = {}
    for name, raw in masks.items():
        mask = (raw & (target > 0)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [cv2.contourArea(contour) for contour in contours if cv2.contourArea(contour) >= 100]
        areas[name] = int(round(sum(valid)))
    return areas


def depth_evidence(
    depth_m: np.ndarray,
    board: np.ndarray,
    target: np.ndarray,
    red: np.ndarray,
) -> dict[str, float | None]:
    valid_all = np.isfinite(depth_m) & (depth_m > 0.2) & (depth_m < 5.0)
    valid_ratio = float(np.count_nonzero(valid_all) / max(1, depth_m.size))
    predicted_board, rmse_mm, board_valid_ratio = fit_board_depth(depth_m, board, target)
    result: dict[str, float | None] = {
        "depth_valid_ratio": round(valid_ratio, 5),
        "board_depth_rmse_mm": round(rmse_mm, 3) if rmse_mm is not None else None,
        "board_depth_valid_ratio": round(board_valid_ratio, 5) if board_valid_ratio is not None else None,
        "object_depth_median_m": None,
        "object_depth_iqr_mm": None,
        "object_height_median_mm": None,
        "object_height_p95_mm": None,
    }
    object_valid = (red > 0) & valid_all
    if np.count_nonzero(object_valid) >= 80:
        values = depth_m[object_valid]
        result["object_depth_median_m"] = round(float(np.median(values)), 4)
        result["object_depth_iqr_mm"] = round(float((np.percentile(values, 75) - np.percentile(values, 25)) * 1000), 3)
        if predicted_board is not None:
            heights = (predicted_board[object_valid] - values) * 1000.0
            heights = heights[np.isfinite(heights) & (heights > -30.0) & (heights < 250.0)]
            if heights.size:
                result["object_height_median_mm"] = round(float(np.median(heights)), 3)
                result["object_height_p95_mm"] = round(float(np.percentile(heights, 95)), 3)
    return result


def extract_features(image_bgr: np.ndarray, depth_m: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    board, board_box = find_board(image_bgr)
    if board_box is None:
        return {
            "board_found": False,
            "foam_found": False,
            "red_found": False,
            "reason": "calibrated_blue_board_not_found",
            "depth_valid_ratio": round(float(np.count_nonzero(np.isfinite(depth_m)) / max(1, depth_m.size)), 5),
        }, {"board": board, "target": board, "red": board}

    foam, foam_box, foam_area = detect_foam(image_bgr, board, board_box)
    target = foam if foam_box is not None else cv2.erode(board, np.ones((25, 25), np.uint8))
    search = padded_board_search(board)
    red_all = cv2.bitwise_and(red_mask(image_bgr), search)
    contour, area = largest_contour(red_all, 100.0)
    red = np.zeros_like(board)
    if contour is not None:
        cv2.drawContours(red, [contour], -1, 255, -1)

    features: dict[str, Any] = {
        "board_found": True,
        "foam_found": foam_box is not None,
        "foam_area_px": round(foam_area, 1),
        "red_found": contour is not None,
        "red_area_px": round(area, 1),
        "red_target_fraction": 0.0,
        "red_bbox_x": None,
        "red_bbox_y": None,
        "red_bbox_w": None,
        "red_bbox_h": None,
        "red_bbox_h_over_w": None,
        "red_rotated_aspect": None,
        "red_laplacian_variance": None,
        "red_edge_density": None,
    }
    if contour is not None:
        x, y, width, height = cv2.boundingRect(contour)
        rotated = cv2.minAreaRect(contour)[1]
        feature_mask = red > 0
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        edges = cv2.Canny(gray, 60, 140)
        features.update({
            "red_target_fraction": round(
                float(np.count_nonzero(feature_mask & (target > 0)) / max(1, np.count_nonzero(feature_mask))),
                4,
            ),
            "red_bbox_x": x,
            "red_bbox_y": y,
            "red_bbox_w": width,
            "red_bbox_h": height,
            "red_bbox_h_over_w": round(height / max(1, width), 4),
            "red_rotated_aspect": round(max(rotated) / max(1.0, min(rotated)), 4),
            "red_laplacian_variance": round(float(laplacian[feature_mask].var()), 3),
            "red_edge_density": round(float(np.count_nonzero(edges[feature_mask]) / max(1, np.count_nonzero(feature_mask))), 5),
        })

    colours = component_colour_areas(image_bgr, target)
    features.update({f"target_{name}_area_px": value for name, value in colours.items()})
    features.update(depth_evidence(depth_m, board, target, red))
    return features, {"board": board, "target": target, "red": red}


def method_a(features: dict[str, Any]) -> tuple[str, float, str]:
    if not features.get("board_found"):
        return "occluded_or_uncertain", 0.35, "blue board was not found"
    if not features.get("red_found") or float(features.get("red_area_px") or 0) < 500:
        return "occluded_or_uncertain", 0.40, "red reference component was not reliably segmented"
    if float(features.get("red_target_fraction") or 0) < 0.30:
        return "outside_target_area", 0.92, "red component lies outside the visible target surface"
    if int(features.get("target_yellow_area_px") or 0) >= 450:
        return "occluded_or_uncertain", 0.88, "multiple coloured components overlap in the target area"
    if float(features.get("red_bbox_h_over_w") or 0) >= 1.25:
        return "on_side", 0.88, "red component has a vertical side profile"

    edge = float(features.get("red_edge_density") or 0)
    laplacian = float(features.get("red_laplacian_variance") or 0)
    if edge >= 0.095 or laplacian >= 275.0:
        return "upright_ready", 0.74, "stud/edge texture is visible on the upper face"
    return "upside_down", 0.72, "upper face is comparatively smooth"


def method_b(features: dict[str, Any], method_a_state: str, method_a_confidence: float) -> tuple[str, float, str]:
    valid_ratio = float(features.get("depth_valid_ratio") or 0)
    object_depth = features.get("object_depth_median_m")
    if valid_ratio < 0.55 or object_depth is None:
        return "occluded_or_uncertain", 0.45, "ZED depth evidence is insufficient"
    if method_a_state == "outside_target_area":
        return method_a_state, min(0.96, method_a_confidence + 0.03), "RGB target relation confirmed with valid ZED depth"
    if method_a_state == "occluded_or_uncertain":
        return method_a_state, min(0.93, method_a_confidence + 0.03), "depth is valid but cannot separate the overlapping components"
    if method_a_state == "on_side":
        height_p95 = float(features.get("object_height_p95_mm") or 0)
        confidence = 0.90 if height_p95 >= 25.0 else 0.78
        return method_a_state, confidence, "side profile retained after board-relative depth check"
    return method_a_state, min(0.90, method_a_confidence + 0.08), "RGB face evidence retained with valid object depth"


def overlay(
    image_bgr: np.ndarray,
    masks: dict[str, np.ndarray],
    features: dict[str, Any],
    a_state: str,
    b_state: str,
) -> np.ndarray:
    output = image_bgr.copy()
    for mask, colour, label in [
        (masks["board"], (255, 180, 0), "calibrated board"),
        (masks["target"], (0, 220, 255), "target surface"),
        (masks["red"], (0, 0, 255), "red component"),
    ]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(output, contours, -1, colour, 2)
    cv2.rectangle(output, (10, 10), (660, 118), (255, 255, 255), -1)
    cv2.putText(output, f"Method A: {a_state}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, STATE_COLOURS[a_state], 2)
    cv2.putText(output, f"Method B: {b_state}", (24, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.72, STATE_COLOURS[b_state], 2)
    cv2.putText(
        output,
        f"target fraction={features.get('red_target_fraction', 0)}  depth valid={features.get('depth_valid_ratio', 0)}",
        (24, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (40, 40, 40),
        1,
    )
    return output


def majority_prediction(rows: list[dict[str, Any]], prefix: str) -> tuple[str, float, float]:
    states = [str(row[f"{prefix}_state"]) for row in rows]
    counts = Counter(states)
    state, count = counts.most_common(1)[0]
    stability = count / max(1, len(states))
    confidence = float(np.mean([float(row[f"{prefix}_confidence"]) for row in rows if row[f"{prefix}_state"] == state]))
    return state, round(confidence, 4), round(stability, 4)


def make_contact_sheet(representatives: list[tuple[str, np.ndarray]], path: Path) -> None:
    if not representatives:
        return
    thumbs: list[np.ndarray] = []
    for label, image in representatives:
        thumb = cv2.resize(image, (512, 288), interpolation=cv2.INTER_AREA)
        cv2.rectangle(thumb, (0, 0), (512, 34), (255, 255, 255), -1)
        cv2.putText(thumb, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
        thumbs.append(thumb)
    while len(thumbs) < 6:
        thumbs.append(np.full_like(thumbs[0], 245))
    sheet = np.vstack([np.hstack(thumbs[:3]), np.hstack(thumbs[3:6])])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def plot_results(run_rows: list[dict[str, Any]], group_rows: list[dict[str, Any]], output_dir: Path) -> None:
    labels = [f"{row['group_id']}-R{row['repeat']}" for row in run_rows]
    depth = [float(row["mean_depth_valid_ratio"]) for row in run_rows]
    a_stability = [float(row["method_a_stability"]) for row in run_rows]
    b_stability = [float(row["method_b_stability"]) for row in run_rows]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    axes[0].bar(labels, depth, color="#2487c7")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Valid depth ratio")
    axes[0].set_title("ZED depth availability by run")
    x = np.arange(len(labels))
    axes[1].bar(x - 0.18, a_stability, 0.36, label="Method A: RGB", color="#e88700")
    axes[1].bar(x + 0.18, b_stability, 0.36, label="Method B: RGB-D + temporal", color="#16845b")
    axes[1].set_xticks(x, labels, rotation=35, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Within-run prediction stability")
    axes[1].legend()
    fig.savefig(output_dir / "part2_depth_and_stability.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    group_labels = [row["group_id"] for row in group_rows]
    method_a_agreement = [float(row["method_a_repeat_agreement"]) for row in group_rows]
    method_b_agreement = [float(row["method_b_repeat_agreement"]) for row in group_rows]
    x = np.arange(len(group_labels))
    ax.bar(x - 0.18, method_a_agreement, 0.36, label="Method A", color="#e88700")
    ax.bar(x + 0.18, method_b_agreement, 0.36, label="Method B", color="#16845b")
    ax.set_xticks(x, group_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Agreement across three repeats")
    ax.set_title("Repeatability of the five controlled scene groups")
    ax.legend()
    fig.savefig(output_dir / "part2_repeat_agreement.png", dpi=180)
    plt.close(fig)


def analyse_run(
    svo_path: Path,
    metadata: dict[str, Any],
    output_dir: Path,
    sample_every: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], tuple[str, np.ndarray] | None]:
    run_id = svo_path.stem
    init = sl.InitParameters()
    init.set_from_svo_file(str(svo_path))
    init.svo_real_time_mode = False
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.depth_minimum_distance = 0.2
    init.depth_maximum_distance = 5.0
    camera = sl.Camera()
    error = camera.open(init)
    if error != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Could not open {svo_path}: {error}")

    frame_rows: list[dict[str, Any]] = []
    representative: tuple[str, np.ndarray] | None = None
    try:
        info = camera.get_camera_information()
        frames = int(camera.get_svo_number_of_frames())
        fps = float(info.camera_configuration.fps)
        runtime = sl.RuntimeParameters()
        image = sl.Mat()
        depth = sl.Mat()
        sampled = sorted(set(range(0, frames, max(1, sample_every))) | {frames // 2})
        sampled_set = set(sampled)
        for frame_id in range(frames):
            if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                break
            if frame_id not in sampled_set:
                continue
            camera.retrieve_image(image, sl.VIEW.LEFT)
            camera.retrieve_measure(depth, sl.MEASURE.DEPTH)
            image_bgr = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
            depth_m = np.asarray(depth.get_data(), dtype=np.float32)
            features, masks = extract_features(image_bgr, depth_m)
            a_state, a_confidence, a_reason = method_a(features)
            b_state, b_confidence, b_reason = method_b(features, a_state, a_confidence)
            row = {
                "run_id": run_id,
                "group_id": metadata["group_id"],
                "repeat": int(metadata["repeat"]),
                "frame_id": frame_id,
                "time_s": round(frame_id / fps, 3),
                "foam_pad_visible_manifest": metadata["foam_pad_visible"],
                "method_a_state": a_state,
                "method_a_action": STATE_TO_ACTION[a_state],
                "method_a_confidence": round(a_confidence, 4),
                "method_a_reason": a_reason,
                "method_b_state": b_state,
                "method_b_action": STATE_TO_ACTION[b_state],
                "method_b_confidence": round(b_confidence, 4),
                "method_b_reason": b_reason,
                **features,
            }
            frame_rows.append(row)
            if frame_id == frames // 2:
                annotated = overlay(image_bgr, masks, features, a_state, b_state)
                overlay_dir = output_dir / "overlays"
                overlay_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(overlay_dir / f"{run_id}_midpoint.png"), annotated)
                representative = (f"{metadata['group_id']} repeat {metadata['repeat']}", annotated)

        a_state, a_confidence, a_stability = majority_prediction(frame_rows, "method_a")
        # Method B confirms a state over the complete short recording rather than
        # treating every frame as a separate final decision.
        b_state, b_confidence, b_stability = majority_prediction(frame_rows, "method_b")

        def numeric_values(name: str) -> list[float]:
            values: list[float] = []
            for row in frame_rows:
                value = row.get(name)
                if value is None or isinstance(value, bool):
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(number):
                    values.append(number)
            return values

        def median_or_none(name: str, digits: int = 4) -> float | None:
            values = numeric_values(name)
            return round(float(np.median(values)), digits) if values else None

        run_summary = {
            "run_id": run_id,
            "group_id": metadata["group_id"],
            "repeat": int(metadata["repeat"]),
            "frame_count": frames,
            "fps": fps,
            "duration_s": round(frames / fps, 3),
            "sampled_frames": len(frame_rows),
            "foam_pad_visible_manifest": metadata["foam_pad_visible"],
            "lighting_note": metadata["lighting_note"],
            "provisional_state_not_ground_truth": metadata["provisional_state"],
            "provisional_action_not_ground_truth": metadata["provisional_action"],
            "method_a_run_state": a_state,
            "method_a_run_action": STATE_TO_ACTION[a_state],
            "method_a_confidence": a_confidence,
            "method_a_stability": a_stability,
            "method_b_run_state": b_state,
            "method_b_run_action": STATE_TO_ACTION[b_state],
            "method_b_confidence": b_confidence,
            "method_b_stability": b_stability,
            "method_a_b_agree": a_state == b_state,
            "mean_depth_valid_ratio": round(float(np.mean([row["depth_valid_ratio"] for row in frame_rows])), 5),
            "board_detection_ratio": round(float(np.mean([bool(row.get("board_found")) for row in frame_rows])), 5),
            "foam_detection_ratio": round(float(np.mean([bool(row.get("foam_found")) for row in frame_rows])), 5),
            "red_detection_ratio": round(float(np.mean([bool(row.get("red_found")) for row in frame_rows])), 5),
            "median_red_area_px": median_or_none("red_area_px", 1),
            "median_red_target_fraction": median_or_none("red_target_fraction", 4),
            "median_board_depth_rmse_mm": median_or_none("board_depth_rmse_mm", 3),
            "median_object_height_mm": median_or_none("object_height_median_mm", 3),
            "median_object_height_p95_mm": median_or_none("object_height_p95_mm", 3),
            "formal_ground_truth_available": False,
        }
        return run_summary, frame_rows, representative
    finally:
        camera.close()


def group_summaries(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[str(row["group_id"])].append(row)
    output: list[dict[str, Any]] = []
    for group_id in sorted(grouped):
        rows = grouped[group_id]
        a_states = [str(row["method_a_run_state"]) for row in rows]
        b_states = [str(row["method_b_run_state"]) for row in rows]
        a_state, a_count = Counter(a_states).most_common(1)[0]
        b_state, b_count = Counter(b_states).most_common(1)[0]
        output.append({
            "group_id": group_id,
            "runs": len(rows),
            "foam_pad_visible": rows[0]["foam_pad_visible_manifest"],
            "provisional_state_not_ground_truth": rows[0]["provisional_state_not_ground_truth"],
            "method_a_group_state": a_state,
            "method_a_group_action": STATE_TO_ACTION[a_state],
            "method_a_repeat_agreement": round(a_count / len(rows), 4),
            "method_b_group_state": b_state,
            "method_b_group_action": STATE_TO_ACTION[b_state],
            "method_b_repeat_agreement": round(b_count / len(rows), 4),
            "method_a_b_group_agree": a_state == b_state,
            "mean_depth_valid_ratio": round(float(np.mean([row["mean_depth_valid_ratio"] for row in rows])), 5),
            "mean_board_detection_ratio": round(float(np.mean([row["board_detection_ratio"] for row in rows])), 5),
            "mean_foam_detection_ratio": round(float(np.mean([row["foam_detection_ratio"] for row in rows])), 5),
            "mean_red_detection_ratio": round(float(np.mean([row["red_detection_ratio"] for row in rows])), 5),
            "median_red_target_fraction": round(float(np.median([
                row["median_red_target_fraction"] for row in rows
                if row["median_red_target_fraction"] is not None
            ])), 4),
            "formal_accuracy_calculated": False,
        })
    return output


def manual_template(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "run_id": row["run_id"],
        "group_id": row["group_id"],
        "repeat": row["repeat"],
        "observed_component_colour": "",
        "observed_component_shape": "",
        "ground_truth_state": "",
        "ground_truth_action": "",
        "target_surface": "black_foam" if row["foam_pad_visible_manifest"] == "yes" else "blue_board",
        "lighting_condition": "adjusted_with_black_foam" if row["foam_pad_visible_manifest"] == "yes" else "original",
        "occlusion_or_ambiguity": "",
        "confirmed_by_user": "no",
        "notes": "Fill later; algorithm outputs are deliberately kept out of this ground-truth sheet.",
    } for row in run_rows]


def write_report(
    output_dir: Path,
    run_rows: list[dict[str, Any]],
    group_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
) -> None:
    a_b_agreement = float(np.mean([row["method_a_b_agree"] for row in run_rows]))
    summary = {
        "analysis_status": "exploratory_complete_pending_manual_ground_truth",
        "runs": len(run_rows),
        "groups": len(group_rows),
        "sampled_frames": len(frame_rows),
        "all_svo2_opened": len(run_rows) == 15,
        "mean_depth_valid_ratio": round(float(np.mean([row["mean_depth_valid_ratio"] for row in run_rows])), 5),
        "method_a_b_run_agreement": round(a_b_agreement, 4),
        "method_a_mean_stability": round(float(np.mean([row["method_a_stability"] for row in run_rows])), 4),
        "method_b_mean_stability": round(float(np.mean([row["method_b_stability"] for row in run_rows])), 4),
        "formal_accuracy_or_f1": None,
        "why_no_formal_accuracy": "Manual ground-truth labels were intentionally postponed by the user.",
        "method_a": "Single-frame RGB heuristic using colour, target relation, silhouette and upper-face texture.",
        "method_b": "Method A plus ZED depth validity, board-relative depth evidence and run-level temporal confirmation.",
        "important_condition": "The black foam and adjusted lighting are recorded as experimental conditions, not Lego states.",
    }
    (output_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Part 2: controlled LEGO state analysis",
        "",
        "Status: exploratory analysis complete; formal ground truth is still pending.",
        "",
        "## What was analysed",
        f"- {len(run_rows)} SVO2 recordings in five groups with three repeats per group.",
        f"- {len(frame_rows)} sampled RGB-depth frames.",
        "- The black foam/light adjustment is a recorded condition and is not treated as an object-state label.",
        "",
        "## Methods",
        "- Method A: single-frame RGB evidence (colour, silhouette, target relation and top-face texture).",
        "- Method B: Method A plus ZED depth checks and temporal majority confirmation over each run.",
        "",
        "## Current evidence",
        f"- Mean valid-depth ratio: {summary['mean_depth_valid_ratio']:.3f}.",
        f"- Method A/B run agreement: {summary['method_a_b_run_agreement']:.3f}.",
        f"- Mean Method A stability: {summary['method_a_mean_stability']:.3f}.",
        f"- Mean Method B stability: {summary['method_b_mean_stability']:.3f}.",
        "",
        "## Important limitation",
        "No accuracy, F1 score or confusion matrix is claimed yet. The group order supplies only provisional scenario intent; it is not a replacement for independent manual ground truth.",
        "A stability or repeat-agreement value of 1.0 means that a static clip produced a consistent output. It does not mean 100% recognition accuracy.",
        "",
        "## Next step",
        "Complete manual_annotation_template.csv without looking at the algorithm predictions, then run src/evaluate_part2_lego_states.py to compare both methods against those labels.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyse the five controlled real-ZED LEGO state groups.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-every", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metadata = read_manifest(args.manifest)
    svo_files = discover_svo(args.input_dir)
    if len(svo_files) != 15:
        raise RuntimeError(f"Expected 15 SVO2 files, found {len(svo_files)} in {args.input_dir}")
    missing = [path.stem for path in svo_files if path.stem not in metadata]
    if missing:
        raise RuntimeError(f"Manifest entries missing for: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    representatives: list[tuple[str, np.ndarray]] = []
    for svo_path in svo_files:
        print(f"Analysing {svo_path.name} ...")
        run_row, frames, representative = analyse_run(
            svo_path,
            metadata[svo_path.stem],
            args.output_dir,
            args.sample_every,
        )
        run_rows.append(run_row)
        frame_rows.extend(frames)
        if representative is not None and int(run_row["repeat"]) == 1:
            representatives.append(representative)

    run_rows.sort(key=lambda row: (row["group_id"], row["repeat"]))
    frame_rows.sort(key=lambda row: (row["group_id"], row["repeat"], row["frame_id"]))
    groups = group_summaries(run_rows)
    write_csv(args.output_dir / "frame_features_and_predictions.csv", frame_rows)
    write_csv(args.output_dir / "run_predictions.csv", run_rows)
    write_csv(args.output_dir / "group_predictions.csv", groups)
    write_csv(args.output_dir / "manual_annotation_template.csv", manual_template(run_rows))
    make_contact_sheet(representatives, args.output_dir / "part2_group_contact_sheet.png")
    plot_results(run_rows, groups, args.output_dir)
    write_report(args.output_dir, run_rows, groups, frame_rows)

    print(f"Completed {len(run_rows)} runs and {len(groups)} groups.")
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
