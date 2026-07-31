from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pyzed.sl as sl

from analyze_part1_known_lego_components import find_board, write_csv
from analyze_part2_lego_states import detect_foam


DEFAULT_INPUT_DIR = Path("data/lab_2026-07-14/part3_random_scenes/svo2")
DEFAULT_MANIFEST = Path("data/lab_2026-07-14/part3_random_scenes/part3_transfer_manifest.csv")
DEFAULT_OUTPUT_DIR = Path("evaluation/lab_2026-07-14/part3_random_scenes")

COLOURS = ("red", "yellow", "blue")
RELATION_ORDER = ("inside_target", "partial_target", "outside_target", "not_observed")
STATE_TO_ACTION = {
    "components_separated_in_target": "proceed_to_component_state_check",
    "partly_clustered_in_target": "inspect_component_relations",
    "stacked_components_in_target": "inspect_stack_order",
    "stacked_or_occluded_components": "separate_or_inspect",
    "components_outside_target": "reposition_outside_components",
    "partial_target_placement": "reposition_partial_components",
    "scene_uncertain": "inspect_again",
}


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return {
        Path(row["source_name"]).stem: row
        for row in rows
        if row.get("record_type") == "svo2"
    }


def colour_masks(image_bgr: np.ndarray, search: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    raw = {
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
            & (hsv[:, :, 2] >= 48)
        ),
    }
    output: dict[str, np.ndarray] = {}
    for colour, values in raw.items():
        mask = (values & (search > 0)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        output[colour] = mask
    return output


def fit_depth_plane(depth_m: np.ndarray, sample_mask: np.ndarray) -> tuple[np.ndarray | None, float | None, float]:
    """Robustly fit the blue baseplate surface as z = ax + by + c."""
    valid = (
        (sample_mask > 0)
        & np.isfinite(depth_m)
        & (depth_m > 0.2)
        & (depth_m < 5.0)
    )
    valid_ratio = float(np.count_nonzero(valid) / max(1, np.count_nonzero(sample_mask)))
    ys, xs = np.where(valid)
    if xs.size < 350:
        return None, None, valid_ratio
    stride = max(1, xs.size // 12000)
    xs_fit = xs[::stride].astype(np.float64)
    ys_fit = ys[::stride].astype(np.float64)
    z_fit = depth_m[ys[::stride], xs[::stride]].astype(np.float64)
    design = np.column_stack((xs_fit, ys_fit, np.ones_like(xs_fit)))
    coefficients, *_ = np.linalg.lstsq(design, z_fit, rcond=None)
    residuals = z_fit - design @ coefficients
    median = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median)))
    threshold = max(0.010, 3.5 * 1.4826 * mad)
    keep = np.abs(residuals - median) <= threshold
    if np.count_nonzero(keep) >= 250:
        coefficients, *_ = np.linalg.lstsq(design[keep], z_fit[keep], rcond=None)
        residuals = z_fit[keep] - design[keep] @ coefficients
    grid_y, grid_x = np.indices(depth_m.shape, dtype=np.float64)
    predicted = (
        coefficients[0] * grid_x
        + coefficients[1] * grid_y
        + coefficients[2]
    ).astype(np.float32)
    rmse_mm = float(np.sqrt(np.mean(np.square(residuals))) * 1000.0)
    return predicted, rmse_mm, valid_ratio


def rgb_blue_component_mask(
    image_bgr: np.ndarray,
    blue_mask: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Keep compact RGB anomalies without treating a blue support as an object."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    target_blue = (blue_mask > 0) & (target > 0)
    if np.count_nonzero(target_blue) < 100:
        return np.zeros_like(blue_mask)
    median_s = float(np.median(hsv[:, :, 1][target_blue]))
    median_v = float(np.median(hsv[:, :, 2][target_blue]))
    anomaly = (
        (np.abs(hsv[:, :, 1].astype(np.float32) - median_s) >= 24.0)
        | (np.abs(hsv[:, :, 2].astype(np.float32) - median_v) >= 24.0)
    )
    lower_scene = np.indices(target.shape)[0] >= int(0.34 * target.shape[0])
    candidate = (
        (blue_mask > 0)
        & (((target > 0) & anomaly) | ((target == 0) & lower_scene))
    ).astype(np.uint8) * 255
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return candidate


def fill_component_features(
    base: dict[str, Any],
    components: dict[str, np.ndarray],
    target: np.ndarray,
    depth_m: np.ndarray,
    predicted_board: np.ndarray | None,
) -> None:
    for colour in COLOURS:
        component = components[colour]
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        box = cv2.boundingRect(max(contours, key=cv2.contourArea)) if contours else None
        area = float(np.count_nonzero(component))
        relation, fraction = target_relation(component, target)
        center_x = center_y = None
        if box is not None:
            x, y, w, h = box
            center_x = round(x + w / 2.0, 2)
            center_y = round(y + h / 2.0, 2)
        base.update({
            f"{colour}_visible": box is not None,
            f"{colour}_relation": relation,
            f"{colour}_target_fraction": round(fraction, 4),
            f"{colour}_area_px": round(area, 1),
            f"{colour}_center_x": center_x,
            f"{colour}_center_y": center_y,
            **{f"{colour}_{key}": value for key, value in object_depth_evidence(depth_m, predicted_board, component).items()},
        })

    visible = [colour for colour in COLOURS if base[f"{colour}_visible"]]
    pair_distances: list[float] = []
    for index, first in enumerate(visible):
        for second in visible[index + 1:]:
            dx = float(base[f"{first}_center_x"]) - float(base[f"{second}_center_x"])
            dy = float(base[f"{first}_center_y"]) - float(base[f"{second}_center_y"])
            pair_distances.append(float(np.hypot(dx, dy)))
    base["visible_component_count"] = len(visible)
    # Keep true overlap/stack evidence separate from components that are merely
    # close together. The old 105 px threshold labelled separated scenes as a
    # stack and made the RGB-only baseline difficult to interpret.
    base["stack_component_pairs"] = sum(distance < 42.0 for distance in pair_distances)
    base["close_component_pairs"] = sum(distance < 65.0 for distance in pair_distances)
    base["minimum_component_distance_px"] = round(min(pair_distances), 2) if pair_distances else None


def best_component(mask: np.ndarray, colour: str) -> tuple[np.ndarray, tuple[int, int, int, int] | None, float]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        if area < 75 or area > 18000 or w > 0.24 * width or h > 0.35 * height:
            continue
        fill = area / max(1, w * h)
        if fill < 0.22:
            continue
        # The recordings contain a large, fixed blue fixture to the lower-left
        # of the board. The experiment component is much smaller, so reject
        # that fixture instead of allowing its area to dominate the score.
        if colour == "blue" and area > 3000:
            continue
        score = area * min(1.0, fill / 0.55)
        candidates.append((score, contour))
    output = np.zeros_like(mask)
    if not candidates:
        return output, None, 0.0
    _, contour = max(candidates, key=lambda item: item[0])
    cv2.drawContours(output, [contour], -1, 255, -1)
    return output, cv2.boundingRect(contour), float(cv2.contourArea(contour))


def target_relation(component: np.ndarray, target: np.ndarray) -> tuple[str, float]:
    area = int(np.count_nonzero(component))
    if area == 0:
        return "not_observed", 0.0
    fraction = float(np.count_nonzero((component > 0) & (target > 0)) / area)
    if fraction >= 0.70:
        return "inside_target", fraction
    if fraction >= 0.15:
        return "partial_target", fraction
    return "outside_target", fraction


def object_depth_evidence(
    depth_m: np.ndarray,
    predicted_board: np.ndarray | None,
    component: np.ndarray,
) -> dict[str, float | None]:
    valid = (component > 0) & np.isfinite(depth_m) & (depth_m > 0.2) & (depth_m < 5.0)
    if np.count_nonzero(valid) < 40:
        return {"depth_median_m": None, "height_median_mm": None, "height_p95_mm": None}
    depth_values = depth_m[valid]
    result: dict[str, float | None] = {
        "depth_median_m": round(float(np.median(depth_values)), 4),
        "height_median_mm": None,
        "height_p95_mm": None,
    }
    if predicted_board is not None:
        heights = (predicted_board[valid] - depth_values) * 1000.0
        heights = heights[np.isfinite(heights) & (heights > -30.0) & (heights < 300.0)]
        if heights.size:
            result["height_median_mm"] = round(float(np.median(heights)), 3)
            result["height_p95_mm"] = round(float(np.percentile(heights, 95)), 3)
    return result


def extract_frame(
    image_bgr: np.ndarray,
    depth_m: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    board, board_box = find_board(image_bgr)
    valid_depth = np.isfinite(depth_m) & (depth_m > 0.2) & (depth_m < 5.0)
    base: dict[str, Any] = {
        "board_found": board_box is not None,
        "foam_found": False,
        "depth_valid_ratio": round(float(np.count_nonzero(valid_depth) / max(1, depth_m.size)), 5),
    }
    if board_box is None:
        blank = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        for colour in COLOURS:
            base.update({
                f"{colour}_visible": False,
                f"{colour}_relation": "not_observed",
                f"{colour}_target_fraction": 0.0,
                f"{colour}_area_px": 0.0,
                f"{colour}_center_x": None,
                f"{colour}_center_y": None,
            })
        method_a = dict(base)
        return base, {
            "board": blank,
            "target": blank,
            "foam": blank,
            "height": blank,
            **{colour: blank for colour in COLOURS},
        }, method_a

    foam, foam_box, _ = detect_foam(image_bgr, board, board_box)
    # Ground-truth clarification from the experiment: the complete blue
    # baseplate is the target region. The black foam changes illumination only.
    target = board.copy()
    # Include a margin around the board so components outside the target remain
    # detectable and can be classified as outside rather than not observed.
    search = cv2.dilate(target, np.ones((201, 201), np.uint8))
    search[: int(0.23 * search.shape[0]), :] = 0
    colour_candidates = colour_masks(image_bgr, search)
    base["foam_found"] = foam_box is not None

    plane_samples = cv2.erode(target, np.ones((13, 13), np.uint8))
    # Foam is not part of the blue baseplate plane and must not bias depth fit.
    plane_samples[foam > 0] = 0
    for colour in COLOURS:
        plane_samples[colour_candidates[colour] > 0] = 0
    predicted_board, board_rmse, board_valid = fit_depth_plane(depth_m, plane_samples)
    base["board_depth_rmse_mm"] = round(float(board_rmse), 3) if board_rmse is not None else None
    base["board_depth_valid_ratio"] = round(float(board_valid), 5)

    rgb_components: dict[str, np.ndarray] = {}
    for colour in ("red", "yellow"):
        rgb_components[colour], _, _ = best_component(colour_candidates[colour], colour)
    # A blue component sits on a blue target. Method A must therefore use a
    # compact colour/brightness anomaly rather than treating the baseplate as
    # the component itself.
    blue_rgb_candidates = rgb_blue_component_mask(
        image_bgr,
        colour_candidates["blue"],
        target,
    )
    rgb_components["blue"], _, _ = best_component(blue_rgb_candidates, "blue")

    rgbd_components = {colour: component.copy() for colour, component in rgb_components.items()}
    if predicted_board is not None:
        height_m = predicted_board - depth_m
        height_mask = (
            np.isfinite(height_m)
            & (height_m >= 0.012)
            & (height_m <= 0.240)
            & (search > 0)
        ).astype(np.uint8) * 255
        height_mask = cv2.morphologyEx(height_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        height_mask = cv2.morphologyEx(height_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        blue_rgbd_candidates = cv2.bitwise_or(
            blue_rgb_candidates,
            cv2.bitwise_and(colour_candidates["blue"], height_mask),
        )
        rgbd_components["blue"], _, _ = best_component(blue_rgbd_candidates, "blue")
        base["elevated_pixel_ratio"] = round(float(np.count_nonzero(height_mask) / max(1, np.count_nonzero(search))), 5)
    else:
        height_mask = np.zeros_like(target)
        base["elevated_pixel_ratio"] = None

    method_a = {
        "board_found": True,
        "foam_found": foam_box is not None,
        "depth_valid_ratio": base["depth_valid_ratio"],
    }
    fill_component_features(method_a, rgb_components, target, depth_m, None)
    fill_component_features(base, rgbd_components, target, depth_m, predicted_board)
    return base, {
        "board": board,
        "target": target,
        "foam": foam,
        "height": height_mask,
        **rgbd_components,
    }, method_a


def interpret(features: dict[str, Any]) -> tuple[str, str, float, str]:
    if not features.get("board_found"):
        state = "scene_uncertain"
        return state, STATE_TO_ACTION[state], 0.30, "calibrated board was not detected"
    visible = [colour for colour in COLOURS if features.get(f"{colour}_visible")]
    relations = [str(features.get(f"{colour}_relation")) for colour in visible]
    stack_pairs = int(features.get("stack_component_pairs") or 0)
    close_pairs = int(features.get("close_component_pairs") or 0)
    if "outside_target" in relations:
        state = "components_outside_target"
        return state, STATE_TO_ACTION[state], 0.88, "at least one visible component lies outside the target"
    if "partial_target" in relations:
        state = "partial_target_placement"
        return state, STATE_TO_ACTION[state], 0.76, "a visible component intersects the target boundary"
    if len(visible) < 3:
        state = "stacked_or_occluded_components"
        return state, STATE_TO_ACTION[state], 0.62, "one or more known components are not independently visible"
    if stack_pairs >= 2:
        state = "stacked_components_in_target"
        return state, STATE_TO_ACTION[state], 0.80, "multiple colour centroids overlap as one tight stack"
    if close_pairs >= 1:
        state = "partly_clustered_in_target"
        return state, STATE_TO_ACTION[state], 0.74, "at least one component pair is close but not a confirmed stack"
    state = "components_separated_in_target"
    return state, STATE_TO_ACTION[state], 0.86, "all known components are visible and spatially separated in the target"


def majority(values: list[str], default: str) -> tuple[str, float]:
    if not values:
        return default, 0.0
    value, count = Counter(values).most_common(1)[0]
    return value, count / len(values)


def aggregate_run(frame_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def numbers(field: str) -> list[float]:
        output: list[float] = []
        for row in frame_rows:
            value = row.get(field)
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                output.append(number)
        return output

    result: dict[str, Any] = {}
    component_rows: list[dict[str, Any]] = []
    for colour in COLOURS:
        relations = [str(row[f"{colour}_relation"]) for row in frame_rows]
        relation, relation_stability = majority(relations, "not_observed")
        xs = numbers(f"{colour}_center_x")
        ys = numbers(f"{colour}_center_y")
        drift = None
        if xs and ys:
            drift = float(np.hypot(np.percentile(xs, 95) - np.percentile(xs, 5), np.percentile(ys, 95) - np.percentile(ys, 5)))
        visibility = float(np.mean([bool(row[f"{colour}_visible"]) for row in frame_rows]))
        component_rows.append({
            "component_colour": colour,
            "visibility_ratio": round(visibility, 4),
            "temporal_relation": relation,
            "relation_stability": round(relation_stability, 4),
            "median_target_fraction": round(float(np.median(numbers(f"{colour}_target_fraction"))), 4),
            "median_area_px": round(float(np.median(numbers(f"{colour}_area_px"))), 1),
            "centroid_drift_p95_px": round(drift, 2) if drift is not None else None,
            "median_depth_m": round(float(np.median(numbers(f"{colour}_depth_median_m"))), 4) if numbers(f"{colour}_depth_median_m") else None,
            "median_height_mm": round(float(np.median(numbers(f"{colour}_height_median_mm"))), 3) if numbers(f"{colour}_height_median_mm") else None,
        })
        result[f"{colour}_visibility_ratio"] = round(visibility, 4)
        result[f"{colour}_temporal_relation"] = relation
        result[f"{colour}_centroid_drift_p95_px"] = round(drift, 2) if drift is not None else None

        method_a_relations = [str(row.get(f"method_a_{colour}_relation", "not_observed")) for row in frame_rows]
        method_a_relation, method_a_relation_stability = majority(method_a_relations, "not_observed")
        result[f"method_a_{colour}_temporal_relation"] = method_a_relation
        result[f"method_a_{colour}_relation_stability"] = round(method_a_relation_stability, 4)
        result[f"method_a_{colour}_visibility_ratio"] = round(
            float(np.mean([bool(row.get(f"method_a_{colour}_visible")) for row in frame_rows])),
            4,
        )

    states = [str(row["method_a_state"]) for row in frame_rows]
    a_state, a_stability = majority(states, "scene_uncertain")
    a_confidence = float(np.mean([float(row["method_a_confidence"]) for row in frame_rows if row["method_a_state"] == a_state]))
    depth_ratio = float(np.mean([float(row["depth_valid_ratio"]) for row in frame_rows]))
    board_ratio = float(np.mean([bool(row["board_found"]) for row in frame_rows]))
    foam_ratio = float(np.mean([bool(row["foam_found"]) for row in frame_rows]))
    static_components = [
        row["centroid_drift_p95_px"]
        for row in component_rows
        if row["visibility_ratio"] >= 0.60 and row["centroid_drift_p95_px"] is not None
    ]
    static_confirmed = bool(static_components) and max(static_components) <= 18.0

    # Method B uses temporal modal relations and ZED depth availability. It does
    # not invent a new label when RGB evidence is ambiguous.
    temporal_features = {
        "board_found": board_ratio >= 0.70,
        "stack_component_pairs": int(round(float(np.median(numbers("stack_component_pairs"))))) if numbers("stack_component_pairs") else 0,
        "close_component_pairs": int(round(float(np.median(numbers("close_component_pairs"))))) if numbers("close_component_pairs") else 0,
    }
    for row in component_rows:
        colour = row["component_colour"]
        temporal_features[f"{colour}_visible"] = row["visibility_ratio"] >= 0.50
        temporal_features[f"{colour}_relation"] = row["temporal_relation"]
    b_state, b_action, b_confidence, b_reason = interpret(temporal_features)
    if depth_ratio < 0.55 or board_ratio < 0.70:
        b_state = "scene_uncertain"
        b_action = STATE_TO_ACTION[b_state]
        b_confidence = 0.42
        b_reason = "temporal RGB-D evidence is incomplete"
    else:
        b_confidence = min(0.95, b_confidence + (0.07 if static_confirmed else 0.0))
        b_reason += "; valid depth and temporal aggregation applied"

    result.update({
        "method_a_run_state": a_state,
        "method_a_run_action": STATE_TO_ACTION[a_state],
        "method_a_confidence": round(a_confidence, 4),
        "method_a_stability": round(a_stability, 4),
        "method_b_run_state": b_state,
        "method_b_run_action": b_action,
        "method_b_confidence": round(b_confidence, 4),
        "method_b_reason": b_reason,
        "method_a_b_agree": a_state == b_state,
        "mean_depth_valid_ratio": round(depth_ratio, 5),
        "board_detection_ratio": round(board_ratio, 4),
        "foam_detection_ratio": round(foam_ratio, 4),
        "static_scene_confirmed": static_confirmed,
        "maximum_visible_component_drift_px": round(max(static_components), 2) if static_components else None,
        "formal_ground_truth_available": False,
    })
    result["_component_rows"] = component_rows
    return result


def overlay(
    image_bgr: np.ndarray,
    masks: dict[str, np.ndarray],
    method_b_features: dict[str, Any],
    method_a_features: dict[str, Any],
) -> np.ndarray:
    output = image_bgr.copy()
    draw = [
        ("target", (0, 220, 255)),
        ("foam", (160, 160, 160)),
        ("red", (0, 0, 255)),
        ("yellow", (0, 210, 255)),
        ("blue", (255, 80, 20)),
    ]
    for name, colour in draw:
        contours, _ = cv2.findContours(masks[name], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(output, contours, -1, colour, 2)
    cv2.putText(output, "blue baseplate = target", (835, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 170, 220), 2)
    cv2.putText(output, "black foam = lighting aid", (835, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (110, 110, 110), 2)
    a_state, _, a_confidence, _ = interpret(method_a_features)
    b_state, b_action, b_confidence, _ = interpret(method_b_features)
    cv2.rectangle(output, (8, 8), (820, 178), (255, 255, 255), -1)
    cv2.putText(output, f"Method A RGB: {a_state} ({a_confidence:.2f})", (22, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (35, 35, 35), 2)
    cv2.putText(output, f"Method B RGB-D: {b_state} ({b_confidence:.2f})", (22, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (35, 35, 35), 2)
    cv2.putText(output, f"B action: {b_action}", (22, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (35, 35, 35), 2)
    y = 122
    for colour in COLOURS:
        cv2.putText(
            output,
            f"{colour}: {method_b_features[f'{colour}_relation']}",
            (22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (35, 35, 35),
            1,
        )
        y += 23
    return output


def analyse_run(
    svo_path: Path,
    metadata: dict[str, str],
    output_dir: Path,
    sample_every: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], np.ndarray | None]:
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
    representative: np.ndarray | None = None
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
            features, masks, method_a_features = extract_frame(image_bgr, depth_m)
            state, action, confidence, reason = interpret(method_a_features)
            method_a_component_evidence: dict[str, Any] = {
                "method_a_stack_component_pairs": method_a_features.get("stack_component_pairs"),
                "method_a_close_component_pairs": method_a_features.get("close_component_pairs"),
            }
            for colour in COLOURS:
                for suffix in ("visible", "relation", "target_fraction", "area_px", "center_x", "center_y"):
                    method_a_component_evidence[f"method_a_{colour}_{suffix}"] = method_a_features.get(f"{colour}_{suffix}")
            frame_rows.append({
                "scene_id": metadata["scene_id"],
                "run_id": svo_path.stem,
                "frame_id": frame_id,
                "time_s": round(frame_id / fps, 3),
                "method_a_state": state,
                "method_a_action": action,
                "method_a_confidence": round(confidence, 4),
                "method_a_reason": reason,
                **method_a_component_evidence,
                **features,
            })
            if frame_id == frames // 2:
                representative = overlay(image_bgr, masks, features, method_a_features)
                overlay_dir = output_dir / "overlays"
                overlay_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(overlay_dir / f"{metadata['scene_id']}_{svo_path.stem}_midpoint.png"), representative)

        aggregate = aggregate_run(frame_rows)
        component_rows = aggregate.pop("_component_rows")
        for row in component_rows:
            row.update({"scene_id": metadata["scene_id"], "run_id": svo_path.stem})
        run_row = {
            "scene_id": metadata["scene_id"],
            "run_id": svo_path.stem,
            "frame_count": frames,
            "fps": fps,
            "duration_s": round(frames / fps, 3),
            "sampled_frames": len(frame_rows),
            "camera_fixed_manifest": metadata["camera_fixed"],
            "target_area_fixed_manifest": metadata["target_area_fixed"],
            "objects_moved_during_recording_manifest": metadata["objects_moved_during_recording"],
            "acquisition_note": metadata["acquisition_note"],
            **aggregate,
        }
        return run_row, frame_rows, component_rows, representative
    finally:
        camera.close()


def make_contact_sheet(representatives: list[tuple[str, np.ndarray]], path: Path) -> None:
    if not representatives:
        return
    tiles: list[np.ndarray] = []
    for label, image in representatives:
        tile = cv2.resize(image, (448, 252), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (448, 30), (255, 255, 255), -1)
        cv2.putText(tile, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 2)
        tiles.append(tile)
    while len(tiles) < 12:
        tiles.append(np.full_like(tiles[0], 245))
    sheet = np.vstack([np.hstack(tiles[row * 4:(row + 1) * 4]) for row in range(3)])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def plot_results(run_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]], output_dir: Path) -> None:
    labels = [row["scene_id"] for row in run_rows]
    depth = [float(row["mean_depth_valid_ratio"]) for row in run_rows]
    drift = [float(row["maximum_visible_component_drift_px"] or 0.0) for row in run_rows]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    axes[0].bar(labels, depth, color="#2785c1")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Valid depth ratio")
    axes[0].set_title("ZED depth availability across ten random static scenes")
    axes[1].bar(labels, drift, color="#16845b")
    axes[1].axhline(18.0, color="#d43f3a", linestyle="--", label="static threshold")
    axes[1].set_ylabel("Maximum centroid drift (px)")
    axes[1].legend()
    fig.savefig(output_dir / "part3_depth_and_static_stability.png", dpi=180)
    plt.close(fig)

    relation_code = {value: index for index, value in enumerate(RELATION_ORDER)}
    matrix = np.full((len(COLOURS), len(labels)), 3, dtype=float)
    lookup = {(row["scene_id"], row["component_colour"]): row for row in component_rows}
    for x, scene_id in enumerate(labels):
        for y, colour in enumerate(COLOURS):
            matrix[y, x] = relation_code[lookup[(scene_id, colour)]["temporal_relation"]]
    fig, ax = plt.subplots(figsize=(11, 3.8), constrained_layout=True)
    image = ax.imshow(matrix, cmap=plt.get_cmap("RdYlGn_r", 4), vmin=-0.5, vmax=3.5, aspect="auto")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(COLOURS)), COLOURS)
    ax.set_title("Algorithmic component-to-target relations (pending manual ground truth)")
    colourbar = fig.colorbar(image, ax=ax, ticks=range(4))
    colourbar.ax.set_yticklabels(RELATION_ORDER)
    fig.savefig(output_dir / "part3_component_target_relations.png", dpi=180)
    plt.close(fig)


def manual_templates(run_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scene_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    for row in run_rows:
        scene_rows.append({
            "scene_id": row["scene_id"],
            "run_id": row["run_id"],
            "true_visible_component_count": "",
            "true_component_colours": "",
            "true_scene_relation": "",
            "true_scene_state": "",
            "true_decision": "",
            "acquisition_condition": "fixed_camera; blue_baseplate_is_target_region; black_foam_is_lighting_aid_only; objects_static_during_recording",
            "confirmed_by_user": "no",
            "notes": "Describe the intended random arrangement; do not copy the algorithm prediction as truth.",
        })
        for colour in COLOURS:
            component_rows.append({
                "scene_id": row["scene_id"],
                "run_id": row["run_id"],
                "component_colour": colour,
                "true_present": "",
                "true_shape": "",
                "true_orientation": "",
                "true_target_relation": "",
                "true_stack_or_occlusion": "",
                "confirmed_by_user": "no",
                "notes": "Fill from the original scene/video; algorithm output is stored separately.",
            })
    return scene_rows, component_rows


def write_reports(
    output_dir: Path,
    run_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
) -> None:
    summary = {
        "analysis_status": "automatic_analysis_complete_pending_manual_ground_truth",
        "scenes": len(run_rows),
        "sampled_frames": len(frame_rows),
        "all_svo2_opened": len(run_rows) == 10,
        "mean_depth_valid_ratio": round(float(np.mean([row["mean_depth_valid_ratio"] for row in run_rows])), 5),
        "static_scenes_confirmed": sum(bool(row["static_scene_confirmed"]) for row in run_rows),
        "method_a_b_scene_agreement": round(float(np.mean([bool(row["method_a_b_agree"]) for row in run_rows])), 4),
        "formal_accuracy_or_f1": None,
        "why_no_formal_accuracy": "The ten random scene meanings have not yet been independently confirmed by the user.",
        "method_a": "Framewise RGB-only baseline aggregated across sampled frames, using component colour, target relation and spatial clustering.",
        "method_b": "Full-clip RGB-D temporal interpretation using modal component relations, depth availability and static consistency.",
        "experimental_controls": {
            "camera_fixed": True,
            "target_area_fixed": True,
            "objects_static_during_each_recording": True,
            "black_foam_or_lighting_adjustment": True,
        },
    }
    (output_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Part 3: random static LEGO scene analysis",
        "",
        "Status: automatic analysis complete; confirmed manual ground truth is stored separately.",
        "",
        "## Experimental meaning",
        "- Ten independent random static scenes test whether the pipeline can describe unfamiliar component combinations.",
        "- Camera and blue-baseplate target area are fixed. LEGO components do not move during an individual recording.",
        "- The complete blue LEGO baseplate is the target region used for inside/partial/outside decisions.",
        "- Black foam is only a lighting aid and is excluded from target-region and depth-plane definitions.",
        "",
        "## Methods",
        "- Method A: framewise RGB-only evidence aggregated across sampled frames, using visible colours, target relation and component clustering.",
        "- Method B: the complete short RGB-D clip, using temporal modal relations, depth availability and static confirmation.",
        "",
        "## Current automatic evidence",
        f"- Opened {len(run_rows)}/10 SVO2 recordings and sampled {len(frame_rows)} RGB-D frames.",
        f"- Mean valid-depth ratio: {summary['mean_depth_valid_ratio']:.3f}.",
        f"- Static-scene confirmation: {summary['static_scenes_confirmed']}/10.",
        f"- Method A/B scene agreement: {summary['method_a_b_scene_agreement']:.3f}.",
        "",
        "## Limitation",
        "The automatic output is a prediction. Accuracy, F1 and confusion matrices are produced by comparing it with the separately confirmed manual annotations.",
        "Blue components can be confused with the blue support platform or fixed blue fixtures using RGB alone. Method B therefore adds height-above-target evidence; unresolved cases remain uncertain rather than being invented.",
        "",
        "## Next step",
        "Run evaluate_part3_random_lego_scenes.py to compare Method A and Method B with the confirmed labels.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyse ten random static real-ZED LEGO scenes.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-every", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metadata = read_manifest(args.manifest)
    svo_files = sorted(args.input_dir.glob("*.svo2"), key=lambda path: metadata[path.stem]["scene_id"])
    if len(svo_files) != 10:
        raise RuntimeError(f"Expected 10 Part 3 SVO2 files, found {len(svo_files)} in {args.input_dir}")
    missing = [path.stem for path in svo_files if path.stem not in metadata]
    if missing:
        raise RuntimeError(f"Manifest entries missing for: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    representatives: list[tuple[str, np.ndarray]] = []
    for svo_path in svo_files:
        scene_id = metadata[svo_path.stem]["scene_id"]
        print(f"Analysing {scene_id}: {svo_path.name} ...")
        run_row, frames, components, representative = analyse_run(
            svo_path,
            metadata[svo_path.stem],
            args.output_dir,
            args.sample_every,
        )
        run_rows.append(run_row)
        frame_rows.extend(frames)
        component_rows.extend(components)
        if representative is not None:
            representatives.append((scene_id, representative))

    run_rows.sort(key=lambda row: row["scene_id"])
    frame_rows.sort(key=lambda row: (row["scene_id"], row["frame_id"]))
    component_rows.sort(key=lambda row: (row["scene_id"], COLOURS.index(row["component_colour"])))
    scene_manual, component_manual = manual_templates(run_rows)
    write_csv(args.output_dir / "frame_component_evidence.csv", frame_rows)
    write_csv(args.output_dir / "detected_components.csv", component_rows)
    write_csv(args.output_dir / "run_scene_predictions.csv", run_rows)
    write_csv(args.output_dir / "manual_scene_annotation_template.csv", scene_manual)
    write_csv(args.output_dir / "manual_component_annotation_template.csv", component_manual)
    make_contact_sheet(representatives, args.output_dir / "part3_scene_contact_sheet.png")
    plot_results(run_rows, component_rows, args.output_dir)
    write_reports(args.output_dir, run_rows, frame_rows)
    print(f"Completed {len(run_rows)} independent random scenes.")
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
