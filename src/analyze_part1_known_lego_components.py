from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyzed.sl as sl


RUNS = [
    ("HD720_SN32760969_11-50-14.svo2", "red_rectangular", 1),
    ("HD720_SN32760969_11-50-21.svo2", "red_rectangular", 2),
    ("HD720_SN32760969_11-50-28.svo2", "red_rectangular", 3),
    ("HD720_SN32760969_11-51-07.svo2", "blue_round", 1),
    ("HD720_SN32760969_11-51-14.svo2", "blue_round", 2),
    ("HD720_SN32760969_11-51-22.svo2", "blue_round", 3),
    ("HD720_SN32760969_11-51-55.svo2", "yellow_square", 1),
    ("HD720_SN32760969_11-52-02.svo2", "yellow_square", 2),
    ("HD720_SN32760969_11-52-10.svo2", "yellow_square", 3),
]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def safe_median(values: list[float]) -> float | None:
    return round(float(np.median(values)), 4) if values else None


def safe_mean(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 4) if values else None


def largest_component(mask: np.ndarray, minimum_area: int = 30) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros_like(mask, dtype=np.uint8), None
    areas = stats[1:, cv2.CC_STAT_AREA]
    label = int(np.argmax(areas)) + 1
    if int(stats[label, cv2.CC_STAT_AREA]) < minimum_area:
        return np.zeros_like(mask, dtype=np.uint8), None
    output = (labels == label).astype(np.uint8)
    box = (
        int(stats[label, cv2.CC_STAT_LEFT]),
        int(stats[label, cv2.CC_STAT_TOP]),
        int(stats[label, cv2.CC_STAT_WIDTH]),
        int(stats[label, cv2.CC_STAT_HEIGHT]),
    )
    return output, box


def find_board(image_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Return the fixed-camera blue-board ROI used by this controlled subset.

    Colour-only contour extraction joined the board to nearby blue robot fixtures.
    The first nine recordings use one unchanged camera/platform arrangement, so a
    calibrated trapezoidal ROI is both more accurate and easier to audit. It must
    be recalibrated before this code is used with another camera pose.
    """
    height, width = image_bgr.shape[:2]
    points = np.array(
        [
            [int(0.421 * width), int(0.292 * height)],
            [int(0.718 * width), int(0.276 * height)],
            [int(0.723 * width), int(0.684 * height)],
            [int(0.333 * width), int(0.756 * height)],
        ],
        dtype=np.int32,
    )
    board = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(board, points, 255)

    # Check that the calibrated area still contains enough blue pixels. This
    # prevents silently applying the fixed ROI to an unrelated camera view.
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([98, 80, 55]), np.array([125, 255, 255]))
    coverage = np.count_nonzero((board > 0) & (blue > 0)) / max(1, np.count_nonzero(board))
    if coverage < 0.45:
        return np.zeros_like(board), None
    x, y, w, h = cv2.boundingRect(points)
    return board, (x, y, w, h)


def target_mask(board: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    target = np.zeros_like(board)
    # The controlled target was placed near the centre of the board. Keeping the
    # search area compact removes the blue fixture and board-edge shadows.
    x1 = int(x + 0.32 * w)
    x2 = int(x + 0.72 * w)
    y1 = int(y + 0.20 * h)
    y2 = int(y + 0.62 * h)
    target[y1:y2, x1:x2] = 255
    return cv2.bitwise_and(target, board)


def fit_board_depth(
    depth_m: np.ndarray,
    board: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray | None, float | None, float | None]:
    valid = np.isfinite(depth_m) & (depth_m > 0.25) & (depth_m < 2.0)
    # Median filtering suppresses isolated invalid/stud-edge depth values. The
    # target search area is excluded so the LEGO top cannot bias the board plane.
    smoothed_depth = cv2.medianBlur(depth_m.astype(np.float32), 5)
    valid = np.isfinite(smoothed_depth) & (smoothed_depth > 0.25) & (smoothed_depth < 2.0)
    fit_mask = (board > 0) & (target == 0) & valid
    fit_mask = cv2.erode(fit_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    ys, xs = np.where(fit_mask)
    if len(xs) < 1500:
        return None, None, None

    # A plane is affine in inverse depth under a pinhole camera model.
    step = max(1, len(xs) // 20000)
    xs = xs[::step]
    ys = ys[::step]
    z = smoothed_depth[ys, xs]
    inverse_z = 1.0 / z
    height, width = depth_m.shape
    design = np.column_stack((xs / width, ys / height, np.ones_like(xs)))
    keep = np.ones(len(xs), dtype=bool)
    coefficients = np.zeros(3, dtype=np.float64)
    for _ in range(4):
        coefficients, *_ = np.linalg.lstsq(design[keep], inverse_z[keep], rcond=None)
        predicted_inverse = design @ coefficients
        predicted_depth = 1.0 / np.maximum(predicted_inverse, 1e-6)
        residual = z - predicted_depth
        median = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - median)) + 1e-6
        keep = np.abs(residual - median) < max(0.006, 3.5 * 1.4826 * mad)

    grid_y, grid_x = np.indices(depth_m.shape)
    predicted_inverse_board = (
        coefficients[0] * grid_x / width
        + coefficients[1] * grid_y / height
        + coefficients[2]
    )
    predicted_board = 1.0 / np.maximum(predicted_inverse_board, 1e-6)
    fitted = predicted_depth[keep]
    observed = z[keep]
    rmse_mm = float(np.sqrt(np.mean((observed - fitted) ** 2)) * 1000.0)
    valid_ratio = float(np.count_nonzero((board > 0) & valid) / max(1, np.count_nonzero(board)))
    return predicted_board.astype(np.float32), rmse_mm, valid_ratio


def colour_masks(image_bgr: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    red = (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 80))
    yellow = ((hsv[:, :, 0] >= 17) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 90))
    blue_dark = ((hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 124) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] <= 220))
    region = target > 0
    return (red & region).astype(np.uint8), (yellow & region).astype(np.uint8), (blue_dark & region).astype(np.uint8)


def component_evidence(
    image_bgr: np.ndarray,
    depth_m: np.ndarray,
    board: np.ndarray,
    target: np.ndarray,
    predicted_board: np.ndarray | None,
    board_rmse_mm: float | None,
) -> dict[str, Any]:
    red, yellow, blue_dark = colour_masks(image_bgr, target)
    red, red_box = largest_component(cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), 80)
    yellow, yellow_box = largest_component(cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), 80)
    blue_dark, blue_box = largest_component(cv2.morphologyEx(blue_dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), 80)

    relative_height_mm = np.full(depth_m.shape, np.nan, dtype=np.float32)
    height_component = np.zeros_like(target, dtype=np.uint8)
    height_box = None
    height_threshold_mm = None
    if predicted_board is not None:
        valid = np.isfinite(depth_m) & (depth_m > 0.25) & (depth_m < 2.0)
        relative_height_mm[valid] = (predicted_board[valid] - depth_m[valid]) * 1000.0
        height_threshold_mm = max(10.0, 3.0 * (board_rmse_mm or 0.0))
        height_mask = (
            (target > 0)
            & np.isfinite(relative_height_mm)
            & (relative_height_mm > height_threshold_mm)
            & (relative_height_mm < 160.0)
        ).astype(np.uint8)
        height_mask = cv2.morphologyEx(height_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        height_mask = cv2.morphologyEx(height_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        height_component, height_box = largest_component(height_mask, 80)

    red_area = int(red.sum())
    yellow_area = int(yellow.sum())
    blue_area = int(blue_dark.sum())
    height_area = int(height_component.sum())

    if red_area >= 250:
        prediction = "red_rectangular"
        component = red
        component_box = red_box
        evidence = "rgb_red"
    elif yellow_area >= 250:
        prediction = "yellow_square"
        component = yellow
        component_box = yellow_box
        evidence = "rgb_yellow"
    elif height_area >= 120 or blue_area >= 250:
        prediction = "blue_round"
        component = height_component if height_area >= 120 else blue_dark
        component_box = height_box if height_area >= 120 else blue_box
        evidence = "board_relative_depth" if height_area >= 120 else "dark_blue_rgb"
    else:
        prediction = "uncertain"
        component = height_component
        component_box = height_box
        evidence = "insufficient"

    area = int(component.sum())
    center_x = None
    center_y = None
    if area:
        ys, xs = np.where(component > 0)
        center_x = float(np.mean(xs))
        center_y = float(np.mean(ys))

    component_height_median = None
    component_height_p95 = None
    if area and np.isfinite(relative_height_mm[component > 0]).any():
        heights = relative_height_mm[component > 0]
        heights = heights[np.isfinite(heights) & (heights > -20) & (heights < 200)]
        if heights.size:
            component_height_median = float(np.median(heights))
            component_height_p95 = float(np.percentile(heights, 95))

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    reference = (board > 0) & (target == 0)
    contrast = None
    if area and np.count_nonzero(reference) > 500:
        reference_colour = np.median(lab[reference], axis=0)
        component_colour = np.median(lab[component > 0], axis=0)
        contrast = float(np.linalg.norm(component_colour - reference_colour))

    return {
        "prediction": prediction,
        "evidence": evidence,
        "component_detected": prediction != "uncertain",
        "component_area_px": area,
        "component_box": component_box,
        "component_center_x_px": center_x,
        "component_center_y_px": center_y,
        "rgb_lab_contrast": contrast,
        "component_height_median_mm": component_height_median,
        "component_height_p95_mm": component_height_p95,
        "height_threshold_mm": height_threshold_mm,
        "red_area_px": red_area,
        "yellow_area_px": yellow_area,
        "blue_dark_area_px": blue_area,
        "height_area_px": height_area,
        "relative_height_mm": relative_height_mm,
        "component_mask": component,
    }


def height_map(relative_height_mm: np.ndarray, board: np.ndarray) -> np.ndarray:
    valid = np.isfinite(relative_height_mm) & (board > 0)
    clipped = np.clip(np.where(valid, relative_height_mm, 0.0), 0.0, 60.0)
    scaled = (clipped / 60.0 * 255.0).astype(np.uint8)
    output = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    output[~valid] = (28, 28, 28)
    cv2.putText(output, "Board-relative height: 0-60 mm", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    return output


def annotate(
    image: np.ndarray,
    board_box: tuple[int, int, int, int],
    component_box: tuple[int, int, int, int] | None,
    expected: str,
    prediction: str,
    evidence: str,
    time_s: float,
) -> np.ndarray:
    output = image.copy()
    x, y, w, h = board_box
    cv2.rectangle(output, (x, y), (x + w, y + h), (255, 180, 0), 3)
    cv2.putText(output, "blue board", (x, max(28, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 180, 0), 2)
    if component_box:
        cx, cy, cw, ch = component_box
        cv2.rectangle(output, (cx, cy), (cx + cw, cy + ch), (0, 255, 0), 3)
    colour = (0, 220, 0) if expected == prediction else (0, 0, 255)
    cv2.rectangle(output, (12, 12), (700, 105), (15, 15, 15), -1)
    cv2.putText(output, f"expected: {expected}", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)
    cv2.putText(output, f"predicted: {prediction} ({evidence})", (28, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.78, colour, 2)
    cv2.putText(output, f"t={time_s:.2f}s", (1040, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return output


def analyse_run(
    svo_path: Path,
    expected: str,
    repeat: int,
    output_dir: Path,
    sample_every: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray | None]:
    init = sl.InitParameters()
    init.set_from_svo_file(str(svo_path))
    init.svo_real_time_mode = False
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init.depth_mode = sl.DEPTH_MODE.NEURAL_LIGHT
    init.depth_minimum_distance = 0.2
    init.depth_maximum_distance = 4.0

    camera = sl.Camera()
    status = camera.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Could not open {svo_path}: {status}")

    rows: list[dict[str, Any]] = []
    representative = None
    try:
        information = camera.get_camera_information()
        frame_count = int(camera.get_svo_number_of_frames())
        fps = float(information.camera_configuration.fps)
        midpoint = frame_count // 2
        sample_indices = set(range(0, frame_count, max(1, sample_every))) | {midpoint, frame_count - 1}
        runtime = sl.RuntimeParameters()
        image_mat = sl.Mat()
        depth_mat = sl.Mat()
        run_dir = output_dir / "keyframes" / svo_path.stem
        run_dir.mkdir(parents=True, exist_ok=True)

        for frame_index in range(frame_count):
            if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                break
            if frame_index not in sample_indices:
                continue
            camera.retrieve_image(image_mat, sl.VIEW.LEFT)
            camera.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)
            image_bgr = cv2.cvtColor(image_mat.get_data(), cv2.COLOR_BGRA2BGR)
            depth_m = np.asarray(depth_mat.get_data(), dtype=np.float32)
            board, board_box = find_board(image_bgr)
            time_s = frame_index / fps
            row: dict[str, Any] = {
                "run_id": svo_path.stem,
                "expected_component": expected,
                "repeat": repeat,
                "frame_id": frame_index,
                "time_s": round(time_s, 3),
                "board_detected": board_box is not None,
            }
            if board_box is None:
                row.update({
                    "prediction": "uncertain",
                    "component_detected": False,
                    "correct_component": False,
                    "notes": "Blue board not found.",
                })
                rows.append(row)
                continue

            target = target_mask(board, board_box)
            predicted_board, rmse_mm, valid_ratio = fit_board_depth(depth_m, board, target)
            evidence = component_evidence(
                image_bgr,
                depth_m,
                board,
                target,
                predicted_board,
                rmse_mm,
            )
            row.update({
                "board_depth_valid_ratio": round(valid_ratio, 4) if valid_ratio is not None else None,
                "board_plane_rmse_mm": round(rmse_mm, 3) if rmse_mm is not None else None,
                "prediction": evidence["prediction"],
                "evidence": evidence["evidence"],
                "component_detected": evidence["component_detected"],
                "correct_component": evidence["prediction"] == expected,
                "component_area_px": evidence["component_area_px"],
                "component_center_x_px": round(evidence["component_center_x_px"], 2) if evidence["component_center_x_px"] is not None else None,
                "component_center_y_px": round(evidence["component_center_y_px"], 2) if evidence["component_center_y_px"] is not None else None,
                "rgb_lab_contrast": round(evidence["rgb_lab_contrast"], 3) if evidence["rgb_lab_contrast"] is not None else None,
                "component_height_median_mm": round(evidence["component_height_median_mm"], 3) if evidence["component_height_median_mm"] is not None else None,
                "component_height_p95_mm": round(evidence["component_height_p95_mm"], 3) if evidence["component_height_p95_mm"] is not None else None,
                "height_threshold_mm": round(evidence["height_threshold_mm"], 3) if evidence["height_threshold_mm"] is not None else None,
                "red_area_px": evidence["red_area_px"],
                "yellow_area_px": evidence["yellow_area_px"],
                "blue_dark_area_px": evidence["blue_dark_area_px"],
                "height_area_px": evidence["height_area_px"],
                "notes": "Controlled known-component baseline; not a general Lego detector.",
            })
            rows.append(row)

            if frame_index == midpoint:
                annotated = annotate(
                    image_bgr,
                    board_box,
                    evidence["component_box"],
                    expected,
                    evidence["prediction"],
                    evidence["evidence"],
                    time_s,
                )
                local_height = height_map(evidence["relative_height_mm"], board)
                comparison = np.hstack((annotated, local_height))
                path = run_dir / f"{svo_path.stem}_midpoint_rgb_and_relative_height.png"
                cv2.imwrite(str(path), comparison)
                representative = comparison

        predictions = [str(row.get("prediction")) for row in rows]
        majority = Counter(predictions).most_common(1)[0][0] if predictions else "uncertain"
        numeric = lambda key: [float(row[key]) for row in rows if row.get(key) not in (None, "")]
        areas = numeric("component_area_px")
        centers_x = numeric("component_center_x_px")
        centers_y = numeric("component_center_y_px")
        summary = {
            "run_id": svo_path.stem,
            "expected_component": expected,
            "repeat": repeat,
            "camera_model": str(information.camera_model),
            "serial_number": int(information.serial_number),
            "frame_count": frame_count,
            "fps": fps,
            "duration_s": round(frame_count / fps, 3),
            "sampled_frames": len(rows),
            "board_detection_rate": round(float(np.mean([bool(row.get("board_detected")) for row in rows])), 4) if rows else 0.0,
            "component_detection_rate": round(float(np.mean([bool(row.get("component_detected")) for row in rows])), 4) if rows else 0.0,
            "frame_classification_accuracy": round(float(np.mean([bool(row.get("correct_component")) for row in rows])), 4) if rows else 0.0,
            "majority_prediction": majority,
            "run_classification_correct": majority == expected,
            "board_depth_valid_ratio_median": safe_median(numeric("board_depth_valid_ratio")),
            "board_plane_rmse_mm_median": safe_median(numeric("board_plane_rmse_mm")),
            "rgb_lab_contrast_median": safe_median(numeric("rgb_lab_contrast")),
            "height_p95_mm_median": safe_median(numeric("component_height_p95_mm")),
            "component_area_cv": round(float(np.std(areas) / np.mean(areas)), 4) if areas and np.mean(areas) else None,
            "component_center_jitter_px": round(float(np.hypot(np.std(centers_x), np.std(centers_y))), 3) if centers_x and centers_y else None,
        }
        return rows, summary, representative
    finally:
        camera.close()


def make_contact_sheet(images: list[np.ndarray], labels: list[str], path: Path) -> None:
    if not images:
        return
    thumbnails: list[np.ndarray] = []
    for image, label in zip(images, labels):
        thumbnail = cv2.resize(image, (800, 225), interpolation=cv2.INTER_AREA)
        cv2.rectangle(thumbnail, (0, 0), (800, 31), (0, 0, 0), -1)
        cv2.putText(thumbnail, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        thumbnails.append(thumbnail)
    rows = [np.hstack(thumbnails[index:index + 3]) for index in range(0, len(thumbnails), 3)]
    cv2.imwrite(str(path), np.vstack(rows))


def group_summaries(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for component in ("red_rectangular", "blue_round", "yellow_square"):
        runs = [row for row in run_rows if row["expected_component"] == component]
        output.append({
            "expected_component": component,
            "runs": len(runs),
            "correct_runs": sum(bool(row["run_classification_correct"]) for row in runs),
            "mean_frame_classification_accuracy": safe_mean([float(row["frame_classification_accuracy"]) for row in runs]),
            "mean_component_detection_rate": safe_mean([float(row["component_detection_rate"]) for row in runs]),
            "median_rgb_lab_contrast": safe_median([float(row["rgb_lab_contrast_median"]) for row in runs if row["rgb_lab_contrast_median"] is not None]),
            "median_height_p95_mm": safe_median([float(row["height_p95_mm_median"]) for row in runs if row["height_p95_mm_median"] is not None]),
            "mean_center_jitter_px": safe_mean([float(row["component_center_jitter_px"]) for row in runs if row["component_center_jitter_px"] is not None]),
        })
    return output


def write_report(path: Path, runs: list[dict[str, Any]], groups: list[dict[str, Any]]) -> None:
    total_frames = sum(int(row["sampled_frames"]) for row in runs)
    correct_frames = sum(round(float(row["frame_classification_accuracy"]) * int(row["sampled_frames"])) for row in runs)
    overall = correct_frames / total_frames if total_frames else 0.0
    lines = [
        "# Part 1: Known LEGO Component Repeat Analysis",
        "",
        "## Experimental interpretation",
        "",
        "The first nine SVO2 recordings contain three known component conditions, with three repeated recordings per condition:",
        "red rectangular component, blue round component, and yellow square component.",
        "They are therefore analysed as a controlled component-appearance and repeatability baseline, not as five pose-state experiments.",
        "",
        "## What was measured",
        "",
        "- Detection of the blue LEGO board and depth availability on the board.",
        "- Component evidence from RGB colour and board-relative depth.",
        "- A board-relative 0-60 mm height map, which replaces the uninformative full-scene 0.2-10 m heat map.",
        "- Within-run centre jitter, component area variation, and across-repeat classification consistency.",
        "",
        "## Results",
        "",
        f"- Sampled frames: {total_frames}",
        f"- Overall frame-level known-component classification accuracy: {overall:.3f}",
        f"- Correct run-level majority classifications: {sum(bool(row['run_classification_correct']) for row in runs)}/{len(runs)}",
        "",
        "| Component | Correct runs | Mean frame accuracy | Mean detection rate | Median RGB contrast | Median height p95 (mm) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in groups:
        lines.append(
            f"| {row['expected_component']} | {row['correct_runs']}/{row['runs']} | "
            f"{row['mean_frame_classification_accuracy']} | {row['mean_component_detection_rate']} | "
            f"{row['median_rgb_lab_contrast']} | {row['median_height_p95_mm']} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "Red and yellow components provide strong RGB contrast against the blue board. The blue round component is the deliberately difficult condition because its hue is close to the board; board-relative depth is therefore the more useful cue.",
        "The three repeats test short-term acquisition and feature stability under a fixed camera and fixed platform, but they do not yet test generalisation to new camera angles, clutter, occlusion, or unseen component types.",
        "",
        "## What these recordings can support",
        "",
        "- Evidence that the ZED recordings contain usable RGB and metric depth data.",
        "- A controlled baseline for known-component identification and repeat consistency.",
        "- Motivation for fusing RGB and depth instead of relying on colour alone.",
        "- Input for refining the real-data pipeline before analysing the remaining recordings.",
        "",
        "## What these recordings cannot support yet",
        "",
        "- They do not validate flip, rotation, reposition, or uncertainty recommendations because those state labels are not varied in this subset.",
        "- They do not validate robot motion or grasping.",
        "- This analysis uses controlled target placement and known component groups; it is not a general detector for every LEGO component.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyse the first nine controlled ZED LEGO recordings.")
    parser.add_argument(
        "input_dir",
        type=Path,
        nargs="?",
        default=Path("raw_data/zed"),
        help="Directory containing ZED recordings (not included in this repository)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/lab_2026-07-14/part1_known_components"),
    )
    parser.add_argument("--sample-every", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name, _, _ in RUNS if not (args.input_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected SVO2 files: {missing}")

    frame_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    representatives: list[np.ndarray] = []
    labels: list[str] = []
    for filename, expected, repeat in RUNS:
        print(f"Analysing {filename} as {expected}, repeat {repeat}...")
        rows, summary, representative = analyse_run(
            args.input_dir / filename,
            expected,
            repeat,
            args.output_dir,
            args.sample_every,
        )
        frame_rows.extend(rows)
        run_rows.append(summary)
        if representative is not None:
            representatives.append(representative)
            labels.append(f"{expected} repeat {repeat}")

    groups = group_summaries(run_rows)
    write_csv(args.output_dir / "frame_metrics.csv", frame_rows)
    write_csv(args.output_dir / "run_summary.csv", run_rows)
    write_csv(args.output_dir / "group_summary.csv", groups)
    make_contact_sheet(representatives, labels, args.output_dir / "part1_contact_sheet.png")
    write_report(args.output_dir / "part1_analysis_report.md", run_rows, groups)
    (args.output_dir / "analysis_summary.json").write_text(
        json.dumps({
            "experiment": "Part 1 known LEGO component repeat baseline",
            "camera": "ZED 2i",
            "runs": run_rows,
            "groups": groups,
            "important_limit": "Known, controlled component groups; not a general LEGO detector or action-state validation.",
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Saved analysis to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
