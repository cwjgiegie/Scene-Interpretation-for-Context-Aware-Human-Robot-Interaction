"""Extract interpretable RGB-D component features for the RealSense D1 pilot."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor


ROOT = Path(__file__).parents[1]
RGBD = ROOT / "data/lab_2026-07-29/realsense_rgbd_middle_v1"
RGBD_MANIFEST = RGBD / "realsense_rgbd_middle_manifest.csv"
COMPONENT_TRUTH = (
    ROOT / "data/lab_2026-07-29/06_frozen_ground_truth/realsense_component_ground_truth.csv"
)
RECORDING_TRUTH = (
    ROOT / "data/lab_2026-07-29/06_frozen_ground_truth/realsense_recording_ground_truth.csv"
)
CALIBRATION = (
    ROOT
    / "evaluation/realsense_d1_rgbd_pilot_v1/calibration/realsense_board_plane_calibration.json"
)
OUTPUT_ROOT = ROOT / "evaluation/realsense_d1_rgbd_pilot_v1"
HEIGHT_THRESHOLD_M = 0.006
ROLE_PATTERN = re.compile(r"^[A-Za-z0-9]+_(01|02|03)_")
FEATURE_FIELDS = (
    "recording_id",
    "component_id",
    "split",
    "primary_clear_static",
    "component_colour",
    "orientation",
    "target_relation",
    "visibility",
    "candidate_status",
    "candidate_policy",
    "mask_path",
    "crop_path",
    "area_px",
    "bbox_width_px",
    "bbox_height_px",
    "bbox_aspect_major_minor",
    "minrect_aspect_major_minor",
    "extent",
    "solidity",
    "height_valid_pixels",
    "height_p50_mm",
    "height_p90_mm",
    "height_p95_mm",
    "height_p99_mm",
    "height_max_mm",
    "gray_mean",
    "gray_std",
    "dark_ratio_within_mask",
    "plane_inlier_ratio",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation", "test", "diagnostic"),
        required=True,
    )
    parser.add_argument("--output-name", required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FEATURE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def save_png(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError(f"Cannot encode {path}")
    encoded.tofile(str(path))


def read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def split_for(recording_id: str) -> str:
    match = ROLE_PATTERN.match(recording_id)
    if not match:
        return "diagnostic"
    return {"01": "train", "02": "validation", "03": "test"}[match.group(1)]


def polygon_mask(shape: tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
    return mask > 0


def load_rgbd(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray, float]:
    rgb = read_image(ROOT / row["rgb_path"])
    archive = np.load(ROOT / row["depth_npz_path"])
    return rgb, archive["depth_raw"], float(archive["depth_scale_metres"])


def fit_height_map(
    depth_raw: np.ndarray,
    scale: float,
    row: dict[str, str],
    plane_mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    depth = depth_raw.astype(np.float64) * scale
    valid_plane = (depth > 0) & plane_mask
    v, u = np.nonzero(valid_plane)
    z = depth[valid_plane]
    fx, fy = float(row["fx"]), float(row["fy"])
    ppx, ppy = float(row["ppx"]), float(row["ppy"])
    x = (u - ppx) * z / fx
    y = (v - ppy) * z / fy
    points = np.column_stack([x, y])
    if len(points) > 40000:
        rng = np.random.default_rng(20260731)
        selected = rng.choice(len(points), size=40000, replace=False)
        points = points[selected]
        z = z[selected]
    estimator = RANSACRegressor(
        estimator=LinearRegression(),
        min_samples=0.5,
        residual_threshold=0.004,
        max_trials=100,
        random_state=20260731,
    )
    estimator.fit(points, z)
    a, b = estimator.estimator_.coef_.tolist()
    c = float(estimator.estimator_.intercept_)

    height, width = depth.shape
    grid_v, grid_u = np.indices((height, width))
    valid = depth > 0
    grid_x = np.zeros_like(depth)
    grid_y = np.zeros_like(depth)
    grid_x[valid] = (grid_u[valid] - ppx) * depth[valid] / fx
    grid_y[valid] = (grid_v[valid] - ppy) * depth[valid] / fy
    signed = np.full(depth.shape, np.nan, dtype=np.float32)
    denominator = np.sqrt(a * a + b * b + 1.0)
    signed[valid] = (
        a * grid_x[valid] + b * grid_y[valid] - depth[valid] + c
    ) / denominator
    return signed, float(estimator.inlier_mask_.mean())


def colour_mask(image: np.ndarray, colour: str) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if colour == "red":
        mask = cv2.inRange(hsv, (0, 100, 65), (15, 255, 255))
        mask |= cv2.inRange(hsv, (170, 100, 65), (179, 255, 255))
    elif colour == "yellow":
        mask = cv2.inRange(hsv, (18, 90, 75), (38, 255, 255))
    else:
        raise ValueError(colour)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return mask > 0


def components(mask: np.ndarray, minimum_area: int = 80) -> list[np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    output = []
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) < minimum_area:
            continue
        output.append(labels == label)
    return output


def component_centre(mask: np.ndarray) -> tuple[float, float]:
    y, x = np.nonzero(mask)
    return float(x.mean()), float(y.mean())


def select_nearest_board(
    candidates: list[np.ndarray], board_polygon: np.ndarray
) -> np.ndarray | None:
    if not candidates:
        return None
    scored = []
    for candidate in candidates:
        centre = component_centre(candidate)
        signed_distance = cv2.pointPolygonTest(
            board_polygon.astype(np.float32), centre, True
        )
        scored.append((float(signed_distance), int(candidate.sum()), candidate))
    return max(scored, key=lambda item: (item[0], item[1]))[2]


def static_above_plane_exclusion(
    manifest: dict[str, dict[str, str]],
    plane_mask: np.ndarray,
    board_mask: np.ndarray,
) -> np.ndarray:
    masks = []
    for recording_id in ("S0_01_empty_board", "S0_02_empty_board", "S0_03_empty_board"):
        _, depth, scale = load_rgbd(manifest[recording_id])
        heights, _ = fit_height_map(depth, scale, manifest[recording_id], plane_mask)
        masks.append((heights > HEIGHT_THRESHOLD_M) & board_mask)
    exclusion = np.logical_or.reduce(masks).astype(np.uint8)
    exclusion = cv2.dilate(exclusion, np.ones((11, 11), np.uint8))
    return exclusion > 0


def blue_mask(
    image: np.ndarray,
    heights: np.ndarray,
    board_mask: np.ndarray,
    static_exclusion: np.ndarray,
) -> np.ndarray | None:
    candidate = (heights > HEIGHT_THRESHOLD_M) & board_mask & ~static_exclusion
    red_yellow = colour_mask(image, "red") | colour_mask(image, "yellow")
    colour_exclusion = cv2.dilate(
        red_yellow.astype(np.uint8), np.ones((13, 13), np.uint8)
    ) > 0
    candidate &= ~colour_exclusion
    candidate = cv2.morphologyEx(
        candidate.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )
    candidate = cv2.morphologyEx(
        candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    found = components(candidate > 0, minimum_area=100)
    if not found:
        return None
    return max(found, key=lambda item: int(item.sum()))


def mask_features(
    image: np.ndarray,
    heights: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int]:
    y, x = np.nonzero(mask)
    x0, x1 = int(x.min()), int(x.max()) + 1
    y0, y1 = int(y.min()), int(y.max()) + 1
    width, height = x1 - x0, y1 - y0
    area = int(mask.sum())
    contour = max(
        cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
    )
    hull = cv2.convexHull(contour)
    rect = cv2.minAreaRect(contour)
    side_a, side_b = rect[1]
    rect_ratio = max(side_a, side_b) / max(min(side_a, side_b), 1e-6)
    valid_heights = heights[mask & np.isfinite(heights)] * 1000.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    values = gray[mask]
    median = float(np.median(values))
    return {
        "area_px": area,
        "bbox_width_px": width,
        "bbox_height_px": height,
        "bbox_aspect_major_minor": max(width, height) / max(min(width, height), 1),
        "minrect_aspect_major_minor": rect_ratio,
        "extent": area / float(width * height),
        "solidity": area / max(float(cv2.contourArea(hull)), 1.0),
        "height_valid_pixels": int(len(valid_heights)),
        "height_p50_mm": float(np.percentile(valid_heights, 50)) if len(valid_heights) else np.nan,
        "height_p90_mm": float(np.percentile(valid_heights, 90)) if len(valid_heights) else np.nan,
        "height_p95_mm": float(np.percentile(valid_heights, 95)) if len(valid_heights) else np.nan,
        "height_p99_mm": float(np.percentile(valid_heights, 99)) if len(valid_heights) else np.nan,
        "height_max_mm": float(np.max(valid_heights)) if len(valid_heights) else np.nan,
        "gray_mean": float(values.mean()),
        "gray_std": float(values.std()),
        "dark_ratio_within_mask": float((values < median - 20).mean()),
    }


def make_crop(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    y, x = np.nonzero(mask)
    x0, x1 = max(0, int(x.min()) - 15), min(image.shape[1], int(x.max()) + 16)
    y0, y1 = max(0, int(y.min()) - 15), min(image.shape[0], int(y.max()) + 16)
    crop = image[y0:y1, x0:x1].copy()
    crop_mask = mask[y0:y1, x0:x1]
    crop[~crop_mask] = 127
    return cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)


def contact_sheet(paths: list[Path], destination: Path) -> None:
    tiles = []
    for path in paths:
        image = read_image(path)
        tiles.append(cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA))
    while len(tiles) % 4:
        tiles.append(np.full((270, 480, 3), 245, dtype=np.uint8))
    sheet = np.vstack(
        [np.hstack(tiles[start : start + 4]) for start in range(0, len(tiles), 4)]
    )
    save_png(destination, sheet)


def main() -> None:
    args = parse_args()
    output = OUTPUT_ROOT / args.output_name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite feature extraction: {output}")
    masks_dir = output / "masks"
    crops_dir = output / "crops"
    overlays_dir = output / "overlays"
    for directory in (masks_dir, crops_dir, overlays_dir):
        directory.mkdir(parents=True)

    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    board_polygon = np.array(calibration["board_polygon_pixels"], dtype=np.int32)
    plane_polygon = np.array(
        calibration["plane_interior_polygon_pixels"], dtype=np.int32
    )
    manifest = {row["recording_id"]: row for row in read_csv(RGBD_MANIFEST)}
    sample_shape = np.load(ROOT / next(iter(manifest.values()))["depth_npz_path"])[
        "depth_raw"
    ].shape
    board = polygon_mask(sample_shape, board_polygon)
    plane = polygon_mask(sample_shape, plane_polygon)
    static_exclusion = static_above_plane_exclusion(manifest, plane, board)
    save_png(output / "static_above_plane_exclusion.png", static_exclusion.astype(np.uint8) * 255)

    recording_rows = {row["recording_id"]: row for row in read_csv(RECORDING_TRUTH)}
    components_by_recording: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(COMPONENT_TRUTH):
        components_by_recording[row["recording_id"]].append(row)

    feature_rows: list[dict[str, Any]] = []
    overlay_paths: list[Path] = []
    for recording_id in sorted(components_by_recording):
        split = split_for(recording_id)
        if split not in args.splits:
            continue
        rgbd_row = manifest[recording_id]
        recording = recording_rows[recording_id]
        image, depth, scale = load_rgbd(rgbd_row)
        heights, plane_inlier_ratio = fit_height_map(depth, scale, rgbd_row, plane)
        overlay = image.copy()
        for truth in components_by_recording[recording_id]:
            colour = truth["component_colour"]
            if colour in {"red", "yellow"}:
                candidate = select_nearest_board(
                    components(colour_mask(image, colour), minimum_area=100), board_polygon
                )
                policy = "known_colour_hsv_nearest_to_board"
            else:
                candidate = blue_mask(image, heights, board, static_exclusion)
                policy = "known_blue_above_plane_minus_static_and_red_yellow"

            base = {
                "recording_id": recording_id,
                "component_id": truth["component_id"],
                "split": split,
                "primary_clear_static": (
                    truth["visibility"] == "clear"
                    and recording["conditions"] == "static"
                    and truth["target_relation"] != "not_applicable"
                ),
                "component_colour": colour,
                "orientation": truth["orientation"],
                "target_relation": truth["target_relation"],
                "visibility": truth["visibility"],
                "candidate_status": "detected" if candidate is not None else "absent",
                "candidate_policy": policy,
                "mask_path": "",
                "crop_path": "",
                "plane_inlier_ratio": round(plane_inlier_ratio, 6),
            }
            if candidate is None:
                empty = {key: "" for key in FEATURE_FIELDS if key not in base}
                feature_rows.append({**empty, **base})
                continue

            mask_path = masks_dir / f"{truth['component_id']}.png"
            crop_path = crops_dir / f"{truth['component_id']}.png"
            save_png(mask_path, candidate.astype(np.uint8) * 255)
            save_png(crop_path, make_crop(image, candidate))
            contour = max(
                cv2.findContours(candidate.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                key=cv2.contourArea,
            )
            colour_bgr = {"red": (0, 0, 255), "yellow": (0, 255, 255), "blue": (255, 100, 0)}[colour]
            cv2.drawContours(overlay, [contour], -1, colour_bgr, 3)
            x, y, _, _ = cv2.boundingRect(contour)
            cv2.putText(
                overlay,
                f"{colour}:{truth['orientation']}",
                (x, max(25, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                colour_bgr,
                2,
                cv2.LINE_AA,
            )
            features = mask_features(image, heights, candidate)
            feature_rows.append(
                {
                    **base,
                    "mask_path": relative(mask_path),
                    "crop_path": relative(crop_path),
                    **{key: round(value, 6) if isinstance(value, float) else value for key, value in features.items()},
                }
            )

        cv2.polylines(overlay, [board_polygon], True, (255, 255, 0), 2)
        overlay_path = overlays_dir / f"{recording_id}.png"
        save_png(overlay_path, overlay)
        overlay_paths.append(overlay_path)

    write_csv(output / "component_features.csv", feature_rows)
    contact_sheet(overlay_paths, output / "candidate_overlay_contact_sheet.png")
    detected = sum(row["candidate_status"] == "detected" for row in feature_rows)
    primary = [row for row in feature_rows if row["primary_clear_static"]]
    summary = {
        "schema_version": "realsense_d1_component_features_v1",
        "status": "development_extraction_complete",
        "requested_splits": args.splits,
        "height_threshold_mm": HEIGHT_THRESHOLD_M * 1000.0,
        "components": len(feature_rows),
        "detected_candidates": detected,
        "candidate_coverage": detected / len(feature_rows) if feature_rows else 0.0,
        "primary_clear_static_components": len(primary),
        "primary_candidate_coverage": (
            sum(row["candidate_status"] == "detected" for row in primary) / len(primary)
            if primary
            else 0.0
        ),
        "known_inventory_condition": (
            "Candidate association is conditioned on the frozen component colour. "
            "This evaluates orientation evidence after known-inventory colour assignment."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
