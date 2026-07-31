"""Calibrate the fixed RealSense board ROI and support plane on empty-board frames."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor


ROOT = Path(__file__).parents[1]
EXTRACT = ROOT / "data/lab_2026-07-29/realsense_rgbd_middle_v1"
MANIFEST = EXTRACT / "realsense_rgbd_middle_manifest.csv"
OUTPUT = ROOT / "evaluation/realsense_d1_rgbd_pilot_v1/calibration"
SUMMARY = OUTPUT / "realsense_board_plane_calibration.json"

# Fixed 1280x720 colour-view board boundary. Extra vertices preserve the
# rounded lower corners instead of forcing one four-corner quadrilateral.
BOARD_POLYGON = np.array(
    [
        [394, 62],
        [914, 62],
        [1129, 596],
        [1129, 618],
        [1110, 636],
        [292, 638],
        [268, 630],
        [258, 612],
        [382, 91],
    ],
    dtype=np.int32,
)

# A conservative interior region used only for plane fitting. It excludes
# every visible board edge, the top clamp and the lower-left fixed fixture.
PLANE_INTERIOR_POLYGON = np.array(
    [[455, 125], [855, 125], [1015, 550], [355, 550]], dtype=np.int32
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def save_png(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError(f"Cannot encode {path}")
    encoded.tofile(str(path))


def fit_plane(row: dict[str, str]) -> dict[str, object]:
    archive = np.load(ROOT / row["depth_npz_path"])
    depth = archive["depth_raw"].astype(np.float64)
    scale = float(archive["depth_scale_metres"])
    height, width = depth.shape
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [PLANE_INTERIOR_POLYGON], 1)
    valid = (depth > 0) & (mask > 0)
    v, u = np.nonzero(valid)
    z = depth[valid] * scale
    fx, fy = float(row["fx"]), float(row["fy"])
    ppx, ppy = float(row["ppx"]), float(row["ppy"])
    x = (u - ppx) * z / fx
    y = (v - ppy) * z / fy
    points = np.column_stack([x, y])
    if len(points) > 50000:
        rng = np.random.default_rng(20260731)
        selected = rng.choice(len(points), size=50000, replace=False)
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
    signed = (a * points[:, 0] + b * points[:, 1] - z + c) / np.sqrt(
        a * a + b * b + 1.0
    )
    inliers = estimator.inlier_mask_
    residual_mm = 1000.0 * signed[inliers]
    return {
        "recording_id": row["recording_id"],
        "plane_equation": {
            "a_x": a,
            "b_y": b,
            "minus_z": -1.0,
            "c": c,
            "form": "a*x + b*y - z + c = 0",
        },
        "sampled_points": int(len(points)),
        "ransac_inlier_ratio": float(inliers.mean()),
        "inlier_signed_residual_mm": {
            "median": float(np.median(residual_mm)),
            "mad": float(np.median(np.abs(residual_mm - np.median(residual_mm)))),
            "p05": float(np.percentile(residual_mm, 5)),
            "p95": float(np.percentile(residual_mm, 95)),
        },
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for row in read_csv(MANIFEST)
        if row["recording_id"].startswith("S0_")
    ]
    if len(rows) != 3:
        raise ValueError(f"Expected three empty-board frames, found {len(rows)}")
    results = [fit_plane(row) for row in rows]

    image = read_image(ROOT / rows[0]["rgb_path"])
    overlay = image.copy()
    cv2.polylines(overlay, [BOARD_POLYGON], True, (255, 255, 0), 3)
    cv2.polylines(overlay, [PLANE_INTERIOR_POLYGON], True, (0, 255, 0), 3)
    cv2.putText(
        overlay,
        "cyan=task board candidate; green=plane-fit interior",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    save_png(OUTPUT / "realsense_board_plane_roi_overlay.png", overlay)

    coefficients = np.array(
        [
            [
                result["plane_equation"]["a_x"],
                result["plane_equation"]["b_y"],
                result["plane_equation"]["c"],
            ]
            for result in results
        ]
    )
    summary = {
        "schema_version": "realsense_board_plane_calibration_v1",
        "status": "development_candidate_requires_overlay_review",
        "image_size": [1280, 720],
        "board_polygon_pixels": BOARD_POLYGON.tolist(),
        "plane_interior_polygon_pixels": PLANE_INTERIOR_POLYGON.tolist(),
        "empty_board_results": results,
        "coefficient_range": {
            "a_x": [float(coefficients[:, 0].min()), float(coefficients[:, 0].max())],
            "b_y": [float(coefficients[:, 1].min()), float(coefficients[:, 1].max())],
            "c": [float(coefficients[:, 2].min()), float(coefficients[:, 2].max())],
        },
        "interpretation": (
            "The outer polygon supports later board-relation work. The inset polygon is "
            "only a clean support-plane sample and intentionally omits edges and fixtures."
        ),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
