from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pyzed.sl as sl

from analyze_part1_known_lego_components import find_board as find_coarse_board, write_csv
from analyze_part2_lego_states import detect_foam
from analyze_part3_random_lego_scenes import fit_depth_plane


PART2_DIR = Path("data/lab_2026-07-14/part2_lego_states/svo2")
PART3_DIR = Path("data/lab_2026-07-14/part3_random_scenes/svo2")
PART2_MANIFEST = Path("data/lab_2026-07-14/part2_lego_states/part2_transfer_manifest.csv")
PART3_MANIFEST = Path("data/lab_2026-07-14/part3_random_scenes/part3_transfer_manifest.csv")
DEFAULT_OUTPUT_DIR = Path("evaluation/lab_2026-07-14/method_b_v8_contact_footprint_real_zed")
COMPONENT_TRUTH = DEFAULT_OUTPUT_DIR / "ground_truth_component_v8.csv"
SCENE_TRUTH = DEFAULT_OUTPUT_DIR / "ground_truth_scene_v8.csv"

COLOURS = ("red", "yellow", "blue")
ORIENTATIONS = ("upright", "upside_down", "on_side", "intermediate_or_uncertain")
TARGET_RELATIONS = ("inside_full", "boundary_overlap", "outside", "spatial_uncertain", "not_applicable")

BOARD_WIDTH_MM = 420.0
BOARD_HEIGHT_MM = 350.0
UPRIGHT_FOOTPRINT_MM = {
    "red": (63.5, 31.8),
    "yellow": (31.8, 31.8),
    "blue": (34.9, 34.9),
}
# The coloured support band is seen from the fixed camera slightly toward the
# camera-side (right/lower) of the true board-plane centre. This offset is used
# only by the diagnostic physical rectangle, pending validation beyond E1.
CONTACT_PLANE_CENTER_X_OFFSET_MM = -18.0
CONTACT_PLANE_CENTER_Y_NEAR_GAIN_MM = -18.0
# Diagnostic acceptance band for the fixed-camera projected base rectangle.
# It is selected from the separated E1 45-degree development cases and must
# remain diagnostic until it is checked against the other E1 boundary groups.
PHYSICAL_MARGIN_TOLERANCE_MM = -20.0

# Optional fixed-camera safety rejection threshold selected by R24 from the
# predefined training families only. It is disabled unless the replay wrapper
# explicitly enables boundary safety mode.
BOUNDARY_REVIEW_MARGIN_MM = -52.71725

# In the fixed ZED pose, the visible lower contour of a raised LEGO brick is
# displaced slightly toward the camera relative to its support-plane contact.
# Move the retained contact band upward by this fraction of its image height.
# It is a calibrated perspective correction, not an expansion of the task area.
CONTACT_VERTICAL_SHIFT_FRACTION = 0.15

# V2's candidate areas were tuned on this detected HD720 baseplate box.  V4
# normalises the same ranges to the currently detected blue-board footprint,
# rather than tying LEGO pixel area to a particular ZED resolution or distance.
REFERENCE_BOARD_BOX_AREA = 414.0 * 334.0
BASE_AREA_EXPECTATIONS = {
    "red": (350.0, 6500.0, 1900.0),
    "yellow": (160.0, 3500.0, 850.0),
    "blue": (120.0, 2500.0, 900.0),
}

# Full task boundary recalibrated from the user's later yellow outer-boundary
# annotation on native 1920x1080 overlays for the fixed lab camera pose. The
# order is top-left, top-right, bottom-right, bottom-left, expressed as image
# fractions so the same calibration remains valid at another 16:9 HD resolution.
FULL_BOARD_1080_POINTS = (
    (822.0 / 1920.0, 337.0 / 1080.0),
    (1333.0 / 1920.0, 366.0 / 1080.0),
    (1533.0 / 1920.0, 946.0 / 1080.0),
    (713.0 / 1920.0, 903.0 / 1080.0),
)

# R27 freezes this candidate using only the four reviewed training masks from
# Batch 01. It remains opt-in until component-level replay confirms that the
# board-mask IoU gain also improves (or at least preserves) task decisions.
FULL_BOARD_R27_TRAINING_ONLY_POINTS = (
    (822.0 / 1920.0, 331.0 / 1080.0),
    (1332.0 / 1920.0, 356.0 / 1080.0),
    (1561.0 / 1920.0, 938.0 / 1080.0),
    (705.0 / 1920.0, 903.0 / 1080.0),
)
BOARD_CALIBRATIONS_1080 = {
    "v8_4": FULL_BOARD_1080_POINTS,
    "r27_training_only": FULL_BOARD_R27_TRAINING_ONLY_POINTS,
}

# User-confirmed non-target blue fixture in the fixed HD1080 camera view.  The
# exclusion is opt-in because it is a scene calibration, not a general colour
# or shape rule.  Coordinates are normalised so 16:9 resolution changes do not
# move the exclusion area.
STATIC_BLUE_FIXTURE_CENTER = (849.0 / 1920.0, 258.0 / 1080.0)
STATIC_BLUE_FIXTURE_RADIUS = (14.0 / 1920.0, 14.0 / 1080.0)

# The large front-left blue positioning fixture also creates dark-blue
# contours near the baseplate.  This calibrated centre exclusion is deliberately
# separate from the small rear fixture so V8.3 remains exactly reproducible.
STATIC_BLUE_FRONT_FIXTURE_BOUNDS = (
    450.0 / 1920.0,
    620.0 / 1080.0,
    980.0 / 1920.0,
    1020.0 / 1080.0,
)
STATIC_BLUE_REAR_FIXTURE_BOUNDS_V8_4 = (
    780.0 / 1920.0,
    180.0 / 1080.0,
    980.0 / 1920.0,
    390.0 / 1080.0,
)


@dataclass
class Candidate:
    colour: str | None
    mask: np.ndarray
    contact_footprint: np.ndarray
    physical_footprint: np.ndarray
    bbox: tuple[int, int, int, int] | None
    area_px: float
    score: float
    target_fraction: float
    physical_margin_mm: float | None
    physical_nearest_edge: str | None
    center_x: float | None
    center_y: float | None
    bbox_aspect: float | None
    bbox_h_over_w: float | None
    height_median_mm: float | None
    height_p95_mm: float | None
    cavity_count: int
    cavity_area_ratio: float
    largest_cavity_ratio: float
    central_dark_ratio: float
    edge_density: float | None
    visible: bool

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_manifests() -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in read_csv(PART2_MANIFEST):
        if row.get("record_type") != "svo2":
            continue
        run_id = Path(row["source_name"]).stem
        output[run_id] = {
            "dataset": "part2",
            "scene_id": f"{row['group_id']}-R{row['repeat']}",
            "group_id": row["group_id"],
            "repeat": row["repeat"],
            "expected_colours": ("red",) if row["group_id"] != "G5" else COLOURS,
        }
    for row in read_csv(PART3_MANIFEST):
        if row.get("record_type") != "svo2":
            continue
        run_id = Path(row["source_name"]).stem
        output[run_id] = {
            "dataset": "part3",
            "scene_id": row["scene_id"],
            "group_id": row["scene_id"],
            "repeat": "1",
            "expected_colours": COLOURS,
        }
    return output


def discover_runs() -> list[Path]:
    return sorted(PART2_DIR.glob("*.svo2")) + sorted(PART3_DIR.glob("*.svo2"))


def calibrated_full_board_1080(
    image_bgr: np.ndarray,
    board_points: tuple[tuple[float, float], ...] = FULL_BOARD_1080_POINTS,
    board_boundary_polygon_normalized: Iterable[Iterable[float]] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Return the labelled task boundary for a calibrated fixed 16:9 setup.

    ``board_points`` remains the four-corner reference used by the planar
    homography.  An optional boundary polygon carries the observed rounded
    baseplate outline used for inside/overlap/outside classification.
    """
    height, width = image_bgr.shape[:2]
    if width < 1600 or abs((width / height) - (16.0 / 9.0)) > 0.03:
        return np.zeros((height, width), dtype=np.uint8), None
    homography_points = np.array(
        [(round(x * width), round(y * height)) for x, y in board_points],
        dtype=np.int32,
    )
    points = homography_points
    if board_boundary_polygon_normalized is not None:
        boundary = np.asarray(
            [
                (round(float(point[0]) * width), round(float(point[1]) * height))
                for point in board_boundary_polygon_normalized
            ],
            dtype=np.int32,
        )
        if boundary.ndim != 2 or boundary.shape[0] < 4 or boundary.shape[1] != 2:
            return np.zeros((height, width), dtype=np.uint8), None
        points = boundary
    board = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(board, [points], 255)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([98, 80, 55]), np.array([128, 255, 255]))
    # Foam, red LEGO, and local glare legitimately reduce blue coverage.  This
    # check rejects an unrelated camera view without shrinking the boundary.
    coverage = np.count_nonzero((board > 0) & (blue > 0)) / max(1, np.count_nonzero(board))
    if coverage < 0.25:
        return np.zeros_like(board), None
    return board, cv2.boundingRect(points)


def find_precise_board(
    image_bgr: np.ndarray,
    board_points: tuple[tuple[float, float], ...] = FULL_BOARD_1080_POINTS,
    board_boundary_polygon_normalized: Iterable[Iterable[float]] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Recover the full blue baseplate footprint inside the calibrated camera ROI.

    The older fixed polygon was deliberately generous and therefore included
    nearby table space. Here it is used only as a search gate. The final target
    is the convex hull of the visible blue baseplate border, so the black foam
    remains a lighting aid inside the target rather than becoming the target.
    """
    calibrated, calibrated_box = calibrated_full_board_1080(
        image_bgr, board_points, board_boundary_polygon_normalized
    )
    if calibrated_box is not None:
        return calibrated, calibrated_box

    coarse, coarse_box = find_coarse_board(image_bgr)
    if coarse_box is None:
        return coarse, None

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([98, 80, 55]), np.array([128, 255, 255]))
    blue = cv2.bitwise_and(blue, coarse)
    # The fixed blue spherical fixture overlaps the generous coarse polygon.
    # The real baseplate starts to the right of 40% of the image width.
    blue[:, : int(0.40 * image_bgr.shape[1])] = 0
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return coarse, coarse_box

    coarse_area = float(np.count_nonzero(coarse))
    viable = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= 0.30 * coarse_area
    ]
    if not viable:
        return coarse, coarse_box

    hull = cv2.convexHull(max(viable, key=cv2.contourArea))
    precise = np.zeros_like(coarse)
    cv2.fillConvexPoly(precise, hull, 255)
    precise_area = float(np.count_nonzero(precise))
    if not 0.45 * coarse_area <= precise_area <= 1.05 * coarse_area:
        return coarse, coarse_box
    return precise, cv2.boundingRect(hull)


def colour_mask(image_bgr: np.ndarray, colour: str, search: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    if colour == "red":
        raw = (
            ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 55)
        )
    elif colour == "yellow":
        raw = (
            (hsv[:, :, 0] >= 16)
            & (hsv[:, :, 0] <= 42)
            & (hsv[:, :, 1] >= 75)
            & (hsv[:, :, 2] >= 65)
        )
    else:
        raw = (
            (hsv[:, :, 0] >= 94)
            & (hsv[:, :, 0] <= 132)
            & (hsv[:, :, 1] >= 75)
            & (hsv[:, :, 2] >= 40)
        )
    mask = (raw & (search > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask


def expanded_search(board: np.ndarray) -> np.ndarray:
    search = cv2.dilate(board, np.ones((181, 181), np.uint8))
    search[: int(0.20 * search.shape[0]), :] = 0
    return search


def expanded_blue_search(board: np.ndarray) -> np.ndarray:
    """Fixed-camera search band covering the recorded clear-outside placements."""
    search = cv2.dilate(board, np.ones((361, 361), np.uint8))
    search[: int(0.15 * search.shape[0]), :] = 0
    return search


def find_foam_robust(
    image_bgr: np.ndarray,
    board: np.ndarray,
    board_box: tuple[int, int, int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    foam, foam_box, _ = detect_foam(image_bgr, board, board_box)
    board_area = float(np.count_nonzero(board))
    if foam_box is not None and np.count_nonzero(foam) >= 0.08 * board_area:
        return foam, foam_box

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    dark_low_saturation = (
        (hsv[:, :, 2] <= 145)
        & (hsv[:, :, 1] <= 135)
        & (board > 0)
    ).astype(np.uint8) * 255
    dark_low_saturation = cv2.morphologyEx(
        dark_low_saturation,
        cv2.MORPH_CLOSE,
        np.ones((17, 17), np.uint8),
    )
    dark_low_saturation = cv2.morphologyEx(
        dark_low_saturation,
        cv2.MORPH_OPEN,
        np.ones((7, 7), np.uint8),
    )
    contours, _ = cv2.findContours(
        dark_low_saturation,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    viable = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= 0.08 * board_area
    ]
    if not viable:
        return foam, foam_box
    contour = max(viable, key=cv2.contourArea)
    fallback = np.zeros_like(board)
    cv2.drawContours(fallback, [contour], -1, 255, -1)
    return fallback, cv2.boundingRect(contour)


def plane_and_height(
    image_bgr: np.ndarray,
    depth_m: np.ndarray,
    board: np.ndarray,
    board_box: tuple[int, int, int, int],
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, float | None, float]:
    foam, foam_box = find_foam_robust(image_bgr, board, board_box)
    plane_samples = cv2.erode(board, np.ones((13, 13), np.uint8))
    if foam_box is not None:
        plane_samples[foam > 0] = 0
    predicted_board, rmse_mm, valid_ratio = fit_depth_plane(depth_m, plane_samples)
    if predicted_board is None:
        return None, np.zeros_like(board), foam, rmse_mm, valid_ratio
    height_m = predicted_board - depth_m
    height_mask = (
        np.isfinite(height_m)
        & (height_m >= 0.008)
        & (height_m <= 0.260)
        & (expanded_search(board) > 0)
    ).astype(np.uint8) * 255
    height_mask = cv2.morphologyEx(height_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    height_mask = cv2.morphologyEx(height_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return predicted_board, height_mask, foam, rmse_mm, valid_ratio


def component_height(
    component: np.ndarray,
    depth_m: np.ndarray,
    predicted_board: np.ndarray | None,
) -> tuple[float | None, float | None]:
    if predicted_board is None:
        return None, None
    valid = (
        (component > 0)
        & np.isfinite(depth_m)
        & (depth_m > 0.2)
        & (depth_m < 5.0)
    )
    if np.count_nonzero(valid) < 35:
        return None, None
    heights = (predicted_board[valid] - depth_m[valid]) * 1000.0
    heights = heights[np.isfinite(heights) & (heights > -35.0) & (heights < 300.0)]
    if heights.size < 20:
        return None, None
    return float(np.median(heights)), float(np.percentile(heights, 95))


def target_fraction(mask: np.ndarray, target: np.ndarray) -> float:
    footprint = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    area = np.count_nonzero(footprint)
    if area == 0:
        return 0.0
    return float(np.count_nonzero((footprint > 0) & (target > 0)) / area)


def board_homography(
    shape: tuple[int, int],
    board_points: tuple[tuple[float, float], ...] = FULL_BOARD_1080_POINTS,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Map the fixed HD1080 task quadrilateral to millimetres on the board."""
    height, width = shape
    if width < 1600 or abs((width / height) - (16.0 / 9.0)) > 0.03:
        return None
    source = np.float32([(x * width, y * height) for x, y in board_points])
    destination = np.float32(
        [(0.0, 0.0), (BOARD_WIDTH_MM, 0.0), (BOARD_WIDTH_MM, BOARD_HEIGHT_MM), (0.0, BOARD_HEIGHT_MM)]
    )
    forward = cv2.getPerspectiveTransform(source, destination)
    return forward, cv2.getPerspectiveTransform(destination, source)


def physical_footprint_from_contact(
    mask: np.ndarray,
    contact: np.ndarray,
    colour: str,
    board_points: tuple[tuple[float, float], ...] = FULL_BOARD_1080_POINTS,
) -> tuple[np.ndarray, float | None, str | None]:
    """Project a known upright base rectangle through the calibrated board plane.

    This is diagnostic evidence only until validated on all edge configurations.
    The contact-band centroid supplies the support-plane location and the visible
    component contour supplies its in-plane yaw.
    """
    homography = board_homography(mask.shape, board_points)
    if homography is None or not np.any(contact):
        return np.zeros_like(mask), None, None
    forward, inverse = homography
    contact_y, contact_x = np.nonzero(contact)
    center_image = np.float32([[[float(np.mean(contact_x)), float(np.mean(contact_y))]]])
    center = cv2.perspectiveTransform(center_image, forward)[0, 0]
    vertical_position = float(np.clip(center[1] / BOARD_HEIGHT_MM, 0.0, 1.0))
    center = center + np.array(
        [
            CONTACT_PLANE_CENTER_X_OFFSET_MM,
            CONTACT_PLANE_CENTER_Y_NEAR_GAIN_MM * vertical_position,
        ],
        dtype=np.float32,
    )
    contour_y, contour_x = np.nonzero(mask)
    if contour_x.size < 20:
        return np.zeros_like(mask), None, None
    points_image = np.column_stack((contour_x, contour_y)).astype(np.float32).reshape(-1, 1, 2)
    points_plane = cv2.perspectiveTransform(points_image, forward).reshape(-1, 2)
    _, (rect_width, rect_height), angle = cv2.minAreaRect(points_plane.astype(np.float32))
    if rect_height > rect_width:
        angle += 90.0
    theta = np.deg2rad(angle)
    long_axis = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
    short_axis = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float32)
    length_mm, width_mm = UPRIGHT_FOOTPRINT_MM[colour]
    corners = np.array(
        [
            center - long_axis * length_mm / 2 - short_axis * width_mm / 2,
            center + long_axis * length_mm / 2 - short_axis * width_mm / 2,
            center + long_axis * length_mm / 2 + short_axis * width_mm / 2,
            center - long_axis * length_mm / 2 + short_axis * width_mm / 2,
        ],
        dtype=np.float32,
    )
    edge_margins = {
        "left": float(np.min(corners[:, 0])),
        "right": float(BOARD_WIDTH_MM - np.max(corners[:, 0])),
        "upper": float(np.min(corners[:, 1])),
        "lower": float(BOARD_HEIGHT_MM - np.max(corners[:, 1])),
    }
    nearest_edge = min(edge_margins, key=edge_margins.get)
    margin = edge_margins[nearest_edge]
    corners_image = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), inverse).reshape(-1, 2)
    footprint = np.zeros_like(mask)
    cv2.fillConvexPoly(footprint, np.round(corners_image).astype(np.int32), 255)
    return footprint, margin, nearest_edge


def contact_footprint_mask(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    colour: str,
) -> np.ndarray:
    """Approximate the support-plane footprint from a raised LEGO silhouette.

    A tilted camera projects the upper face of an upright brick toward the far
    side of the baseplate.  Testing the complete coloured silhouette against
    the board therefore produces false boundary overlaps.  The lower 42% of
    the component contour is the visible band nearest the support plane. A
    shallow closing joins small colour gaps but intentionally does not dilate
    the band: near-edge full-footprint cases must not be expanded past the
    annotated blue-board boundary.
    """
    x, y, width, height = bbox
    contact = np.zeros_like(mask)
    start_y = min(mask.shape[0], y + max(1, int(round(0.58 * height))))
    contact[start_y : min(mask.shape[0], y + height), :] = mask[
        start_y : min(mask.shape[0], y + height), :
    ]
    contact = cv2.morphologyEx(contact, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    # The red/yellow brick top face has a consistent raised-face projection in
    # this view. The blue cylinder uses its unshifted lower support band; a
    # downward test did not improve the complete E3 protocol.
    shift_fraction = 0.0 if colour == "blue" else CONTACT_VERTICAL_SHIFT_FRACTION
    shift_px = int(round(shift_fraction * height))
    if shift_px == 0:
        return contact
    corrected = np.zeros_like(contact)
    if shift_px > 0:
        corrected[:-shift_px, :] = contact[shift_px:, :]
    else:
        downward = -shift_px
        corrected[downward:, :] = contact[:-downward, :]
    return corrected


def face_evidence(
    image_bgr: np.ndarray,
    component: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[int, float, float, float, float | None]:
    x, y, w, h = bbox
    pad_x = max(3, int(0.08 * w))
    pad_y = max(3, int(0.08 * h))
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2 = min(image_bgr.shape[1], x + w + pad_x)
    y2 = min(image_bgr.shape[0], y + h + pad_y)
    roi = image_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 0, 0.0, 0.0, 0.0, None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    component_roi = cv2.dilate(component[y1:y2, x1:x2], np.ones((11, 11), np.uint8))
    valid = component_roi > 0
    if np.count_nonzero(valid) < 30:
        return 0, 0.0, 0.0, 0.0, None
    value_values = hsv[:, :, 2][valid]
    dark_threshold = min(115.0, max(38.0, float(np.percentile(value_values, 22)) + 9.0))
    raw_dark = hsv[:, :, 2] <= dark_threshold
    dark = (raw_dark & valid).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = float(np.count_nonzero(valid))
    cavity_areas = [
        cv2.contourArea(contour)
        for contour in contours
        if 0.008 * roi_area <= cv2.contourArea(contour) <= 0.24 * roi_area
    ]
    cavity_ratio = float(sum(cavity_areas) / max(1.0, roi_area))
    largest_cavity_ratio = float(max(cavity_areas, default=0.0) / max(1.0, roi_area))
    component_x1 = x - x1
    component_y1 = y - y1
    center_region = np.zeros_like(valid)
    center_region[
        component_y1 + int(0.28 * h): component_y1 + int(0.72 * h) + 1,
        component_x1 + int(0.28 * w): component_x1 + int(0.72 * w) + 1,
    ] = True
    central_dark_ratio = float(
        np.count_nonzero(raw_dark & center_region)
        / max(1, np.count_nonzero(center_region))
    )
    edges = cv2.Canny(gray, 45, 125)
    edge_density = float(np.count_nonzero((edges > 0) & valid) / max(1, np.count_nonzero(valid)))
    return (
        len(cavity_areas),
        cavity_ratio,
        largest_cavity_ratio,
        central_dark_ratio,
        edge_density,
    )


def empty_candidate(shape: tuple[int, int]) -> Candidate:
    return Candidate(
        colour=None,
        mask=np.zeros(shape, dtype=np.uint8),
        contact_footprint=np.zeros(shape, dtype=np.uint8),
        physical_footprint=np.zeros(shape, dtype=np.uint8),
        bbox=None,
        area_px=0.0,
        score=0.0,
        target_fraction=0.0,
        physical_margin_mm=None,
        physical_nearest_edge=None,
        center_x=None,
        center_y=None,
        bbox_aspect=None,
        bbox_h_over_w=None,
        height_median_mm=None,
        height_p95_mm=None,
        cavity_count=0,
        cavity_area_ratio=0.0,
        largest_cavity_ratio=0.0,
        central_dark_ratio=0.0,
        edge_density=None,
        visible=False,
    )


def scaled_area_expectation(
    colour: str,
    board_box: tuple[int, int, int, int],
) -> tuple[float, float, float]:
    """Scale V2 contour-area expectations by detected blue-board area."""
    _, _, board_width, board_height = board_box
    scale = (board_width * board_height) / REFERENCE_BOARD_BOX_AREA
    minimum, maximum, ideal = BASE_AREA_EXPECTATIONS[colour]
    return minimum * scale, maximum * scale, ideal * scale


def overlaps_calibrated_fixture(
    contour: np.ndarray,
    image_shape: tuple[int, int],
    fixture_polygons_normalized: Iterable[Iterable[Iterable[float]]],
    minimum_overlap_fraction: float = 0.20,
) -> bool:
    """Return True when a candidate is inside a scene-calibrated fixture area."""
    height, width = image_shape
    candidate_area = max(1.0, float(cv2.contourArea(contour)))
    moments = cv2.moments(contour)
    if moments["m00"]:
        center = (
            float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]),
        )
    else:
        x, y, candidate_width, candidate_height = cv2.boundingRect(contour)
        center = (x + candidate_width / 2.0, y + candidate_height / 2.0)

    candidate_mask: np.ndarray | None = None
    for normalised in fixture_polygons_normalized:
        polygon = np.asarray(
            [
                (round(float(point[0]) * width), round(float(point[1]) * height))
                for point in normalised
            ],
            dtype=np.int32,
        )
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
            continue
        if cv2.pointPolygonTest(polygon.astype(np.float32), center, False) >= 0:
            return True
        if candidate_mask is None:
            candidate_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(candidate_mask, [contour], -1, 255, -1)
        fixture_mask = np.zeros_like(candidate_mask)
        cv2.fillPoly(fixture_mask, [polygon], 255)
        overlap = float(
            np.count_nonzero(cv2.bitwise_and(candidate_mask, fixture_mask))
        )
        if overlap / candidate_area >= minimum_overlap_fraction:
            return True
    return False


def select_candidate(
    image_bgr: np.ndarray,
    depth_m: np.ndarray,
    predicted_board: np.ndarray | None,
    colour: str,
    raw_colour: np.ndarray,
    height_mask: np.ndarray,
    foam: np.ndarray,
    target: np.ndarray,
    board_box: tuple[int, int, int, int],
    exclude_static_blue_fixture: bool = False,
    exclude_static_blue_front_fixture: bool = False,
    enable_dark_blue_fallback: bool = False,
    dark_blue_inside_only: bool = False,
    enable_blue_outside_colour_fallback: bool = False,
    board_points: tuple[tuple[float, float], ...] = FULL_BOARD_1080_POINTS,
    blue_fixture_polygons_normalized: Iterable[
        Iterable[Iterable[float]]
    ]
    | None = None,
) -> Candidate:
    x_board, y_board, w_board, h_board = board_box
    board_center = np.array([x_board + w_board / 2.0, y_board + h_board / 2.0])
    board_diag = float(np.hypot(w_board, h_board))
    candidate_masks = [raw_colour]
    if colour == "blue":
        # The blue baseplate studs are already roughly 11-14 mm above the
        # fitted plane. Use a 30 mm depth residual for a cylinder on exposed
        # blue board, so those studs do not merge into a board-sized candidate.
        foam_gate = cv2.erode(foam, np.ones((11, 11), np.uint8))
        on_foam = cv2.bitwise_and(raw_colour, foam_gate)
        elevated_on_target = cv2.bitwise_and(raw_colour, target)
        if predicted_board is None:
            tall_height = np.zeros_like(target)
        else:
            residual_m = predicted_board - depth_m
            tall_height = (
                np.isfinite(residual_m)
                & (residual_m >= 0.030)
                & (residual_m <= 0.260)
            ).astype(np.uint8) * 255
        elevated_on_target = cv2.bitwise_and(
            elevated_on_target,
            cv2.dilate(tall_height, np.ones((5, 5), np.uint8)),
        )
        outside_gate = expanded_search(target)
        outside_gate[target > 0] = 0
        near_target_outside = cv2.bitwise_and(raw_colour, outside_gate)
        elevated_outside = cv2.bitwise_and(
            near_target_outside,
            cv2.dilate(height_mask, np.ones((5, 5), np.uint8)),
        )
        on_foam = cv2.morphologyEx(on_foam, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        elevated_on_target = cv2.morphologyEx(
            elevated_on_target,
            cv2.MORPH_CLOSE,
            np.ones((7, 7), np.uint8),
        )
        elevated_outside = cv2.morphologyEx(
            elevated_outside,
            cv2.MORPH_CLOSE,
            np.ones((7, 7), np.uint8),
        )
        candidate_masks = [elevated_on_target, on_foam, elevated_outside]
        if enable_blue_outside_colour_fallback:
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            # Outside the board, the real cylinder remains highly saturated
            # while the blue-lit conveyor creates a lower-saturation connected
            # region.  This fixed-camera fallback is evaluated separately from
            # the depth-gated V8.3 search.
            saturated_outside = (
                (raw_colour > 0)
                & (hsv[:, :, 1] >= 210)
            ).astype(np.uint8) * 255
            saturated_outside[target > 0] = 0
            outside_colour = cv2.morphologyEx(
                saturated_outside,
                cv2.MORPH_OPEN,
                np.ones((3, 3), np.uint8),
            )
            outside_colour = cv2.morphologyEx(
                outside_colour,
                cv2.MORPH_CLOSE,
                np.ones((7, 7), np.uint8),
            )
            candidate_masks.append(outside_colour)
        if enable_dark_blue_fallback:
            # ZED depth can be invalid or nearly coplanar on a low-texture blue
            # cylinder.  A conservative dark-blue mask complements the 30 mm
            # height gate; it is capped at V=185 so stud shadows do not merge
            # into a board-sized component.
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            board_blue_values = hsv[:, :, 2][(target > 0) & (raw_colour > 0)]
            if board_blue_values.size:
                dark_threshold = min(185.0, float(np.median(board_blue_values) - 25.0))
                dark_blue = (
                    (raw_colour > 0)
                    & (hsv[:, :, 2] <= dark_threshold)
                ).astype(np.uint8) * 255
                if dark_blue_inside_only:
                    dark_blue[target == 0] = 0
                dark_blue = cv2.morphologyEx(
                    dark_blue,
                    cv2.MORPH_OPEN,
                    np.ones((3, 3), np.uint8),
                )
                dark_blue = cv2.morphologyEx(
                    dark_blue,
                    cv2.MORPH_CLOSE,
                    np.ones((7, 7), np.uint8),
                )
                candidate_masks.append(dark_blue)

    contours: list[np.ndarray] = []
    for candidate_mask in candidate_masks:
        found, _ = cv2.findContours(
            candidate_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        contours.extend(found)
    ranked: list[tuple[float, Candidate]] = []
    expected_area = scaled_area_expectation(colour, board_box)
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not expected_area[0] <= area <= expected_area[1]:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 7 or h < 7 or w > 0.24 * image_bgr.shape[1] or h > 0.40 * image_bgr.shape[0]:
            continue
        center = np.array([x + w / 2.0, y + h / 2.0])
        in_front_fixture_region = False
        if colour == "blue" and exclude_static_blue_fixture:
            image_height, image_width = image_bgr.shape[:2]
            center_fraction = (center[0] / image_width, center[1] / image_height)
            if blue_fixture_polygons_normalized is not None:
                if overlaps_calibrated_fixture(
                    contour,
                    image_bgr.shape[:2],
                    blue_fixture_polygons_normalized,
                ):
                    continue
            else:
                if (
                    abs(center_fraction[0] - STATIC_BLUE_FIXTURE_CENTER[0])
                    <= STATIC_BLUE_FIXTURE_RADIUS[0]
                    and abs(center_fraction[1] - STATIC_BLUE_FIXTURE_CENTER[1])
                    <= STATIC_BLUE_FIXTURE_RADIUS[1]
                ):
                    continue
                if exclude_static_blue_front_fixture:
                    left, top, right, bottom = STATIC_BLUE_FRONT_FIXTURE_BOUNDS
                    in_front_fixture_region = (
                        left <= center_fraction[0] <= right
                        and top <= center_fraction[1] <= bottom
                    )
                    left, top, right, bottom = STATIC_BLUE_REAR_FIXTURE_BOUNDS_V8_4
                    if left <= center_fraction[0] <= right and top <= center_fraction[1] <= bottom:
                        continue
        fill = area / max(1.0, w * h)
        if fill < 0.18:
            continue
        mask = np.zeros_like(target)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        contact_footprint = contact_footprint_mask(mask, (x, y, w, h), colour)
        physical_footprint, physical_margin_mm, physical_nearest_edge = physical_footprint_from_contact(
            mask,
            contact_footprint,
            colour,
            board_points,
        )
        relation_fraction = target_fraction(contact_footprint, target)
        if (
            colour == "blue"
            and exclude_static_blue_front_fixture
            and max(w, h) / max(1.0, min(w, h)) > 4.0
            and relation_fraction < 0.50
        ):
            continue
        if in_front_fixture_region and relation_fraction < 0.05:
            continue
        height_median, height_p95 = component_height(mask, depth_m, predicted_board)
        distance = float(np.linalg.norm(center - board_center) / max(1.0, board_diag))
        area_score = np.exp(-abs(np.log(max(area, 1.0) / expected_area[2])))
        elevation_score = min(1.0, max(0.0, float(height_p95 or 0.0) / 35.0))
        location_score = max(0.0, 1.0 - distance / 0.95)
        relation_score = 0.25 + 0.75 * relation_fraction
        score = 2.0 * area_score + 1.4 * location_score + 0.8 * relation_score
        if colour == "blue":
            # The fixed blue support behind the board has a shallow residual
            # (about 22 mm in E3), while the upright blue cylinder is normally
            # 50--70 mm. Prefer the true elevated cylinder even when it lies
            # outside the board and therefore has a lower location score.
            score += 3.6 * elevation_score
            if height_p95 is None or height_p95 < 30.0:
                score -= 5.0
            if area > 2100:
                score -= 1.2
        else:
            score += 0.5 * elevation_score
        (
            cavity_count,
            cavity_ratio,
            largest_cavity_ratio,
            central_dark_ratio,
            edge_density,
        ) = face_evidence(
            image_bgr,
            mask,
            (x, y, w, h),
        )
        ranked.append((
            score,
            Candidate(
                colour=colour,
                mask=mask,
                contact_footprint=contact_footprint,
                physical_footprint=physical_footprint,
                bbox=(x, y, w, h),
                area_px=area,
                score=score,
                target_fraction=relation_fraction,
                physical_margin_mm=physical_margin_mm,
                physical_nearest_edge=physical_nearest_edge,
                center_x=float(center[0]),
                center_y=float(center[1]),
                bbox_aspect=max(w, h) / max(1.0, min(w, h)),
                bbox_h_over_w=h / max(1.0, w),
                height_median_mm=height_median,
                height_p95_mm=height_p95,
                cavity_count=cavity_count,
                cavity_area_ratio=cavity_ratio,
                largest_cavity_ratio=largest_cavity_ratio,
                central_dark_ratio=central_dark_ratio,
                edge_density=edge_density,
                visible=True,
            ),
        ))
    if not ranked:
        return empty_candidate(target.shape)
    return max(ranked, key=lambda item: item[0])[1]


def relation_label(candidate: Candidate, enable_physical_margin_override: bool = False) -> str:
    if not candidate.visible:
        return "not_applicable"
    if candidate.target_fraction >= 0.92:
        return "inside_full"
    if candidate.target_fraction >= 0.20:
        # Validated only for red LEGO in the fixed HD1080 lab pose. The
        # physical rectangle is a corrective second opinion for perspective-
        # induced false overlaps at the upper/right board boundaries; it must
        # never relax a lower-edge overlap.
        if (
            enable_physical_margin_override
            and candidate.colour == "red"
            and candidate.physical_margin_mm is not None
            and candidate.physical_margin_mm >= PHYSICAL_MARGIN_TOLERANCE_MM
            and candidate.physical_nearest_edge in {"upper", "right"}
        ):
            return "inside_full"
        return "boundary_overlap"
    return "outside"


def orientation_evidence(
    candidate: Candidate,
    colour: str,
    relation: str,
    orientation_policy: str = "v8_1",
    blue_candidate_policy: str = "v8_2_unconstrained",
) -> tuple[str, float, str]:
    if not candidate.visible:
        return "intermediate_or_uncertain", 0.20, "component was not reliably detected"
    aspect = float(candidate.bbox_aspect or 1.0)
    h_over_w = float(candidate.bbox_h_over_w or 1.0)
    height_p95 = float(candidate.height_p95_mm or 0.0)
    cavities = candidate.cavity_count
    cavity_ratio = candidate.cavity_area_ratio

    if "severe_occlusion" in relation:
        return (
            "intermediate_or_uncertain",
            0.46,
            "the orientation-defining face is hidden by a stacked component",
        )

    if colour == "red":
        if relation == "stacked_top" and h_over_w < 0.90:
            return "upright", 0.72, "top component has a horizontal top-face profile"
        # A side-standing block can expose several dark features that resemble
        # underside holes. Its tall silhouette and height above the support
        # plane are stronger physical evidence, so evaluate those first.
        red_vertical_side_profile = h_over_w >= 1.35
        if orientation_policy == "v8_2_red_height_gate":
            red_vertical_side_profile = red_vertical_side_profile and height_p95 >= 60.0
        if red_vertical_side_profile or (
            height_p95 >= 145.0
            and not relation.startswith("stacked")
        ):
            return "on_side", 0.90, "vertical rectangular side profile and increased depth height"
        if cavities >= 2 and cavity_ratio >= 0.12 and height_p95 >= 70.0:
            return "upside_down", 0.86, "multiple large underside cavities face the camera"
        confidence = 0.76 if (candidate.edge_density or 0.0) >= 0.04 else 0.64
        return "upright", confidence, "low profile with no large underside cavities"

    if colour == "yellow":
        if relation == "stacked_top" and h_over_w < 0.90:
            return "upright", 0.68, "top component has a horizontal top-face profile"
        if aspect >= 1.28 and height_p95 >= 72.0:
            return "on_side", 0.84, "elongated high profile supports a side pose"
        return "upright", 0.66, "compact profile; yellow cavity contrast is not reliable enough to claim upside down"

    if (
        blue_candidate_policy in {
            "v8_3_inside_dark_fixture_exclusion",
            "v8_4_dual_fixture_near_board_dark",
        }
        and candidate.target_fraction >= 0.92
        and height_p95 < 25.0
        and aspect <= 1.70
    ):
        return (
            "upright",
            0.64,
            "inside-board dark-blue fallback has a compact top-face profile",
        )
    if blue_candidate_policy == "v8_4_dual_fixture_near_board_dark" and aspect > 4.0:
        return (
            "intermediate_or_uncertain",
            0.34,
            "blue contour is merged with a long board/background structure",
        )
    if aspect >= 1.42:
        return "on_side", 0.86, "cylinder becomes elongated when lying on its side"
    if (
        cavities >= 3
        and aspect <= 1.30
        and height_p95 <= 115.0
        and candidate.largest_cavity_ratio >= 0.075
    ):
        return "upside_down", 0.76, "compact low profile with strong underside-cavity evidence"
    if cavities >= 3:
        return "upright", 0.80, "four separated top features support an upright cylinder"
    if cavities == 1 and candidate.largest_cavity_ratio >= 0.12:
        return "upside_down", 0.72, "one dominant central underside cavity faces upward"
    if cavities >= 2 or (candidate.edge_density or 0.0) >= 0.055:
        return "upright", 0.78, "multiple small top features support an upright cylinder"
    return "upright", 0.60, "compact vertical cylinder profile with weak top-face evidence"


def bbox_overlap(first: Candidate, second: Candidate) -> float:
    if first.bbox is None or second.bbox is None:
        return 0.0
    ax, ay, aw, ah = first.bbox
    bx, by, bw, bh = second.bbox
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    return intersection / max(1.0, min(aw * ah, bw * bh))


def relation_evidence(candidates: dict[str, Candidate]) -> dict[str, str]:
    visible = [colour for colour in COLOURS if candidates[colour].visible]
    output = {colour: ("absent" if colour not in visible else "separate_clear") for colour in COLOURS}
    close_pairs: list[tuple[str, str, float, float]] = []
    for index, first in enumerate(visible):
        for second in visible[index + 1:]:
            a, b = candidates[first], candidates[second]
            distance = float(np.hypot(
                float(a.center_x) - float(b.center_x),
                float(a.center_y) - float(b.center_y),
            ))
            overlap = bbox_overlap(a, b)
            if distance <= 72.0 or overlap >= 0.15:
                close_pairs.append((first, second, distance, overlap))
    strong_stack_pairs = [
        pair for pair in close_pairs
        if pair[3] >= 0.28 or pair[2] <= 42.0
    ]
    if len(strong_stack_pairs) >= 2:
        ordered = sorted(
            visible,
            key=lambda colour: float(candidates[colour].height_p95_mm or 0.0),
            reverse=True,
        )
        if ordered:
            output[ordered[0]] = "stacked_top"
        if len(ordered) >= 2:
            output[ordered[1]] = "stacked_middle_severe_occlusion"
        if len(ordered) >= 3:
            output[ordered[2]] = "stacked_bottom_severe_occlusion"
    elif close_pairs:
        for first, second, _, _ in close_pairs:
            output[first] = "connected_partial_occlusion"
            output[second] = "connected_partial_occlusion"
    return output


def aggregate_values(values: Iterable[Any], default: Any) -> tuple[Any, float]:
    clean = [value for value in values if value is not None]
    if not clean:
        return default, 0.0
    value, count = Counter(clean).most_common(1)[0]
    return value, count / len(clean)


def aggregate_component(
    frame_rows: list[dict[str, Any]],
    colour: str,
    boundary_review_margin_mm: float | None = None,
) -> dict[str, Any]:
    visible_rows = [row for row in frame_rows if row[f"{colour}_visible"]]
    visibility_ratio = len(visible_rows) / max(1, len(frame_rows))
    if visibility_ratio < 0.35:
        return {
            "component_colour": colour,
            "pred_present": "no",
            "pred_orientation": "not_applicable",
            "orientation_confidence": round(1.0 - visibility_ratio, 4),
            "pred_target_relation": "not_applicable",
            "target_confidence": round(1.0 - visibility_ratio, 4),
            "pred_relation_or_visibility": "absent",
            "pred_component_action": "inspect_again",
            "pred_decision_status": "occluded_or_uncertain",
            "boundary_review_required": False,
            "boundary_review_reason": "component was not consistently detected",
            "boundary_risk_fraction": None,
            "boundary_temporal_stability": None,
            "median_physical_margin_mm": None,
            "modal_physical_nearest_edge": None,
            "visibility_ratio": round(visibility_ratio, 4),
            "evidence_note": "component was not consistently detected",
        }
    orientation, orientation_stability = aggregate_values(
        [row[f"{colour}_orientation"] for row in visible_rows],
        "intermediate_or_uncertain",
    )
    target, target_stability = aggregate_values(
        [row[f"{colour}_target_relation"] for row in visible_rows],
        "spatial_uncertain",
    )
    relation, relation_stability = aggregate_values(
        [row[f"{colour}_relation_or_visibility"] for row in visible_rows],
        "separate_clear",
    )
    orientation_confidence = float(np.median([
        float(row[f"{colour}_orientation_confidence"])
        for row in visible_rows
        if row[f"{colour}_orientation"] == orientation
    ]))
    median_area = float(np.median([
        float(row[f"{colour}_area_px"])
        for row in visible_rows
    ]))
    median_h_over_w = float(np.median([
        float(row[f"{colour}_bbox_h_over_w"])
        for row in visible_rows
        if row[f"{colour}_bbox_h_over_w"] is not None
    ]))
    if "severe_occlusion" in str(relation):
        orientation = "intermediate_or_uncertain"
        orientation_confidence = min(orientation_confidence, 0.48)
    elif relation == "stacked_top" and colour in {"red", "yellow"} and median_h_over_w < 0.90:
        orientation = "upright"
        orientation_confidence = min(max(orientation_confidence, 0.68), 0.78)
    margin_rows = [
        row
        for row in visible_rows
        if row.get(f"{colour}_physical_margin_mm") is not None
    ]
    margins = [float(row[f"{colour}_physical_margin_mm"]) for row in margin_rows]
    median_physical_margin_mm = float(np.median(margins)) if margins else None
    modal_physical_nearest_edge = aggregate_values(
        [row.get(f"{colour}_physical_nearest_edge") for row in margin_rows],
        None,
    )[0]
    risk_states = []
    if boundary_review_margin_mm is not None:
        risk_states = [
            row[f"{colour}_target_relation"] == "outside"
            and float(row[f"{colour}_physical_margin_mm"]) >= boundary_review_margin_mm
            for row in margin_rows
        ]
    risk_fraction = sum(risk_states) / len(risk_states) if risk_states else None
    boundary_review_required = bool(
        target == "outside"
        and risk_fraction is not None
        and risk_fraction >= 0.5
    )
    boundary_temporal_stability = (
        max(risk_fraction, 1.0 - risk_fraction)
        if risk_fraction is not None
        else None
    )
    action = (
        "inspect_again"
        if boundary_review_required
        else derive_component_action(orientation, target)
    )
    decision_status = (
        "occluded_or_uncertain" if boundary_review_required else "accepted"
    )
    boundary_review_reason = (
        "outside footprint is not safely beyond the frozen signed-margin threshold"
        if boundary_review_required
        else ""
    )
    return {
        "component_colour": colour,
        "pred_present": "yes",
        "pred_orientation": orientation,
        "orientation_confidence": round(orientation_confidence * orientation_stability, 4),
        "pred_target_relation": target,
        "target_confidence": round(target_stability, 4),
        "pred_relation_or_visibility": relation,
        "relation_confidence": round(relation_stability, 4),
        "pred_component_action": action,
        "pred_decision_status": decision_status,
        "boundary_review_required": boundary_review_required,
        "boundary_review_reason": boundary_review_reason,
        "boundary_risk_fraction": round(risk_fraction, 4)
        if risk_fraction is not None
        else None,
        "boundary_temporal_stability": round(boundary_temporal_stability, 4)
        if boundary_temporal_stability is not None
        else None,
        "median_physical_margin_mm": round(median_physical_margin_mm, 4)
        if median_physical_margin_mm is not None
        else None,
        "modal_physical_nearest_edge": modal_physical_nearest_edge,
        "visibility_ratio": round(visibility_ratio, 4),
        "median_bbox_aspect": round(float(np.median([
            float(row[f"{colour}_bbox_aspect"])
            for row in visible_rows
            if row[f"{colour}_bbox_aspect"] is not None
        ])), 4),
        "median_bbox_h_over_w": round(median_h_over_w, 4),
        "median_area_px": round(median_area, 2),
        "median_height_p95_mm": round(float(np.median([
            float(row[f"{colour}_height_p95_mm"])
            for row in visible_rows
            if row[f"{colour}_height_p95_mm"] is not None
        ])), 3) if any(row[f"{colour}_height_p95_mm"] is not None for row in visible_rows) else None,
        "median_cavity_count": round(float(np.median([
            int(row[f"{colour}_cavity_count"]) for row in visible_rows
        ])), 2),
        "median_largest_cavity_ratio": round(float(np.median([
            float(row[f"{colour}_largest_cavity_ratio"]) for row in visible_rows
        ])), 4),
        "median_central_dark_ratio": round(float(np.median([
            float(row[f"{colour}_central_dark_ratio"]) for row in visible_rows
        ])), 4),
        "evidence_note": str(aggregate_values(
            [row[f"{colour}_orientation_reason"] for row in visible_rows],
            "",
        )[0]),
    }


def derive_component_action(orientation: str, target_relation_value: str) -> str:
    if target_relation_value in {"outside", "boundary_overlap", "spatial_uncertain"}:
        return "reposition_required"
    if orientation == "upside_down":
        return "flip_required"
    if orientation == "on_side":
        return "rotate_or_reposition"
    if orientation == "upright":
        return "ready_to_use"
    return "inspect_again"


def derive_scene(component_rows: list[dict[str, Any]]) -> tuple[str, str, str]:
    return derive_scene_for_inventory(component_rows, COLOURS)


def derive_scene_for_inventory(
    component_rows: list[dict[str, Any]],
    expected_colours: Iterable[str],
) -> tuple[str, str, str]:
    expected = set(expected_colours)
    present = [row for row in component_rows if row["pred_present"] == "yes"]
    present_colours = {row["component_colour"] for row in present}
    if not expected.issubset(present_colours):
        return "known_component_absent", "inspect_again", "one or more known components are absent"
    boundary_reviews = [
        row for row in present if bool(row.get("boundary_review_required", False))
    ]
    if boundary_reviews:
        colours = ", ".join(str(row["component_colour"]) for row in boundary_reviews)
        return (
            "spatial_uncertain",
            "inspect_again",
            f"boundary safety review required for: {colours}",
        )
    target_values = [row["pred_target_relation"] for row in present]
    if "boundary_overlap" in target_values:
        return "boundary_overlap", "reposition_required", "a component footprint crosses the target boundary"
    if "outside" in target_values:
        state = "component_outside_target" if len(expected) == 1 else "components_outside_target"
        return state, "reposition_required", "at least one component is outside the blue baseplate"
    relations = [str(row["pred_relation_or_visibility"]) for row in present]
    if any("severe_occlusion" in value for value in relations):
        return (
            "stacked_components_with_orientation_uncertainty",
            "inspect_again",
            "a stacked scene hides at least one orientation-defining face",
        )
    orientations = [row["pred_orientation"] for row in present]
    if "intermediate_or_uncertain" in orientations:
        return "scene_orientation_uncertain", "inspect_again", "orientation evidence is incomplete"
    if any(value in {"on_side", "upside_down"} for value in orientations):
        if len(expected) == 1:
            state = "component_upside_down" if "upside_down" in orientations else "component_on_side"
            action = "flip_required" if state == "component_upside_down" else "rotate_or_reposition"
            return state, action, "the known component is not upright"
        if any("connected" in value or "stacked" in value for value in relations):
            return (
                "mixed_orientation_connected_components",
                "rotate_or_reposition",
                "connected components include a non-upright orientation",
            )
        return "mixed_orientation_components", "rotate_or_reposition", "at least one component is not upright"
    low_visibility = any(float(row["orientation_confidence"]) < 0.58 for row in present)
    if low_visibility:
        return "all_components_ready_low_visibility", "ready_to_use", "all components appear ready but evidence is weak"
    return "all_components_ready", "ready_to_use", "all known components are upright and inside the target"


def extract_frame(
    image_bgr: np.ndarray,
    depth_m: np.ndarray,
    expected_colours: Iterable[str],
    enable_physical_margin_override: bool = False,
    orientation_policy: str = "v8_1",
    blue_candidate_policy: str = "v8_2_unconstrained",
    board_points: tuple[tuple[float, float], ...] = FULL_BOARD_1080_POINTS,
    blue_fixture_polygons_normalized: Iterable[
        Iterable[Iterable[float]]
    ]
    | None = None,
    board_boundary_polygon_normalized: Iterable[Iterable[float]] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    board, board_box = find_precise_board(
        image_bgr, board_points, board_boundary_polygon_normalized
    )
    if board_box is None:
        blank = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        return {"board_found": False}, {"board": blank, "foam": blank, **{colour: blank for colour in COLOURS}}
    predicted_board, height_mask, foam, rmse_mm, depth_valid = plane_and_height(
        image_bgr,
        depth_m,
        board,
        board_box,
    )
    search = expanded_search(board)
    candidates: dict[str, Candidate] = {}
    expected = set(expected_colours)
    for colour in COLOURS:
        if colour in expected:
            colour_search = (
                expanded_blue_search(board)
                if colour == "blue" and blue_candidate_policy == "v8_4_dual_fixture_near_board_dark"
                else search
            )
            candidates[colour] = select_candidate(
                image_bgr,
                depth_m,
                predicted_board,
                colour,
                colour_mask(image_bgr, colour, colour_search),
                height_mask,
                foam,
                board,
                board_box,
                blue_candidate_policy in {
                    "v8_3_static_fixture_exclusion",
                    "v8_3_depth_or_dark_fixture_exclusion",
                    "v8_3_inside_dark_fixture_exclusion",
                    "v8_4_dual_fixture_near_board_dark",
                },
                blue_candidate_policy == "v8_4_dual_fixture_near_board_dark",
                blue_candidate_policy in {
                    "v8_3_depth_or_dark_fixture_exclusion",
                    "v8_3_inside_dark_fixture_exclusion",
                    "v8_4_dual_fixture_near_board_dark",
                },
                blue_candidate_policy in {
                    "v8_3_inside_dark_fixture_exclusion",
                    "v8_4_dual_fixture_near_board_dark",
                },
                blue_candidate_policy == "v8_4_dual_fixture_near_board_dark",
                board_points,
                blue_fixture_polygons_normalized,
            )
        else:
            candidates[colour] = empty_candidate(board.shape)
    component_relations = relation_evidence(candidates)
    row: dict[str, Any] = {
        "board_found": True,
        "board_depth_rmse_mm": round(float(rmse_mm), 3) if rmse_mm is not None else None,
        "board_depth_valid_ratio": round(float(depth_valid), 5),
        "foam_detected": bool(np.count_nonzero(foam)),
    }
    for colour in COLOURS:
        candidate = candidates[colour]
        row.update({
            f"{colour}_visible": candidate.visible,
            f"{colour}_area_px": round(candidate.area_px, 2),
            f"{colour}_candidate_score": round(candidate.score, 4),
            # Candidate centres make it possible to distinguish a real LEGO
            # from a stationary same-colour fixture during replay diagnosis.
            f"{colour}_center_x": round(candidate.center_x, 2) if candidate.visible else None,
            f"{colour}_center_y": round(candidate.center_y, 2) if candidate.visible else None,
            f"{colour}_target_fraction": round(candidate.target_fraction, 4),
            f"{colour}_physical_margin_mm": round(candidate.physical_margin_mm, 3) if candidate.physical_margin_mm is not None else None,
            f"{colour}_physical_nearest_edge": candidate.physical_nearest_edge,
            f"{colour}_physical_inside_tolerance": (
                candidate.physical_margin_mm is not None
                and candidate.physical_margin_mm >= PHYSICAL_MARGIN_TOLERANCE_MM
            ),
            f"{colour}_target_relation": relation_label(candidate, enable_physical_margin_override),
            f"{colour}_bbox_aspect": round(candidate.bbox_aspect, 4) if candidate.bbox_aspect is not None else None,
            f"{colour}_bbox_h_over_w": round(candidate.bbox_h_over_w, 4) if candidate.bbox_h_over_w is not None else None,
            f"{colour}_height_median_mm": round(candidate.height_median_mm, 3) if candidate.height_median_mm is not None else None,
            f"{colour}_height_p95_mm": round(candidate.height_p95_mm, 3) if candidate.height_p95_mm is not None else None,
            f"{colour}_cavity_count": candidate.cavity_count,
            f"{colour}_cavity_area_ratio": round(candidate.cavity_area_ratio, 4),
            f"{colour}_largest_cavity_ratio": round(candidate.largest_cavity_ratio, 4),
            f"{colour}_central_dark_ratio": round(candidate.central_dark_ratio, 4),
            f"{colour}_edge_density": round(candidate.edge_density, 4) if candidate.edge_density is not None else None,
            f"{colour}_relation_or_visibility": component_relations[colour],
        })
        orientation, confidence, reason = orientation_evidence(
            candidate,
            colour,
            component_relations[colour],
            orientation_policy,
            blue_candidate_policy,
        )
        row.update({
            f"{colour}_orientation": orientation,
            f"{colour}_orientation_confidence": confidence,
            f"{colour}_orientation_reason": reason,
        })
    return row, {
        "board": board,
        "foam": foam,
        **{colour: candidates[colour].mask for colour in COLOURS},
        **{f"contact_{colour}": candidates[colour].contact_footprint for colour in COLOURS},
        **{f"physical_{colour}": candidates[colour].physical_footprint for colour in COLOURS},
    }


def analyse_run(
    svo_path: Path,
    metadata: dict[str, Any],
    output_dir: Path,
    sample_every: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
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
    try:
        info = camera.get_camera_information()
        frame_count = int(camera.get_svo_number_of_frames())
        fps = float(info.camera_configuration.fps)
        runtime = sl.RuntimeParameters()
        image = sl.Mat()
        depth = sl.Mat()
        sample_ids = sorted(set(range(0, frame_count, max(1, sample_every))) | {frame_count // 2})
        sample_set = set(sample_ids)
        for frame_id in range(frame_count):
            if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                break
            if frame_id not in sample_set:
                continue
            camera.retrieve_image(image, sl.VIEW.LEFT)
            camera.retrieve_measure(depth, sl.MEASURE.DEPTH)
            image_bgr = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
            depth_m = np.asarray(depth.get_data(), dtype=np.float32)
            frame, masks = extract_frame(
                image_bgr,
                depth_m,
                metadata["expected_colours"],
                bool(metadata.get("enable_physical_margin_override", False)),
                str(metadata.get("orientation_policy", "v8_1")),
                str(metadata.get("blue_candidate_policy", "v8_2_unconstrained")),
                metadata.get("board_points", FULL_BOARD_1080_POINTS),
                metadata.get("blue_fixture_polygons_normalized"),
                metadata.get("board_boundary_polygon_normalized"),
            )
            frame_rows.append({
                "dataset": metadata["dataset"],
                "scene_id": metadata["scene_id"],
                "run_id": svo_path.stem,
                "frame_id": frame_id,
                "time_s": round(frame_id / fps, 3),
                **frame,
            })
            if frame_id == frame_count // 2:
                annotated = make_overlay(image_bgr, masks, frame, metadata["scene_id"])
                overlay_dir = output_dir / "overlays_v8"
                overlay_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(overlay_dir / f"{metadata['scene_id']}_{svo_path.stem}.png"), annotated)

        valid_rows = [row for row in frame_rows if row.get("board_found")]
        component_rows = []
        for colour in metadata["expected_colours"]:
            component = aggregate_component(
                valid_rows,
                colour,
                metadata.get("boundary_review_margin_mm"),
            )
            component.update({
                "dataset": metadata["dataset"],
                "scene_id": metadata["scene_id"],
                "run_id": svo_path.stem,
            })
            component_rows.append(component)
        scene_state, scene_action, scene_reason = derive_scene_for_inventory(
            component_rows,
            metadata["expected_colours"],
        )
        run_row = {
            "dataset": metadata["dataset"],
            "scene_id": metadata["scene_id"],
            "run_id": svo_path.stem,
            "frame_count": frame_count,
            "fps": fps,
            "duration_s": round(frame_count / fps, 3),
            "sampled_frames": len(frame_rows),
            "board_detection_ratio": round(len(valid_rows) / max(1, len(frame_rows)), 4),
            "pred_scene_state": scene_state,
            "pred_scene_action": scene_action,
            "scene_reason": scene_reason,
        }
        for component in component_rows:
            colour = component["component_colour"]
            for key, value in component.items():
                if key not in {"dataset", "scene_id", "run_id", "component_colour"}:
                    run_row[f"{colour}_{key}"] = value
        return run_row, frame_rows, component_rows
    finally:
        camera.close()


def make_overlay(
    image_bgr: np.ndarray,
    masks: dict[str, np.ndarray],
    frame: dict[str, Any],
    scene_id: str,
) -> np.ndarray:
    output = image_bgr.copy()
    for name, colour in [
        ("board", (255, 190, 0)),
        ("foam", (160, 160, 160)),
        ("red", (0, 0, 255)),
        ("yellow", (0, 220, 255)),
        ("blue", (255, 80, 20)),
    ]:
        contours, _ = cv2.findContours(masks[name], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(output, contours, -1, colour, 2)
    for colour in COLOURS:
        contours, _ = cv2.findContours(
            masks[f"contact_{colour}"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            cv2.drawContours(output, contours, -1, (220, 0, 220), 1)
        contours, _ = cv2.findContours(
            masks[f"physical_{colour}"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            cv2.drawContours(output, contours, -1, (0, 230, 0), 1)
    cv2.rectangle(output, (8, 8), (810, 182), (255, 255, 255), -1)
    cv2.putText(output, f"Method B v8: {scene_id}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (30, 30, 30), 2)
    y = 65
    for colour in COLOURS:
        text = (
            f"{colour}: {frame.get(f'{colour}_orientation', 'unknown')} | "
            f"{frame.get(f'{colour}_target_relation', 'unknown')} | "
            f"{frame.get(f'{colour}_relation_or_visibility', 'unknown')}"
        )
        cv2.putText(output, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (30, 30, 30), 1)
        y += 31
    cv2.putText(
        output,
        "cyan = target; magenta = contact; green = physical-footprint diagnostic",
        (20, 169),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (30, 30, 30),
        1,
    )
    return output


def metric_block(truth: list[str], predicted: list[str]) -> dict[str, Any]:
    labels = sorted(set(truth) | set(predicted))
    correct = sum(actual == guess for actual, guess in zip(truth, predicted))
    scores: list[float] = []
    confusion = Counter(f"{actual}->{guess}" for actual, guess in zip(truth, predicted))
    for label in labels:
        tp = sum(actual == label and guess == label for actual, guess in zip(truth, predicted))
        fp = sum(actual != label and guess == label for actual, guess in zip(truth, predicted))
        fn = sum(actual == label and guess != label for actual, guess in zip(truth, predicted))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return {
        "samples": len(truth),
        "accuracy": round(correct / len(truth), 4) if truth else None,
        "macro_f1": round(float(np.mean(scores)), 4) if scores else None,
        "confusion": dict(sorted(confusion.items())),
    }


def evaluate(
    output_dir: Path,
    run_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    component_predictions = {
        (row["run_id"], row["component_colour"]): row
        for row in component_rows
    }
    scene_predictions = {row["run_id"]: row for row in run_rows}
    component_truth = read_csv(COMPONENT_TRUTH)
    scene_truth = read_csv(SCENE_TRUTH)
    component_eval: list[dict[str, Any]] = []
    for truth in component_truth:
        predicted = component_predictions.get((truth["run_id"], truth["component_colour"]))
        if predicted is None:
            continue
        component_eval.append({
            **truth,
            "pred_present": predicted["pred_present"],
            "pred_orientation": predicted["pred_orientation"],
            "pred_target_relation": predicted["pred_target_relation"],
            "pred_relation_or_visibility": predicted["pred_relation_or_visibility"],
            "pred_component_action": predicted["pred_component_action"],
            "orientation_correct": truth["true_orientation"] == predicted["pred_orientation"],
            "target_relation_correct": truth["true_target_relation"] == predicted["pred_target_relation"],
            "component_action_correct": truth["true_component_action"] == predicted["pred_component_action"],
        })
    scene_eval: list[dict[str, Any]] = []
    for truth in scene_truth:
        predicted = scene_predictions.get(truth["run_id"])
        if predicted is None:
            continue
        scene_eval.append({
            **truth,
            "pred_scene_state": predicted["pred_scene_state"],
            "pred_scene_action": predicted["pred_scene_action"],
            "scene_state_correct": truth["true_scene_state"] == predicted["pred_scene_state"],
            "scene_action_correct": truth["true_scene_action"] == predicted["pred_scene_action"],
        })

    orientation_rows = [
        row for row in component_eval
        if row["true_orientation"] != "not_applicable"
    ]
    target_rows = [
        row for row in component_eval
        if row["true_target_relation"] != "not_applicable"
    ]
    part3_component_rows = [
        row for row in component_eval
        if row["dataset"] == "part3"
    ]
    part3_target_rows = [
        row for row in part3_component_rows
        if row["true_target_relation"] != "not_applicable"
    ]
    part3_scene_rows = [
        row for row in scene_eval
        if row["dataset"] == "part3"
    ]
    legacy_summary_path = Path(
        "evaluation/lab_2026-07-14/part3_random_scenes/method_comparison_summary.json"
    )
    legacy_part3: dict[str, Any] | None = None
    if legacy_summary_path.exists():
        legacy = json.loads(legacy_summary_path.read_text(encoding="utf-8"))
        legacy_part3 = {
            "scope": "the same ten Part 3 scenes; only directly comparable metrics are reported",
            "method_a_target_relation_accuracy": legacy["method_a"]["component_target_relation"]["accuracy"],
            "legacy_method_b_target_relation_accuracy": legacy["method_b"]["component_target_relation"]["accuracy"],
            "method_b_v2_target_relation_accuracy": metric_block(
                [row["true_target_relation"] for row in part3_target_rows],
                [row["pred_target_relation"] for row in part3_target_rows],
            )["accuracy"],
            "method_b_v2_component_action_accuracy": metric_block(
                [row["true_component_action"] for row in part3_component_rows],
                [row["pred_component_action"] for row in part3_component_rows],
            )["accuracy"],
            "method_b_v2_exact_scene_action_accuracy": metric_block(
                [row["true_scene_action"] for row in part3_scene_rows],
                [row["pred_scene_action"] for row in part3_scene_rows],
            )["accuracy"],
            "comparison_caveat": (
                "Legacy scene-state and decision labels used a coarser ontology, "
                "so only target-relation accuracy is a like-for-like legacy comparison."
            ),
        }
    summary = {
        "evaluation_scope": "development-set evaluation on the same controlled recordings used to define the interpretable evidence rules",
        "important_limitation": "These scores demonstrate feasibility and error reduction on the collected set; they are not held-out generalisation claims.",
        "dataset": {
            "runs": len(run_rows),
            "component_rows": len(component_eval),
            "scene_rows": len(scene_eval),
        },
        "method_b_v2": {
            "component_orientation": metric_block(
                [row["true_orientation"] for row in orientation_rows],
                [row["pred_orientation"] for row in orientation_rows],
            ),
            "component_target_relation": metric_block(
                [row["true_target_relation"] for row in target_rows],
                [row["pred_target_relation"] for row in target_rows],
            ),
            "component_action": metric_block(
                [row["true_component_action"] for row in component_eval],
                [row["pred_component_action"] for row in component_eval],
            ),
            "exact_scene_state": metric_block(
                [row["true_scene_state"] for row in scene_eval],
                [row["pred_scene_state"] for row in scene_eval],
            ),
            "exact_scene_action": metric_block(
                [row["true_scene_action"] for row in scene_eval],
                [row["pred_scene_action"] for row in scene_eval],
            ),
        },
        "legacy_part3_comparison": legacy_part3,
    }
    write_csv(output_dir / "method_b_v2_component_evaluation.csv", component_eval)
    write_csv(output_dir / "method_b_v2_scene_evaluation.csv", scene_eval)
    write_csv(
        output_dir / "method_b_v2_component_errors.csv",
        [
            {
                **row,
                "error_fields": "|".join(
                    field
                    for field, correct_key in (
                        ("orientation", "orientation_correct"),
                        ("target_relation", "target_relation_correct"),
                        ("component_action", "component_action_correct"),
                    )
                    if not row[correct_key]
                ),
            }
            for row in component_eval
            if not (
                row["orientation_correct"]
                and row["target_relation_correct"]
                and row["component_action_correct"]
            )
        ],
    )
    write_csv(
        output_dir / "method_b_v2_scene_errors.csv",
        [
            {
                **row,
                "error_fields": "|".join(
                    field
                    for field, correct_key in (
                        ("scene_state", "scene_state_correct"),
                        ("scene_action", "scene_action_correct"),
                    )
                    if not row[correct_key]
                ),
            }
            for row in scene_eval
            if not (row["scene_state_correct"] and row["scene_action_correct"])
        ],
    )
    (output_dir / "method_b_v2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    plot_metrics(summary, output_dir / "method_b_v2_metrics.png")
    return summary


def plot_metrics(summary: dict[str, Any], path: Path) -> None:
    blocks = summary["method_b_v2"]
    labels = ["Orientation", "Target relation", "Component action", "Scene state", "Scene action"]
    keys = [
        "component_orientation",
        "component_target_relation",
        "component_action",
        "exact_scene_state",
        "exact_scene_action",
    ]
    accuracy = [float(blocks[key]["accuracy"]) for key in keys]
    macro_f1 = [float(blocks[key]["macro_f1"]) for key in keys]
    x = np.arange(len(labels))
    width = 0.36
    fig, axis = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    axis.bar(x - width / 2, accuracy, width, label="Accuracy", color="#2686c0")
    axis.bar(x + width / 2, macro_f1, width, label="Macro-F1", color="#16845b")
    axis.set_xticks(x, labels, rotation=18, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Method B v2: real ZED development-set evaluation")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    for index, value in enumerate(accuracy):
        axis.text(index - width / 2, value + 0.025, f"{value:.2f}", ha="center", fontsize=9)
    for index, value in enumerate(macro_f1):
        axis.text(index + width / 2, value + 0.025, f"{value:.2f}", ha="center", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_method_report(output_dir: Path, summary: dict[str, Any]) -> None:
    metrics = summary["method_b_v2"]
    lines = [
        "# Method B v2: Real ZED LEGO Evidence Fusion",
        "",
        "## Purpose",
        "",
        "This implementation keeps the original Method A and Method B files unchanged.",
        "It adds an independently named V2 method so the development history remains auditable.",
        "",
        "## Evidence modules",
        "",
        "1. HSV colour and contour segmentation finds the known red, yellow and blue components.",
        "2. The fixed blue baseplate is the target region; the black foam is only a lighting aid.",
        "3. ZED depth fits the support plane and estimates component height above the platform.",
        "4. Shape and cavity evidence distinguishes upright, upside-down and on-side poses.",
        "5. Full-footprint overlap distinguishes inside, boundary-overlap and outside placement.",
        "6. Temporal majority voting suppresses single-frame errors.",
        "7. Severe stack occlusion produces an uncertain orientation instead of inventing a hidden face.",
        "",
        "## Current measured result",
        "",
        f"- Component orientation accuracy: {metrics['component_orientation']['accuracy']:.3f}; macro-F1: {metrics['component_orientation']['macro_f1']:.3f}.",
        f"- Target relation accuracy: {metrics['component_target_relation']['accuracy']:.3f}; macro-F1: {metrics['component_target_relation']['macro_f1']:.3f}.",
        f"- Component action accuracy: {metrics['component_action']['accuracy']:.3f}; macro-F1: {metrics['component_action']['macro_f1']:.3f}.",
        f"- Exact scene-state accuracy: {metrics['exact_scene_state']['accuracy']:.3f}; macro-F1: {metrics['exact_scene_state']['macro_f1']:.3f}.",
        f"- Exact scene-action accuracy: {metrics['exact_scene_action']['accuracy']:.3f}; macro-F1: {metrics['exact_scene_action']['macro_f1']:.3f}.",
        "",
        "## Like-for-like legacy comparison",
        "",
        (
            f"- Part 3 target-relation accuracy: Method A "
            f"{summary['legacy_part3_comparison']['method_a_target_relation_accuracy']:.3f}, "
            f"old Method B {summary['legacy_part3_comparison']['legacy_method_b_target_relation_accuracy']:.3f}, "
            f"Method B v2 {summary['legacy_part3_comparison']['method_b_v2_target_relation_accuracy']:.3f}."
            if summary.get("legacy_part3_comparison")
            else "- Legacy comparison file was not available."
        ),
        "- Legacy scene labels used a different, coarser ontology, so their scene scores are not presented as a direct improvement claim.",
        "",
        "## Scientific limitation",
        "",
        "The rules were refined using these controlled recordings and their manual annotations.",
        "Therefore this is a development-set feasibility result, not a held-out generalisation claim.",
        "The next defensible validation step is to freeze thresholds and record new scenes with changed positions, lighting and camera distance.",
    ]
    (output_dir / "METHOD_B_V2_README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the independent Method B v2 on all real ZED LEGO recordings.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-every", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = read_manifests()
    runs = discover_runs()
    if len(runs) != 25:
        raise RuntimeError(f"Expected 25 controlled Part 2/3 SVO2 recordings, found {len(runs)}")
    run_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    for index, path in enumerate(runs, start=1):
        print(f"[{index:02d}/{len(runs)}] Analysing {path.name}")
        run, frames, components = analyse_run(
            path,
            metadata[path.stem],
            args.output_dir,
            args.sample_every,
        )
        run_rows.append(run)
        frame_rows.extend(frames)
        component_rows.extend(components)
    run_rows.sort(key=lambda row: (row["dataset"], row["scene_id"]))
    frame_rows.sort(key=lambda row: (row["dataset"], row["scene_id"], row["frame_id"]))
    component_rows.sort(key=lambda row: (row["dataset"], row["scene_id"], COLOURS.index(row["component_colour"])))
    write_csv(args.output_dir / "method_b_v2_frame_evidence.csv", frame_rows)
    write_csv(args.output_dir / "method_b_v2_component_predictions.csv", component_rows)
    write_csv(args.output_dir / "method_b_v2_scene_predictions.csv", run_rows)
    summary = evaluate(args.output_dir, run_rows, component_rows)
    write_method_report(args.output_dir, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
