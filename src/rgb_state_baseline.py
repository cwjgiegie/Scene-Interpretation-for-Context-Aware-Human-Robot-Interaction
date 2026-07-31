from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lego_task_readiness_baseline import write_csv


DEFAULT_MANIFEST = Path(
    "data/mujoco_lego_state_readiness/mujoco_rgb_image_manifest.csv"
)
DEFAULT_OUTPUT_DIR = Path("evaluation/mujoco_rgb_state_baseline")

STATE_TO_ACTION = {
    "upright_ready": "ready_to_use",
    "upside_down": "flip_required",
    "on_side": "rotate_or_reposition",
    "outside_target_area": "reposition_required",
    "occluded_or_uncertain": "inspect_again",
}

FEATURE_NAMES = [
    "centroid_x",
    "centroid_y",
    "area_fraction",
    "bbox_width_fraction",
    "bbox_height_fraction",
    "bbox_fill_fraction",
    "major_minor_ratio",
    "major_axis_sin",
    "major_axis_cos",
    "interior_dark_fraction",
    "mean_red",
    "mean_green",
    "mean_blue",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def red_component_mask(rgb: np.ndarray) -> np.ndarray:
    red = rgb[:, :, 0].astype(np.int16)
    green = rgb[:, :, 1].astype(np.int16)
    blue = rgb[:, :, 2].astype(np.int16)
    return (red > 105) & (red > green * 1.35) & (red > blue * 1.25)


def interior_dark_fraction(rgb: np.ndarray, mask: np.ndarray) -> float:
    dark = np.max(rgb, axis=2) < 75
    dark_pixels = 0
    span_pixels = 0
    for y in np.flatnonzero(mask.any(axis=1)):
        xs = np.flatnonzero(mask[y])
        if xs.size < 2:
            continue
        left = int(xs.min())
        right = int(xs.max())
        span_pixels += right - left + 1
        dark_pixels += int(dark[y, left : right + 1].sum())
    return dark_pixels / span_pixels if span_pixels else 0.0


def extract_features(image_path: Path) -> dict[str, float]:
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    height, width = rgb.shape[:2]
    mask = red_component_mask(rgb)
    ys, xs = np.nonzero(mask)
    if xs.size < 20:
        raise ValueError(f"Red component was not found reliably in {image_path}")

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bbox_width = x_max - x_min + 1
    bbox_height = y_max - y_min + 1
    centered = np.column_stack((xs - xs.mean(), ys - ys.mean()))
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    major = max(float(eigenvalues[order[0]]), 1e-6)
    minor = max(float(eigenvalues[order[1]]), 1e-6)
    major_vector = eigenvectors[:, order[0]]
    angle = math.atan2(float(major_vector[1]), float(major_vector[0]))
    object_pixels = rgb[mask].astype(np.float32) / 255.0

    return {
        "centroid_x": float(xs.mean() / width),
        "centroid_y": float(ys.mean() / height),
        "area_fraction": float(mask.mean()),
        "bbox_width_fraction": float(bbox_width / width),
        "bbox_height_fraction": float(bbox_height / height),
        "bbox_fill_fraction": float(xs.size / (bbox_width * bbox_height)),
        "major_minor_ratio": float(math.log1p(major / minor)),
        "major_axis_sin": float(math.sin(2.0 * angle)),
        "major_axis_cos": float(math.cos(2.0 * angle)),
        "interior_dark_fraction": float(interior_dark_fraction(rgb, mask)),
        "mean_red": float(object_pixels[:, 0].mean()),
        "mean_green": float(object_pixels[:, 1].mean()),
        "mean_blue": float(object_pixels[:, 2].mean()),
    }


def feature_vector(features: dict[str, float]) -> np.ndarray:
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)


def standardise(
    development: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean = development.mean(axis=0)
    scale = development.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (development - mean) / scale, (query - mean) / scale


def weighted_knn_predict(
    development_vectors: np.ndarray,
    development_labels: list[str],
    query_vector: np.ndarray,
    k: int,
) -> tuple[str, float, list[tuple[str, float]]]:
    distances = np.linalg.norm(development_vectors - query_vector, axis=1)
    neighbour_indices = np.argsort(distances)[:k]
    votes: defaultdict[str, float] = defaultdict(float)
    neighbours: list[tuple[str, float]] = []
    for index in neighbour_indices:
        label = development_labels[int(index)]
        distance = float(distances[int(index)])
        votes[label] += 1.0 / (distance + 1e-6)
        neighbours.append((label, distance))

    predicted = max(votes, key=votes.get)
    confidence = votes[predicted] / sum(votes.values())
    return predicted, float(confidence), neighbours


def confusion(actual: list[str], predicted: list[str]) -> dict[str, int]:
    return dict(Counter(f"{a}->{p}" for a, p in zip(actual, predicted)))


def load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ):
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def create_error_contact_sheet(
    prediction_rows: list[dict[str, Any]], output_path: Path
) -> int:
    errors = [
        row
        for row in prediction_rows
        if row["split"] == "held_out" and row["state_match"] == "false"
    ]
    if not errors:
        return 0

    tile_width = 320
    tile_height = 240
    caption_height = 62
    columns = 2
    rows = math.ceil(len(errors) / columns)
    sheet = Image.new(
        "RGB", (columns * tile_width, rows * (tile_height + caption_height)), "white"
    )
    draw = ImageDraw.Draw(sheet)
    title_font = load_font(17)
    small_font = load_font(14)

    for index, row in enumerate(errors):
        column = index % columns
        sheet_row = index // columns
        x = column * tile_width
        y = sheet_row * (tile_height + caption_height)
        image = Image.open(row["image_path"]).convert("RGB")
        sheet.paste(image, (x, y))
        draw.text(
            (x + 8, y + tile_height + 4),
            f"{row['case_id']} | actual: {row['state_label']}",
            fill=(25, 25, 25),
            font=title_font,
        )
        draw.text(
            (x + 8, y + tile_height + 30),
            f"predicted: {row['predicted_state_label']}",
            fill=(180, 20, 20),
            font=small_font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return len(errors)


def evaluate(rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    subset = [row for row in rows if row["split"] == split]
    actual_states = [row["state_label"] for row in subset]
    predicted_states = [row["predicted_state_label"] for row in subset]
    actual_actions = [row["recommended_action"] for row in subset]
    predicted_actions = [row["predicted_recommended_action"] for row in subset]
    state_correct = sum(a == p for a, p in zip(actual_states, predicted_states))
    action_correct = sum(a == p for a, p in zip(actual_actions, predicted_actions))
    return {
        "rows": len(subset),
        "state_accuracy": round(state_correct / len(subset), 3) if subset else None,
        "decision_accuracy": round(action_correct / len(subset), 3) if subset else None,
        "state_confusion": confusion(actual_states, predicted_states),
        "decision_confusion": confusion(actual_actions, predicted_actions),
    }


def markdown_report(summary: dict[str, Any]) -> str:
    development = summary["splits"]["development"]
    held_out = summary["splits"]["held_out"]
    return f"""# Method A - Single-Frame RGB State Baseline

Date generated: 2026-07-11

## Method

The baseline reads one RGB image at a time. It segments the red proxy
component and extracts position, size, shape, principal-axis, underside-marker
and colour features. A weighted {summary['k']}-nearest-neighbour classifier is
fitted using only the development split.

| Split | Images | State accuracy | Decision accuracy |
| --- | ---: | ---: | ---: |
| Development | {development['rows']} | {development['state_accuracy']:.3f} | {development['decision_accuracy']:.3f} |
| Held-out | {held_out['rows']} | {held_out['state_accuracy']:.3f} | {held_out['decision_accuracy']:.3f} |

## Interpretation

The held-out result is the first actual image-method score in the narrowed
project. Unlike the exact-pose MuJoCo self-check, Method A does not read object
position or quaternion from the simulator. It sees only rendered RGB pixels.

There are **{summary['held_out_error_count']} held-out errors**. The error
contact sheet records exactly which scene states failed and provides the
evidence for the next method improvement.

The result is still a simulation baseline, not final laboratory evidence. Its
main limitations are the simplified component, fixed camera, controlled
lighting and small dataset. Later RGB-D/ZED evaluation must test whether the
same labels remain reliable under real occlusion, depth noise and appearance
variation.

## Next Comparison

Method B will use depth or exact 3D orientation evidence and later temporal
confirmation. Both methods must keep the same five output labels so that their
held-out errors can be compared fairly.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a simple single-frame RGB state baseline."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--k", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = read_csv(args.manifest)
    if not manifest:
        raise ValueError(f"No RGB manifest rows found in {args.manifest}")
    if args.k < 1:
        raise ValueError("k must be at least 1")

    feature_rows: list[dict[str, Any]] = []
    for row in manifest:
        features = extract_features(Path(row["image_path"]))
        feature_rows.append({**row, **features})

    development = [row for row in feature_rows if row["split"] == "development"]
    if args.k > len(development):
        raise ValueError("k cannot exceed the number of development images")

    development_matrix = np.vstack(
        [feature_vector(row) for row in development]
    )
    all_matrix = np.vstack([feature_vector(row) for row in feature_rows])
    development_scaled, all_scaled = standardise(development_matrix, all_matrix)
    development_labels = [row["state_label"] for row in development]

    prediction_rows: list[dict[str, Any]] = []
    for row, vector in zip(feature_rows, all_scaled):
        state, confidence, neighbours = weighted_knn_predict(
            development_scaled, development_labels, vector, args.k
        )
        action = STATE_TO_ACTION[state]
        prediction_rows.append(
            {
                "case_id": row["case_id"],
                "split": row["split"],
                "image_path": row["image_path"],
                "state_label": row["state_label"],
                "predicted_state_label": state,
                "state_match": str(state == row["state_label"]).lower(),
                "recommended_action": row["recommended_action"],
                "predicted_recommended_action": action,
                "decision_match": str(action == row["recommended_action"]).lower(),
                "prediction_confidence": round(confidence, 4),
                "nearest_neighbours": ";".join(
                    f"{label}:{distance:.3f}" for label, distance in neighbours
                ),
            }
        )

    summary = {
        "method": "single_frame_rgb_weighted_knn",
        "k": args.k,
        "feature_names": FEATURE_NAMES,
        "training_split": "development",
        "primary_evaluation_split": "held_out",
        "splits": {
            "development": evaluate(prediction_rows, "development"),
            "held_out": evaluate(prediction_rows, "held_out"),
        },
        "limitations": [
            "Simplified MuJoCo proxy component.",
            "Fixed viewpoint and controlled lighting.",
            "Small simulated dataset.",
            "No real ZED evidence in this score.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = args.output_dir / "rgb_state_features.csv"
    prediction_path = args.output_dir / "rgb_state_predictions.csv"
    summary_path = args.output_dir / "rgb_state_summary.json"
    report_path = args.output_dir / "rgb_state_report.md"
    error_sheet_path = args.output_dir / "rgb_state_held_out_errors.png"
    summary["held_out_error_count"] = create_error_contact_sheet(
        prediction_rows, error_sheet_path
    )
    write_csv(feature_path, feature_rows)
    write_csv(prediction_path, prediction_rows)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(markdown_report(summary), encoding="utf-8")

    print(f"Saved RGB features: {feature_path}")
    print(f"Saved RGB predictions: {prediction_path}")
    print(f"Saved RGB summary: {summary_path}")
    print(f"Saved RGB report: {report_path}")
    print(f"Saved held-out error sheet: {error_sheet_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
