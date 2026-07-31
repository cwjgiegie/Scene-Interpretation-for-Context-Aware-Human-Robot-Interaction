"""Verify YOLO polygons against reviewed masks and render split contact sheets."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).parents[1]
C1 = (
    ROOT
    / "data/lab_2026-07-21/boundary_development/annotation_pilot/"
    "c1_yolo_seg_pilot_v2"
)
MANIFEST = C1 / "c1_pilot_manifest.csv"
OUTPUT = C1 / "audit"
METRICS = OUTPUT / "polygon_mask_iou.csv"
SUMMARY = OUTPUT / "dataset_audit_summary.json"
CLASS_NAMES = ("red_brick", "yellow_brick", "blue_cylinder")
COLOURS = ((40, 40, 240), (20, 210, 245), (230, 110, 20))


def read_image(path: Path, mode: int) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, mode)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def resolve(value: str) -> Path:
    path = Path(value.replace("\\", "/"))
    return path if path.is_absolute() else ROOT / path


def iou(first: np.ndarray, second: np.ndarray) -> float:
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def panel(image: np.ndarray, sample_id: str, split: str, labels: list[str]) -> np.ndarray:
    width = 640
    height = int(round(image.shape[0] * width / image.shape[1]))
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    header = np.full((56, width, 3), 248, dtype=np.uint8)
    cv2.putText(
        header,
        f"{sample_id} | {split}",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        2,
    )
    cv2.putText(
        header,
        ", ".join(labels),
        (12, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (45, 45, 45),
        1,
    )
    return np.vstack([header, resized])


def contact_sheet(panels: list[np.ndarray], columns: int) -> np.ndarray:
    panel_height = max(item.shape[0] for item in panels)
    panel_width = panels[0].shape[1]
    blank = np.full((panel_height, panel_width, 3), 255, dtype=np.uint8)
    padded = []
    for item in panels:
        if item.shape[0] < panel_height:
            item = cv2.copyMakeBorder(
                item,
                0,
                panel_height - item.shape[0],
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
        padded.append(item)
    while len(padded) % columns:
        padded.append(blank.copy())
    return np.vstack(
        [np.hstack(padded[index : index + columns]) for index in range(0, len(padded), columns)]
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
        manifest_rows = list(csv.DictReader(handle))
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in manifest_rows:
        grouped[(row["split"], row["sample_id"])].append(row)

    metric_rows: list[dict[str, object]] = []
    panels_by_split: dict[str, list[np.ndarray]] = defaultdict(list)
    errors: list[str] = []

    for (split, sample_id), objects in sorted(grouped.items()):
        image_path = resolve(objects[0]["dataset_image_path"])
        label_path = resolve(objects[0]["dataset_label_path"])
        image = read_image(image_path, cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        lines = [line.split() for line in label_path.read_text(encoding="ascii").splitlines() if line]
        ordered_objects = sorted(objects, key=lambda row: row["object_instance_id"])
        if len(lines) != len(ordered_objects):
            errors.append(
                f"{sample_id}: {len(lines)} YOLO labels vs {len(ordered_objects)} reviewed objects"
            )
            continue

        display_labels: list[str] = []
        for line, row in zip(lines, ordered_objects, strict=True):
            class_id = int(line[0])
            values = np.array([float(value) for value in line[1:]], dtype=np.float64)
            if len(values) < 6 or len(values) % 2:
                errors.append(f"{sample_id}: invalid polygon value count")
                continue
            if np.any(values < 0.0) or np.any(values > 1.0):
                errors.append(f"{sample_id}: polygon coordinate outside [0,1]")
            points = values.reshape(-1, 2)
            points[:, 0] *= width
            points[:, 1] *= height
            polygon = np.rint(points).astype(np.int32)
            polygon_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(polygon_mask, [polygon], 255)
            reviewed_mask = read_image(resolve(row["reviewed_mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
            score = iou(polygon_mask > 0, reviewed_mask)
            expected_class = int(row["class_id"])
            if class_id != expected_class:
                errors.append(
                    f"{sample_id}/{row['object_instance_id']}: class {class_id} vs {expected_class}"
                )
            metric_rows.append(
                {
                    "split": split,
                    "sample_id": sample_id,
                    "object_instance_id": row["object_instance_id"],
                    "object_class": CLASS_NAMES[class_id],
                    "orientation_label": row["orientation_label"],
                    "polygon_vertex_count": len(polygon),
                    "polygon_vs_reviewed_mask_iou": round(score, 6),
                    "polygon_geometry_policy": row["polygon_geometry_policy"],
                }
            )
            colour = COLOURS[class_id]
            cv2.polylines(image, [polygon], True, colour, 5, cv2.LINE_AA)
            x, y = polygon[:, 0].min(), polygon[:, 1].min()
            label = f"{CLASS_NAMES[class_id]}:{row['orientation_label']}"
            cv2.putText(
                image,
                label,
                (int(x), max(24, int(y) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                colour,
                2,
                cv2.LINE_AA,
            )
            display_labels.append(label)
        panels_by_split[split].append(panel(image, sample_id, split, display_labels))

    if not metric_rows:
        raise ValueError("No polygon metrics produced")
    with METRICS.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    sheet_paths = {}
    for split, panels in sorted(panels_by_split.items()):
        path = OUTPUT / f"{split}_polygon_overlay_contact_sheet.png"
        write_image(path, contact_sheet(panels, columns=3 if split == "train" else 2))
        sheet_paths[split] = str(path.relative_to(ROOT)).replace("\\", "/")

    scores = [float(row["polygon_vs_reviewed_mask_iou"]) for row in metric_rows]
    summary = {
        "schema_version": "c1_yolo_seg_pilot_dataset_audit_v1",
        "status": "passed" if not errors else "blocked",
        "audited_images": len(grouped),
        "audited_objects": len(metric_rows),
        "polygon_vs_reviewed_mask_mean_iou": round(float(np.mean(scores)), 6),
        "polygon_vs_reviewed_mask_min_iou": round(float(np.min(scores)), 6),
        "tight_hull_object_count": sum(
            row["polygon_geometry_policy"] == "tight_hull_merges_reviewed_visible_faces"
            for row in metric_rows
        ),
        "errors": errors,
        "metrics_csv": str(METRICS.relative_to(ROOT)).replace("\\", "/"),
        "contact_sheets": sheet_paths,
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
