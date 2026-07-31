"""Build a leakage-audited YOLO segmentation pilot from reviewed LEGO masks."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).parents[1]
PILOT = ROOT / "data/lab_2026-07-21/boundary_development/annotation_pilot"
PACKAGE = PILOT / "review_package_2026-07-23"
MASTER = PACKAGE / "annotation_working_with_split_plan_v2_batch01_batch02_reviewed.csv"
EXTENSION = (
    PACKAGE
    / "review_batches/batch_03_e5_m03_pose_diversity/"
    "e5_m03_orientation_training_extension_batch03_reviewed_v1.csv"
)
FRAME_MANIFEST = PILOT / "annotation_pilot_native_frame_export.csv"
OUTPUT = PILOT / "c1_yolo_seg_pilot_v2"
DATASET = OUTPUT / "dataset"
MANIFEST = OUTPUT / "c1_pilot_manifest.csv"
SUMMARY = OUTPUT / "c1_pilot_dataset_summary.json"
DATA_YAML = OUTPUT / "c1_pilot_data.yaml"
CLASS_NAMES = ("red_brick", "yellow_brick", "blue_cylinder")
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}
COLOUR_CLASS = {
    "red": "red_brick",
    "yellow": "yellow_brick",
    "blue": "blue_cylinder",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve(value: str) -> Path:
    path = Path(value.replace("\\", "/"))
    return path if path.is_absolute() else ROOT / path


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def read_image(path: Path, mode: int) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, mode)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def mask_polygon(
    mask_path: Path,
) -> tuple[list[float], int, float, float, str]:
    mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE) > 0
    area = int(mask.sum())
    if area == 0:
        raise ValueError(f"Empty reviewed mask: {mask_path}")
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    largest = contours[0]
    largest_share = float(cv2.contourArea(largest) / area)
    hull = cv2.convexHull(np.vstack(contours))
    hull_fill_ratio = float(cv2.contourArea(hull) / area)
    if largest_share >= 0.90:
        selected = largest
        geometry_policy = "largest_external_contour"
    elif hull_fill_ratio <= 1.20:
        # Reviewer strokes can split adjacent visible faces by a one-pixel
        # internal line. A tightly bounded hull restores the one-object outer
        # silhouette without joining spatially separate objects.
        selected = hull
        geometry_policy = "tight_hull_merges_reviewed_visible_faces"
    else:
        raise ValueError(
            "Mask fragments are too far apart for one YOLO instance "
            f"(largest={largest_share:.3f}, hull/mask={hull_fill_ratio:.3f}): {mask_path}"
        )
    epsilon = max(1.0, 0.002 * cv2.arcLength(selected, True))
    polygon = cv2.approxPolyDP(selected, epsilon, True).reshape(-1, 2)
    if len(polygon) < 3:
        raise ValueError(f"Invalid polygon: {mask_path}")
    height, width = mask.shape
    normalized = [
        coordinate
        for x, y in polygon
        for coordinate in (float(x) / width, float(y) / height)
    ]
    return normalized, len(contours), largest_share, hull_fill_ratio, geometry_policy


def main() -> None:
    frames = {
        row["pilot_id"]: row for row in read_csv(FRAME_MANIFEST)
    }
    source_rows: list[dict[str, object]] = []

    for row in read_csv(MASTER):
        if row["review_status"] != "reviewed":
            continue
        frame = frames[row["image_id"]]
        source_rows.append(
            {
                "sample_id": row["image_id"],
                "object_instance_id": row["object_instance_id"],
                "source_svo2": row["source_svo2"],
                "scenario_family": row["scenario_family"],
                "split": row["split"],
                "object_class": row["object_class"],
                "orientation_label": row["orientation_label"],
                "spatial_label": row["spatial_label"],
                "visibility_label": row["visibility_label"],
                "raw_rgb_path": frame["raw_rgb_relative_path"],
                "reviewed_mask_path": row["instance_mask_path"],
                "annotation_source": "batch01_or_batch02_reviewed_master",
            }
        )

    for row in read_csv(EXTENSION):
        source_rows.append(
            {
                "sample_id": row["extension_id"].split("_", 1)[0],
                "object_instance_id": row["extension_id"],
                "source_svo2": row["source_svo2"],
                "scenario_family": row["scenario_id"],
                "split": "train",
                "object_class": COLOUR_CLASS[row["component_colour"]],
                "orientation_label": row["true_orientation"],
                "spatial_label": row["target_relation"],
                "visibility_label": row["visibility_state"],
                "raw_rgb_path": row["raw_rgb_path"],
                "reviewed_mask_path": row["candidate_mask_path"],
                "annotation_source": "batch03_reviewed_training_extension",
            }
        )

    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in source_rows:
        grouped[(str(row["split"]), str(row["sample_id"]))].append(row)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite versioned C1 dataset; choose a new version: {OUTPUT}"
        )
    for split in ("train", "validation", "test"):
        (DATASET / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, object]] = []
    source_splits: dict[str, set[str]] = defaultdict(set)
    image_counts: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    orientation_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for (split, sample_id), objects in sorted(grouped.items()):
        raw_paths = {str(row["raw_rgb_path"]) for row in objects}
        if len(raw_paths) != 1:
            raise ValueError(f"Multiple raw images for {sample_id}: {raw_paths}")
        raw_path = resolve(raw_paths.pop())
        image = read_image(raw_path, cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        image_destination = DATASET / "images" / split / f"{sample_id}.png"
        shutil.copy2(raw_path, image_destination)

        label_lines: list[str] = []
        for row in sorted(objects, key=lambda item: str(item["object_instance_id"])):
            object_class = str(row["object_class"])
            if object_class not in CLASS_IDS:
                raise ValueError(f"Unsupported class {object_class}: {row}")
            mask_path = resolve(str(row["reviewed_mask_path"]))
            mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask.shape != (height, width):
                raise ValueError(
                    f"Mask/image shape mismatch {mask.shape} vs {(height, width)}: {mask_path}"
                )
            (
                polygon,
                component_count,
                largest_share,
                hull_fill_ratio,
                geometry_policy,
            ) = mask_polygon(mask_path)
            label_lines.append(
                " ".join(
                    [str(CLASS_IDS[object_class]), *(f"{value:.7f}" for value in polygon)]
                )
            )
            source_splits[str(row["source_svo2"])].add(split)
            object_counts[split] += 1
            class_counts[split][object_class] += 1
            orientation_counts[split][str(row["orientation_label"])] += 1
            manifest_rows.append(
                {
                    **row,
                    "dataset_image_path": relative(image_destination),
                    "dataset_label_path": relative(
                        DATASET / "labels" / split / f"{sample_id}.txt"
                    ),
                    "class_id": CLASS_IDS[object_class],
                    "mask_external_component_count": component_count,
                    "largest_component_area_share": round(largest_share, 6),
                    "hull_to_reviewed_mask_area_ratio": round(hull_fill_ratio, 6),
                    "polygon_geometry_policy": geometry_policy,
                }
            )
        (DATASET / "labels" / split / f"{sample_id}.txt").write_text(
            "\n".join(label_lines) + "\n", encoding="ascii"
        )
        image_counts[split] += 1

    leakage = sorted(source for source, splits in source_splits.items() if len(splits) > 1)
    if leakage:
        raise ValueError(f"Recording-family split leakage: {leakage}")

    yaml_text = "\n".join(
        [
            f"path: {DATASET.as_posix()}",
            "train: images/train",
            "val: images/validation",
            "test: images/test",
            "names:",
            *(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES)),
            "",
        ]
    )
    DATA_YAML.write_text(yaml_text, encoding="utf-8")
    write_csv(MANIFEST, manifest_rows)

    summary = {
        "schema_version": "c1_yolo_seg_pilot_dataset_v2",
        "status": "ready_for_small_c1_pilot",
        "scope_warning": (
            "Only human-reviewed rows are included. This is a small pilot, not a formal "
            "large-sample detector benchmark. Validation/test are especially small."
        ),
        "images_by_split": dict(sorted(image_counts.items())),
        "objects_by_split": dict(sorted(object_counts.items())),
        "classes_by_split": {
            split: dict(sorted(counts.items())) for split, counts in sorted(class_counts.items())
        },
        "orientations_by_split": {
            split: dict(sorted(counts.items()))
            for split, counts in sorted(orientation_counts.items())
        },
        "recording_family_split_leakage": leakage,
        "class_names": list(CLASS_NAMES),
        "data_yaml": relative(DATA_YAML),
        "manifest": relative(MANIFEST),
        "total_reviewed_objects": len(manifest_rows),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
