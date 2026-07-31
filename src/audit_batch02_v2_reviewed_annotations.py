"""Audit Batch 02 v2 reviewer strokes before promoting them to training truth."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).parents[1]
BATCH = (
    ROOT
    / "data/lab_2026-07-21/boundary_development/annotation_pilot/"
    "review_package_2026-07-23/review_batches/batch_02_v2"
)
EXTRACTION = BATCH / "reviewed_proposals_2026-07-31"
AUDIT_CSV = BATCH / "batch_02_v2_extraction_audit.csv"
AUDIT_JSON = BATCH / "batch_02_v2_extraction_audit.json"
CONTACT_SHEET = BATCH / "batch_02_v2_extraction_contact_sheet.png"

EXPECTED = {
    "P010": [("red", "upright", "outside")],
    "P016": [("red", "upright", "inside_full")],
    "P022": [("blue", "upright", "inside_full")],
    "P029": [("blue", "upright", "boundary_overlap")],
    "P034": [("red", "upright", "inside_full")],
    "P038": [("red", "upside_down", "inside_full")],
    "P040": [("red", "on_side", "inside_full")],
    "P043": [
        ("red", "upright", "inside_full"),
        ("yellow", "upright", "inside_full"),
        ("blue", "upright", "inside_full"),
    ],
    "P047": [("blue", "upright", "inside_full")],
    "P048": [("red", "upright", "inside_full")],
}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def choose_candidate(
    image_id: str,
    expected_colour: str,
    candidates: list[dict[str, object]],
) -> tuple[dict[str, object], str]:
    exact = [item for item in candidates if item["color_key"] == expected_colour]
    if len(exact) == 1:
        return exact[0], "colour_vote_match"
    if image_id == "P029" and len(candidates) == 1:
        return candidates[0], "manifest_bound_single_unknown_boundary_contour"
    raise ValueError(
        f"{image_id}: cannot bind expected {expected_colour} to "
        f"{[item['color_key'] for item in candidates]}"
    )


def panel(image_id: str, expected_text: str) -> np.ndarray:
    overlay = read_image(EXTRACTION / f"{image_id}_manual_stroke_extraction_overlay.png")
    height, width = overlay.shape[:2]
    target_width = 900
    target_height = int(round(height * target_width / width))
    resized = cv2.resize(overlay, (target_width, target_height), interpolation=cv2.INTER_AREA)
    header = np.full((62, target_width, 3), 248, dtype=np.uint8)
    cv2.putText(header, image_id, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 2)
    cv2.putText(
        header,
        expected_text,
        (14, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (45, 45, 45),
        1,
    )
    return np.vstack([header, resized])


def main() -> None:
    manifest_rows = list(
        csv.DictReader((BATCH / "batch_02_manifest.csv").open(encoding="utf-8-sig"))
    )
    manifest_ids = [row["image_id"] for row in manifest_rows]
    if manifest_ids != list(EXPECTED):
        raise ValueError(f"Manifest order/content mismatch: {manifest_ids}")

    audit_rows: list[dict[str, object]] = []
    panels: list[np.ndarray] = []
    board_areas: list[int] = []
    errors: list[str] = []

    for image_id in manifest_ids:
        audit_path = EXTRACTION / f"{image_id}_manual_stroke_extraction.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        warnings = list(audit["warnings"])
        if warnings:
            errors.append(f"{image_id}: {'; '.join(warnings)}")
        candidates = list(audit["instance_candidates"])
        expected_instances = EXPECTED[image_id]
        if len(candidates) != len(expected_instances):
            errors.append(
                f"{image_id}: extracted {len(candidates)} candidates, "
                f"expected {len(expected_instances)}"
            )
        board_area = int(audit["yellow_board_candidate_area_px"])
        board_areas.append(board_area)

        for instance_index, (colour, orientation, relation) in enumerate(
            expected_instances, start=1
        ):
            candidate, binding = choose_candidate(image_id, colour, candidates)
            audit_rows.append(
                {
                    "image_id": image_id,
                    "instance_index": instance_index,
                    "expected_colour": colour,
                    "expected_orientation": orientation,
                    "expected_relation": relation,
                    "extracted_colour_vote": candidate["color_key"],
                    "semantic_binding": binding,
                    "visible_face_contour_count": candidate["visible_face_contour_count"],
                    "reviewed_mask_area_px": candidate["area_px"],
                    "reviewed_bbox_xyxy": ",".join(
                        str(value) for value in candidate["bbox_xyxy"]
                    ),
                    "candidate_mask_path": candidate["mask_path"],
                    "board_mask_area_px": board_area,
                    "extraction_warning_count": len(warnings),
                }
            )
        expected_text = "; ".join(
            f"{colour}: {orientation}, {relation}"
            for colour, orientation, relation in expected_instances
        )
        panels.append(panel(image_id, expected_text))

    board_median = float(np.median(board_areas))
    board_deviation = {
        image_id: abs(area - board_median) / board_median
        for image_id, area in zip(manifest_ids, board_areas, strict=True)
    }
    excessive = [image_id for image_id, value in board_deviation.items() if value > 0.06]
    if excessive:
        errors.append(f"Board-mask area differs by more than 6%: {excessive}")

    panel_height = max(item.shape[0] for item in panels)
    padded: list[np.ndarray] = []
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
    rows = [np.hstack(padded[index : index + 2]) for index in range(0, len(padded), 2)]
    write_image(CONTACT_SHEET, np.vstack(rows))
    write_csv(AUDIT_CSV, audit_rows)

    summary = {
        "schema_version": "batch_02_v2_extraction_audit_v1",
        "status": "automatic_extraction_gate_passed" if not errors else "blocked",
        "image_count": len(manifest_ids),
        "expected_instance_count": sum(len(value) for value in EXPECTED.values()),
        "extracted_instance_count": len(audit_rows),
        "images_without_extraction_warnings": sum(
            1
            for image_id in manifest_ids
            if not json.loads(
                (EXTRACTION / f"{image_id}_manual_stroke_extraction.json").read_text(
                    encoding="utf-8"
                )
            )["warnings"]
        ),
        "board_area_median_px": round(board_median, 1),
        "board_area_max_relative_deviation": round(max(board_deviation.values()), 6),
        "special_semantic_binding": {
            "P029": (
                "The only reviewed green contour is bound to the manifest-specified blue "
                "cylinder. Its automatic colour vote is unknown because the boundary contour "
                "contains both cylinder and baseplate pixels."
            )
        },
        "automatic_errors": errors,
        "contact_sheet": str(CONTACT_SHEET.relative_to(ROOT)).replace("\\", "/"),
        "audit_csv": str(AUDIT_CSV.relative_to(ROOT)).replace("\\", "/"),
        "next_gate": "human_visual_confirmation_of_contact_sheet",
    }
    AUDIT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
