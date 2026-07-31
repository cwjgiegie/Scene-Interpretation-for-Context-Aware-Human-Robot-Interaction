"""Freeze reviewed July-29 truth and setup calibration into a hashed snapshot.

The command refuses to write outputs unless the strict human-truth gate is
READY and the changed-camera ZED calibration has been manually approved. It
does not import or run Method A, Method B, or a learned model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from validate_lab_2026_07_29_ground_truth import validate_review_root


PROJECT_ROOT = Path(__file__).absolute().parents[1]
DEFAULT_REVIEW_ROOT = (
    PROJECT_ROOT / "data" / "lab_2026-07-29" / "05_manual_review"
)
DEFAULT_CALIBRATION = (
    PROJECT_ROOT / "config" / "lab_2026_07_29_zed_setup_calibration.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "lab_2026-07-29" / "06_frozen_ground_truth"
)

RECORDING_OUTPUT_FIELDS = [
    "recording_id",
    "sensor",
    "dataset_role",
    "case_group",
    "recording_path",
    "recording_validity",
    "include_in_evaluation",
    "actual_summary",
    "conditions",
    "dynamic_windows",
    "confidence",
    "notes",
]

COMPONENT_OUTPUT_FIELDS = [
    "recording_id",
    "component_id",
    "sensor",
    "dataset_role",
    "planned_component_colour",
    "component_colour",
    "orientation",
    "target_relation",
    "target_scope",
    "expected_action",
    "secondary_correction",
    "visibility",
    "confidence",
    "include_in_evaluation",
    "notes",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def final_recording_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for row in rows:
        validity = clean(row["manual_recording_validity"]).lower()
        output.append(
            {
                "recording_id": row["recording_id"],
                "sensor": row["sensor"],
                "dataset_role": row["dataset_role"],
                "case_group": row["case_group"],
                "recording_path": row["recording_path"],
                "recording_validity": validity,
                "include_in_evaluation": "yes" if validity == "accept" else "no",
                "actual_summary": clean(row["manual_actual_summary"]),
                "conditions": clean(row["manual_conditions"]),
                "dynamic_windows": clean(row["manual_dynamic_windows"]),
                "confidence": clean(row["manual_confidence"]).lower(),
                "notes": clean(row["manual_notes"]),
            }
        )
    return sorted(output, key=lambda row: row["recording_id"])


def final_component_rows(
    rows: list[dict[str, str]],
    recording_validity: dict[str, str],
) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for row in rows:
        validity = recording_validity[row["recording_id"]]
        manual_relation = clean(row["manual_relation"]).lower()
        # outside_near means this is a task target close enough to score. The
        # evaluated spatial class remains the supervisor-facing class outside.
        relation = "outside" if manual_relation == "outside_near" else manual_relation
        target_scope = "near_boundary" if manual_relation == "outside_near" else "task_target"
        semantic_complete = all(
            clean(row[field])
            for field in (
                "manual_colour",
                "manual_orientation",
                "manual_relation",
                "manual_action",
                "manual_visibility",
            )
        )
        include = validity == "accept" and semantic_complete
        output.append(
            {
                "recording_id": row["recording_id"],
                "component_id": row["component_id"],
                "sensor": row["sensor"],
                "dataset_role": row["dataset_role"],
                "planned_component_colour": clean(row["planned_colour"]).lower(),
                "component_colour": clean(row["manual_colour"]).lower(),
                "orientation": clean(row["manual_orientation"]).lower(),
                "target_relation": relation,
                "target_scope": target_scope,
                "expected_action": clean(row["manual_action"]).lower(),
                "secondary_correction": clean(row["manual_secondary_correction"]).lower(),
                "visibility": clean(row["manual_visibility"]).lower(),
                "confidence": clean(row["manual_confidence"]).lower(),
                "include_in_evaluation": "yes" if include else "no",
                "notes": clean(row["manual_notes"]),
            }
        )
    return sorted(output, key=lambda row: (row["recording_id"], row["component_id"]))


def validate_calibration(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Approved setup calibration is missing: {path}")
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if calibration.get("schema_version") != "lab_2026-07-29_zed_setup_calibration_v1":
        raise ValueError("Unexpected setup calibration schema")
    if calibration.get("manual_approved") is not True:
        raise ValueError("Setup calibration has not been manually approved")
    board = calibration.get("board_points_normalized")
    fixtures = calibration.get("blue_fixture_polygons_normalized")
    if not isinstance(board, list) or len(board) != 4:
        raise ValueError("Approved calibration must contain four board points")
    if not isinstance(fixtures, list) or len(fixtures) != 2:
        raise ValueError("Approved calibration must contain two fixture polygons")
    return calibration


def freeze(
    review_root: Path,
    calibration_path: Path,
    output_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    gate = validate_review_root(review_root)
    if gate["status"] != "ready":
        raise RuntimeError(
            "Ground-truth gate is not ready: "
            f"status={gate['status']} errors={gate['error_count']} "
            f"incomplete={gate['incomplete_count']}"
        )
    validate_calibration(calibration_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "freeze_manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(
            f"Frozen snapshot already exists: {manifest_path}. "
            "Use --force only when intentionally replacing an unanalysed snapshot."
        )

    source_tables = [
        "zed_recording_review.csv",
        "zed_component_truth_review.csv",
        "realsense_recording_review.csv",
        "realsense_component_truth_review.csv",
    ]
    generated: list[Path] = []
    counts: dict[str, int] = {}
    for sensor in ("zed", "realsense"):
        source_recordings = read_csv(review_root / f"{sensor}_recording_review.csv")
        recording_rows = final_recording_rows(source_recordings)
        validity = {
            row["recording_id"]: row["recording_validity"] for row in recording_rows
        }
        component_rows = final_component_rows(
            read_csv(review_root / f"{sensor}_component_truth_review.csv"),
            validity,
        )
        recording_output = output_dir / f"{sensor}_recording_ground_truth.csv"
        component_output = output_dir / f"{sensor}_component_ground_truth.csv"
        write_csv(recording_output, RECORDING_OUTPUT_FIELDS, recording_rows)
        write_csv(component_output, COMPONENT_OUTPUT_FIELDS, component_rows)
        generated.extend([recording_output, component_output])
        counts[f"{sensor}_recordings"] = len(recording_rows)
        counts[f"{sensor}_components"] = len(component_rows)
        counts[f"{sensor}_accepted_recordings"] = sum(
            row["include_in_evaluation"] == "yes" for row in recording_rows
        )
        counts[f"{sensor}_accepted_components"] = sum(
            row["include_in_evaluation"] == "yes" for row in component_rows
        )

    source_hashes = {
        table: sha256(review_root / table) for table in source_tables
    }
    manifest = {
        "schema_version": "lab_2026-07-29_frozen_ground_truth_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_blind": True,
        "truth_gate_status": "ready",
        "review_root": str(review_root),
        "source_table_sha256": source_hashes,
        "approved_calibration": str(calibration_path),
        "approved_calibration_sha256": sha256(calibration_path),
        "counts": counts,
        "output_sha256": {path.name: sha256(path) for path in generated},
        "evaluation_partition_policy": {
            "primary_held_out": "primary score",
            "optional_and_supplementary": "reported separately",
            "rejected_or_uncertain_recordings": "excluded with reason retained",
            "realsense": "sensor-quality study; not ZED fusion",
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(counts, indent=2))
    print(f"Frozen truth manifest: {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", type=Path, default=DEFAULT_REVIEW_ROOT)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    freeze(
        args.review_root.absolute(),
        args.calibration.absolute(),
        args.output_dir.absolute(),
        args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
