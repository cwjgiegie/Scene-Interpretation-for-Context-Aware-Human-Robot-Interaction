"""Validate prediction-blind human truth before the 2026-07-29 evaluation.

Exit codes:
    0: all required human truth is complete and structurally valid
    2: tables are structurally valid but human review is incomplete
    3: structural/data-integrity errors make the review package invalid

This script never imports or runs Method A, Method B, or a learned model.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVIEW_ROOT = (
    PROJECT_ROOT / "data" / "lab_2026-07-29" / "05_manual_review"
)

TABLE_SPECS = {
    "zed_recording_review.csv": {
        "kind": "recording",
        "sensor": "zed2i",
        "expected_rows": 60,
        "expected_roles": {
            "primary_held_out_42": 42,
            "optional_compound_z43_z54": 12,
            "supplementary_z55_z60": 6,
        },
    },
    "zed_component_truth_review.csv": {
        "kind": "component",
        "sensor": "zed2i",
        "expected_rows": 63,
    },
    "realsense_recording_review.csv": {
        "kind": "recording",
        "sensor": "realsense_d435i",
        "expected_rows": 55,
        "expected_roles": {
            "core_sensor_pilot_18": 18,
            "supplementary_sensor_challenge": 37,
        },
    },
    "realsense_component_truth_review.csv": {
        "kind": "component",
        "sensor": "realsense_d435i",
        "expected_rows": 64,
    },
}

RECORDING_FIELDS = {
    "recording_id",
    "sensor",
    "dataset_role",
    "recording_path",
    "review_frame_paths",
    "automated_open_status",
    "manual_recording_validity",
    "manual_actual_summary",
    "manual_dynamic_windows",
    "manual_confidence",
    "manual_notes",
    "manual_truth_checked",
}

COMPONENT_FIELDS = {
    "recording_id",
    "component_id",
    "sensor",
    "dataset_role",
    "manual_colour",
    "manual_orientation",
    "manual_relation",
    "manual_action",
    "manual_secondary_correction",
    "manual_visibility",
    "manual_confidence",
    "manual_notes",
    "manual_truth_checked",
}

VALID_RECORDING_VALIDITY = {"accept", "reject", "uncertain"}
VALID_COLOURS = {"red", "yellow", "blue", "occluded_or_uncertain"}
VALID_ORIENTATIONS = {
    "upright",
    "upside_down",
    "on_side",
    "occluded_or_uncertain",
    "not_applicable",
}
VALID_RELATIONS = {
    "inside_full",
    "boundary_overlap",
    "outside_near",
    "occluded_or_uncertain",
    "not_applicable",
}
VALID_ACTIONS = {
    "ready_to_use",
    "flip_required",
    "rotate_or_reposition",
    "reposition_required",
    "inspect_again",
    "not_applicable",
}
VALID_SECONDARY = {
    "",
    "flip_required",
    "rotate_or_reposition",
    "reposition_required",
    "inspect_again",
    "occluded_or_uncertain",
    "not_applicable",
}
VALID_VISIBILITY = {"clear", "partial", "occluded", "uncertain"}
VALID_CONFIDENCE = {"high", "medium", "low"}

DYNAMIC_RECORDINGS = {
    "Z59",
    "Z60",
    "F3_01_red_outside_overlap_inside_transition",
    "F3_02_red_outside_overlap_inside_transition_clean",
    "F3_03_red_outside_overlap_inside_transition_clean_repeat",
    "O1_red_half_occlusion_recovery",
    "T1_red_outside_overlap_inside_transition",
}


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def is_yes(value: Any) -> bool:
    return clean(value).lower() == "yes"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def add_missing(
    target: list[dict[str, str]], table: str, row_id: str, field: str, message: str
) -> None:
    target.append(
        {"table": table, "row_id": row_id, "field": field, "message": message}
    )


def check_allowed(
    *,
    value: str,
    allowed: set[str],
    table: str,
    row_id: str,
    field: str,
    incomplete: list[dict[str, str]],
    errors: list[dict[str, str]],
) -> None:
    if not value:
        add_missing(incomplete, table, row_id, field, "required manual field is blank")
    elif value not in allowed:
        add_missing(
            errors,
            table,
            row_id,
            field,
            f"invalid value {value!r}; allowed={sorted(allowed)}",
        )


def validate_recording_rows(
    *,
    table: str,
    rows: list[dict[str, str]],
    errors: list[dict[str, str]],
    incomplete: list[dict[str, str]],
    warnings: list[dict[str, str]],
) -> dict[str, str]:
    validity_by_id: dict[str, str] = {}
    for row in rows:
        row_id = clean(row.get("recording_id")) or "<blank-recording-id>"
        validity = clean(row.get("manual_recording_validity")).lower()
        validity_by_id[row_id] = validity

        source = Path(clean(row.get("recording_path")))
        if not source.is_file():
            add_missing(errors, table, row_id, "recording_path", "recording does not exist")
        if clean(row.get("automated_open_status")).lower() != "pass":
            add_missing(errors, table, row_id, "automated_open_status", "recording did not pass automated open check")

        frame_paths = [
            Path(part.strip())
            for part in clean(row.get("review_frame_paths")).split(";")
            if part.strip()
        ]
        if not frame_paths:
            add_missing(errors, table, row_id, "review_frame_paths", "no review frames are listed")
        for frame_path in frame_paths:
            if not frame_path.is_file():
                add_missing(errors, table, row_id, "review_frame_paths", f"missing review frame: {frame_path}")

        if not is_yes(row.get("manual_truth_checked")):
            add_missing(incomplete, table, row_id, "manual_truth_checked", "row has not been manually confirmed")
        check_allowed(
            value=validity,
            allowed=VALID_RECORDING_VALIDITY,
            table=table,
            row_id=row_id,
            field="manual_recording_validity",
            incomplete=incomplete,
            errors=errors,
        )
        if not clean(row.get("manual_actual_summary")):
            add_missing(incomplete, table, row_id, "manual_actual_summary", "actual scene summary is required")
        check_allowed(
            value=clean(row.get("manual_confidence")).lower(),
            allowed=VALID_CONFIDENCE,
            table=table,
            row_id=row_id,
            field="manual_confidence",
            incomplete=incomplete,
            errors=errors,
        )
        if validity in {"reject", "uncertain"} and not clean(row.get("manual_notes")):
            add_missing(incomplete, table, row_id, "manual_notes", f"{validity} recording requires a reason")
        if row_id in DYNAMIC_RECORDINGS and validity == "accept" and not clean(row.get("manual_dynamic_windows")):
            add_missing(incomplete, table, row_id, "manual_dynamic_windows", "accepted dynamic recording requires actual time windows")
        if row_id not in DYNAMIC_RECORDINGS and clean(row.get("manual_dynamic_windows")):
            add_missing(warnings, table, row_id, "manual_dynamic_windows", "time windows were entered for a recording not listed as dynamic")
    return validity_by_id


def validate_component_rows(
    *,
    table: str,
    rows: list[dict[str, str]],
    recording_validity: dict[str, str],
    errors: list[dict[str, str]],
    incomplete: list[dict[str, str]],
    warnings: list[dict[str, str]],
) -> None:
    for row in rows:
        recording_id = clean(row.get("recording_id")) or "<blank-recording-id>"
        component_id = clean(row.get("component_id")) or "<blank-component-id>"
        row_id = f"{recording_id}/{component_id}"
        if recording_id not in recording_validity:
            add_missing(errors, table, row_id, "recording_id", "component references an unknown recording")
            parent_validity = ""
        else:
            parent_validity = recording_validity[recording_id]

        if not is_yes(row.get("manual_truth_checked")):
            add_missing(incomplete, table, row_id, "manual_truth_checked", "row has not been manually confirmed")

        if parent_validity == "reject":
            if not clean(row.get("manual_notes")):
                add_missing(incomplete, table, row_id, "manual_notes", "component of a rejected recording requires a note")
            continue

        values = {
            "manual_colour": (VALID_COLOURS, clean(row.get("manual_colour")).lower()),
            "manual_orientation": (VALID_ORIENTATIONS, clean(row.get("manual_orientation")).lower()),
            "manual_relation": (VALID_RELATIONS, clean(row.get("manual_relation")).lower()),
            "manual_action": (VALID_ACTIONS, clean(row.get("manual_action")).lower()),
            "manual_visibility": (VALID_VISIBILITY, clean(row.get("manual_visibility")).lower()),
            "manual_confidence": (VALID_CONFIDENCE, clean(row.get("manual_confidence")).lower()),
        }
        for field, (allowed, value) in values.items():
            check_allowed(
                value=value,
                allowed=allowed,
                table=table,
                row_id=row_id,
                field=field,
                incomplete=incomplete,
                errors=errors,
            )

        secondary = clean(row.get("manual_secondary_correction")).lower()
        if secondary not in VALID_SECONDARY:
            add_missing(errors, table, row_id, "manual_secondary_correction", f"invalid value {secondary!r}; allowed={sorted(VALID_SECONDARY)}")

        orientation = values["manual_orientation"][1]
        relation = values["manual_relation"][1]
        action = values["manual_action"][1]
        visibility = values["manual_visibility"][1]
        uncertain = "occluded_or_uncertain" in {orientation, relation} or visibility in {"occluded", "uncertain"}
        if uncertain and action not in {"inspect_again", "not_applicable", ""}:
            add_missing(warnings, table, row_id, "manual_action", "uncertain/occluded evidence normally uses inspect_again; explain any exception in manual_notes")
        if uncertain and not clean(row.get("manual_notes")):
            add_missing(incomplete, table, row_id, "manual_notes", "uncertain or occluded component requires an explanation")


def duplicate_values(values: Iterable[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if value and count > 1)


def validate_review_root(review_root: Path) -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    incomplete: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    loaded: dict[str, list[dict[str, str]]] = {}
    table_counts: dict[str, int] = {}

    for table, spec in TABLE_SPECS.items():
        path = review_root / table
        if not path.is_file():
            add_missing(errors, table, "<table>", "path", "required table is missing")
            continue
        fields, rows = read_csv(path)
        loaded[table] = rows
        table_counts[table] = len(rows)
        required = RECORDING_FIELDS if spec["kind"] == "recording" else COMPONENT_FIELDS
        missing_fields = sorted(required.difference(fields))
        if missing_fields:
            add_missing(errors, table, "<header>", "fields", f"missing columns: {missing_fields}")
            continue
        if len(rows) != spec["expected_rows"]:
            add_missing(errors, table, "<table>", "row_count", f"expected {spec['expected_rows']} rows, found {len(rows)}")
        sensors = {clean(row.get("sensor")).lower() for row in rows}
        if sensors != {spec["sensor"]}:
            add_missing(errors, table, "<table>", "sensor", f"expected only {spec['sensor']!r}, found {sorted(sensors)}")
        if spec["kind"] == "recording":
            duplicates = duplicate_values(clean(row.get("recording_id")) for row in rows)
        else:
            duplicates = duplicate_values(
                f"{clean(row.get('recording_id'))}/{clean(row.get('component_id'))}"
                for row in rows
            )
        if duplicates:
            add_missing(errors, table, "<table>", "id", f"duplicate IDs: {duplicates}")
        expected_roles = spec.get("expected_roles")
        if expected_roles:
            actual_roles = dict(Counter(clean(row.get("dataset_role")) for row in rows))
            if actual_roles != expected_roles:
                add_missing(errors, table, "<table>", "dataset_role", f"expected {expected_roles}, found {actual_roles}")

    validity_maps: dict[str, dict[str, str]] = {}
    for sensor in ("zed", "realsense"):
        recording_table = f"{sensor}_recording_review.csv"
        rows = loaded.get(recording_table)
        if rows is None or any(item["table"] == recording_table and item["row_id"] == "<header>" for item in errors):
            continue
        validity_maps[sensor] = validate_recording_rows(
            table=recording_table,
            rows=rows,
            errors=errors,
            incomplete=incomplete,
            warnings=warnings,
        )

    for sensor in ("zed", "realsense"):
        component_table = f"{sensor}_component_truth_review.csv"
        rows = loaded.get(component_table)
        if rows is None or sensor not in validity_maps:
            continue
        validate_component_rows(
            table=component_table,
            rows=rows,
            recording_validity=validity_maps[sensor],
            errors=errors,
            incomplete=incomplete,
            warnings=warnings,
        )

    if errors:
        status = "invalid"
        exit_code = 3
    elif incomplete:
        status = "incomplete"
        exit_code = 2
    else:
        status = "ready"
        exit_code = 0

    return {
        "schema_version": "lab_2026-07-29_ground_truth_gate_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "review_root": str(review_root),
        "status": status,
        "exit_code": exit_code,
        "table_counts": table_counts,
        "error_count": len(errors),
        "incomplete_count": len(incomplete),
        "warning_count": len(warnings),
        "errors": errors,
        "incomplete": incomplete,
        "warnings": warnings,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", type=Path, default=DEFAULT_REVIEW_ROOT)
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional JSON output path. No report is written when omitted.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = validate_review_root(args.review_root.resolve())
    if args.report:
        report_path = args.report.resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"ground-truth gate: {result['status'].upper()}")
    print(f"errors={result['error_count']} incomplete={result['incomplete_count']} warnings={result['warning_count']}")
    for category in ("errors", "incomplete", "warnings"):
        items = result[category]
        if items:
            print(f"{category}: showing {min(10, len(items))}/{len(items)}")
            for item in items[:10]:
                print(f"  {item['table']} [{item['row_id']}] {item['field']}: {item['message']}")
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
