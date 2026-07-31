"""Guarded Method A / frozen Method B V8.4 replay for the July-29 ZED set.

Without ``--execute`` this command performs only input/hash/configuration
checks. Expected colours come from the pre-recording plan stored in the frozen
snapshot; manual orientation/relation/action labels are never passed to either
method.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import pyzed.sl as sl

from analyze_method_b_v8_contact_footprint_real_zed import (
    analyse_run,
    calibrated_full_board_1080,
    write_csv,
)
from replay_method_a_rgb_lab_2026_07_21 import select_rgb_candidate


PROJECT_ROOT = Path(__file__).absolute().parents[1]
DEFAULT_TRUTH_DIR = (
    PROJECT_ROOT / "data" / "lab_2026-07-29" / "06_frozen_ground_truth"
)
DEFAULT_CALIBRATION = (
    PROJECT_ROOT / "config" / "lab_2026_07_29_zed_setup_calibration.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "lab_2026-07-29" / "frozen_replay"

ROLE_CHOICES = (
    "primary_held_out_42",
    "optional_compound_z43_z54",
    "supplementary_z55_z60",
)

LEGACY_BOUNDARY_CASE_GROUPS = {
    "R2",
    "R3",
    "R4",
    "upside_down_boundary_overlap",
    "upside_down_outside_near",
    "on_side_boundary_overlap",
    "on_side_outside_near",
    "boundary_dynamic",
}

DYNAMIC_RECORDING_IDS = {"Z59", "Z60"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def recording_source(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def verify_frozen_snapshot(truth_dir: Path) -> dict[str, Any]:
    manifest_path = truth_dir / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen truth manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "lab_2026-07-29_frozen_ground_truth_v1":
        raise ValueError("Unexpected frozen truth schema")
    if manifest.get("truth_gate_status") != "ready":
        raise ValueError("Frozen truth manifest is not marked ready")
    for name, expected_hash in manifest.get("output_sha256", {}).items():
        path = truth_dir / name
        if not path.is_file() or sha256(path) != expected_hash:
            raise RuntimeError(f"Frozen truth hash mismatch: {path}")
    return manifest


def load_calibration(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256(path) != manifest.get("approved_calibration_sha256"):
        raise RuntimeError("Approved calibration hash differs from the frozen snapshot")
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if calibration.get("manual_approved") is not True:
        raise ValueError("ZED setup calibration is not manually approved")
    if len(calibration.get("board_points_normalized", [])) != 4:
        raise ValueError("ZED setup calibration does not contain four board points")
    if len(calibration.get("board_boundary_polygon_normalized", [])) < 4:
        raise ValueError(
            "ZED setup calibration does not contain the observed board boundary polygon"
        )
    if len(calibration.get("blue_fixture_polygons_normalized", [])) != 2:
        raise ValueError("ZED setup calibration does not contain two fixture polygons")
    return calibration


def expected_colours_by_recording(
    component_rows: list[dict[str, str]],
) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for row in component_rows:
        colour = row.get("planned_component_colour", "").strip().lower()
        if not colour:
            raise ValueError(
                "Frozen component truth has no planned_component_colour; "
                "regenerate it with the current freeze script"
            )
        grouped.setdefault(row["recording_id"], [])
        if colour not in grouped[row["recording_id"]]:
            grouped[row["recording_id"]].append(colour)
    return {
        recording_id: tuple(colours) for recording_id, colours in grouped.items()
    }


def analyse_method_a_recording(
    recording: dict[str, str],
    colours: tuple[str, ...],
    board_points: tuple[tuple[float, float], ...],
    board_boundary_polygon_normalized: tuple[tuple[float, float], ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = recording_source(recording["recording_path"])
    init = sl.InitParameters()
    init.set_from_svo_file(str(source))
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE
    camera = sl.Camera()
    error = camera.open(init)
    if error != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Could not open {source}: {error}")
    try:
        frame_count = int(camera.get_svo_number_of_frames())
        fps = float(camera.get_camera_information().camera_configuration.fps)
        target_frame = frame_count // 2
        runtime = sl.RuntimeParameters()
        image = sl.Mat()
        for frame_id in range(frame_count):
            if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                break
            if frame_id != target_frame:
                continue
            camera.retrieve_image(image, sl.VIEW.LEFT)
            image_bgr = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
            board, board_box = calibrated_full_board_1080(
                image_bgr, board_points, board_boundary_polygon_normalized
            )
            components: list[dict[str, Any]] = []
            for colour in colours:
                if board_box is None:
                    prediction = {
                        "component_colour": colour,
                        "pred_present": "no",
                        "pred_orientation": "not_applicable",
                        "pred_target_relation": "not_applicable",
                        "pred_component_action": "inspect_again",
                        "orientation_reason": "scene-calibrated board was not found",
                    }
                else:
                    prediction = select_rgb_candidate(
                        image_bgr, board, board_box, colour
                    )
                components.append(
                    {
                        "recording_id": recording["recording_id"],
                        "dataset_role": recording["dataset_role"],
                        "case_group": recording["case_group"],
                        "run_id": source.stem,
                        "frame_id": frame_id,
                        "time_s": round(frame_id / fps, 3),
                        **prediction,
                    }
                )
            scene = {
                "recording_id": recording["recording_id"],
                "dataset_role": recording["dataset_role"],
                "case_group": recording["case_group"],
                "run_id": source.stem,
                "frame_count": frame_count,
                "fps": fps,
                "sampled_frames": 1,
                "board_found": "yes" if board_box is not None else "no",
            }
            return scene, components
        raise RuntimeError(f"Could not retrieve centre frame from {source}")
    finally:
        camera.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth-dir", type=Path, default=DEFAULT_TRUTH_DIR)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("method_a", "method_b"),
        default=("method_a", "method_b"),
    )
    parser.add_argument("--roles", nargs="+", choices=ROLE_CHOICES, default=ROLE_CHOICES)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--dynamic-sample-every", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    truth_dir = args.truth_dir.absolute()
    calibration_path = args.calibration.absolute()
    manifest = verify_frozen_snapshot(truth_dir)
    calibration = load_calibration(calibration_path, manifest)
    recordings = read_csv(truth_dir / "zed_recording_ground_truth.csv")
    components = read_csv(truth_dir / "zed_component_ground_truth.csv")
    expected_colours = expected_colours_by_recording(components)
    selected_roles = set(args.roles)
    recordings = [
        row
        for row in recordings
        if row["include_in_evaluation"] == "yes"
        and row["dataset_role"] in selected_roles
    ]
    if args.limit:
        recordings = recordings[: args.limit]
    sources = [recording_source(row["recording_path"]) for row in recordings]
    board_points = tuple(
        tuple(float(value) for value in point)
        for point in calibration["board_points_normalized"]
    )
    board_boundary_polygon = tuple(
        tuple(float(value) for value in point)
        for point in calibration["board_boundary_polygon_normalized"]
    )
    fixture_polygons = [
        fixture["points"]
        for fixture in calibration["blue_fixture_polygons_normalized"]
    ]

    print(
        json.dumps(
            {
                "status": "ready_to_execute" if args.execute else "preflight_only",
                "recordings": len(recordings),
                "roles": sorted(selected_roles),
                "methods": args.methods,
                "sources_verified": len(sources),
                "manual_truth_passed_to_methods": False,
                "expected_colours_source": "planned_component_colour",
            },
            indent=2,
        )
    )
    if not args.execute:
        print("No predictions were run. Add --execute only after the approved pre-flight.")
        return 0

    output_dir = args.output_dir.absolute()
    prediction_outputs = [
        output_dir / f"{method}_component_predictions.csv" for method in args.methods
    ]
    if not args.force and any(path.exists() for path in prediction_outputs):
        existing = [str(path) for path in prediction_outputs if path.exists()]
        raise FileExistsError(f"Prediction outputs already exist: {existing}")
    output_dir.mkdir(parents=True, exist_ok=True)

    replay_manifest: dict[str, Any] = {
        "schema_version": "lab_2026-07-29_frozen_replay_v1",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "truth_manifest_sha256": sha256(truth_dir / "freeze_manifest.json"),
        "calibration_sha256": sha256(calibration_path),
        "methods": args.methods,
        "roles": sorted(selected_roles),
        "recordings": len(recordings),
        "method_a": {
            "input": "one centre left RGB frame",
            "depth": False,
            "temporal_aggregation": False,
        },
        "method_b": {
            "version": "V8.4 frozen rules with approved scene calibration",
            "orientation_policy": "v8_2_red_height_gate",
            "blue_candidate_policy": "v8_4_dual_fixture_near_board_dark",
            "boundary_safety_mode": False,
            "static_sample_every": args.sample_every,
            "dynamic_sample_every": args.dynamic_sample_every,
        },
    }

    if "method_a" in args.methods:
        method_a_scenes: list[dict[str, Any]] = []
        method_a_components: list[dict[str, Any]] = []
        for index, recording in enumerate(recordings, start=1):
            print(f"[Method A {index:03d}/{len(recordings):03d}] {recording['recording_id']}")
            scene, predictions = analyse_method_a_recording(
                recording,
                expected_colours.get(recording["recording_id"], ()),
                board_points,
                board_boundary_polygon,
            )
            method_a_scenes.append(scene)
            method_a_components.extend(predictions)
        write_csv(output_dir / "method_a_scene_predictions.csv", method_a_scenes)
        write_csv(
            output_dir / "method_a_component_predictions.csv", method_a_components
        )

    if "method_b" in args.methods:
        method_b_scenes: list[dict[str, Any]] = []
        method_b_frames: list[dict[str, Any]] = []
        method_b_components: list[dict[str, Any]] = []
        method_b_output = output_dir / "method_b_artifacts"
        for index, recording in enumerate(recordings, start=1):
            source = recording_source(recording["recording_path"])
            recording_id = recording["recording_id"]
            print(f"[Method B {index:03d}/{len(recordings):03d}] {recording_id}")
            metadata = {
                "dataset": "lab_2026_07_29",
                "scene_id": recording_id,
                "expected_colours": expected_colours.get(recording_id, ()),
                "enable_physical_margin_override": recording["case_group"]
                in LEGACY_BOUNDARY_CASE_GROUPS,
                "orientation_policy": "v8_2_red_height_gate",
                "blue_candidate_policy": "v8_4_dual_fixture_near_board_dark",
                "board_points": board_points,
                "blue_fixture_polygons_normalized": fixture_polygons,
                "board_boundary_polygon_normalized": board_boundary_polygon,
                "boundary_review_margin_mm": None,
            }
            sample_every = (
                args.dynamic_sample_every
                if recording_id in DYNAMIC_RECORDING_IDS
                else args.sample_every
            )
            scene, frames, predictions = analyse_run(
                source, metadata, method_b_output, sample_every
            )
            scene.update(
                {
                    "recording_id": recording_id,
                    "dataset_role": recording["dataset_role"],
                    "case_group": recording["case_group"],
                }
            )
            for row in frames:
                row.update(
                    {
                        "recording_id": recording_id,
                        "dataset_role": recording["dataset_role"],
                        "case_group": recording["case_group"],
                    }
                )
            for row in predictions:
                row.update(
                    {
                        "recording_id": recording_id,
                        "dataset_role": recording["dataset_role"],
                        "case_group": recording["case_group"],
                    }
                )
            method_b_scenes.append(scene)
            method_b_frames.extend(frames)
            method_b_components.extend(predictions)
        write_csv(output_dir / "method_b_scene_predictions.csv", method_b_scenes)
        write_csv(output_dir / "method_b_frame_evidence.csv", method_b_frames)
        write_csv(
            output_dir / "method_b_component_predictions.csv", method_b_components
        )

    replay_manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    replay_manifest["invocation_methods"] = list(args.methods)
    replay_manifest["completed_method_outputs"] = [
        method
        for method in ("method_a", "method_b")
        if (output_dir / f"{method}_component_predictions.csv").is_file()
    ]
    replay_manifest["output_sha256"] = {
        path.name: sha256(path)
        for path in output_dir.glob("*.csv")
        if path.is_file()
    }
    (output_dir / "replay_manifest.json").write_text(
        json.dumps(replay_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Replay complete: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
