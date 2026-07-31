"""Extract one audited aligned RGB-D frame from each frozen RealSense BAG."""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs


ROOT = Path(__file__).parents[1]
REVIEW = ROOT / "data/lab_2026-07-29/05_manual_review/realsense_recording_review.csv"
OUTPUT = ROOT / "data/lab_2026-07-29/realsense_rgbd_middle_v1"
MANIFEST = OUTPUT / "realsense_rgbd_middle_manifest.csv"
SUMMARY = OUTPUT / "realsense_rgbd_middle_summary.json"
TIME_PATTERN = re.compile(r"middle_(\d+(?:\.\d+)?)s_rgb\.jpg$")
FIELDS = (
    "recording_id",
    "case_group",
    "dataset_role",
    "recording_path",
    "requested_time_s",
    "actual_time_s",
    "rgb_path",
    "depth_npz_path",
    "depth_preview_path",
    "width",
    "height",
    "fps",
    "depth_scale_metres",
    "valid_depth_ratio",
    "fx",
    "fy",
    "ppx",
    "ppy",
    "distortion_model",
    "distortion_coefficients",
    "status",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ids",
        nargs="*",
        help="Optional recording IDs. Omit to extract every accepted BAG.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def middle_time(row: dict[str, str]) -> float:
    candidates = []
    for value in row["review_frame_paths"].split(";"):
        match = TIME_PATTERN.search(value.replace("\\", "/"))
        if match:
            candidates.append(float(match.group(1)))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one audited middle RGB time for {row['recording_id']}: {candidates}"
        )
    return candidates[0]


def save_png(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError(f"Cannot encode {path}")
    encoded.tofile(str(path))


def depth_preview(depth_raw: np.ndarray, scale: float) -> np.ndarray:
    metres = depth_raw.astype(np.float32) * scale
    valid = metres > 0
    preview = np.zeros((*depth_raw.shape, 3), dtype=np.uint8)
    if not valid.any():
        return preview
    near, far = np.percentile(metres[valid], [2, 98])
    normalized = np.zeros(depth_raw.shape, dtype=np.uint8)
    normalized[valid] = np.clip(
        255.0 * (metres[valid] - near) / max(far - near, 1e-6), 0, 255
    ).astype(np.uint8)
    preview = cv2.applyColorMap(255 - normalized, cv2.COLORMAP_TURBO)
    preview[~valid] = 0
    return preview


def extract(row: dict[str, str]) -> dict[str, Any]:
    recording_id = row["recording_id"]
    requested = middle_time(row)
    bag = ROOT / row["recording_path"]
    destination = OUTPUT / recording_id
    destination.mkdir(parents=True, exist_ok=True)
    rgb_path = destination / "middle_rgb.png"
    depth_path = destination / "middle_aligned_depth_raw.npz"
    preview_path = destination / "middle_aligned_depth_preview.png"

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(str(bag), repeat_playback=False)
    profile = pipeline.start(config)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)
    align = rs.align(rs.stream.color)
    try:
        playback.seek(timedelta(seconds=max(0.0, requested - 0.35)))
        selected = None
        actual = None
        for _ in range(120):
            frames = pipeline.wait_for_frames(10000)
            position = playback.get_position() / 1_000_000_000.0
            aligned = align.process(frames)
            colour = aligned.get_color_frame()
            depth = aligned.get_depth_frame()
            if colour and depth and position >= requested:
                selected = (colour, depth)
                actual = position
                break
        if selected is None or actual is None:
            raise RuntimeError(f"No aligned frame reached {requested:.3f} s")
        colour, depth = selected
        rgb = np.asanyarray(colour.get_data())
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        depth_raw = np.asanyarray(depth.get_data()).copy()
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        intrinsics = depth.get_profile().as_video_stream_profile().get_intrinsics()
        save_png(rgb_path, bgr)
        np.savez_compressed(
            depth_path,
            depth_raw=depth_raw,
            depth_scale_metres=np.float64(depth_scale),
        )
        save_png(preview_path, depth_preview(depth_raw, depth_scale))
        return {
            "recording_id": recording_id,
            "case_group": row["case_group"],
            "dataset_role": row["dataset_role"],
            "recording_path": row["recording_path"],
            "requested_time_s": f"{requested:.3f}",
            "actual_time_s": f"{actual:.6f}",
            "rgb_path": relative(rgb_path),
            "depth_npz_path": relative(depth_path),
            "depth_preview_path": relative(preview_path),
            "width": depth.get_width(),
            "height": depth.get_height(),
            "fps": colour.get_profile().as_video_stream_profile().fps(),
            "depth_scale_metres": f"{depth_scale:.9f}",
            "valid_depth_ratio": f"{float((depth_raw > 0).mean()):.6f}",
            "fx": f"{intrinsics.fx:.9f}",
            "fy": f"{intrinsics.fy:.9f}",
            "ppx": f"{intrinsics.ppx:.9f}",
            "ppy": f"{intrinsics.ppy:.9f}",
            "distortion_model": str(intrinsics.model),
            "distortion_coefficients": json.dumps(list(intrinsics.coeffs)),
            "status": "pass",
        }
    finally:
        pipeline.stop()


def main() -> None:
    args = parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for row in read_csv(REVIEW)
        if row["manual_recording_validity"] == "accept"
        and row["manual_truth_checked"] == "yes"
    ]
    if args.ids:
        wanted = set(args.ids)
        rows = [row for row in rows if row["recording_id"] in wanted]
        missing = wanted - {row["recording_id"] for row in rows}
        if missing:
            raise ValueError(f"Unknown or unaccepted recording IDs: {sorted(missing)}")

    existing = {row["recording_id"]: row for row in read_csv(MANIFEST)} if MANIFEST.exists() else {}
    for index, row in enumerate(rows, start=1):
        recording_id = row["recording_id"]
        current = existing.get(recording_id)
        if current and all(
            (ROOT / current[key]).exists()
            for key in ("rgb_path", "depth_npz_path", "depth_preview_path")
        ):
            print(f"{index}/{len(rows)} {recording_id}: existing", flush=True)
            continue
        print(f"{index}/{len(rows)} {recording_id}: extracting", flush=True)
        existing[recording_id] = extract(row)
        write_csv(MANIFEST, [existing[key] for key in sorted(existing)])

    complete = [existing[key] for key in sorted(existing)]
    summary = {
        "schema_version": "realsense_rgbd_middle_extract_v1",
        "status": "complete" if len(complete) == 55 else "partial",
        "extracted_recordings": len(complete),
        "expected_recordings": 55,
        "mean_valid_depth_ratio": (
            float(np.mean([float(row["valid_depth_ratio"]) for row in complete]))
            if complete
            else None
        ),
        "claim": (
            "Each NPZ stores raw aligned uint16 depth plus the recorded depth scale. "
            "Colourized depth PNGs are visual previews only."
        ),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
