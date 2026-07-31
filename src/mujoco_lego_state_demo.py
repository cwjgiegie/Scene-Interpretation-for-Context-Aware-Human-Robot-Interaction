from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco

from lego_task_readiness_baseline import load_label_map, predict, write_csv


DEFAULT_MODEL = Path("sim/mujoco/ur10e_lego_state_readiness_scene.xml")
DEFAULT_LABELS = Path("config/lego_state_decision_labels.csv")
DEFAULT_OUTPUT_DIR = Path("evaluation/mujoco_lego_state_readiness")

MANUAL_EXPECTED = {
    "brick_upright": ("upright_ready", "ready_to_use"),
    "brick_upside_down": ("upside_down", "flip_required"),
    "brick_on_side": ("on_side", "rotate_or_reposition"),
    "brick_outside_target": ("outside_target_area", "reposition_required"),
}


def body_id(model: mujoco.MjModel, name: str) -> int:
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body < 0:
        raise ValueError(f"Body not found in MuJoCo model: {name}")
    return body


def target_bounds(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    body = body_id(model, "target_assembly_area")
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "target_area_marker"
    )
    if geom < 0:
        raise ValueError("Geom not found in MuJoCo model: target_area_marker")

    center_x, center_y = (float(value) for value in data.xpos[body][:2])
    half_x, half_y = (float(value) for value in model.geom_size[geom][:2])
    return {
        "x_min": center_x - half_x,
        "x_max": center_x + half_x,
        "y_min": center_y - half_y,
        "y_max": center_y + half_y,
    }


def target_status(x: float, y: float, bounds: dict[str, float]) -> str:
    inside = (
        bounds["x_min"] <= x <= bounds["x_max"]
        and bounds["y_min"] <= y <= bounds["y_max"]
    )
    return "inside" if inside else "outside"


def local_z_alignment(data: mujoco.MjData, body: int) -> float:
    rotation = data.xmat[body].reshape(3, 3)
    return float(rotation[2, 2])


def classify_state(z_alignment: float, area_status: str) -> str:
    if area_status == "outside":
        return "outside_target_area"
    if z_alignment >= 0.75:
        return "upright_ready"
    if z_alignment <= -0.75:
        return "upside_down"
    if abs(z_alignment) <= 0.35:
        return "on_side"
    return "occluded_or_uncertain"


def build_observation_rows(model_path: Path) -> list[dict[str, Any]]:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bounds = target_bounds(model, data)

    rows: list[dict[str, Any]] = []
    for frame_id, object_id in enumerate(MANUAL_EXPECTED):
        body = body_id(model, object_id)
        x, y, z = (float(value) for value in data.xpos[body])
        z_score = local_z_alignment(data, body)
        area_status = target_status(x, y, bounds)
        observed_state = classify_state(z_score, area_status)
        manual_state, manual_action = MANUAL_EXPECTED[object_id]

        rows.append(
            {
                "source_id": model_path.stem,
                "frame_id": frame_id,
                "time_s": 0.0,
                "object_id": object_id,
                "object_class": "lego_brick",
                "observed_state_label": observed_state,
                "target_area_status": area_status,
                "confidence": 0.95,
                "manual_state_label": manual_state,
                "manual_recommended_action": manual_action,
                "mujoco_x_m": round(x, 4),
                "mujoco_y_m": round(y, 4),
                "mujoco_z_m": round(z, 4),
                "local_z_alignment": round(z_score, 4),
                "notes": "Generated from the minimal MuJoCo Lego state-readiness scene.",
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal MuJoCo Lego state-readiness validation demo."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = build_observation_rows(args.model)
    label_map = load_label_map(args.labels)
    predictions, summary = predict(rows, label_map, args.confidence_threshold)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    observation_path = args.output_dir / "mujoco_lego_observations.csv"
    prediction_path = args.output_dir / "mujoco_lego_state_predictions.csv"
    summary_path = args.output_dir / "mujoco_lego_state_summary.json"

    write_csv(observation_path, rows)
    write_csv(prediction_path, predictions)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Saved MuJoCo observations: {observation_path}")
    print(f"Saved MuJoCo predictions: {prediction_path}")
    print(f"Saved MuJoCo summary: {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
