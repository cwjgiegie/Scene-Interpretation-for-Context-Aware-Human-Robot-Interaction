from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_LABELS = Path("config/lego_state_decision_labels.csv")
DEFAULT_INPUT = Path("data/lego_state_readiness/sample_observations.csv")
DEFAULT_OUTPUT_DIR = Path("evaluation/lego_state_readiness")

REQUIRED_COLUMNS = [
    "source_id",
    "frame_id",
    "time_s",
    "object_id",
    "object_class",
    "observed_state_label",
    "target_area_status",
    "confidence",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_label_map(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path)
    label_map = {row["state_label"]: row for row in rows}
    if "outside_target_area" not in label_map:
        raise ValueError("Label table must contain outside_target_area.")
    if "occluded_or_uncertain" not in label_map:
        raise ValueError("Label table must contain occluded_or_uncertain.")
    return label_map


def require_columns(rows: list[dict[str, str]], path: Path) -> None:
    if not rows:
        raise ValueError(f"No rows found in {path}.")
    missing = [column for column in REQUIRED_COLUMNS if column not in rows[0]]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {', '.join(missing)}")


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def choose_state(row: dict[str, str], confidence_threshold: float) -> str:
    observed = row.get("observed_state_label", "").strip()
    target_area_status = row.get("target_area_status", "").strip().lower()
    confidence = to_float(row.get("confidence", ""), 0.0)

    if confidence < confidence_threshold:
        return "occluded_or_uncertain"
    if observed == "occluded_or_uncertain":
        return "occluded_or_uncertain"
    if target_area_status == "outside":
        return "outside_target_area"
    return observed


def predict(
    rows: list[dict[str, str]],
    label_map: dict[str, dict[str, str]],
    confidence_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    state_confusion = Counter()
    decision_confusion = Counter()
    predicted_actions = Counter()

    for row in rows:
        predicted_state = choose_state(row, confidence_threshold)
        if predicted_state not in label_map:
            predicted_state = "occluded_or_uncertain"

        label = label_map[predicted_state]
        predicted_action = label["recommended_action"]
        predicted_actions[predicted_action] += 1

        manual_state = row.get("manual_state_label", "").strip()
        manual_action = row.get("manual_recommended_action", "").strip()
        state_match = ""
        decision_match = ""
        if manual_state:
            state_match = str(predicted_state == manual_state).lower()
            state_confusion[(manual_state, predicted_state)] += 1
        if manual_action:
            decision_match = str(predicted_action == manual_action).lower()
            decision_confusion[(manual_action, predicted_action)] += 1

        predictions.append(
            {
                "source_id": row.get("source_id", ""),
                "frame_id": row.get("frame_id", ""),
                "time_s": row.get("time_s", ""),
                "object_id": row.get("object_id", ""),
                "object_class": row.get("object_class", ""),
                "observed_state_label": row.get("observed_state_label", ""),
                "target_area_status": row.get("target_area_status", ""),
                "confidence": row.get("confidence", ""),
                "predicted_state_label": predicted_state,
                "predicted_recommended_action": predicted_action,
                "predicted_reason_code": label["reason_code"],
                "manual_state_label": manual_state,
                "manual_recommended_action": manual_action,
                "state_match": state_match,
                "decision_match": decision_match,
                "notes": row.get("notes", ""),
            }
        )

    labelled_state_rows = [row for row in predictions if row["state_match"]]
    labelled_decision_rows = [row for row in predictions if row["decision_match"]]
    state_matches = sum(row["state_match"] == "true" for row in labelled_state_rows)
    decision_matches = sum(row["decision_match"] == "true" for row in labelled_decision_rows)

    summary = {
        "input_rows": len(rows),
        "confidence_threshold": confidence_threshold,
        "labelled_state_rows": len(labelled_state_rows),
        "state_accuracy": round(state_matches / len(labelled_state_rows), 3)
        if labelled_state_rows
        else None,
        "labelled_decision_rows": len(labelled_decision_rows),
        "decision_accuracy": round(decision_matches / len(labelled_decision_rows), 3)
        if labelled_decision_rows
        else None,
        "predicted_action_counts": dict(predicted_actions),
        "state_confusion": {
            f"{actual}->{predicted}": count
            for (actual, predicted), count in state_confusion.items()
        },
        "decision_confusion": {
            f"{actual}->{predicted}": count
            for (actual, predicted), count in decision_confusion.items()
        },
    }
    return predictions, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Map observed Lego states to assembly-readiness decisions."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_csv(args.input)
    require_columns(rows, args.input)
    label_map = load_label_map(args.labels)
    predictions, summary = predict(rows, label_map, args.confidence_threshold)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output_dir / "lego_task_readiness_baseline_predictions.csv"
    summary_path = args.output_dir / "lego_task_readiness_baseline_summary.json"
    write_csv(prediction_path, predictions)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Saved predictions: {prediction_path}")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
