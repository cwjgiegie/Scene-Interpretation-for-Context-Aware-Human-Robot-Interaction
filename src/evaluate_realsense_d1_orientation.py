"""Evaluate the frozen interpretable RealSense D1 orientation rules."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


ROOT = Path(__file__).parents[1]
DEFAULT_PROTOCOL = (
    ROOT / "config/realsense_d1_orientation_pilot_frozen_2026-07-31.json"
)
LABELS = ("upright", "upside_down", "on_side")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def predict(row: dict[str, str]) -> str:
    if row["candidate_status"] != "detected":
        return "not_detected"
    colour = row["component_colour"]
    height = float(row["height_p95_mm"])
    dark = float(row["dark_ratio_within_mask"])
    if colour == "blue":
        if height < 27.022301:
            return "on_side"
        if height > 42.770073:
            return "upside_down"
        return "upright"
    if colour == "red":
        if height > 29.827385:
            return "on_side"
        if dark < 0.056500:
            return "upside_down"
        return "upright"
    if colour == "yellow":
        if height > 27.047649:
            return "on_side"
        if dark < 0.220500:
            return "upside_down"
        return "upright"
    raise ValueError(f"Unsupported colour: {colour}")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(matrix: np.ndarray, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(6.2, 5.4))
    image = axis.imshow(matrix, cmap="Blues", vmin=0)
    axis.set_xticks(range(len(LABELS)), LABELS, rotation=25, ha="right")
    axis.set_yticks(range(len(LABELS)), LABELS)
    axis.set_xlabel("Predicted orientation")
    axis.set_ylabel("Ground-truth orientation")
    axis.set_title("RealSense D1 orientation confusion matrix")
    for row in range(len(LABELS)):
        for column in range(len(LABELS)):
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    features = args.features.resolve()
    protocol_path = args.protocol.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {output}")
    output.mkdir(parents=True)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    rows = [
        row
        for row in read_csv(features)
        if row["split"] == args.split and row["primary_clear_static"] == "True"
    ]
    if not rows:
        raise RuntimeError(f"No primary rows for split={args.split}: {features}")

    predictions = []
    truth = []
    predicted = []
    for row in rows:
        label = row["orientation"]
        prediction = predict(row)
        truth.append(label)
        predicted.append(prediction)
        predictions.append(
            {
                "recording_id": row["recording_id"],
                "component_id": row["component_id"],
                "component_colour": row["component_colour"],
                "truth_orientation": label,
                "predicted_orientation": prediction,
                "correct": prediction == label,
                "candidate_status": row["candidate_status"],
                "height_p95_mm": row["height_p95_mm"],
                "dark_ratio_within_mask": row["dark_ratio_within_mask"],
            }
        )

    detected = sum(value != "not_detected" for value in predicted)
    accuracy = accuracy_score(truth, predicted)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=LABELS, zero_division=0
    )
    matrix = confusion_matrix(truth, predicted, labels=LABELS)
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(LABELS)
    }
    gates = protocol["decision_gate"]
    gate_results = {
        "candidate_coverage": detected / len(rows)
        >= gates["minimum_test_candidate_coverage"],
        "orientation_accuracy": accuracy
        >= gates["minimum_test_orientation_accuracy"],
        "orientation_macro_f1": float(np.mean(f1))
        >= gates["minimum_test_orientation_macro_f1"],
    }
    summary = {
        "schema_version": "realsense_d1_orientation_evaluation_v1",
        "split": args.split,
        "scope": protocol["scope"],
        "features_path": str(features),
        "features_sha256": sha256(features),
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256(protocol_path),
        "primary_components": len(rows),
        "detected_candidates": detected,
        "candidate_coverage": detected / len(rows),
        "orientation_accuracy": float(accuracy),
        "orientation_macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix": matrix.tolist(),
        "decision_gate_applies": args.split == "test",
        "gate_results": gate_results if args.split == "test" else None,
        "overall_gate_passed": all(gate_results.values()) if args.split == "test" else None,
    }
    write_csv(
        output / "predictions.csv",
        predictions,
        [
            "recording_id",
            "component_id",
            "component_colour",
            "truth_orientation",
            "predicted_orientation",
            "correct",
            "candidate_status",
            "height_p95_mm",
            "dark_ratio_within_mask",
        ],
    )
    write_csv(
        output / "confusion_matrix.csv",
        [
            {"truth_orientation": label, **dict(zip(LABELS, matrix[index].tolist()))}
            for index, label in enumerate(LABELS)
        ],
        ["truth_orientation", *LABELS],
    )
    save_confusion_matrix(matrix, output / "confusion_matrix.png")
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
