"""Render frozen July 29 Method A/B metrics without changing any predictions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INPUT = Path("results/zed_held_out/final_metrics/metrics.json")
OUTPUT = INPUT.parent / "figures"
METHODS = ("method_a", "method_b")
FIELD_TITLES = {
    "orientation": "Orientation",
    "target_relation": "Target relation",
    "action": "Primary action",
}


def readable(label: str) -> str:
    return label.replace("_", "\n")


def confusion(
    metrics: dict[str, object], method: str, partition: str, field: str
) -> tuple[list[str], np.ndarray]:
    key = f"{method}/{partition}/{field}"
    counts = metrics["methods"][method]["confusion_matrices"][key]
    labels = list(counts)
    for row in counts.values():
        labels.extend(label for label in row if label not in labels)
    labels = list(dict.fromkeys(labels))
    matrix = np.array(
        [[int(counts.get(actual, {}).get(predicted, 0)) for predicted in labels] for actual in labels],
        dtype=int,
    )
    return labels, matrix


def summary_row(
    metrics: dict[str, object], method: str, partition: str, field: str
) -> dict[str, object]:
    return next(
        row
        for row in metrics["metric_summary"]
        if row["method"] == method
        and row["partition"] == partition
        and row["field"] == field
    )


def save_matrix_csv(
    path: Path, labels: list[str], matrix: np.ndarray
) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ground_truth\\predicted", *labels])
        for label, row in zip(labels, matrix, strict=True):
            writer.writerow([label, *row.tolist()])


def render_pair(
    metrics: dict[str, object], partition: str, field: str, stem: str
) -> Path:
    matrices = [confusion(metrics, method, partition, field) for method in METHODS]
    maximum = max(int(matrix.max()) for _, matrix in matrices)
    figure, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)

    for axis, method, (labels, matrix) in zip(axes, METHODS, matrices, strict=True):
        result = summary_row(metrics, method, partition, field)
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(maximum, 1))
        macro_f1 = result.get("macro_f1")
        subtitle = f"accuracy {result['accuracy']:.2%}"
        if macro_f1 is not None:
            subtitle += f"; macro F1 {macro_f1:.2%}"
        subtitle += f"; rejection {result.get('rejection_rate', 0.0):.2%}"
        axis.set_title(f"{method.replace('_', ' ').title()}\n{subtitle}", fontsize=10)
        axis.set_xticks(range(len(labels)), [readable(label) for label in labels], rotation=35, ha="right")
        axis.set_yticks(range(len(labels)), [readable(label) for label in labels])
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("Ground-truth label")
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = int(matrix[row_index, column_index])
                axis.text(
                    column_index,
                    row_index,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > maximum * 0.55 else "black",
                )
        save_matrix_csv(
            OUTPUT / f"{stem}_{method}_counts.csv", labels, matrix
        )
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Component count")

    partition_title = {
        "primary_held_out": "Primary held-out set (42 components)",
        "optional_compound": "Optional compound set (12 components)",
    }[partition]
    figure.suptitle(f"{partition_title}: {FIELD_TITLES[field]}", fontsize=14)
    path = OUTPUT / f"{stem}.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def render_primary_summary(metrics: dict[str, object]) -> Path:
    fields = ("orientation", "target_relation", "action", "all_fields_exact")
    labels = ("Orientation", "Target relation", "Primary action", "Exact agreement")
    values = {
        method: [
            summary_row(metrics, method, "primary_held_out", field)["accuracy"]
            for field in fields
        ]
        for method in METHODS
    }
    positions = np.arange(len(fields))
    width = 0.36
    figure, axis = plt.subplots(figsize=(10, 5.8), constrained_layout=True)
    colours = ("#6b7280", "#0f766e")
    for index, method in enumerate(METHODS):
        bars = axis.bar(
            positions + (index - 0.5) * width,
            values[method],
            width,
            label=method.replace("_", " ").title(),
            color=colours[index],
        )
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in values[method]], padding=3)
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1.03)
    axis.set_ylabel("Accuracy")
    axis.set_title("July 29 primary held-out comparison (42 components)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    path = OUTPUT / "primary_held_out_method_a_b_summary.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global OUTPUT
    OUTPUT = args.output or args.input.parent / "figures"
    metrics = json.loads(args.input.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rendered = [
        render_primary_summary(metrics),
        render_pair(metrics, "primary_held_out", "orientation", "primary_orientation_confusion"),
        render_pair(metrics, "primary_held_out", "target_relation", "primary_relation_confusion"),
        render_pair(metrics, "primary_held_out", "action", "primary_action_confusion"),
        render_pair(metrics, "optional_compound", "orientation", "compound_orientation_confusion"),
    ]
    print("Rendered frozen-result figures:")
    for path in rendered:
        print(path)


if __name__ == "__main__":
    main()
