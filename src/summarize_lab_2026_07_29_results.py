"""Summarise frozen July-29 component truth against one or more methods.

All primary metrics use the same accepted component denominator. Missing and
abstained predictions remain visible. Optional/supplementary recordings are
reported separately from the 42-recording primary held-out partition.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).absolute().parents[1]
DEFAULT_TRUTH_DIR = (
    PROJECT_ROOT / "data" / "lab_2026-07-29" / "06_frozen_ground_truth"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "lab_2026-07-29" / "final_metrics"

FIELD_SPECS = {
    "orientation": {
        "truth": "orientation",
        "prediction": "pred_orientation",
        "labels": [
            "upright",
            "upside_down",
            "on_side",
            "occluded_or_uncertain",
        ],
        "rejections": {
            "occluded_or_uncertain",
            "not_applicable",
            "missing_prediction",
        },
    },
    "target_relation": {
        "truth": "target_relation",
        "prediction": "pred_target_relation",
        "labels": [
            "inside_full",
            "boundary_overlap",
            "outside",
            "occluded_or_uncertain",
        ],
        "rejections": {
            "occluded_or_uncertain",
            "not_applicable",
            "missing_prediction",
        },
    },
    "action": {
        "truth": "expected_action",
        "prediction": "pred_component_action",
        "labels": [
            "ready_to_use",
            "flip_required",
            "rotate_or_reposition",
            "reposition_required",
            "inspect_again",
        ],
        "rejections": {"inspect_again", "not_applicable", "missing_prediction"},
    },
}

PREDICTION_ALIASES = {
    "intermediate_or_uncertain": "occluded_or_uncertain",
    "spatial_uncertain": "occluded_or_uncertain",
    "outside_near": "outside",
    "": "missing_prediction",
}

PARTITIONS = {
    "primary_held_out": {"primary_held_out_42"},
    "optional_compound": {"optional_compound_z43_z54"},
    "supplementary": {"supplementary_z55_z60"},
    "all_zed": {
        "primary_held_out_42",
        "optional_compound_z43_z54",
        "supplementary_z55_z60",
    },
}

SUMMARY_FIELDS = [
    "method",
    "partition",
    "field",
    "components",
    "correct",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "rejections",
    "rejection_rate",
    "accepted_components",
    "coverage",
    "accepted_correct",
    "accepted_accuracy",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip().lower()


def normalise_prediction(value: Any) -> str:
    cleaned = clean(value)
    return PREDICTION_ALIASES.get(cleaned, cleaned)


def prediction_key(row: dict[str, str]) -> tuple[str, str]:
    recording_id = clean(row.get("recording_id"))
    if not recording_id:
        recording_id = clean(row.get("scene_id"))
    colour = clean(row.get("component_colour"))
    return recording_id, colour


def truth_key(row: dict[str, str]) -> tuple[str, str]:
    return clean(row["recording_id"]), clean(row["component_colour"])


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def classification_metrics(
    expected: list[str],
    predicted: list[str],
    preferred_labels: Iterable[str],
    rejections: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, int]]]:
    if len(expected) != len(predicted):
        raise ValueError("Expected and predicted vectors have different lengths")
    labels = list(dict.fromkeys([*preferred_labels, *expected, *predicted]))
    confusion = {
        truth: {prediction: 0 for prediction in labels} for truth in labels
    }
    for truth, prediction in zip(expected, predicted):
        confusion[truth][prediction] += 1

    per_class: list[dict[str, Any]] = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[truth][label] for truth in labels if truth != label)
        fn = sum(confusion[label][prediction] for prediction in labels if prediction != label)
        support = sum(confusion[label].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "label": label,
                "support": support,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
            }
        )

    # Macro metrics use classes with ground-truth support. Unexpected predicted
    # labels remain in the confusion matrix and contribute false positives.
    supported = [row for row in per_class if row["support"] > 0]
    total = len(expected)
    correct = sum(truth == prediction for truth, prediction in zip(expected, predicted))
    rejected = [prediction in rejections for prediction in predicted]
    rejection_count = sum(rejected)
    accepted_indices = [index for index, flag in enumerate(rejected) if not flag]
    accepted_correct = sum(
        expected[index] == predicted[index] for index in accepted_indices
    )
    metrics = {
        "components": total,
        "correct": correct,
        "accuracy": safe_ratio(correct, total),
        "macro_precision": round(
            sum(row["precision"] for row in supported) / len(supported), 6
        )
        if supported
        else None,
        "macro_recall": round(
            sum(row["recall"] for row in supported) / len(supported), 6
        )
        if supported
        else None,
        "macro_f1": round(
            sum(row["f1"] for row in supported) / len(supported), 6
        )
        if supported
        else None,
        "rejections": rejection_count,
        "rejection_rate": safe_ratio(rejection_count, total),
        "accepted_components": len(accepted_indices),
        "coverage": safe_ratio(len(accepted_indices), total),
        "accepted_correct": accepted_correct,
        "accepted_accuracy": safe_ratio(accepted_correct, len(accepted_indices)),
    }
    return metrics, per_class, confusion


def load_prediction_index(
    path: Path,
) -> tuple[dict[tuple[str, str], dict[str, str]], list[str]]:
    rows = read_csv(path)
    index: dict[tuple[str, str], dict[str, str]] = {}
    duplicates: list[str] = []
    for row in rows:
        key = prediction_key(row)
        if not all(key):
            raise ValueError(f"Prediction row has no recording/colour key: {row}")
        if key in index:
            duplicates.append("/".join(key))
        index[key] = row
    if duplicates:
        raise ValueError(f"Duplicate prediction keys in {path}: {sorted(set(duplicates))}")
    return index, ["/".join(key) for key in index]


def evaluate_method(
    method: str,
    truth_rows: list[dict[str, str]],
    prediction_path: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    predictions, prediction_keys = load_prediction_index(prediction_path)
    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    confusion_output: dict[str, Any] = {}

    eligible_truth = [
        row
        for row in truth_rows
        if clean(row.get("include_in_evaluation")) == "yes"
    ]
    truth_keys = {truth_key(row) for row in eligible_truth}
    extras = sorted(set(prediction_keys).difference("/".join(key) for key in truth_keys))

    for partition, roles in PARTITIONS.items():
        partition_truth = [
            row for row in eligible_truth if row["dataset_role"] in roles
        ]
        field_vectors: dict[str, tuple[list[str], list[str]]] = {}
        exact_matches = 0
        exact_components = 0
        for row in partition_truth:
            key = truth_key(row)
            prediction = predictions.get(key)
            all_match = True
            comparison = {
                "method": method,
                "partition": partition,
                "recording_id": row["recording_id"],
                "component_colour": row["component_colour"],
                "dataset_role": row["dataset_role"],
                "visibility": row["visibility"],
                "confidence": row["confidence"],
            }
            exact_applicable = True
            for field, spec in FIELD_SPECS.items():
                truth_value = clean(row[spec["truth"]])
                predicted_value = (
                    normalise_prediction(prediction.get(spec["prediction"]))
                    if prediction
                    else "missing_prediction"
                )
                comparison[f"truth_{field}"] = truth_value
                comparison[f"pred_{field}"] = predicted_value
                if truth_value == "not_applicable":
                    comparison[f"match_{field}"] = "not_scored"
                    exact_applicable = False
                    continue
                field_vectors.setdefault(field, ([], []))[0].append(truth_value)
                field_vectors[field][1].append(predicted_value)
                comparison[f"match_{field}"] = (
                    "yes" if truth_value == predicted_value else "no"
                )
                all_match = all_match and truth_value == predicted_value
            comparison["all_fields_match"] = (
                ("yes" if all_match else "no")
                if exact_applicable
                else "not_scored"
            )
            comparison_rows.append(comparison)
            if exact_applicable:
                exact_components += 1
                exact_matches += all_match

        for field, (expected, predicted) in field_vectors.items():
            spec = FIELD_SPECS[field]
            metrics, per_class, confusion = classification_metrics(
                expected,
                predicted,
                spec["labels"],
                spec["rejections"],
            )
            summary_rows.append(
                {"method": method, "partition": partition, "field": field, **metrics}
            )
            for row in per_class:
                per_class_rows.append(
                    {"method": method, "partition": partition, "field": field, **row}
                )
            confusion_output[f"{method}/{partition}/{field}"] = confusion

        denominator = exact_components
        summary_rows.append(
            {
                "method": method,
                "partition": partition,
                "field": "all_fields_exact",
                "components": denominator,
                "correct": exact_matches,
                "accuracy": safe_ratio(exact_matches, denominator),
                "macro_precision": "",
                "macro_recall": "",
                "macro_f1": "",
                "rejections": "",
                "rejection_rate": "",
                "accepted_components": "",
                "coverage": "",
                "accepted_correct": "",
                "accepted_accuracy": "",
            }
        )

    diagnostics = {
        "prediction_file": str(prediction_path),
        "prediction_rows": len(predictions),
        "eligible_truth_rows": len(eligible_truth),
        "extra_prediction_keys_not_in_accepted_truth": extras,
        "missing_primary_prediction_rows": sum(
            prediction_key is None
            for prediction_key in (
                predictions.get(truth_key(row))
                for row in eligible_truth
                if row["dataset_role"] == "primary_held_out_42"
            )
        ),
    }
    return summary_rows, per_class_rows, comparison_rows, {
        "confusion_matrices": confusion_output,
        "diagnostics": diagnostics,
    }


def parse_method(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=prediction.csv")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Use NAME=prediction.csv")
    return name.strip(), Path(path.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth-dir", type=Path, default=DEFAULT_TRUTH_DIR)
    parser.add_argument("--method", action="append", type=parse_method, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    truth_path = args.truth_dir.absolute() / "zed_component_ground_truth.csv"
    if not truth_path.is_file():
        raise FileNotFoundError(truth_path)
    truth_rows = read_csv(truth_path)
    output_dir = args.output_dir.absolute()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summary: list[dict[str, Any]] = []
    all_per_class: list[dict[str, Any]] = []
    all_comparisons: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "schema_version": "lab_2026-07-29_metrics_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "truth_file": str(truth_path),
        "partition_policy": {
            partition: sorted(roles) for partition, roles in PARTITIONS.items()
        },
        "methods": {},
    }
    for method, path in args.method:
        prediction_path = path.absolute()
        summary, per_class, comparisons, details = evaluate_method(
            method, truth_rows, prediction_path
        )
        all_summary.extend(summary)
        all_per_class.extend(per_class)
        all_comparisons.extend(comparisons)
        report["methods"][method] = details

    write_csv(output_dir / "metric_summary.csv", all_summary)
    write_csv(output_dir / "per_class_metrics.csv", all_per_class)
    write_csv(output_dir / "component_comparisons.csv", all_comparisons)
    report["metric_summary"] = all_summary
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(all_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
