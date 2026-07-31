"""Evaluate frozen C1 segmentation weights with one-to-one mask matching."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).parents[1]
PROTOCOL_PATH = ROOT / "config/c1_yolo_seg_pilot_frozen_2026-07-31.json"
TRAINING_SUMMARY_PATH = (
    ROOT / "evaluation/c1_yolo_seg_pilot_v1/c1_yolo_seg_training_summary.json"
)
CLASS_NAMES = ("red_brick", "yellow_brick", "blue_cylinder")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def resolve(value: str) -> Path:
    path = Path(value.replace("\\", "/"))
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_image(path: Path, mode: int) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, mode)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection = int(np.logical_and(left, right).sum())
    union = int(np.logical_or(left, right).sum())
    return float(intersection / union) if union else 0.0


def greedy_match(iou: np.ndarray, threshold: float = 0.5) -> list[tuple[int, int, float]]:
    candidates = sorted(
        (
            (float(iou[truth_index, pred_index]), truth_index, pred_index)
            for truth_index in range(iou.shape[0])
            for pred_index in range(iou.shape[1])
        ),
        reverse=True,
    )
    used_truth: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for score, truth_index, pred_index in candidates:
        if score < threshold:
            break
        if truth_index in used_truth or pred_index in used_pred:
            continue
        used_truth.add(truth_index)
        used_pred.add(pred_index)
        matches.append((truth_index, pred_index, score))
    return sorted(matches)


def contours(mask: np.ndarray) -> list[np.ndarray]:
    found, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return found


def main() -> None:
    args = parse_args()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    training_summary = json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
    weights = ROOT / training_summary["save_dir"] / "weights/best.pt"
    if sha256(weights) != training_summary["best_weights_sha256"]:
        raise ValueError("Frozen best weights hash mismatch")

    output = ROOT / f"evaluation/c1_yolo_seg_pilot_v1/frozen_{args.split}_evaluation_v2"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen evaluation: {output}")
    overlays = output / "overlays"
    overlays.mkdir(parents=True)

    rows = [
        row
        for row in read_csv(resolve(protocol["dataset"]["manifest"]))
        if row["split"] == args.split
    ]
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(row)

    inference = protocol["frozen_inference"]
    model = YOLO(str(weights))
    object_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    total_predictions = 0
    total_matched = 0
    class_correct = 0
    matched_ious: list[float] = []

    for sample_id, truth_rows in sorted(grouped.items()):
        image_path = resolve(truth_rows[0]["dataset_image_path"])
        image = read_image(image_path, cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        truth_masks = [
            read_image(resolve(row["reviewed_mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
            for row in truth_rows
        ]
        result = model.predict(
            source=str(image_path),
            imgsz=int(protocol["training"]["image_size"]),
            conf=float(inference["confidence_threshold"]),
            iou=float(inference["iou_threshold"]),
            max_det=int(inference["maximum_detections"]),
            device="cpu",
            retina_masks=True,
            verbose=False,
        )[0]

        pred_classes = (
            result.boxes.cls.cpu().numpy().astype(int).tolist()
            if result.boxes is not None
            else []
        )
        pred_confidences = (
            result.boxes.conf.cpu().numpy().tolist() if result.boxes is not None else []
        )
        pred_masks: list[np.ndarray] = []
        if result.masks is not None:
            for tensor in result.masks.data.cpu().numpy():
                mask = tensor > 0.5
                if mask.shape != (height, width):
                    mask = cv2.resize(
                        mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
                    ) > 0
                pred_masks.append(mask)
        if len(pred_masks) != len(pred_classes):
            raise ValueError(f"Prediction box/mask count mismatch for {sample_id}")

        iou_matrix = np.zeros((len(truth_masks), len(pred_masks)), dtype=float)
        for truth_index, truth_mask in enumerate(truth_masks):
            for pred_index, pred_mask in enumerate(pred_masks):
                iou_matrix[truth_index, pred_index] = mask_iou(truth_mask, pred_mask)
        matches = greedy_match(iou_matrix, threshold=0.5)
        truth_to_prediction = {
            truth_index: (pred_index, score)
            for truth_index, pred_index, score in matches
        }
        matched_prediction_indices = {pred_index for _, pred_index, _ in matches}
        total_predictions += len(pred_masks)
        total_matched += len(matches)

        overlay = image.copy()
        for truth_index, (row, truth_mask) in enumerate(zip(truth_rows, truth_masks)):
            cv2.drawContours(overlay, contours(truth_mask), -1, (0, 255, 0), 2)
            match = truth_to_prediction.get(truth_index)
            if match is None:
                predicted_class = "absent"
                confidence = None
                score = 0.0
                matched = False
                correct = False
            else:
                pred_index, score = match
                predicted_class = CLASS_NAMES[pred_classes[pred_index]]
                confidence = float(pred_confidences[pred_index])
                matched = True
                correct = predicted_class == row["object_class"]
                matched_ious.append(score)
                class_correct += int(correct)
            object_rows.append(
                {
                    "split": args.split,
                    "sample_id": sample_id,
                    "object_instance_id": row["object_instance_id"],
                    "true_class": row["object_class"],
                    "orientation_label_metadata_only": row["orientation_label"],
                    "matched_at_mask_iou_0_5": matched,
                    "predicted_class": predicted_class,
                    "class_correct_if_matched": correct if matched else "",
                    "confidence": round(confidence, 6) if confidence is not None else "",
                    "mask_iou": round(score, 6),
                }
            )

        for pred_index, pred_mask in enumerate(pred_masks):
            cv2.drawContours(overlay, contours(pred_mask), -1, (0, 0, 255), 2)
            prediction_rows.append(
                {
                    "split": args.split,
                    "sample_id": sample_id,
                    "prediction_index": pred_index,
                    "predicted_class": CLASS_NAMES[pred_classes[pred_index]],
                    "confidence": round(float(pred_confidences[pred_index]), 6),
                    "matched_at_mask_iou_0_5": pred_index in matched_prediction_indices,
                    "scoring_status": (
                        "matched_scored"
                        if pred_index in matched_prediction_indices
                        else "unmatched_unscored_partial_annotation"
                    ),
                }
            )

        cv2.putText(
            overlay,
            "green=reviewed truth; red=C1 prediction",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        success, encoded = cv2.imencode(".png", overlay)
        if not success:
            raise RuntimeError(f"Cannot encode overlay for {sample_id}")
        encoded.tofile(str(overlays / f"{sample_id}_overlay.png"))

    truth_count = len(object_rows)
    unmatched_unscored = total_predictions - total_matched
    object_recall = total_matched / truth_count if truth_count else 0.0
    class_accuracy = class_correct / total_matched if total_matched else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    gate = protocol["decision_gates"]["c1a_segmentation_pilot"]
    passed = (
        object_recall >= float(gate["minimum_test_object_recall"])
        and class_accuracy >= float(gate["minimum_test_class_accuracy_on_matched_objects"])
        and mean_iou >= float(gate["minimum_test_mean_mask_iou_on_matched_objects"])
    )
    summary = {
        "schema_version": "c1_yolo_seg_frozen_evaluation_v2",
        "status": "pilot_gate_passed" if passed else "pilot_gate_rejected",
        "split": args.split,
        "test_split_opened": args.split == "test",
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "weights_sha256": sha256(weights),
        "images": len(grouped),
        "ground_truth_objects": truth_count,
        "predictions": total_predictions,
        "matched_objects_iou_at_least_0_5": total_matched,
        "unmatched_predictions_unscored": unmatched_unscored,
        "false_positive_predictions": None,
        "object_recall": round(object_recall, 6),
        "object_precision": None,
        "matched_class_accuracy": round(class_accuracy, 6),
        "matched_mean_mask_iou": round(mean_iou, 6),
        "gate_thresholds": gate,
        "pilot_gate_passed": passed,
        "interpretation": (
            "This is a small-sample segmentation feasibility result. It does not measure "
            "orientation accuracy or establish population-level generalisation."
        ),
        "partial_annotation_note": (
            "Only requested target instances were annotated. Unmatched predictions can be "
            "real unlabelled LEGO distractors, so false positives and precision are not estimable."
        ),
    }
    with (output / "object_matches.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(object_rows[0]))
        writer.writeheader()
        writer.writerows(object_rows)
    with (output / "predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
