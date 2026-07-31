"""Train the frozen C1 YOLO segmentation pilot without opening its test split."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).parents[1]
PROTOCOL_PATH = ROOT / "config/c1_yolo_seg_pilot_frozen_2026-07-31.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol["status"] != "frozen_before_training":
        raise ValueError("C1 protocol is not frozen_before_training")

    dataset = protocol["dataset"]
    for key in ("yaml", "manifest", "summary", "audit"):
        path = resolve(dataset[key])
        actual = sha256(path)
        expected = dataset["sha256"][key]
        if actual != expected:
            raise ValueError(f"Frozen input hash changed for {key}: {actual} != {expected}")

    weights = resolve(protocol["model"]["initial_weights"])
    actual_weights_hash = sha256(weights)
    if actual_weights_hash != protocol["model"]["initial_weights_sha256"]:
        raise ValueError("Initial model weights no longer match the frozen protocol")

    if ultralytics.__version__ != protocol["software"]["ultralytics"]:
        raise ValueError("Ultralytics version changed after protocol freeze")
    if torch.__version__ != protocol["software"]["torch"]:
        raise ValueError("Torch version changed after protocol freeze")
    if torch.cuda.is_available():
        raise ValueError("Frozen pilot specifies CPU training, but CUDA is active")

    training = protocol["training"]
    project = resolve(training["output_project"])
    run_dir = project / training["run_name"]
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing frozen run: {run_dir}")
    project.mkdir(parents=True, exist_ok=True)

    seed = int(training["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    snapshot = {
        "schema_version": "c1_training_snapshot_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)).replace("\\", "/"),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "dataset_hashes_verified": True,
        "test_split_opened": False,
    }
    (project / "protocol_snapshot_before_training.json").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )

    augmentation = training["augmentations"]
    model = YOLO(str(weights))
    result = model.train(
        data=str(resolve(dataset["yaml"])),
        project=str(project),
        name=training["run_name"],
        exist_ok=False,
        device="cpu",
        seed=seed,
        deterministic=bool(training["deterministic"]),
        epochs=int(training["epochs"]),
        patience=int(training["patience"]),
        imgsz=int(training["image_size"]),
        batch=int(training["batch"]),
        workers=int(training["workers"]),
        optimizer=training["optimizer"],
        lr0=float(training["initial_learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        cos_lr=bool(training["cosine_learning_rate"]),
        freeze=int(training["freeze_layers"]),
        hsv_h=float(augmentation["hsv_h"]),
        hsv_s=float(augmentation["hsv_s"]),
        hsv_v=float(augmentation["hsv_v"]),
        degrees=float(augmentation["degrees"]),
        translate=float(augmentation["translate"]),
        scale=float(augmentation["scale"]),
        fliplr=float(augmentation["horizontal_flip_probability"]),
        flipud=float(augmentation["vertical_flip_probability"]),
        mosaic=float(augmentation["mosaic"]),
        mixup=float(augmentation["mixup"]),
        copy_paste=float(augmentation["copy_paste"]),
        amp=False,
        cache=False,
        plots=True,
        save=True,
        val=True,
        verbose=True,
    )

    best = run_dir / "weights/best.pt"
    last = run_dir / "weights/last.pt"
    summary = {
        "schema_version": "c1_yolo_seg_training_summary_v1",
        "status": "training_complete_test_still_embargoed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "test_split_opened": False,
        "save_dir": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
        "best_weights_sha256": sha256(best),
        "last_weights_sha256": sha256(last),
        "validation_metrics": {
            str(key): float(value) for key, value in result.results_dict.items()
        },
        "limitations": [
            "Validation contains only two upright objects.",
            "Validation metrics are pilot diagnostics, not final accuracy claims.",
            "Segmentation predicts object masks and identity, not orientation by itself."
        ],
    }
    (project / "c1_yolo_seg_training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
