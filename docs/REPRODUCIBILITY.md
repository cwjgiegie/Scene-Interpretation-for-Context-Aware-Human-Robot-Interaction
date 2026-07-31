# Reproduction Guide

## What Is Included

- source code for simulation, Method A/B, C1a and RealSense D1;
- frozen label schemas, calibration metadata and component ground truth;
- frozen Method A/B predictions;
- final metrics, confusion matrices and failure tables;
- focused tests for geometry and temporal logic.

Raw SVO2/BAG recordings and full annotation canvases are excluded because they
are large laboratory artefacts. Consequently, the frozen metrics can be
recomputed from included truth/prediction tables, while complete sensor replay
requires the private raw archive and vendor SDKs.

## Environment

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional tracks:

```powershell
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-realsense.txt
python -m pip install -r requirements-mujoco.txt
```

For ZED SVO2 replay, install the matching Stereolabs ZED SDK and its generated
Python wheel. The wheel is platform/SDK specific and is not committed.

## Run Focused Tests

```powershell
python -m pytest -q
```

Tests that require `pyzed`, `pyrealsense2` or MuJoCo may be skipped or run in
their corresponding optional environment.

## Recompute Frozen Method A/B Metrics

```powershell
python src/summarize_lab_2026_07_29_results.py `
  --truth-dir ground_truth `
  --method method_a=results/zed_held_out/frozen_predictions/method_a_component_predictions.csv `
  --method method_b=results/zed_held_out/frozen_predictions/method_b_component_predictions.csv `
  --output-dir reproduced/zed_metrics

python src/plot_lab_2026_07_29_final_metrics.py `
  --input reproduced/zed_metrics/metrics.json `
  --output reproduced/zed_metrics/figures
```

Compare the regenerated outputs with `results/zed_held_out/final_metrics/`.

## RealSense D1 Evaluation

The evaluation stage accepts a component-feature CSV and a frozen protocol:

```powershell
python src/evaluate_realsense_d1_orientation.py `
  --features path/to/component_features.csv `
  --split test `
  --protocol configs/realsense_d1_orientation_pilot_frozen_2026-07-31.json `
  --output reproduced/realsense_test
```

The sensor extraction stage requires the original BAG recordings:

```powershell
python src/extract_realsense_middle_rgbd.py --help
python src/calibrate_realsense_support_plane.py
python src/extract_realsense_d1_component_features.py --help
```

## C1a Evaluation

Training/evaluation requires the reviewed image/mask dataset and Ultralytics:

```powershell
python src/build_c1_yolo_seg_pilot_dataset.py
python src/audit_c1_yolo_seg_pilot_dataset.py
python src/train_c1_yolo_seg_pilot.py
python src/evaluate_c1_yolo_seg_pilot.py --split test
```

The frozen protocol and retained summaries are included under `configs/` and
`results/c1_segmentation/`.

## Experimental Integrity

1. Split by recording family rather than individual frames.
2. Select thresholds and epochs using training/validation only.
3. Hash the protocol and relevant inputs before one-shot test evaluation.
4. Do not tune on the frozen test after inspection.
5. Record failures, rejection rate and unavailable evidence explicitly.
