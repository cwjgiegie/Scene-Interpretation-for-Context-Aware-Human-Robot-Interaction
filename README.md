# Scene Interpretation for Context-Aware Human-Robot Interaction

[![Public evidence validation](https://github.com/cwjgiegie/Scene-Interpretation-for-Context-Aware-Human-Robot-Interaction/actions/workflows/ci.yml/badge.svg)](https://github.com/cwjgiegie/Scene-Interpretation-for-Context-Aware-Human-Robot-Interaction/actions/workflows/ci.yml)

An MSc robotics/computer-vision project that converts RGB/RGB-D observations of
a small known LEGO set into an object-centric scene state and an explainable
robot recommendation:

```text
detect object -> estimate orientation -> evaluate target-area relation
-> reason over uncertainty and time -> ready / flip / reposition / inspect again
```

The project studies a practical question: **how should a robot interpret a
visually ambiguous tabletop scene before attempting pick-and-place?** It
combines simulation, rule-based computer vision, physical geometry, temporal
confirmation, a small supervised segmentation pilot, and frozen laboratory
evaluation.

**Project status:** the agreed MSc engineering and experimental evidence scope
is complete. Final report writing and submission remain separate assessment
tasks; production deployment and open-world generalisation are outside the
validated scope.

![Method B boundary-overlap example](docs/assets/method_b_boundary_overlap.png)

## Why This Project Matters

A detector alone does not tell a robot whether a part is usable. The same object
may be upright, upside down, on its side, partly outside the task area, hidden by
another object, or visually uncertain. This project therefore treats scene
interpretation as a multi-field decision problem rather than a single bounding
box prediction.

The output for each component is structured as:

```text
identity + orientation + target relation + interaction state + recommended action
```

## System Overview

```mermaid
flowchart LR
    A["MuJoCo, ZED or RealSense input"] --> B["Object candidates"]
    B --> C["RGB appearance evidence"]
    B --> D["Depth and support-plane evidence"]
    B --> E["Contact footprint geometry"]
    C --> F["Object-centric scene state"]
    D --> F
    E --> F
    F --> G["Temporal and uncertainty gate"]
    G --> H["Ready, flip, reposition or inspect again"]
```

Four evidence tracks are retained because they answer different research
questions:

| Track | Method | Purpose |
|---|---|---|
| Method A | RGB-only colour/shape rules | Transparent baseline |
| Method B | Calibrated RGB proposals, depth residuals, support-plane/contact-footprint geometry and temporal rules | Explainable physical-evidence pipeline |
| C1a | YOLO11n-seg transfer-learning pilot | Test whether reviewed masks can improve object isolation and identity |
| RealSense D1 | RANSAC support plane plus interpretable height/appearance thresholds | Test real aligned RGB-D orientation evidence separately from ZED |

Method B is not presented as a general open-world detector, and RealSense D1 is
a separate fixed-camera pilot rather than a completed ZED/RealSense fusion
system.

## Frozen Results

### ZED primary held-out set

The final prediction-blind comparison contains 42 accepted components. Test
predictions were frozen before inspection.

![Held-out Method A/B comparison](docs/assets/method_a_b_held_out_summary.png)

| Metric | Method A | Method B | Change |
|---|---:|---:|---:|
| Orientation accuracy | 52.38% | 66.67% | +14.29 pp |
| Target-relation accuracy | 66.67% | 88.10% | +21.43 pp |
| Primary-action accuracy | 59.52% | 71.43% | +11.90 pp |
| Exact agreement | 45.24% | 61.90% | +16.67 pp |

The strongest supported contribution is the improvement in target-boundary
reasoning. Method B made eight paired corrections and one regression.

### C1a segmentation feasibility pilot

The reviewed pilot has 21 images and 28 object instances, split by recording
family to avoid leakage. On the frozen four-object test, YOLO11n-seg recalled
3/4 objects, classified all three matched objects correctly, and achieved mean
matched-mask IoU 0.7253.

![C1a compound test overlay](docs/assets/c1_compound_test_overlay.png)

Green is reviewed ground truth and red is prediction. The missed blue on-side
cylinder and duplicate red candidates are retained as visible limitations; this
is feasibility evidence, not a population-level detector benchmark.

### RealSense D1 orientation pilot

All 55 accepted BAG recordings produced aligned RGB/depth middle frames. The
frozen test achieved 13/13 candidate coverage, 12/13 orientation accuracy
(92.31%), and 91.11% macro F1.

![RealSense orientation confusion matrix](docs/assets/realsense_orientation_confusion.png)

## Evaluation Discipline

- Recording-family train/validation/test separation prevents near-duplicate
  frames from leaking across splits.
- Configuration files and input manifests were frozen and hashed before final
  test inspection.
- Accuracy, precision, recall, macro F1, confusion matrices and rejection rates
  are retained alongside qualitative overlays.
- `occluded_or_uncertain` is a valid safety outcome rather than a forced class.
- Failed ideas and regressions remain documented; they were not renamed as
  successful versions.

## Repository Map

```text
src/             core algorithms, replay, training and evaluation scripts
tests/           focused tests for geometry, temporal logic and Method B versions
sim/             MuJoCo scene assets used for controlled experiments
configs/         frozen protocols, label schemas and calibration metadata
ground_truth/    small frozen component/recording truth tables (no raw video)
results/         frozen CSV/JSON metrics and selected diagnostic figures
docs/            architecture, methodology, evidence reports and micro-reports
```

Start with:

- [Completion, evidence and CV guide](docs/PROJECT_COMPLETION_AND_PORTFOLIO_GUIDE.md)
- [Architecture and algorithm choices](docs/ARCHITECTURE.md)
- [Results and honest limitations](docs/RESULTS_AND_LIMITATIONS.md)
- [Reproduction guide](docs/REPRODUCIBILITY.md)
- [Detailed algorithm evidence report](docs/LEGO_algorithm_version_evidence_report_2026-07-23.md)
- [Bilingual algorithm method cards](docs/LEGO_algorithm_method_cards_bilingual_2026-07-23.md)

## Quick Start

Python 3.10 was used for the hardware SDK workflows.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

Optional environments:

```powershell
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-realsense.txt
python -m pip install -r requirements-mujoco.txt
```

ZED replay additionally requires the matching Stereolabs ZED SDK and its
`pyzed` wheel. Raw SVO2/BAG recordings are intentionally excluded from GitHub
because of size and laboratory-data governance; frozen truth, predictions,
metrics and representative overlays are included.

## Scope

This is a research prototype for a known-object, fixed-workcell task. It is not
a certified robot safety controller. The current evidence supports calibrated
boundary reasoning and fixed-camera RGB-D orientation feasibility, while
compound pose, heavy occlusion, blue-on-blue segmentation and moved-camera
generalisation remain open problems.

Code and documentation are released under the [MIT License](LICENSE). Raw
laboratory recordings are not included.

## 中文简介

本项目研究机器人在抓取前如何理解乐高积木场景：识别物体、判断朝向、判断完整
footprint 是否位于任务区内，并输出 `ready / flip / reposition / inspect again`。
仓库保留了成功结果、失败实验、冻结测试和不确定性处理，避免把小样本固定机位结果
夸大成通用机器人视觉系统。
