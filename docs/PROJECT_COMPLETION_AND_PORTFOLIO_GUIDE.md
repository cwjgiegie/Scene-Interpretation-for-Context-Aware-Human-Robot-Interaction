# Project Completion, Evidence and Portfolio Guide

Updated: 1 August 2026

## 1. Completion Decision

The agreed MSc engineering and experimental scope is complete. The repository
contains a closed evidence chain from task definition and ground truth through
method comparison, frozen testing, failure analysis and reproducibility.

This does not mean that general robot vision has been solved. Report writing,
submission and presentation are separate assessment tasks. Open-world objects,
moved-camera generalisation, robust compound poses and production deployment
remain future work rather than missing requirements of the scoped prototype.

## 2. Completion Audit

| Engineering requirement | Evidence | Status |
|---|---|---|
| Define an object-centric scene state and robot recommendation | `configs/lego_state_decision_labels.csv`, `docs/ARCHITECTURE.md` | Complete |
| Build a transparent RGB baseline | Method A source, tests and frozen predictions | Complete |
| Build an explainable physical-evidence method | Method B source, contact-footprint geometry, depth and temporal tests | Complete |
| Establish simulation ground truth | MuJoCo scene, controlled-case generators and tests | Complete |
| Collect and manually review real laboratory evidence | 60 ZED recordings / 63 components and 55 RealSense recordings / 64 components in the private archive; frozen public truth tables | Complete |
| Compare methods on a prediction-blind held-out set | 42-component Method A/B comparison with accuracy, precision, recall, F1 and confusion data | Complete |
| Preserve failures and uncertainty behaviour | Compound set, Z60 occlusion failure, rejection metrics and failure reports | Complete |
| Investigate a trained vision method | C1a YOLO11n-seg identity/mask feasibility pilot with recording-family split | Complete as a feasibility pilot, not a full detector |
| Investigate true RGB-D evidence | RealSense D1 RANSAC support-plane orientation pilot | Complete as a separate fixed-camera pilot |
| Make claims reproducible | Frozen configs, hashes, truth, predictions, tests, commands and CI | Complete |

No additional laboratory recording or algorithm tuning is required for the
current dissertation evidence package. New data would only be required for a
new claim, such as moved-camera generalisation or an integrated end-to-end
learned system.

Administrative items cannot be proven by this public repository. The student
should separately confirm that the University's risk assessment, ethical review
and supervisor meeting records have been submitted or retained as required.

## 3. Alignment with the MSc Assessment Criteria

The 2025-26 Advanced Project criteria assess topic understanding, critical
literature engagement, method choice and justification, analysis of findings,
impact, and presentation quality. The non-report engineering work now supplies
the required technical evidence for the methodology and results sections:

- a focused aim, explicit labels and a bounded system claim;
- justified RGB, physical-geometry, learned-segmentation and RGB-D methods;
- controlled simulation plus manually reviewed real experiments;
- prediction-blind splits, frozen protocols, quantitative metrics and failures;
- industrial and societal impact arguments grounded in action reliability and
  reduced manual inspection.

The engineering scope is therefore 100% complete against the agreed prototype
milestones, with zero additional experiments required for the existing claims.
This is not 100% completion of the assessed module: the final report must still
critically connect the work to literature, provide the mandatory impact
statement, present figures/tables clearly and cite sources correctly. The
University's report word, figure and table limits should be checked during
writing rather than by adding more experiments.

## 4. Evidence Map for the Dissertation

| Claim | Frozen result | Primary evidence |
|---|---:|---|
| Method B improves orientation over Method A | 52.38% to 66.67% | `results/zed_held_out/final_metrics/metrics.json` |
| Method B's strongest contribution is boundary reasoning | 66.67% to 88.10%, +21.43 pp | `results/zed_held_out/final_metrics/component_comparisons.csv` |
| Downstream action decisions improve | 59.52% to 71.43% | `results/zed_held_out/final_metrics/metric_summary.csv` |
| All applicable fields improve together | 45.24% to 61.90% | `docs/assets/method_a_b_held_out_summary.png` |
| Learned masks are feasible but not yet general | recall 3/4, matched mask IoU 0.7253 | `results/c1_segmentation/frozen_test/summary.json` |
| Real aligned RGB-D provides promising orientation evidence | 12/13, 92.31%; macro F1 91.11% | `results/realsense_d1/frozen_test_orientation/summary.json` |
| Dynamic occlusion rejection is unresolved | Z60 uncertain output 0/11 | `results/zed_held_out/dynamic_zed_audit/dynamic_window_metrics.json` |
| Compound orientation is unresolved | Method B 0/12 | `docs/RESULTS_AND_LIMITATIONS.md` |

Use the 42-component ZED comparison as the main system result. Present C1a and
RealSense D1 as separate feasibility studies because their datasets and claims
are not directly interchangeable.

## 5. What the Engineering Contribution Is

The contribution is not a new universal object detector. It is a tested,
explainable bridge between perception and robot action for a calibrated
known-object workcell:

```text
RGB/RGB-D observation
-> identity and orientation evidence
-> full support-footprint relation to the task area
-> uncertainty and temporal reasoning
-> ready / flip / reposition / inspect again
```

The strongest insight is that detecting an object or checking its centre point
is insufficient for manipulation. The complete contact footprint, support
plane and evidence quality must be considered before recommending an action.

## 6. CV Wording

### English, two-bullet version

- Developed an explainable RGB/RGB-D scene-interpretation pipeline for a
  UR10e LEGO workcell using HSV/contour proposals, RANSAC support-plane fitting,
  contact-footprint geometry and uncertainty-aware temporal reasoning.
- Designed prediction-blind evaluation with frozen ground truth and
  recording-family splits; improved held-out target-relation accuracy from
  66.67% to 88.10% (+21.43 percentage points) over an RGB-only baseline, while
  documenting compound-pose and occlusion failures.

### English, optional third bullet

- Evaluated learned and geometric extensions through a YOLO11n-seg mask pilot
  and a RealSense RGB-D orientation pilot, which achieved 12/13 (92.31%)
  orientation accuracy and 91.11% macro F1 on its small frozen test.

### 中文，两条版本

- 面向 UR10e 乐高工作区开发可解释 RGB/RGB-D 场景理解流程，结合 HSV/轮廓候选、
  RANSAC 支撑平面、完整接触 footprint 几何与具有不确定性处理的时序推理。
- 设计预测盲测、冻结真值和按录像族隔离的数据划分；相比 RGB-only 基线，将独立
  测试中的目标区域关系准确率由 66.67% 提升至 88.10%，并保留复合位姿与遮挡失败。

Do not combine the ZED, C1a and RealSense percentages into one overall system
accuracy. They answer different questions on different populations.

## 7. One-Minute Interview Explanation

> I investigated what a robot must know after detecting an object but before
> acting on it. My pipeline predicts object identity, orientation, whether the
> full contact footprint is inside the task area, and whether the evidence is
> reliable enough to recommend ready, flip, reposition or inspect again. I
> compared an RGB-only baseline with an explainable physical-evidence method on
> a frozen 42-component ZED test. The largest improvement was target-relation
> accuracy, from 66.67% to 88.10%. I also tested YOLO segmentation and RealSense
> support-plane depth as separate pilots. I retained failures such as compound
> poses and dynamic occlusion rather than claiming a general production system.

## 8. Claims to Avoid

- Do not call Method B a completed ZED/RealSense fusion system.
- Do not claim arbitrary-camera, open-world or deployment-level performance.
- Do not present the four-object C1a test as a general detector benchmark.
- Do not present the post-test uncertainty diagnostic as untouched test data.
- Do not hide the 0/12 compound-orientation and 0/11 Z60 rejection failures.

These limitations strengthen the project when they are connected to specific
future work rather than omitted.
