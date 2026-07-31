# LEGO Perception Methodology And Annotation Protocol

Date: 2026-07-23  
Basis: supervisor meeting on 2026-07-23

## 1. Research Question And Engineering Contribution

> For controlled UR10e tabletop LEGO scenes, how consistently do a frame-wise
> RGB rule baseline, a trainable RGB segmentation/detection method, and an
> RGB-D temporal evidence method recognise component task state under easy and
> difficult visual conditions?

The contribution is not a claim to invent a perfect universal algorithm. It
is a reproducible engineering comparison: define the task labels and ground
truth, compare specified methods on the same split, expose difficult cases,
and identify which method/sensor choices improve or limit performance.

## Pipeline Diagram Source

```mermaid
flowchart LR
    A["Synthetic MuJoCo scenes\nauto masks, pose, labels"] --> D["Reviewed annotation record\ninstances + baseplate + task state"]
    B["Real ZED / RealSense recordings\nkeyframe extraction"] --> C["Manual or SAM-assisted\nmask proposal and review"]
    C --> D
    D --> E["Scene-family split\ntrain / validation / held-out test"]
    E --> F["A0 RGB rule baseline\nno training"]
    E --> G["C1 YOLO11n-seg candidate\ntrain on train, tune on validation"]
    E --> H["B0 RGB-D + temporal evidence\nno training"]
    F --> I["State, confidence, abstention"]
    G --> I
    H --> I
    I --> J["Accuracy, macro F1, masks,\nconfusion, coverage, failures"]
```

## 2. Current Methods: Accurate Names

| ID | Name | Current status | Input | Learning? | Role |
| --- | --- | --- | --- | --- | --- |
| A0 | RGB colour/contour rule baseline | implemented | one left RGB frame | No | Simple explainable baseline; current `replay_method_a_rgb_lab_2026_07_21.py`. |
| B0 | Calibrated RGB-D contact-footprint scene interpretation (V8.4; V8.3 frozen predecessor) | implemented candidate | ZED RGB, relative depth/board geometry, temporal evidence | No | Depth/footprint/uncertainty comparison method; V8.4 retains the red height gate and V8.3 identity controls, then adds separate board-inside and high-saturation board-outside blue fallbacks. It remains development evidence only. |
| C1 | Supervised RGB instance segmentation/detection candidate | to implement | RGB frame | Yes | Proposed lightweight start: Ultralytics `YOLO11n-seg`, trained to segment LEGO instances and the blue baseplate. |
| C2 | Crop orientation classifier | optional after C1 | RGB crop, optionally depth features | Yes | Only start if annotation counts cover upright, upside-down and on-side states sufficiently. |

`Codex` is a coding assistant used to implement and document the work. It is
not Method A, Method B, a training model, or a source of ground truth.

The repository also contains a legacy out-of-the-box Ultralytics `yolo11n.pt`
configuration in `config/object_detection.yaml` and
`config/scene_understanding.yaml` (local package version observed on
2026-07-23: `ultralytics 8.4.60`). It is a generic COCO detector used by older
prototype code, not a LEGO-trained model and not part of the current LEGO
metrics. It must be described that way.

Segment Anything (SAM/SAM2) may be used to **propose** masks during annotation.
It is not ground truth and not the final state classifier: every accepted mask
must be manually checked and recorded as reviewed.

Before any C1/C2 training run, record the exact repository/package, model
variant, version, pretrained weights (if any), input resolution, augmentations,
optimizer, learning-rate schedule, epochs, random seed, hardware and source
citation in the experiment log. The proposed C1 name (`YOLO11n-seg`) is a plan,
not a claim that it has been trained or evaluated yet.

## 3. Formal Task Labels

The supervisor described five task-level states. To avoid losing information,
the dataset keeps separate axes and derives a five-way primary task state for
the trained classifier/report.

### 3.1 Independent annotation axes

| Axis | Allowed values | Why it is separate |
| --- | --- | --- |
| `orientation_label` | `upright`, `upside_down`, `on_side`, `uncertain` | An object can retain its orientation while being outside the board. |
| `spatial_label` | `inside_full`, `boundary_overlap`, `outside`, `spatial_uncertain` | Uses the full footprint against the blue baseplate outer edge. |
| `visibility_label` | `clear`, `partial_occlusion`, `not_visible`, `glare_or_blur` | Makes evidence quality explicit. |

The black foam is a lighting/background aid only. It is never the task area
and must not define an inside/outside label.

### 3.2 Derived five-way primary task state

For concise supervised classification and reporting, derive exactly one
primary state by the following priority order:

1. `outside_or_not_visible`: `not_visible`, `spatial_uncertain`, or `outside`.
2. `boundary_overlap`: a visible component footprint crosses the blue-board
   outer edge.
3. `upside_down`: visible, fully inside, and orientation is upside down.
4. `on_side`: visible, fully inside, and orientation is on a side.
5. `upright_inside_full`: visible, fully inside, and upright.

This matches the supervisor's five task categories while preserving the
separate labels needed for boundary and failure analysis. An image with
insufficient evidence is assigned ground-truth `not_visible` or `uncertain`
after manual review; an algorithm may output `inspect_again` as an abstention.
That abstention is reported separately, rather than silently dropped or
pretended to be a correct state.

## 4. Data Sources And Leakage-Safe Split

### 4.1 Sources

- **Synthetic MuJoCo:** automatically export RGB, depth, instance masks,
  baseplate mask, boxes, 3D pose, orientation and spatial labels. Use for
  abundant low-cost pretraining and controlled stress variation.
- **Real ZED 2026-07-21:** labelled development pool used to establish A0/B0
  and prepare annotation tooling. Its current V8.4 results are development
  evidence, not a final trained-model test result. V8.3 remains frozen as the
  immediately preceding comparison point, with V8.1/V8.2 retained historically.
- **New real recordings:** the frozen 42-run V8.4 independent-repeat protocol
  becomes the real held-out test set once captured and manually labelled.
- **RealSense pilot:** a small sensor comparison only; it does not replace the
  main ZED dataset until the point-cloud/depth quality is measured.

### 4.2 Split rule

Never put sampled frames from the same SVO2 recording, physical placement
family, or near-identical repeat into different train/validation/test splits.
Adjacent video frames are highly correlated and would create false high scores.

| Split | Role | Data rule |
| --- | --- | --- |
| Training | fit C1/C2 parameters | Synthetic scenes plus real development recording families only. |
| Validation | choose epoch, confidence threshold and augmentation choices | Separate real development recording families; never update using test. |
| Test | final comparison of A0, B0 and C1/C2 | New 42-run independent real recordings, frozen before inference. |

For the real training pool, first split by scenario/recording family, then
sample representative keyframes. Stratify the training and validation pools by
the five primary states, colour/background, lighting and occlusion condition.
The test set must remain untouched until the model and thresholds are frozen.

For the currently exported **48-frame annotation pilot**, the immutable
scenario-family plan is
`config/lab_2026-07-21_annotation_pilot_split_plan_v2.csv`. It assigns
30/12/12 component rows to train/validation/test with no SVO2 leakage; its
physical-placement strata are only provisional until the images are reviewed.
This pilot split supports a small internal feasibility study, not the final
42-run independent comparison described above. V1 is retained only as an
audit record because its training partition contained no `outside` family.

Instead of claiming a fixed arbitrary image count, report a learning curve:
train C1 on 25%, 50%, 75% and 100% of the training scenes and plot validation
performance. This directly answers how much data the candidate needs.

## 5. Annotation Workflow And Ground Truth

1. Extract a limited set of keyframes from each selected recording; preserve
   the source SVO2, frame index and timestamp.
2. Annotate the blue baseplate outer mask/quadrilateral and each visible LEGO
   instance mask. SAM may propose a mask; the annotator corrects it.
3. Record object class/colour, three independent labels, derived five-way
   state, lighting, clutter, occlusion and annotation confidence.
4. A second manual pass reviews difficult images, especially blue-on-blue,
   boundary overlap, glare and occlusion. Disagreements become `uncertain`,
   not invented labels.
5. Export reviewed annotations to the chosen training format (for example,
   YOLO segmentation polygons) and retain the richer project CSV as the
   authoritative ground-truth record.

The machine-readable schema is
`config/lego_training_annotation_schema_v3.csv`. The older V1/V2 label files
remain reproducibility records; this protocol controls new supervised data.

## 6. Training And Comparison Sequence

1. Freeze the split and annotation guide; build a small reviewed pilot set.
2. Establish C1 data loading and a reproducible first training run. Do not
   call it trained until the training manifest and configuration are saved.
3. Compare A0, C1 and B0 on the **same** validation/test items. C2 is added
   only when state annotations make it viable.
4. Tune C1 confidence/other hyperparameters only on validation data. Freeze
   the selected configuration before the independent test replay.
5. Report easy and difficult conditions separately: blue-on-white/contrasting
   background, blue-on-blue, controlled light, local glare, clutter,
   overlap/occlusion and boundary cases.

## 7. Metrics

| Layer | Required measures |
| --- | --- |
| Detection/segmentation | detection precision/recall; mask IoU and the detector's documented mAP measure where applicable. |
| Five-way task state | accuracy, class precision/recall/F1, macro-F1 and confusion matrix. |
| Independent axes | orientation and spatial-relation accuracy/F1/confusion matrices. |
| Abstention | coverage (non-rejected proportion), uncertain/rejection rate, and accuracy on accepted predictions. |
| Conditions | per-condition count, success/failure, error type and representative visual overlay. |
| Runtime | frame time/FPS for each deployable method. |

Do not average E6 glare/dynamic cases into the normal E1--E5 score. Report
their result separately as sensor/robustness evidence.

## 8. RealSense Pilot: 29 July

The active one-session priority and exact recording order are now frozen in
`documents/experiments/2026-07-29_final_lab_session_protocol.md`: complete the
42-run ZED held-out set first, then perform this sensor pilot. RealSense
availability was confirmed on 2026-07-28, so it is mandatory after the ZED
held-out set rather than an optional equipment-dependent task.

The initial RealSense work is a sensor-quality pilot, not a large new model
project. Keep ZED at its 2026-07-21-style fixed pose and HD1080/15 FPS; mount
RealSense beside the ZED left lens without moving ZED. RealSense uses one
stable fixed RGB/depth profile recorded in the manifest, preferably depth
848x480/30 FPS plus RGB 1280x720/30 FPS when supported, otherwise
640x480/30 FPS. With the same board and unchanged paired placements, capture
three repeats of:

1. empty blue baseplate;
2. tall blue cylinder on blue;
3. the shortest available blue LEGO on blue;
4. red LEGO near a blue-board edge;
5. one local-glare and one non-glare position if the setup permits.

For ZED and RealSense, save RGB, depth and point cloud/registered depth where
available. Compare valid-depth coverage, blue-board plane residual/noise, and
estimated object height above the local board plane. A better-looking point
cloud alone is not a conclusion; the comparison should show whether the short
blue object becomes separable more consistently.

## 9. Next Supervisor Demonstration

Prepare a compact visual pack rather than only a verbal update:

1. **Pipeline slide:** data -> keyframes -> annotation/ground truth -> A0,
   C1, B0 -> confidence/abstention -> metrics.
2. **Easy example:** RGB, board/object mask or overlay, depth/heat map, ground
   truth and each method's prediction.
3. **Difficult examples:** blue-on-blue short/tall object, glare, and one
   occlusion/boundary example showing why an abstention is safer.
4. **Quantitative slide:** development versus held-out status, per-condition
   results, macro metrics, confusion matrix and coverage/rejection rate.
5. **Sensor slide:** ZED/RealSense pilot once it is captured.

## 10. Claims To Avoid

- Do not say A0/B0 were trained AI models; they are rule/evidence methods.
- Do not call SAM-generated masks ground truth without manual review.
- Do not report development-tuned V8.1, V8.2, V8.3 or V8.4 as independent test performance.
- Do not claim complete real RGB-D point-cloud fusion before it is implemented
  and evaluated.
- Do not promise a perfect model; state sensor and annotation limitations.
