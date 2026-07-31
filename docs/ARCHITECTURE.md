# Architecture and Algorithm Choices

## 1. Problem Definition

The scene interpreter receives an RGB or RGB-D observation of a known LEGO
workcell. For each relevant component it predicts:

- identity: red rectangular brick, yellow square brick or blue cylinder;
- orientation: `upright`, `upside_down`, `on_side` or uncertain;
- target relation: `inside_full`, `boundary_overlap`, `outside` or uncertain;
- interaction state: separate, touching, stacked/occluded or uncertain;
- action: ready, flip, rotate/reposition, reposition or inspect again.

This decomposition makes failures diagnosable. A correct identity can coexist
with a wrong orientation or target relation, which would be hidden by a single
scene-level accuracy score.

## 2. Method A: RGB-Only Baseline

Method A uses colour thresholding, connected components, contour geometry and
simple appearance rules on the left RGB image. It deliberately excludes depth
and temporal aggregation. Its role is to provide a transparent baseline rather
than a competitive learned detector.

Why it was selected:

- the object inventory is small and colours are known;
- decisions can be inspected through masks and contours;
- it establishes the value added by physical/depth evidence.

## 3. Method B: Explainable Physical-Evidence Pipeline

Method B evolved through controlled, documented changes:

| Version | Main change | Decision |
|---|---|---|
| B2 | Real-ZED colour candidates, fixed pixel/depth/temporal rules | Baseline retained |
| B4 | Candidate areas normalised by detected board area | Retained |
| B5 | User-reviewed full-board quadrilateral | Retained |
| B6 | Broad blue elevation rule | Rejected: selected a fixed blue fixture |
| B7 | Local support-plane residual for the known blue cylinder | Retained but setup-specific |
| B8.1 | Calibrated board polygon plus support-plane contact footprint | Current boundary foundation |
| B8.2-B8.4 | Narrow physical gates and blue identity/outside handling | Development improvements, followed by frozen evaluation |

### Contact footprint

The visible top contour is not the same as the object's support footprint under
an oblique camera. Method B estimates the footprint on the board/support plane,
then compares that polygon with the calibrated target polygon:

- all footprint points inside: `inside_full`;
- partial intersection: `boundary_overlap`;
- no meaningful intersection: `outside`.

This directly addresses the failure of centre-point tests, where an object's
centre is inside while one or more rotated corners cross the boundary.

### Depth and support plane

Depth is interpreted relative to a local fitted plane rather than as raw camera
distance. Height residuals, robust percentiles and cavity/shape evidence help
distinguish upright, inverted and side poses. These features remain conditional:
when depth is missing or visibility is poor, the system may reject the sample.

### Temporal confirmation

Frame-level outputs pass through a short temporal gate. A state must remain
consistent for a configured number of frames before it becomes actionable.
Transitions and occlusion should produce uncertainty rather than rapid action
switching. The frozen Z60 result shows this policy is not yet reliable under all
dynamic occlusions, so the limitation remains explicit.

## 4. C1a: YOLO11n-seg Transfer Learning

Instance segmentation was selected because a box cannot represent the contact
footprint needed for boundary reasoning. Reviewed polygon masks were split by
recording family, then used for a small YOLO11n-seg transfer-learning pilot.

The pilot tests mask and identity feasibility only. Its four-object frozen test
is too small to establish generalisation, and orientation/action claims are not
derived from this model.

## 5. RealSense D1: Interpretable RGB-D Orientation

The D1 pilot uses real aligned depth:

1. extract an aligned RGB/depth middle frame from each accepted BAG;
2. fit the empty-board support plane with RANSAC;
3. associate known colour candidates;
4. compute robust height percentiles and appearance ratios;
5. apply thresholds selected from training data only;
6. evaluate once on the frozen test set.

This provides evidence that real support-plane geometry can improve orientation
reasoning. It is a separate sensor study, not a claim that RealSense and ZED are
synchronised or fused.

## 6. Decision Fusion

The project uses conditional evidence fusion rather than one fixed score:

- strong RGB candidate plus valid depth: combine appearance and geometry;
- missing/noisy depth: use conservative RGB evidence or reject;
- footprint close to a boundary: prefer geometric relation and signed margin;
- occlusion or inconsistent frames: output `occluded_or_uncertain`;
- only stable, compatible fields generate a robot action.

This design prioritises traceability: every action can be mapped back to the
identity, pose, relation and uncertainty evidence that produced it.
