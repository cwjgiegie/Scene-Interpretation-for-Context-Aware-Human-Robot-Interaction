# Results and Limitations

## Frozen ZED Comparison

The primary held-out partition contains 42 accepted components. Method A and B
were compared against the same frozen component ground truth.

| Field | Method A | Method B | Difference |
|---|---:|---:|---:|
| Orientation | 52.38% | 66.67% | +14.29 pp |
| Target relation | 66.67% | 88.10% | +21.43 pp |
| Primary action | 59.52% | 71.43% | +11.90 pp |
| Exact all-field agreement | 45.24% | 61.90% | +16.67 pp |

Method B produced eight paired corrections and one regression. The clearest
contribution is target-relation reasoning using the full physical footprint
rather than only a centre point or visible top contour.

Detailed counts, per-class metrics and confusion matrices are under
`results/zed_held_out/final_metrics/`.

## C1a Segmentation Pilot

| Measure | Frozen test result |
|---|---:|
| Object recall | 3/4 |
| Matched identity accuracy | 3/3 |
| Mean matched mask IoU | 0.7253 |

The model missed the blue on-side cylinder and generated duplicate red
candidates in a compound scene. The result is retained as feasibility evidence
for learned mask/identity proposals, not as a complete C1 detector.

## RealSense D1 Pilot

| Measure | Frozen test result |
|---|---:|
| Candidate coverage | 13/13 (100%) |
| Orientation accuracy | 12/13 (92.31%) |
| Macro F1 | 91.11% |

The sole error was a yellow upside-down component at Position B classified as
upright. A location-dependent shadow shifted the dark-pixel feature beyond its
training-only threshold.

The later static uncertainty diagnostic rejected 10/10 partial/interacting
components and accepted 50/50 clear components. Because this diagnostic was
improved after inspecting an earlier diagnostic failure, it is not reported as
an independent test score.

## Important Negative Results

Negative results were preserved because they define the valid operating range:

- Method B orientation and exact agreement were both 0/12 on the separate
  compound-pose set.
- The frozen Z60 occlusion window produced 0/11 uncertain outputs, showing that
  temporal rejection still needs work.
- A HOG plus RBF-SVM orientation probe fitted training scenes but did not improve
  the frozen validation/test gate and was rejected.
- A red orientation threshold improved training but reduced untouched test
  performance from 3/5 to 1/5 in one masked variant.
- A signed boundary-margin tolerance improved training but did not improve
  validation or test, so it was not integrated.

## Interpretation Boundary

Supported claim:

> In this calibrated known-object workcell, adding physical footprint and depth
> evidence improves held-out target-relation and action decisions over an
> RGB-only baseline. A separate RealSense pilot demonstrates promising
> fixed-camera RGB-D orientation evidence.

Unsupported claims:

- general open-world object detection;
- arbitrary camera placement or unseen workcells;
- robust compound/stacked pose understanding;
- certified safety control;
- completed ZED/RealSense fusion;
- population-level performance from the four-object C1a test.
