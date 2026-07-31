# LEGO Algorithm Study Guide For The Supervisor Meeting

Date: 2026-07-27

Purpose: explain what the project actually uses, why each algorithm was chosen,
how the modules work together, what is fixed, what was rejected, and what has
now been tested. This guide is for learning and verbal explanation; the
version evidence report remains the authoritative numerical record.

## 1. The 30-Second Answer

### Chinese

我没有把录像直接交给 Codex 或某个黑箱模型得到答案。当前系统比较两种独立方法：Method A 是单帧 RGB 规则基线；Method B V8.4 是模块化、固定相机标定的 RGB-D 几何管线。Method B 先用 HSV 颜色分割、形态学和轮廓分析寻找候选物，再用 ZED 深度拟合蓝板平面，计算物体相对高度；随后通过平面单应性和已测量 LEGO 尺寸重建接触 footprint，判断完整物体是 `inside_full`、`boundary_overlap` 还是 `outside`；最后结合轮廓、孔洞、边缘、深度高度和多帧多数投票判断朝向，并在证据不足时输出 `uncertain/inspect_again`。这些模块按任务层次组合，不是随机混用，也不是在 Method A 和 Method B 之间挑一个看起来正确的答案。

### English

> I compare two independent methods. Method A is a single-frame RGB rule
> baseline. Method B V8.4 is a modular, fixed-camera calibrated RGB-D geometric
> pipeline. HSV segmentation, morphology and contour analysis generate object
> candidates. A robust board-plane fit supplies relative depth height. A planar
> homography and measured LEGO dimensions reconstruct the support footprint for
> inside/overlap/outside decisions. Shape, cavity, edge and height evidence
> estimate orientation, while temporal voting and abstention handle weak or
> occluded evidence. It is a hybrid evidence pipeline, not a trained black-box
> model and not a choice between whichever method gives the desired answer.

## 2. Are The Algorithms Mixed?

Yes, Method B is a **hybrid modular pipeline**, but the mixing is structured.

| Question | Correct answer |
| --- | --- |
| Are Method A and Method B mixed together? | No. They are run separately on the same examples so Method A remains a fair RGB-only control. |
| Does Method B combine several algorithms? | Yes. Colour, geometry, depth, texture and time solve different sub-problems in one fixed sequence. |
| Does the program switch methods to obtain a favourable answer? | No. V8.4 parameters and branch rules are frozen before the independent test. |
| Is every rule used for every object? | No. Shared modules always run, while evidence branches are conditional on colour and evidence availability. For example, the 30 mm depth residual is specifically useful for the known tall blue cylinder. |
| Is the system permanently fixed for every laboratory? | No. The decision logic is reproducible, but board corners and stationary-fixture exclusions are fixed-camera calibration. A moved camera or changed fixture layout requires recalibration, not hidden threshold adjustment on test data. |
| Is V8.4 an AI model? | No. It is an engineered RGB-D rule/geometry method. The HOG-SVM probes were rejected. A separate YOLO11n-seg C1a mask/identity pilot has now been trained and frozen-tested, but it is not mixed into V8.4 and does not yet form a complete orientation system. |

The hierarchy is:

1. Find the board and candidate LEGO regions.
2. Estimate object evidence from RGB and depth.
3. Reconstruct the support/contact footprint in board coordinates.
4. Predict independent orientation and board-relation labels.
5. Aggregate multiple frames and reject insufficient evidence.
6. Convert the accepted state into a deterministic action.

This decomposition was chosen because one object can be upright but outside,
or upside down but fully inside. One five-way classifier would hide which part
failed.

## 3. Current Algorithms And Why They Are Used

### 3.1 Method A: RGB Rule-Based Visual Baseline

**Formal name:** `RGB Rule-Based Visual Baseline using HSV Thresholding,
Morphological Filtering, Contour Analysis and 2-D Shape/Texture Heuristics`.

**Why use it:** A dissertation comparison needs a simple control. Method A
shows what can be achieved from colour and appearance alone, so any improvement
from depth/geometry in Method B can be measured rather than assumed.

**How it works:**

1. Read one middle left-RGB frame with `DEPTH_MODE.NONE`.
2. Convert BGR to HSV and threshold known red, yellow and blue ranges.
3. Use morphological opening to remove isolated noise and closing to fill small
   gaps.
4. Use contour extraction, area, fill ratio and distance to the board to rank
   candidate regions.
5. Use bounding-box aspect ratio, dark cavity count and Canny edge density for
   a rough orientation label.
6. Compare the visible colour mask with the board mask for a 2-D relation.

**Why these algorithms:** HSV separates hue from brightness better than raw RGB
under moderate lighting changes. Morphology and contours are transparent,
fast and suitable when the object colours are known. The weakness is equally
important: RGB appearance alone cannot reliably resolve blue-on-blue depth,
perspective-displaced footprints or ambiguous side poses.

**Current result:** 51.64% orientation, 59.02% relation, 50.00% action and
53.55% field-micro agreement on the shared development set.

### 3.2 Method B V8.4: Calibrated RGB-D Contact-Footprint Pipeline

**Formal name:** `Calibrated RGB-D Contact-Footprint Scene Interpretation
Pipeline with Fixed-Camera Blue Candidate Recovery`.

This is the current real-ZED development candidate. Its modules are below.

| Module / formal algorithm | Why it was selected | When it is used | Fixed limitation |
| --- | --- | --- | --- |
| HSV colour thresholding | Known LEGO colours provide cheap candidate evidence. HSV is less coupled to brightness than RGB. | All expected red/yellow/blue objects. | Similar colours and glare can merge or remove candidates. |
| Morphological opening/closing | Removes isolated pixels and joins small holes after thresholding. | Every colour mask and several fallbacks. | Kernel sizes are fixed development parameters. |
| Contour analysis and scale-normalised area filtering | Rejects board-sized regions and implausible tiny/large contours. Scaling by detected board size avoids HD720/HD1080 pixel mismatch. | All candidates. | Assumes the known object families and a visible board. |
| Approved board polygon plus four-point planar reference | The user-labelled rounded outer boundary is used for containment, while four reference points retain a stable 420 x 350 mm homography. | Each explicitly calibrated fixed-camera setup. | Must be recalibrated after the camera or board moves. |
| Planar homography | Maps the perspective quadrilateral to the measured 420 x 350 mm board plane. | Physical footprint and signed edge margin. | A wrong quadrilateral changes both the outline and the coordinate mapping. |
| Robust least-squares plane fitting with MAD outlier rejection | Fits expected board depth while rejecting foam/object depth outliers. It is the reference needed for relative height. | Method B depth frames. | This is not full point-cloud fusion and not RANSAC. ZED depth can be noisy on small/low-texture objects. |
| Depth-residual height, median and p95 | `predicted board depth - object depth` measures height above the plane. Percentiles reduce sensitivity to single noisy pixels. | Candidate ranking and orientation confirmation. | Absolute height classes overlap, especially for the blue cylinder standing versus lying. |
| Contact-band approximation | The lower 42% of a visible raised silhouette is closer to the support plane than the displaced top face. | Boundary relation for all colours. | It is a fixed-camera approximation, not an observed bottom surface. |
| Rotated known-size footprint reconstruction using `minAreaRect` | A complete support footprint, including rotated corners, is the physical definition of inside/overlap/outside. | Board relation and signed margin. | Uses measured object dimensions and assumes known object identity. |
| Mask-board overlap fractions | A retained footprint fraction >=0.92 is `inside_full`, 0.20-0.92 is `boundary_overlap`, and <0.20 is `outside`. | Every visible candidate. | Thresholds are frozen development rules and require held-out testing. |
| Cavity, aspect-ratio and Canny edge evidence | Studs, underside holes and silhouette elongation contain orientation clues. | Colour-specific orientation branches. | Occlusion, stacking and glare can mimic these features. |
| Red side-pose depth-height confirmation gate | A tall 2-D rectangle was often only perspective. Requiring height p95 >=60 mm prevents false `on_side` labels. | Red candidate that looks vertically elongated. | It improves side-pose errors but does not solve upside-down recognition. |
| Blue-on-blue 30 mm residual gate | Colour alone cannot separate blue cylinder from blue board; the tall cylinder should rise well above board studs. | Known tall blue cylinder on the board. | Not justified for a short blue brick; ZED depth may be too noisy. |
| Inside-board dark-blue and outside-board high-saturation fallbacks | Depth can be invalid on blue surfaces, while outside the board the saturated cylinder differs from the blue-lit conveyor. | V8.4 blue recovery branch. | Fixed-camera photometric logic, not universal colour recognition. |
| Calibrated static-background exclusion | Two known blue fixtures repeatedly looked like the target cylinder. Excluding their fixed locations prevents semantic false positives. | Only the unchanged laboratory pose. | Recalibrate if the camera or fixtures move. |
| Pairwise bounding-box overlap/distance | Close or overlapping candidates indicate connected/stacked objects and hidden faces. | Multi-object scenes. | It cannot recover an orientation-defining face that is physically hidden. |
| Temporal majority voting and visibility ratio | A video supplies repeated evidence; the modal state reduces single-frame flicker. | Method B SVO2 replay. | Correlated frames are not independent training examples. |
| Selective classification / abstention | Weak visibility, severe occlusion or an optional risky boundary can become `uncertain` and `inspect_again` instead of a forced class. | Evidence-quality gate. | Must report coverage and rejection rate as well as accepted accuracy. |
| Deterministic state-to-action mapping | Separates perception from the robot recommendation. | Final output. | It is decision support, not a verified robot grasp controller. |

**Current development result:** 79.51% orientation, 92.62% relation, 85.25%
action and 85.79% field-micro agreement (314 correct field labels out of 366).
Strict three-field joint agreement is 76.23% (93/122 components have correct
orientation, relation and action simultaneously). These numbers are from data
used during development and are not independent final accuracy.

**Independent July 29 frozen result (42 primary components):** Method A versus
Method B is 52.38% versus 66.67% orientation, 66.67% versus 88.10% relation,
59.52% versus 71.43% primary action and 45.24% versus 61.90% exact agreement.
This supports the boundary-geometry contribution, but the separate 12-component
compound set has 0/12 Method B orientation and 0/12 exact agreement. The Z60
occlusion window also has 0/11 uncertain outputs. The method therefore improves
the primary test without solving orientation generalisation or rejection.

### 3.3 C1a And RealSense D1: Separate Follow-Up Pilots

**C1a formal name:** `YOLO11n-seg Transfer-Learned LEGO Instance Segmentation
and Identity Feasibility Pilot`.

It was introduced because HSV masks fail for blue-on-blue objects and merged
compound scenes. It learns reviewed instance polygons and object identity from
17 training images / 22 objects. The one-shot four-object test recalls 3/4,
classifies all three matched objects correctly and gives mean matched-mask IoU
0.7253. It misses the on-side blue cylinder and duplicates a red candidate, so
it is a learned mask/identity candidate only, not a complete C1 promotion.

**RealSense D1 formal name:** `Known-Inventory RealSense RGB-D Support-Plane
Height and Appearance Orientation Pilot`.

Aligned depth is converted to height above a RANSAC-fitted board plane. Red and
yellow candidates use HSV association; blue uses elevated points after static
background subtraction. Train-only midpoint rules combine height p95 and a
simple dark-region ratio. Validation is 14/14; the frozen test is 12/13
(92.31%) with 91.11% macro F1 and 13/13 candidate coverage. This is a separate
sensor pilot, not ZED fusion and not a precise RealSense boundary classifier.

## 4. Why Each Version Was Invented

The versions were not arbitrary. Every accepted change answers an observed
failure.

| Version | Observed problem | Reasoned change | Outcome |
| --- | --- | --- | --- |
| V2 | Pixel-area limits from an earlier resolution missed HD1080 objects. | Keep the basic RGB-D rules as a frozen starting point. | 25.41% all-field baseline. |
| V4 | HD720-sized candidate thresholds did not scale to HD1080. | Normalise candidate area by detected board area. | 41.26%; retained. |
| V5 | The legacy ROI described an inner region, not the full allowed blue board. | Use the user-confirmed full board quadrilateral. | 55.46%; retained. |
| V6 | Blue object disappeared on a blue board. | Try a broad elevated-blue depth rule. | Rejected because it selected a fixed blue fixture. |
| V7 | The tall blue cylinder has weak colour contrast but measurable height. | Require a local board-plane residual >=30 mm. | 63.39%; retained only for the known tall cylinder/fixed setup. |
| V8.1 | Visible top/silhouette position created false boundary decisions. | Use calibrated homography and support-plane contact footprint. | Relation 68.03% -> 87.70%; retained. |
| V8.2 | Perspective made upright red bricks look vertically elongated. | Require both 2-D side shape and depth-height p95 >=60 mm. | Orientation 61.48% -> 74.59%; retained. |
| V8.3 | A stationary blue fixture was selected as LEGO. | Add narrow fixed-camera identity exclusions and conservative rejection. | Fixture selections 11 -> 0; retained. |
| V8.4 | Blue objects outside the board were often absent after fixture removal. | Separate inside dark-blue recovery from outside high-saturation recovery and widen only the blue search band. | 11 fields improved, 0 regressed; retained as current candidate. |

The correct sentence is: **the algorithm evolved from measured failure modes,
and every proposed fix had to pass replay comparisons before integration.**

## 5. Learned Or Alternative Algorithms That Were Tested

These are part of the research record, but they are not secretly mixed into
V8.4.

| Algorithm | Why it was considered | Result and decision |
| --- | --- | --- |
| HOG + class-balanced RBF-SVM | HOG represents local edge/orientation patterns; an RBF-SVM can learn nonlinear boundaries from a small dataset; class balancing prevents common upright samples from dominating. | R19 fitted 22/22 training but did not improve validation/test and missed all four held-out upside-down targets. Rejected. |
| Mask-isolated HOG + RBF-SVM | Removing the background should reduce scene memorisation. | R20 test fell 3/5 -> 1/5. The automatic masks and data diversity were insufficient. Rejected. |
| Pose-diversity training extension | The failure suggested missing pose/colour diversity rather than a stronger classifier. | R21 corrected one held-out yellow upside-down target without regression, but validation did not improve. Promising data direction, not integrated. |
| Synthetic HOG/SVM and augmentation | MuJoCo gives exact cheap labels and controlled perturbations; augmentation tests sensitivity to view and appearance. | Orientation feasibility improved in some splits, but spatial relation was weak and split-sensitive. Kept only as simulation evidence. |
| Depth-profile morphology | Blue-on-blue colour fails, so the shape of elevated pixels in the depth heatmap may distinguish upright/side poses. | R22 improved clear test side poses but failed occlusion and regressed validation. Heatmaps remain diagnostic only. |
| Two-feature depth confirmation gate | Combine two plateau fractions and accept only selective high-confidence cases. | R23 fitted training and improved test but reduced validation accepted accuracy. Rejected. |
| Signed-margin selective rejection | A near-boundary physical margin can identify risky decisions even if it cannot identify the exact class. | R24-R26 removed accepted relation errors at 86.07% coverage, but strict action accuracy fell because 14 outputs became `inspect_again`. Implemented only as an optional, default-off safety mode. |
| Coordinate-descent board calibration | Eight board-corner coordinates can be optimised against reviewed board masks. | R27 improved board-mask IoU but caused five downstream task regressions for one improvement. Rejected; a prettier outline alone is not a better task calibration. |
| Generic COCO YOLO11n zero-shot | Test whether an off-the-shelf detector already recognises LEGO. | It returned unrelated COCO classes because COCO has no LEGO class. Rejected as a LEGO detector. |
| SAM/SAM2 mask proposal | Reduce the time needed for manual instance masks. | Annotation assistant only. Every mask must be manually corrected; it is not ground truth or the current inference model. |
| C1a YOLO11n-seg transfer-learning pilot | The supervisor requested a clearly defined supervised model with train/validation/test data. Instance segmentation can separate object pixels from the board before local orientation and Method B geometry. | Trained and frozen-tested: 3/4 recall, 3/3 matched identity, mask IoU 0.7253. Retained only as small-sample mask/identity feasibility because one blue side object is missed and duplicate red candidates remain. |
| RealSense D1 interpretable RGB-D rules | Real aligned depth can measure height above a support plane and reduce blue-on-blue ambiguity without needing a large training set. | Frozen test 12/13 orientation, macro F1 91.11%. Separate fixed-camera pilot; no ZED fusion or boundary-relation claim. |

## 6. What Is Fixed And What Changes By Situation

### Frozen for the independent test

- Method A code and thresholds.
- Method B V8.4 code, HSV ranges, morphology kernels, candidate scores,
  relation thresholds and orientation rules.
- The chosen camera calibration after the empty-board setup check.
- The list of expected object colours for each recording.
- The ground-truth definitions and evaluation metrics.

### Conditional but predefined

- Red, yellow and blue use different known-colour and shape rules.
- Blue invokes the depth/dark-blue/outside-saturation branches because it is
  the same colour as the baseplate.
- Red vertical profiles invoke the 60 mm depth confirmation gate.
- Multi-object proximity invokes overlap/occlusion reasoning.
- Low visibility invokes rejection instead of a forced orientation.

### Must be recalibrated in a new scene

- The four blue-board corner coordinates.
- The fixed blue-fixture exclusion regions.
- Camera-to-board geometry and possibly colour/exposure conditions.

Recalibration is allowed before a new test set is viewed. Changing these values
after seeing test predictions would be test leakage.

## 7. Current Data And Training Truth

- The 108 recordings from 2026-07-21 are the development set used to discover
  and diagnose V2-V8.4. They cannot also prove independent final accuracy.
- Ground truth comes from physical placement notes, measured board/object
  dimensions, user-reviewed visible masks and controlled labels. Codex does not
  generate ground truth.
- Batch 01 contains eight reviewed images and 10 reviewed instances.
- R28.1 corrected P013/P037 visible-silhouette semantics and reduced semantic
  audit flags from two to zero.
- R29/R21.1 reran the R21 pose-diversity probe with six reviewed Batch 03 masks.
  All six boxes changed, but 0/41 predictions changed; validation stayed 6/8 and
  test 4/5. This validates the annotation path but does not create V8.5.
- Batch 02 v2 is complete. The combined C1 pilot has 21 reviewed images / 28
  objects with leakage-free 17/2/2 image train/validation/test splits.
- The 42 primary July 29 recordings have now been evaluated once as a held-out
  test set. They must not be reused for C1 threshold or model selection.
- All 55 RealSense BAG files have aligned middle-frame RGB-D extracts. The
  separate D1 frozen orientation pilot scores 12/13 with 91.11% macro F1; its
  accurate board-relation and moved-camera generalisation remain untested.

## 8. Five Questions The Supervisor May Ask

### What AI model are you using?

> Method A and Method B are not trained AI models. They are reproducible rule
> and geometry pipelines. I tested HOG with a class-balanced RBF-SVM, but the
> held-out gate failed, so I rejected it. I then trained a separate
> YOLO11n-seg C1a pilot on reviewed masks. Its four-object test recalled 3/4
> objects and it remains a mask/identity feasibility result, not a complete
> orientation system or a hidden replacement for Method B.

### Where does ground truth come from?

> Ground truth comes from controlled physical placements, manual orientation
> records, measured board and LEGO dimensions, and manually reviewed masks.
> Automatic HSV or SAM proposals are only annotation aids.

### Why use depth?

> RGB is ambiguous for blue-on-blue objects and perspective boundary cases.
> Depth and calibrated geometry supply height and support-contact evidence. On
> the independent July 29 primary test, Method B improves relation from 66.67%
> to 88.10%, while orientation remains weaker at 66.67% and compound poses fail.

### Why not just train YOLO immediately?

> A supervised model needs consistent reviewed masks, labels and leakage-safe
> splits. I waited for Batch 02 v2 review, froze the split and protocol, then
> trained C1a. The small test just passes its feasibility gate but is too small
> for a population-level claim. The rule methods remain the fair system
> baseline and expose which task layer benefits from depth.

### What is your engineering contribution?

> The contribution is a systematic, reproducible comparison of RGB and
> geometry-aware approaches, full-footprint boundary reasoning, explicit
> uncertainty evaluation, difficult-condition analysis, and documented
> acceptance or rejection of every attempted change. The occlusion test shows
> that uncertainty handling is currently inadequate, so this is not a claim of
> a universal perfect detector or completed ZED RGB-D fusion.

## 9. Suggested Study Order For Tonight

1. Memorise Sections 1 and 2 first.
2. Learn Method A and the Method B module table in Section 3.
3. Learn the failure-to-change sequence V2 -> V8.4 in Section 4.
4. Remember only the main lesson from each rejected experiment in Section 5;
   do not memorise every threshold.
5. Practise answering the five supervisor questions in Section 8 aloud.
