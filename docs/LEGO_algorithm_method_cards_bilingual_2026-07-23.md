# LEGO Algorithm Method Cards / LEGO 算法方法卡

**Purpose / 用途:** a bilingual, supervisor-facing explanation of the exact
algorithms inside the project-specific names `Method A` and `Method B V8.1`.

## 1. Naming Rule / 命名规则

`Method A`, `Method B V2` and `Method B V8.1` are **project method names**, not
single standard algorithms such as YOLO or SAM.

| Project name / 项目名称 | Defensible descriptive name / 可使用的描述性名称 | What it is / 它是什么 |
|---|---|---|
| Method A | **RGB Rule-Based Visual Baseline** / 基于 RGB 的规则视觉基线 | One left RGB image, colour/contour/shape rules, no depth and no temporal evidence. |
| Method B V8.1 | **Calibrated RGB-D Contact-Footprint Scene Interpretation Pipeline** / 标定式 RGB-D 接触 footprint 场景理解管线 | A modular combination of segmentation, depth-plane geometry, contact footprint, orientation evidence and temporal safety logic. |
| S2.1 | **Class-Balanced Local-Object HOG + RBF-SVM Orientation Feasibility Probe** / 类别平衡的局部物体 HOG + RBF-SVM 朝向可行性验证 | Synthetic-only visual classifier. It is not the real ZED method. |
| S4 / S4.2 audit | **Augmented Class-Balanced Local-Object HOG + RBF-SVM Orientation Probe** / 增强式类别平衡局部 HOG + RBF-SVM 朝向验证 | Synthetic-only experiment; the original 86.67% orientation result is split-sensitive and is not retained as a stable gain. |
| S5.2 | **Pose-Disjoint Multi-View Augmented Local-Object HOG + RBF-SVM Orientation Feasibility Probe** / 姿态隔离多视角增强局部 HOG + RBF-SVM 朝向可行性验证 | Synthetic-only orientation experiment with three fixed camera perturbations per pose; it does not replace the real spatial pipeline. |

Two additional evaluated modules are kept separate from Method B:

- **C1a: YOLO11n-seg Transfer-Learned LEGO Instance Segmentation and Identity
  Feasibility Pilot**. It is a learned real-RGB mask/identity module, not an
  orientation system and not integrated into V8.4.
- **RealSense D1: Known-Inventory RGB-D Support-Plane Height and Appearance
  Orientation Pilot**. It uses aligned D435I depth and a RANSAC support plane;
  it is not ZED fusion.

Do not call Method B V8.1 "an AI/deep-learning model". Its correct
description is a **rule-based RGB-D geometric pipeline**. C1a is now trained,
but remains a separate feasibility pilot.

## 2. Method A / 方法 A

**Full name / 全称:** RGB Rule-Based Visual Baseline / 基于 RGB 的规则视觉基线.

| Stage / 阶段 | Standard algorithm name / 标准名称 | How it works / 如何实现 | Output / 输出 |
|---|---|---|---|
| A1 | Single-view RGB acquisition / 单视角 RGB 获取 | Read one centre-frame ZED **left** image with `DEPTH_MODE.NONE`. | BGR/RGB image only. |
| A2 | HSV colour thresholding / HSV 颜色阈值分割 | Convert BGR to HSV; threshold known red/yellow/blue ranges inside a board-centred search area. | Binary colour masks. |
| A3 | Morphological opening and closing / 形态学开闭运算 | Opening removes small isolated pixels; closing fills small gaps in LEGO colour regions. | Cleaner masks. |
| A4 | Contour extraction and geometric filtering / 轮廓提取与几何筛选 | `findContours`, area, bounding box and fill score select one candidate per known colour. | Object contour, mask, box. |
| A5 | 2D shape heuristics / 二维形状启发式 | Bounding-box aspect and simple dark-face evidence estimate upright/on-side; board-mask overlap estimates spatial relation. | Orientation, relation and rule-derived action. |

**What Method A deliberately does not use / 刻意不使用的内容:** depth,
board-plane fitting, physical millimetre footprint, frame aggregation and
temporal occlusion confirmation. It is the comparison baseline.

## 3. Method B V8.1 / 方法 B V8.1

**Full name / 全称:** Calibrated RGB-D Contact-Footprint Scene Interpretation
Pipeline / 标定式 RGB-D 接触 footprint 场景理解管线.

### B1. Board segmentation and calibration / 底板分割与标定

| Standard algorithm / 标准算法 | Chinese / 中文 | How it is implemented / 具体实现 | Why it exists / 对应问题 |
|---|---|---|---|
| HSV thresholding / HSV 颜色阈值 | 蓝色板颜色分割 | Convert image to HSV; threshold blue; limit it to a fixed camera ROI. | Find the blue task board despite the black table. |
| Morphological closing / 形态学闭运算 | 填补蓝板孔洞和小断裂 | 15x15 close joins gaps caused by studs/reflection. | Prevent the board from becoming fragmented. |
| Largest contour + convex hull / 最大轮廓与凸包 | 得到完整板面外形 | Retain a sufficiently large blue contour, take `convexHull`, fill the polygon. | Exclude the nearby blue fixture and recover one board mask. |
| Manual quadrilateral calibration / 手工四边形标定 | 固定相机完整板边界 | The HD1080 outer board corners came from user-verified boundary annotations. | Replace the earlier wrong internal ROI. |

### B2. Object candidate segmentation / LEGO 候选物分割

| Standard algorithm / 标准算法 | Chinese / 中文 | How it is implemented / 具体实现 | Output / 输出 |
|---|---|---|---|
| HSV colour segmentation / HSV 已知颜色分割 | 红黄蓝 LEGO 掩码 | Threshold each known colour; apply opening 3x3 then closing 5x5. | Candidate pixels. |
| Connected contour analysis / 连通轮廓分析 | 对候选块分组 | `findContours(RETR_EXTERNAL)` finds connected regions. | Candidate contour list. |
| Scale-normalised geometric filtering / 尺度归一化几何筛选 | 适应 HD720 到 HD1080 | Candidate area expectations are multiplied by detected-board area / legacy board area. | V4 correction: avoid rejecting valid HD1080 LEGO as too large. |
| Candidate ranking / 候选排序 | 选最可信目标 | Area and contour fill score rank candidates; a known oversized fixed blue fixture is rejected. | One candidate per expected colour. |

### B3. Depth-plane and height evidence / 深度平面与高度证据

| Standard algorithm / 标准算法 | Chinese / 中文 | Formula or implementation / 公式或实现 | Version role / 版本作用 |
|---|---|---|---|
| Robust least-squares plane fitting / 鲁棒最小二乘平面拟合 | 拟合蓝板深度平面 | Fit `z = ax + by + c` to valid board depth points with `numpy.linalg.lstsq`; remove outliers using median absolute deviation (MAD), then refit. | Gives the expected board depth at every image pixel. |
| Depth residual height map / 深度残差高度图 | 计算物体高于板面的高度 | `height(x,y) = z_plane(x,y) - z_depth(x,y)`. | Supports object selection and side-pose evidence. |
| Height percentile feature / 高度百分位特征 | 使用 p95 高度而非单像素 | Use the 95th percentile of valid candidate heights. | Reduces isolated depth-noise influence. |
| 30 mm residual gate / 30 毫米残差门控 | 高蓝圆柱筛选 | In V7, exposed-board blue candidate needs local residual `>= 30 mm`. | Separates known tall blue cylinder from shallow blue board/fixture in this setup. |

### B4. Orientation evidence / 朝向证据

| Standard algorithm / 标准算法 | Chinese / 中文 | How it is implemented / 具体实现 | Limitation / 局限 |
|---|---|---|---|
| Adaptive dark-region blob analysis / 自适应暗孔 blob 分析 | 检测底面大孔或顶面小凸起 | Within the candidate ROI, use a value-channel percentile-derived dark threshold, morphology, and contour area filtering. | Glare/overlap may hide or create dark regions. |
| Canny edge density / Canny 边缘密度 | 辅助纹理证据 | Run `Canny(gray, 45, 125)` within the candidate mask. | Weak evidence only; not a learned classifier. |
| Bounding-box aspect ratio / 包围框长宽比 | 侧放形状证据 | Use `w/h` and `h/w`; a tall/elongated profile plus high p95 height supports `on_side`. | Perspective can change the apparent aspect. |
| Rule fusion / 规则融合 | 组合多种姿态线索 | Red/yellow/blue use different ordered rules: side profile first, then cavity evidence, then upright fallback. | Current upside-down F1 is still 0.00 on real V8.1 development data. |

### B5. Contact footprint and calibrated spatial relation / 接触 footprint 与标定空间关系

| Standard algorithm / 标准算法 | Chinese / 中文 | How it is implemented / 具体实现 | Why it matters / 为什么重要 |
|---|---|---|---|
| Support-plane contact-band approximation / 支撑平面接触带近似 | 从抬高轮廓提取靠近板面的部分 | Keep lower 42% of the coloured contour; close small gaps. Red/yellow are shifted upward by a fixed 15% of object height; blue is unshifted. | Tilted camera makes top faces appear farther from their real contact location. |
| Planar homography / 平面单应性变换 | 像素坐标映射到板面毫米坐标 | `getPerspectiveTransform` maps the four calibrated board corners to a 420 x 350 mm plane. | Removes perspective before checking a known physical footprint. |
| Minimum-area rotated rectangle / 最小面积旋转矩形 | 估计物体平面 yaw | Transform contour points into board plane, use `minAreaRect` to estimate long-axis angle. | Needed for rotated red/yellow footprint corners. |
| Known-size rotated footprint reconstruction / 已知尺寸旋转 footprint 重建 | 构造完整 LEGO 接触矩形 | Use measured length/width, contact-band centre, yaw and four rotated corners. | A centre point alone cannot detect a corner crossing the boundary. |
| Signed nearest-edge margin / 带符号最近边距离 | 计算最近板边余量 | Compute min left/right/upper/lower corner margin in millimetres. | V8.1 only uses a limited fixed-camera red upper/right correction; it is not a universal tolerance. |
| Overlap-fraction decision rule / 重叠比例判定 | 输出 inside/overlap/outside | `>=0.92 -> inside_full`; `0.20-0.92 -> boundary_overlap`; `<0.20 -> outside`, subject to the limited V8.1 physical correction. | This is the strongest current real-data layer. |

### B6. Multi-object and temporal safety / 多物体与时间安全

| Standard algorithm / 标准算法 | Chinese / 中文 | How it is implemented / 具体实现 | Output / 输出 |
|---|---|---|---|
| Bounding-box overlap and centre-distance test / 包围框重叠与中心距离 | 判断接触/遮挡关系 | Pair candidates using overlap ratio and Euclidean centre distance; identify connected or stacked cases. | `separate_clear`, partial occlusion, stacked levels. |
| Majority vote aggregation / 众数时间聚合 | 多帧稳定输出 | Aggregate per-frame labels by most frequent value and report vote fraction as confidence. | Recording-level component state. |
| Area-ratio occlusion gate / 面积比例遮挡门控 | 遮挡时拒绝猜测 | Compare candidate area with median of initial 10 samples; after 3 consecutive samples below 65%, force `inspect_again`; release after 3 normal samples. | Conservative dynamic-occlusion behaviour. |
| Deterministic decision rules / 确定性决策规则 | 从状态导出动作 | `outside/overlap -> reposition`; upside-down -> flip; on-side -> rotate; low evidence -> inspect. | Explainable action recommendation. |

## 4. Version-to-Algorithm Map / 版本与算法对应

| Version / 版本 | Added or changed algorithm / 新增或改变算法 | Retained? / 是否采用 | Measured effect / 测得效果 |
|---|---|---|---|
| V2 | HSV segmentation, morphology, contours, initial depth/shape/orientation rules, fixed areas. | Frozen baseline. | All-field agreement 25.41%. |
| V4 | Board-area scale normalisation for contour area. | Yes. | 25.41% -> 41.26%. |
| V5 | User-verified full-board quadrilateral / complete board ROI. | Yes. | Relation 36.07% -> 56.56%. |
| V6 | Broad elevated-blue mask. | No. | Rejected: included stationary blue fixture. |
| V7 | Robust board-plane residual + `>=30 mm` blue gate. | Yes, scoped. | Blue-on-blue improvement; all fields 63.39%. |
| V8.1 | Contact band, homography, rotated known-size footprint, signed margin, limited fixed-pose correction. | Yes, fixed-camera candidate. | Relation 87.70%; all fields 75.14%. |
| S2.1 | HOG feature + RBF-SVM + class-weight balancing on simulated object crops. | Synthetic only. | Orientation 73.33% on 15 synthetic held-out images. |
| S4 / S4.2 audit | S2.1 plus six local image augmentations per development crop; then repeat on a corrected full-footprint, relation-stratified split. | Synthetic only. | Historical split orientation 86.67%, but the valid re-split is 53.33%; reject as a stable gain. |
| S5.2 | S5.1 data plus six local crop augmentations: three deterministic camera renders per exact pose, with every view of a pose kept in one split. | Synthetic orientation module only. | Per-view orientation 60.00% -> 73.33% and macro F1 56.47% -> 69.84%; spatial remains 46.67% and overlap F1 0.00. |

## 5. Exact Answer to a Supervisor / 可直接对导师说

> **English:** Method B V8.1 is not one black-box AI model. It is a calibrated
> RGB-D geometric pipeline: HSV and contour segmentation find known LEGO
> candidates; robust least-squares plane fitting turns ZED depth into height
> evidence; a contact-band and planar homography reconstruct a known-size
> rotated footprint on the board; rule fusion estimates orientation; and a
> temporal area gate outputs `inspect_again` during occlusion. The measured
> improvement is mainly spatial relation, not real orientation classification.

> **中文：** Method B V8.1 不是一个黑箱 AI 模型，而是一条经过标定的 RGB-D
> 几何管线：先用 HSV 与轮廓分割找到已知 LEGO，再用鲁棒最小二乘平面拟合把 ZED
> 深度变成高度证据，然后用接触带与平面单应性重建已知尺寸、可旋转的 footprint，
> 用规则融合估计朝向，最后用时间面积门控在遮挡时输出 `inspect_again`。目前可量化
> 的主要提升是空间关系，不是已经解决真实朝向分类。

## 6. Important Honesty Statement / 重要诚实说明

- The pipeline does not use YOLO, SAM, SAM2, a transformer, or a trained
  detector in its current real ZED results.
- `S2.1` and `S4` use standard HOG + RBF-SVM, but only on the 60-image
  synthetic proxy-brick dataset. The S4 result is split-sensitive and is not
  a retained performance claim.
- C1a now uses YOLO11n-seg transfer learning on manually reviewed real frames.
  Its frozen four-object test recalls 3/4 targets and reaches mean matched-mask
  IoU 0.7253; it is not a complete orientation or end-to-end system.
- RealSense D1 uses aligned D435I depth, RANSAC support-plane height and
  interpretable thresholds. Its frozen orientation test is 12/13 with 91.11%
  macro F1, but it is a separate fixed-camera pilot rather than ZED fusion.

## Code Traceability / 代码可追溯性

- `src/replay_method_a_rgb_lab_2026_07_21.py`
- `src/analyze_method_b_v8_contact_footprint_real_zed.py`
- `src/analyze_part3_random_lego_scenes.py` (`fit_depth_plane`)
- `src/evaluate_mujoco_rgb_hierarchical_s2.py`
- `src/train_c1_yolo_seg_pilot.py`
- `src/evaluate_c1_yolo_seg_pilot.py`
- `src/extract_realsense_d1_component_features.py`
- `src/evaluate_realsense_d1_orientation.py`
