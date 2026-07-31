# R36 微报告：RealSense D1 冻结朝向测试与不确定性诊断

日期：2026-07-31  
状态：冻结主测试完成；安全拒绝器为测试后诊断  
范围：RealSense D435I 独立 RGB-D pilot，不是 ZED RGB-D 融合

## 想解决什么

验证真实对齐 RGB-D 是否能提供比单纯 ZED RGB 轮廓更直接的朝向证据，尤其是
`upright`、`upside_down` 和 `on_side`；同时避免在遮挡或物体贴合时强行输出确定
结论。

## 使用的算法

1. **Depth-to-colour alignment**：把 BAG 的深度帧对齐到 RGB 坐标。
2. **RANSAC support-plane fitting**：在空板内区拟合蓝板支撑平面，计算每个像素
   相对平面的有符号高度。
3. **Known-inventory candidate association**：红/黄用 HSV 连通域并选择最靠近
   板区的候选；蓝色用高于平面 6 mm 的点，减去空板固定结构及红/黄掩膜。
4. **Interpretable midpoint decision rules**：阈值只由 `_01` 训练重复确定。
   蓝色主要使用高度 p95；红/黄色使用高度 p95 加候选内部暗像素比例。
5. **Selective rejection diagnostic**：候选面积极不合理或同帧物体掩膜距离过近
   时输出 `occluded_or_uncertain`，而不是强制分类。

这不是 HOG/SVM 或新的深度神经网络。选择简单物理特征的原因是训练样本很少，
而训练/验证中三种朝向已经能被高度和开孔外观分开，更复杂模型会增加过拟合且
更难向导师解释。

## 冻结方式

- `_01`：train；`_02`：validation；`_03`：test。
- 测试特征提取前冻结协议、输入 SHA-256、6 mm 高度阈值、三色决策规则和门槛。
- 门槛：候选覆盖率 >= 90%，朝向准确率 >= 80%，macro-F1 >= 75%。
- RealSense 板边界未认证为精确空间真值，所以主测试不评分位置关系。

冻结协议 SHA-256：
`E22B0A5332B63757F2AE1D121B8E3607B372B20660C0E798487983C566C5FCA3`。

## 结果

| 数据 | 候选覆盖 | 朝向准确率 | Macro-F1 | 结论 |
|---|---:|---:|---:|---|
| Validation，14 个清晰静态组件 | 14/14 = 100% | 14/14 = 100% | 100% | 规则可进入冻结测试 |
| Frozen test，13 个清晰静态组件 | 13/13 = 100% | 12/13 = 92.31% | 91.11% | 三个预设门槛全部通过 |

冻结 test 每类结果：

- `upright`：precision 87.50%，recall 100%，F1 93.33%（7 个）；
- `upside_down`：precision 100%，recall 66.67%，F1 80.00%（3 个）；
- `on_side`：precision/recall/F1 均为 100%（3 个）。

唯一错误是 `Y2_03_yellow_upside_down_inside_positionB`：真实为
`upside_down`，预测为 `upright`。其高度 p95 仍接近另外两条倒置样本，但 Position B
的侧面阴影令暗像素比例由约 5% 升到 29%，跨过了训练冻结阈值。中央大孔肉眼仍
明显，因此这是“暗像素比例对位置光照敏感”的真实失败，不能测试后调阈值消除。

## 不确定性迭代

### v1 失败

按颜色设置训练面积范围后，64 个组件的 uncertain precision 为 80.00%，recall 为
85.71%，F1 为 82.76%，清晰接受率为 94.00%。它误拒绝了三个 Position B 黄色
清晰样本，并漏掉两个只有时间上下文才能识别的动态 transition 中间帧。

### v2 改进

v2 使用全体训练物体的宽松全局面积范围，并把动态 transition 移交时间模块；
掩膜最小间距规则保持不变。在现有静态诊断范围内：

- 10/10 partial/interacting 组件输出 `occluded_or_uncertain`；
- 50/50 clear 组件保持 accepted；
- uncertain precision/recall/F1 均为 100%；
- 静态拒绝率为 16.67%；
- 4 个动态组件明确标记为 deferred temporal。

v2 是在观察 v1 失败后形成的工程改进，不是独立测试结果，不能与 92.31% 冻结
准确率混成一个数字。

## 成果代表什么

RealSense 真实 RGB-D 在这个固定相机、已知三类物体的小样本 pilot 中，已经提供
可复现的朝向证据，并明显覆盖蓝色倒置/侧放等 ZED 复合测试中的弱点。它仍没有
证明移动相机泛化、开放世界检测、毫米级板边界关系或完整 ZED 融合。当前最诚实的
结论是：**D1 朝向可行性门槛通过，静态不确定性策略可用作诊断，完整系统尚未达到
部署级泛化。**

## 证据与复现

```powershell
.\.venv\Scripts\python.exe .\src\extract_realsense_middle_rgbd.py
.\.venv\Scripts\python.exe .\src\calibrate_realsense_support_plane.py
.\.venv\Scripts\python.exe .\src\extract_realsense_d1_component_features.py --splits train validation --output-name development_features_v1
.\.venv\Scripts\python.exe .\src\evaluate_realsense_d1_orientation.py --features .\evaluation\realsense_d1_rgbd_pilot_v1\development_features_v1\component_features.csv --split validation --output .\evaluation\realsense_d1_rgbd_pilot_v1\frozen_validation_orientation_v1
.\.venv\Scripts\python.exe .\src\extract_realsense_d1_component_features.py --splits test --output-name frozen_test_features_v1
.\.venv\Scripts\python.exe .\src\evaluate_realsense_d1_orientation.py --features .\evaluation\realsense_d1_rgbd_pilot_v1\frozen_test_features_v1\component_features.csv --split test --output .\evaluation\realsense_d1_rgbd_pilot_v1\frozen_test_orientation_v1
```

主要目录：

- `./config\realsense_d1_orientation_pilot_frozen_2026-07-31.json`
- `./evaluation\realsense_d1_rgbd_pilot_v1\frozen_test_orientation_v1\`
- `./evaluation\realsense_d1_rgbd_pilot_v1\uncertainty_diagnostic_v1\`
- `./evaluation\realsense_d1_rgbd_pilot_v1\uncertainty_diagnostic_v2\`

## 下一步和要学的知识

- 论文主结果继续以冻结 ZED Method A/B 对比为主，RealSense D1 作为独立 sensor
  pilot 和未来融合方向。
- 动态 transition 使用连续帧确认，不允许静态中间帧替代时间推理。
- 需要理解：RANSAC 平面拟合、深度反投影、percentile height、macro-F1、confusion
  matrix、selective prediction/rejection，以及为什么 test 后迭代不能再称独立测试。
