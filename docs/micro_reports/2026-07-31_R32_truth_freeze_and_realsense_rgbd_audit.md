# R32 微报告：真值冻结与 RealSense RGB-D 审计

日期：2026-07-31  
状态：完成  
范围：7 月 29 日数据完整性、人工真值和 RealSense RGB-D 可用性；不包含 RealSense 分类准确率

## 做了什么

- 审核并冻结 60 条 ZED 录像的 63 个物体真值。
- 审核并冻结 55 条 RealSense BAG 的 64 个物体真值。
- 把动态录像中的稳定窗口、人工操作窗口和遮挡窗口分开记录。
- 从四条代表性 BAG 回放 RGB 与深度，完成深度对齐和点云重建检查。

## 为什么这样做

正式比较算法前，必须先固定 ground truth，防止看到预测结果后再改标签。
RealSense Viewer 中没有单独显示“3D 录像”并不代表没有保存点云：BAG 保存了
深度、彩色图、相机内参和时间戳，点云可以在回放时重新计算。

## 怎么做的

1. 按实验计划和人工复核说明填写每条录像的朝向、位置关系、动作和排除窗口。
2. 运行真值校验器，检查缺失值、非法标签和录像路径。
3. 冻结通过检查的 CSV，并生成带 SHA-256 的冻结清单。
4. 对边界、蓝色物体、多物体和遮挡四种代表情况回放 BAG。
5. 将深度对齐到彩色图后，用相机内参反投影为三维点。

## 结果

- Ground-truth gate：`READY`。
- 校验结果：`errors=0`、`incomplete=0`、`warnings=0`。
- ZED：60/60 条录像存在并通过路径检查。
- RealSense：55/55 条 BAG 存在并通过路径检查。
- 代表性 BAG 均包含 `848x480 @ 30 fps` 深度和 `1280x720 @ 30 fps` RGB。
- 对齐深度有效率为 88.32% 至 90.17%。
- 每个代表帧可重建约 813,973 至 830,969 个有效三维点。
- 四条代表性点云回放全部通过，因此当前数据不需要补录。

## 结果代表什么

这证明 RealSense 数据足以支持后续真实 RGB-D/点云实验，但目前只证明了
“数据可用”和“点云可重建”。项目尚未实现并评估 RealSense 的完整状态分类
管线，因此不能把这些结果写成 RealSense 识别准确率，也不能声称 ZED 已完成
真实深度融合。

## 证据位置

- 冻结清单：`./data\lab_2026-07-29\06_frozen_ground_truth\freeze_manifest.json`
- RealSense 点云审计：`./evaluation\lab_2026-07-29\realsense_pointcloud_replay_audit.json`
- RealSense 人工审核来源：`./data\lab_2026-07-29\05_manual_review\human_review_provenance_realsense_2026-07-31.json`
- ZED 人工审核来源：`./data\lab_2026-07-29\05_manual_review\human_review_provenance_zed_2026-07-31.json`

## 下一步

在不改动冻结测试标签的前提下，单独开发一个最小 RealSense RGB-D 基线：先做
平面拟合、板面上方点分割和高度特征，再在训练/验证数据上决定是否加入分类器。

## 2026-07-31 全量补充审计

- 已从全部 55/55 条通过人工审核的 BAG 中提取审计中间帧的 RGB、对齐原始
  `uint16` depth、depth scale 和彩色预览；平均有效深度比例为 89.67%。
- 三条空板重复通过 RANSAC 支撑平面拟合：平面内点比例约
  99.94%--99.98%，中位残差约 0 mm，MAD 约 0.56 mm。
- 标定外边界足以限制候选和拟合支撑平面，但没有被认证为毫米级
  `inside_full/boundary_overlap/outside` 真值，因此后续 D1 只正式评价朝向。
- 本节替代“只检查四条代表 BAG”的数据可用性结论；原四条点云结果仍作为
  可视化和三维重建证明保留，不另建重复报告。

新增证据：

- `./data\lab_2026-07-29\realsense_rgbd_middle_v1\`
- `./evaluation\realsense_d1_rgbd_pilot_v1\calibration\`
- `./src\extract_realsense_middle_rgbd.py`
- `./src\calibrate_realsense_support_plane.py`

## 原始视频归档与路径复现

- 213 个 SVO2（2,369,343,767 bytes）已从 D 盘项目数据目录移动到
  `private raw-video archive\project_data_archive\data\` 的镜像结构。
- 14 个原目录均替换为 junction，所以已有脚本仍使用原
  `./data\...` 路径，无需改代码或 CSV。
- RealSense 的 55 个 BAG 继续位于既有 F 盘 junction；总大小
  63,204,471,918 bytes。
- 迁移后 7 月 29 日 validator 仍为 `READY` 且错误/缺失/警告均为 0；
  7 月 21 日 108/108 条 ground-truth 录像原路径可读。
- 代表 SVO2 的 D-junction 与 F 实体 SHA-256 均为
  `39A8689B3637318D905C102AAE5E56E176027C3F6E268FE2CB16BB516BC67AE0`。

归档清单：
`./data\raw_video_archive_junctions_2026-07-31.csv`。

## 需要学习的知识

- **Ground-truth freeze**：测试前固定标签，防止评价泄漏。
- **Depth-to-colour alignment**：把深度像素映射到彩色相机坐标。
- **Back-projection**：利用相机内参把二维深度恢复成三维点。
- **Point cloud**：由大量带三维坐标的点表示场景几何。
