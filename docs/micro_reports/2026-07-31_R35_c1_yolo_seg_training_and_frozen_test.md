# R35 微报告：C1 YOLO11n-seg 训练与冻结测试

日期：2026-07-31  
状态：C1a pilot 数值通过；完整 C1 不晋级

## 使用了什么算法

算法名称：**YOLO11n-seg instance segmentation with transfer learning**。

它以 COCO 预训练权重为起点，在 28 个用户人工审核实例上微调，输出三类任务物体的像素级掩膜：`red_brick`、`yellow_brick`、`blue_cylinder`。它的职责是替代脆弱的固定 HSV 候选，提供物体身份和外轮廓；它本身不输出 `upright/upside_down/on_side`，也不替代 Method B 的底板边界与接触 footprint 几何。

## 为什么选择它

- 用户人工描出的外轮廓可以直接作为实例分割监督；
- 比只输出矩形框更适合后续接触 footprint、遮挡比例和边界关系；
- YOLO11n-seg 是小型模型，CPU 可以在本项目数据量上完成一次可复现实验；
- 迁移学习降低了 28 个实例从零训练的风险。

## 怎样做出来的

训练前冻结：

- 数据：17 图/22 物体训练，2 图/2 物体验证，2 图/4 物体测试；
- 同一录像族不跨分区；
- 输入尺寸 640，batch 4，AdamW，初始学习率 0.001；
- 固定种子 20260731，最多 80 epoch，patience 20；
- 冻结前 10 层；关闭 mosaic、mixup 和 copy-paste；
- 测试置信阈值 0.25、NMS IoU 0.70；
- 协议、数据、初始权重和最终权重均记录 SHA256。

训练在第 70 个 epoch 自动早停，最佳模型来自第 50 个 epoch。训练和验证阶段没有读取测试分区。

## 验证结果

验证集只有 2 个 `upright` 物体，因此只作为学习诊断：

- 目标召回：2/2；
- 匹配类别：2/2；
- 匹配掩膜平均 IoU：86.19%；
- Ultralytics mask mAP50-95：70.20%。

P019 还检测到画面左侧真实存在、但没有被该标注任务要求描出的红色 LEGO。由于数据是部分标注，它不能记作假阳性，因此当前 precision 不可可靠估计。

## 一次性冻结测试

预注册 C1a 门：4 个测试物体中召回至少 75%，匹配类别准确率至少 75%，匹配掩膜平均 IoU 至少 70%。

实际结果：

- 目标召回：3/4 = **75.00%**；
- 匹配类别准确率：3/3 = **100.00%**；
- 匹配掩膜平均 IoU：**72.53%**；
- P013 红色 45 度压边：正确，mask IoU 82.38%；
- P044 倒置红色：正确匹配，mask IoU 66.94%；
- P044 倒置黄色：正确匹配，mask IoU 68.26%；
- P044 侧放蓝圆柱：未检出；
- P044 出现两个重复红色候选。由于部分标注限制，它们保存为未计分预测，但覆盖图显示其分离质量仍不适合直接部署。

因此 C1a **刚好通过小样本分割门**，但完整 C1 **不晋级**。测试只有 4 个物体，且关键的侧放蓝色仍失败，不能说模型已经解决泛化、姿态或蓝色同背景问题。

## 相比以前改变了什么

旧 HSV 在 4 个审核蓝色目标上完全没有可用提议；C1 能在验证集识别海绵前的直立蓝圆柱，并在测试中稳定分割红、黄重叠物体。它证明学习式掩膜有价值。与此同时，侧放蓝圆柱漏检和重复候选证明 28 个实例不足以独立替代规则系统。

正确组合应是：

```text
C1 学习式物体掩膜/身份候选
-> RGB 或 RGB-D 朝向证据
-> Method B 底板与接触 footprint 几何
-> 遮挡/低置信度不确定性门
```

不是 Method A、Method B、C1 三者随意混用，也不是按测试图临时选最好结果。

## 证据位置

```text
config/c1_yolo_seg_pilot_frozen_2026-07-31.json
evaluation/c1_yolo_seg_pilot_v1/c1_yolo_seg_training_summary.json
evaluation/c1_yolo_seg_pilot_v1/seed_20260731/
evaluation/c1_yolo_seg_pilot_v1/frozen_validation_evaluation_v2/
evaluation/c1_yolo_seg_pilot_v1/frozen_test_evaluation_v2/
src/train_c1_yolo_seg_pilot.py
src/evaluate_c1_yolo_seg_pilot.py
```

## 下一步

不再用 P013/P044 改 C1。下一步单独开发 RealSense RGB-D 小基线，验证支撑平面、板面以上高度、三维形状和蓝色侧放是否提供纯 RGB 没有的证据。RealSense 指标必须单独报告，不能写成已完成 ZED RGB-D 融合。

## 需要学习的知识

- Transfer learning：从预训练视觉特征开始，用小数据调整任务头。
- Early stopping：验证指标长期不再改善时停止，减少过拟合和无效训练。
- Partial annotation：未标注区域可能仍有真实目标，因此不能直接估计假阳性和 precision。
- Modular perception：分割、姿态、空间关系和不确定性是不同模块，单个模型通过不代表完整系统通过。
