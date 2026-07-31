# R33 微报告：Method A / Method B 冻结测试评估

日期：2026-07-31  
状态：完成  
范围：7 月 29 日冻结 ZED 数据；未使用测试结果调参

## 做了什么

使用同一套冻结人工真值回放 Method A 和 Method B，并分别计算朝向、目标区
位置关系、主动作、完整字段一致率、每类 precision/recall/F1、拒绝率以及动态
窗口表现。之后逐项检查两种方法发生变化的样本和 Method B 的失败样本。

## 为什么这样做

导师要求系统比较两种方法，并说明算法在什么条件下成功、什么时候失败以及
为什么失败。只给一个总体准确率会掩盖边界、倒置、侧放和遮挡的不同问题，
所以冻结测试被分成主测试、复杂组合、补充诊断和动态录像四部分。

## 核心算法区别

- **Method A：RGB-only rule-based baseline**。使用 ZED 左目 RGB、颜色候选、
  轮廓/形状和板面参考规则，不使用真实深度与时间确认。
- **Method B：geometry-aware rule-based method**。在颜色候选基础上加入固定相机
  板面标定、完整接触 footprint 的边界判断、姿态几何规则和时间证据。当前
  ZED Method B 的几何高度来自既有规则，不等同于完整真实 ZED RGB-D 融合。

## 主测试集结果（42 个物体）

| 指标 | Method A | Method B | B 相对 A |
|---|---:|---:|---:|
| 朝向准确率 | 52.38% (22/42) | 66.67% (28/42) | +14.29 个百分点 |
| 位置关系准确率 | 66.67% (28/42) | 88.10% (37/42) | +21.43 个百分点 |
| 主动作准确率 | 59.52% (25/42) | 71.43% (30/42) | +11.91 个百分点 |
| 所有适用字段完全一致 | 45.24% (19/42) | 61.90% (26/42) | +16.67 个百分点 |

Method B 在 8 个 Method A 错误样本上改为正确，在 1 个原本正确样本上发生
回退；另有 18 个两者都正确、15 个两者都错误。主要进步来自蓝色圆柱候选和
右上 45 度边界样本，因此最有证据支持的贡献是目标区位置关系判断。

## 复杂组合与失败结果

- 12 个复杂组合样本中，Method B 朝向为 0/12，位置关系和主动作为 10/12，
  所有字段完全一致为 0/12。Method A 的完整一致为 2/12。
- 主要失败包括：红色倒置孔洞阈值不泛化、红色长边侧放被判为朝上、蓝色
  圆柱顶部轮廓投影不能代表真实接触面、部分遮挡时仍强制输出确定标签。
- 主测试中两种方法的拒绝率均为 0。覆盖率虽然是 100%，但困难样本也不拒绝，
  说明系统存在过度自信，不能把零拒绝率解释为优点。

## 动态录像结果

- Z59 的稳定 outside、overlap、inside 窗口中，Method B 位置关系分别为
  25/25、30/30、28/28；朝向分别为 25/25、29/30、26/28。
- Z60 的遮挡窗口中，11 帧均未输出 `occluded_or_uncertain`，不确定/拒绝率
  为 0/11。这是明确失败：遮挡时算法仍输出 `upright + inside_full`。
- 动态窗口中的三样本确认是离线诊断，不应描述为已经部署的在线控制器。

## 结果代表什么

Method B 相比 Method A 在独立主测试上有明显提升，尤其是边界位置关系；但
它还不是可靠的完整 LEGO 状态识别器。朝向泛化、复杂组合和遮挡拒绝仍是主要
限制。这个结果同时包含成功和失败，适合用于论文中的方法比较、confusion
matrix 和限制讨论，不应只展示最好看的百分比。

## 评价纪律

- 7 月 29 日数据已经作为冻结测试，不再根据这些失败修改阈值后重新报告同一
  测试成绩。
- 后续改进必须在训练/验证数据（包括待完成的 Batch 02 v2）上进行。
- 完成改进后需要使用未参与开发的数据进行新的最终测试。

## 证据位置

- 指标：`./evaluation\lab_2026-07-29\final_metrics`
- 可展示的柱状图、混淆矩阵 PNG 和逐格 CSV：
  `./evaluation\lab_2026-07-29\final_metrics\figures`
- 配对变化与失败审计：`./evaluation\lab_2026-07-29\failure_audit`
- 动态窗口：`./evaluation\lab_2026-07-29\dynamic_zed_audit`
- 帧级覆盖图：`./evaluation\lab_2026-07-29\frozen_replay\method_b_artifacts\overlays_v8`

## 下一步

1. 等 Batch 02 v2 完成人工标注后，只在训练/验证分区改善倒置、长边侧放和
   `occluded_or_uncertain`。
2. 为蓝色圆柱尝试真实 support-plane 三维接触 footprint，而不是顶部轮廓投影。
3. 为 RealSense 单独建立最小 RGB-D 基线，不与现有 ZED 指标混写。
4. 保留 7 月 29 日全部预测和失败图，作为不可覆盖的审计证据。

## 在 VS Code 中怎样复核

在 VS Code 打开 `repository root`，启动 PowerShell 终端。现有冻结预测不需要
重新回放 60 条录像；可以直接从已保存 CSV 重算指标和图表：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\preflight_lab_2026_07_29_analysis.ps1

.\.venv-zed\Scripts\python.exe .\src\summarize_lab_2026_07_29_results.py `
  --method method_a=.\evaluation\lab_2026-07-29\frozen_replay\method_a_component_predictions.csv `
  --method method_b=.\evaluation\lab_2026-07-29\frozen_replay\method_b_component_predictions.csv

.\.venv-zed\Scripts\python.exe .\src\build_lab_2026_07_29_failure_audit.py
.\.venv-zed\Scripts\python.exe .\src\analyze_lab_2026_07_29_dynamic_zed.py
.\.venv\Scripts\python.exe .\src\plot_lab_2026_07_29_final_metrics.py
```

`replay_method_a_b_lab_2026_07_29.py` 才是调用 SVO2 和两种方法的完整回放入口。
因为冻结输出已经存在，日常检查不应使用 `--force` 覆盖它们；需要练习时应给
`--output-dir` 指定一个新的临时目录。

## 需要学习的知识

- **Held-out test**：开发期间不能用于调参的独立测试集。
- **Macro F1**：先分别计算每个类别的 F1，再平均，避免多数类别掩盖少数类别。
- **Selective classification / rejection**：证据不足时拒绝给出确定结论。
- **Error taxonomy**：按候选、姿态、接触面、遮挡等原因归类错误，而非只看总数。
