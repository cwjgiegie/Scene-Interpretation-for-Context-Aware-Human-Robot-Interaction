# 2026-07-29 Final Laboratory Evidence Session

## 实际采集状态（实验后更新）

- 实验室采集已经结束；本节以下内容保留为采集时使用的计划和操作记录。
- ZED 实际得到 60 段可回放 SVO2：42 段主要 held-out test、12 段可选复合姿态/边界
  录像、6 段补充录像。
- RealSense 实际得到 55 段可回放 BAG：18 段核心传感器实验、37 段补充录像。
- 两种传感器没有形成逐条同步或像素级配对；后续只能做 category-matched 对比。
- 人工真值尚待在 `data/lab_2026-07-29/05_manual_review` 冻结。冻结前不运行最终 A/B
  评分，也不把录制计划标签当成实际实验结果。
- 距离蓝板超过 80 mm 的 LEGO 按预先约定作为远处背景忽略；近边界目标仍必须标为
  `inside_full`、`boundary_overlap` 或 `outside_near`。

## 1. 本次实验的唯一目标

这次进入实验室是最终证据采集，不是继续调阈值。进入实验室前冻结：

- Method A：单帧 ZED 左目 RGB 规则基线；
- Method B V8.4：固定相机、HSV/轮廓、ZED 深度残差、平面标定、完整接触 footprint 和时间多数投票；
- R24-R26 边界安全模式保持可选且默认关闭；
- 不创建 V8.5，不在 42 条测试录像上改算法。

旧的 108 条录像已经参与 V2-V8.4 的开发，所以只能叫 development set。新的
42 条录像必须在不查看 Method A/B 输出的情况下完整录完，才可以作为 held-out
test。RealSense 只做传感器质量对比，不宣称已经融合进 Method B。

## 2. 时间与优先级

| 阶段 | 建议时间 | 必须得到的结果 | 优先级 |
| --- | ---: | --- | --- |
| RealSense 设置与测试 BAG | 20-30 分钟 | 固定设置、可回放 BAG、2D/3D 截图和 PLY | P0 |
| RealSense 优先传感器实验 | 45-60 分钟 | 18/18 可回放 BAG、清单、代表截图/PLY | P1 |
| ZED 固定和空场标定 | 30-40 分钟 | 安装照片、测量、空板 SVO2、RGB/depth 图 | P1 |
| ZED 独立测试 | 90-120 分钟 | 42/42 可回放 SVO2 和完整真值记录 | P2 |
| 中途完整性检查 | 15 分钟 | 数量、命名、回放和第一份备份 | P2 |
| 弱类别训练素材 | 有剩余时间再做 | 与测试集分开的姿态多样性录像 | P3 |
| 最终备份 | 离开前 30 分钟 | 两份可读取副本 | P0 |

相机已经连接，因此先连续完成 RealSense P0/P1。ZED 在 RealSense 结束后按同一
case family 和有记录的板上位置补录；这属于 category-matched 对比，不虚称为同时
或像素级严格配对。不要为了可选训练数据牺牲 18 组或 42 条独立测试。

## 3. 到实验室前的准备

### 3.1 需要带的东西

- ZED、RealSense 和各自的 USB 3 数据线；
- 录制电脑和外置 SSD；
- 毫米尺、胶带、手机水平仪和手机相机；
- 红色长方体、黄色积木、高蓝色圆柱、最矮的可用蓝色积木；
- 黑色海绵只作光照辅助，不作任务边界；
- 至少两倍预计数据量的可用空间。

### 3.2 提前创建文件夹

```text
./data\lab_2026-07-29\00_setup\
./data\lab_2026-07-29\01_held_out_zed\
./data\lab_2026-07-29\02_realsense_pilot\
./data\lab_2026-07-29\03_training_only_optional\
./data\lab_2026-07-29\04_changed_camera_optional\
./data\lab_2026-07-29\ground_truth_photos\
```

复制 `config/v8_4_final_independent_repeat_manifest_template.csv` 到当天数据文件夹，
不要直接修改 `config` 中的模板。RealSense 使用
`config/2026-07-29_realsense_paired_pilot_manifest_template.csv`。

### 3.3 RealSense 软件已经配置

本机已固定使用官方稳定版 `2.56.5`：

- Viewer：`tools/realsense/v2.56.5/Intel.RealSense.Viewer.exe`；
- 设备检查：`tools/realsense/v2.56.5/rs-enumerate-devices.exe`；
- Python：`.venv-zed` 中的 `pyrealsense2==2.56.5.9235`；
- 固定设置：`config/realsense_lab_2026-07-29.json`。

在项目根目录运行：

```powershell
.\.venv-zed\Scripts\python.exe src\check_realsense_environment.py
powershell -ExecutionPolicy Bypass -File scripts\start_realsense_viewer.ps1
```

录制 BAG 只需要 Viewer，Python 绑定用于实验后读取和质量分析。不要在未知相机
型号时提前升级固件；先到实验室读取型号、序列号和当前固件，仅在无法正常串流时
再讨论固件处理。带直连 USB 3 端口和数据线，不使用无供电扩展坞。

官方安装说明：
`https://github.com/realsenseai/librealsense/blob/master/doc/distribution_windows.md`

## 4. 到实验室后的 ZED 固定与标定

1. 蓝色底板保持 42 cm 左右、35 cm 上下；物理蓝板外边缘是正确区域。
2. 尽量完全复用 2026-07-21 的 ZED 支架位置、高度、方向和俯角。
3. 使用 ZED 左目画面；必须看见蓝板四角，并在四边外各保留少量背景。
4. 使用 `HD1080`、`15 FPS`、`SVO2`。P1 不用 HD2K。
5. 记录曝光/白平衡是自动还是手动；42 条录像期间保持不变。
6. 固定相机、蓝板、机器人、灯和两个蓝色固定器后不要再移动。
7. 将空板画面与旧 V8.4 覆盖图对比。若旧四边形明显不贴合，只允许在看任何
   新测试预测之前重新记录四角，并立即冻结；之后不得按测试结果微调。

保存到 `00_setup`：

- 正面、侧面和接近俯视的三张安装照片；
- 左 ZED 镜头中心到板面的垂直距离；
- 镜头到板中心的水平偏移和相机俯角；
- 8-10 秒空板 SVO2；
- 空板左 RGB、depth/heat-map，软件允许时再存 point cloud 截图；
- 红色 upright 和高蓝圆柱 upright 的 RGB/depth 健康检查图。

热力图合格标准：板面总体连续；目标区域没有大片无效深度；红色和高蓝圆柱在
局部产生可见的深度变化。颜色不需要特别鲜艳。若空板大面积无效，只能在 P1
开始前修好一次设置。

## 5. 三种边界真值和组合标签

- `inside_full`：积木与板接触的完整底面，包括旋转后的四个角，全部在物理蓝板
  外边缘以内。
- `boundary_overlap`：完整接触底面一部分在板内、一部分越过物理边缘。
- `outside`：完整接触底面全部在板外。
- `signed margin`：最近接触点距边界的有符号距离。`+3 mm` 表示仍在板内 3 mm；
  `-8 mm` 表示越界 8 mm；接近 `0 mm` 表示压边。
- `upright + inside_full + ready_to_use`：姿态正确、完整底面全在正确区域内，系统
  建议可直接使用。
- `upright + boundary_overlap + reposition_required`：姿态正确但压边，需要移回板内。
- `upside_down + inside_full + flip_required`：位置正确但倒置，需要翻转。
- `on_side + inside_full + rotate_or_reposition`：侧放在板内，需要旋转或重新摆放。
- `occluded_or_uncertain + inspect_again`：证据不足，不强行输出确定状态。

所有近边界真值以毫米尺和接近俯视的手机照片为准，不能只凭斜视 ZED 画面判断。

## 6. 每条 ZED 测试录像的固定动作

1. 先读 CSV 下一行的 `sample_id`。
2. 拿起再放下积木，不从上一个位置直接滑过去。
3. 运行算法之前先写真值。边界样本记录边、yaw、毫米 margin，并拍俯视照片。
4. 手完全离开画面，静止录 8-10 秒。
5. 文件名包含 sample id、分辨率、序列号和时间。
6. 填写 `source_svo2`、时间、`manual_truth_checked=yes` 和备注。
7. 只检查文件存在并可播放，不运行 Method A/B。

每录完一个组，抽查该组第一、中间和最后一个文件。损坏文件重新录，并在备注写明，
不要拿另一摆位静默替代。

## 7. 42 条 held-out ZED 测试的摆法

| 组 | 数量 | 具体摆法 | 真值组合 |
| --- | ---: | --- | --- |
| R1 | 3 | 红色 upright，三个新的中央位置，离所有边至少 30 mm | upright + inside_full + ready_to_use |
| R2-upper | 3 | 红色 upright、yaw 45 度，最近旋转角距上边约 +2/+3.5/+5 mm | upright + inside_full + ready_to_use |
| R2-right | 3 | 同样 +2/+3.5/+5 mm，改为右边三个新位置 | 同上 |
| R3-upper | 3 | 红色 upright，越过上边约 -3/-8/-15 mm；yaw 0/25/45 度 | upright + boundary_overlap + reposition_required |
| R3-right | 3 | 同样 -3/-8/-15 mm，改为右边 | 同上 |
| R4 | 3 | 红色 upright 完全在板外，最近点至少在板外 20 mm | upright + outside + reposition_required |
| B1-centre | 3 | 高蓝圆柱 upright，裸蓝板中央三个新位置，不垫海绵 | upright + inside_full + ready_to_use |
| B1-edge | 3 | 高蓝圆柱完整圆形底面在边内 +2 至 +5 mm | upright + inside_full + ready_to_use |
| B2-overlap | 3 | 高蓝圆柱约 1/4、1/2、3/4 圆形底面越边 | upright + boundary_overlap + reposition_required |
| B2-outside | 3 | 高蓝圆柱完全在板外至少 20 mm，三个位置 | upright + outside + reposition_required |
| O1-centre | 3 | 红色 upside_down，中央三个位置，大孔朝相机 | upside_down + inside_full + flip_required |
| O1-edge | 3 | 红色 upside_down，仍完整在边内 +2 至 +5 mm | upside_down + inside_full + flip_required |
| O2-long | 3 | 红色稳定放在长侧面，中央三个位置 | on_side + inside_full + rotate_or_reposition |
| O2-wide | 3 | 红色稳定放在宽/端侧面，中央三个位置 | on_side + inside_full + rotate_or_reposition |

总数必须是 42。完成后核对：R1=3、R2=6、R3=6、R4=3、B1=6、B2=6、
O1=6、O2=6；抽查首/中/尾录像；先备份一次，再开始 RealSense。

## 8. RealSense 第一次使用：逐步操作

### 8.1 连接与确认

1. 已确认设备为 **Intel RealSense D435I**，USB `3.2`，序列号
   `408322071715`，固件 `5.17.3.10`。
2. 保持 RealSense 直接连接 USB 3，不使用无供电扩展坞。
3. 关闭其他可能占用 RealSense 的相机程序，只保留一个 Viewer。
4. 如果 Viewer 看不到相机：换直连 USB 3 口、换数据线、重开 Viewer；仍失败则
   截图并记录，不要在未知状态下继续录制。

### 8.2 固定机位

1. 当前 RGB 视角可用：蓝板四边和四角可见，红色 LEGO 清晰，斜俯视角适合拟合
   板平面和观察物体高度。现在只做小幅微调，不重新寻找完全不同的机位。
2. 固定后保证蓝板四角离画面边缘至少约 20-30 像素，近边和远边 LEGO 都不会
   被裁掉；不让机器人遮住蓝板边缘。
3. 不移动 ZED；把 RealSense 固定在 ZED 左镜头旁边，尽量做到光心高度差不超过
   约 2 cm、俯仰/偏航差不超过约 3 度。
4. 拍正面和侧面照片，并测量两光心的左右、上下、前后偏移。不是要求两个视角
   完全相同，而是要求偏移可追踪。

### 8.3 Viewer 中的设置

1. 先切到右上角 **2D**。如果无法改 profile，先把 **Stereo Module** 和
   **RGB Camera** 右侧开关关闭，设好后再打开。
2. 展开 **Stereo Module**，Depth 选择 `848x480`、`30 FPS`、`Z16`。
3. 展开 **RGB Camera**，Color 选择 `1280x720`、`30 FPS`、`RGB8`。
4. 先完成 profile、Motion、Emitter 和 exposure 的全部设置，**最后一步**再把
   **Preset** 从 `Custom` 改为 **High Density**。Viewer 在之后改动深度控制时会
   重新显示 Custom；一旦发生，必须重新选择 High Density。选定后整批不再更改。
5. 保持已检测到的设置：Emitter `On`、Laser Power `150`、Stereo Auto Exposure
   `On`、Gain `16`、Color Auto Exposure `On`、Auto White Balance `On`。
6. **Motion Module 保持 Off**。不要开启 Hole Filling 来掩盖无效深度；黑洞比例
   本身就是这次传感器实验要记录的结果。其他高级参数保持默认。
7. 如果首条测试 BAG 掉帧或不能回放，才退到 Depth/Color 都为
   `640x480 @ 30 FPS`，并从头统一使用 fallback；不能在 18 条中混用 profile。
8. 连续串流并预热 5 分钟，确认 RGB、Depth 都稳定，再录测试 BAG。
9. 点击齿轮进入 **Playback & Record**：选择 **Ask me every time**；默认目录设为
   `./data\lab_2026-07-29\02_realsense_pilot\bags`；ROS-bag
   Compression 保持 **Use device defaults**，点击 **Apply -> OK**。
10. **Performance** 保持当前设置；若长时间运行出现 Viewer 卡顿或显存/内存异常，
    再关闭 `Use GLSL for Rendering`，并将该变化写入清单，不能无记录地中途切换。
11. **General** 中 `Metric System`、日志到 console 和 Warn 均可保持；不要启用 DDS。

### 8.4 3D 模式按钮怎么使用

3D 是实时/回放点云检查，不是另一种录像格式：

1. 点击右上角 **3D**。
2. **Source** 选择 `Stereo Module / Depth`；**Texture** 选择
   `RGB Camera / Color`，让深度点云贴上 RGB 颜色。
3. 点击 **Reset** 把虚拟视角恢复到默认。只有需要旋转观察时才点 **Unlock**；
   这只改变屏幕中的虚拟观察角，不改变真实数据或相机标定。
4. **Shading** 的主诊断视图选 **Raw Point-Cloud**，避免网格显示让人误以为黑洞
   已被真实测量。需要观察表面外观时可另存一张 **Flat-Shaded Mesh** 截图，但它
   只是第二显示视图，不作为有效深度率依据。
5. **Measure** 用于诊断：点第一个有效点，再点第二个有效点，读取两点距离。
   不要点黑色区域，因为黑色表示该像素没有有效深度。
6. **Export** 只把当前一帧保存为 `.ply` 点云。测试 BAG 导出 1 个 PLY；正式
   实验每个 case family 导出 1 个代表 PLY，不需要每条都导出。
7. **Pause** 只用于静止查看，不在正式录制期间使用。

当前 3D 图中的黑洞主要集中在反光区、遮挡边缘和 LEGO 附近。先用 High Density
重新观察；剩余黑洞要保留并量化，不能靠显示滤波把它们藏起来。

### 8.5 先做一条测试 BAG

1. 测试场景只保留一个红色 LEGO；移走黄色和蓝色 LEGO。把红色放在蓝板中央偏左
   或偏上，使用当前已消除明显强反光的稳定照明，作为设置测试，不计入正式
   18 组。当天不再人为制造强反光；已有 ZED 强反光录像保留为既有困难条件证据。
2. 回到 **2D**，点击左侧设备栏白色圆形 **Record**，保存为
   `./data\lab_2026-07-29\02_realsense_pilot\bags\_PILOT_D435I_848x480_30_highdensity_red_centre.bag`。
3. 场景完全静止录 12 秒：前 2 秒稳定、中央 8 秒有效、后 2 秒余量；再次点击
   **Record** 停止。录制期间不点 Pause、Measure 或 Export。
4. 点击 **Add Source -> Load Recorded Sequence**，加载该 BAG；检查 Color 和
   Depth 都能播放，拖动到中间帧。
5. 切换 **3D**，按 8.4 设置 Source/Texture，检查蓝板平面和红色 LEGO 是否可见。
6. 将 RGB、Depth、3D 三张截图保存到 `02_realsense_pilot/screenshots`，并用
   **Export** 将一个中间帧 PLY 保存到 `02_realsense_pilot/pointclouds`。
7. 只有 BAG 可回放、10 秒内没有明显卡顿、完整蓝板仍可见，才进入正式 18 组。
8. 正式开始前再展开 Stereo Module 和 RGB Camera，截图证明 Depth 是
   `848x480 @ 30 Z16`、Color 是 `1280x720 @ 30 RGB8`；目前提交的截图尚未显示
   profile，因此这一项仍属于待确认，而不是已完成。
9. 同一张最终截图还必须显示：`Preset = High Density`、`Motion Module = Off`。
   当前 3D 截图中的 Raw Point-Cloud 和 Color texture 已通过检查，但 Custom 与
   Motion On 尚未通过。

### 8.6 18 组 RealSense 优先实验

先连续录完 18 条 RealSense BAG，不在中途切换 ZED。每个非空 family 使用统一的
`A/A/B` 规则：`01` 和 `02` 保持完全相同的物体、位置、yaw 和状态，用于测重复性；
`03` 移到第二个受控位置 B，允许改变平面 yaw，但 orientation 和 target relation
标签必须保持不变。移动后等待 3 秒再录。每次变更 family 或位置时拍一张 RGB
位置照片，并按蓝板 studs/边距记录位置，供 ZED 稍后重建同类场景。ZED 后续不是
像素级严格配对，报告时称 category-matched comparison。

| 组 | 重复 | 摆法 |
| --- | ---: | --- |
| S0 | 3 | 空蓝板；三条之间不移动相机、蓝板或灯光 |
| S1 | 3 | 高蓝圆柱 upright + inside_full；01/02 中央 A，03 内部位置 B |
| S2 | 3 | 优先最矮蓝色积木 upright + inside_full；无该物体则统一改为蓝圆柱 on_side + inside_full；仍按 A/A/B |
| S3 | 3 | 红色 upright + inside_full；01/02 同一近边 A，03 换另一条边 B；记录毫米 margin |
| S4a | 3 | 红色 upside_down + inside_full；01/02 中央 A，03 内部位置 B；按 A/A/B |
| S4b | 3 | 红色 on_side + inside_full；01/02 中央 A，03 内部位置 B；按 A/A/B |

命名示例：`RS_S1_01_tall_blue_inside.bag`。每条 BAG 场景静止 10 秒；停止后立刻填写
当天清单 `data/lab_2026-07-29/02_realsense_pilot/realsense_paired_pilot_manifest.csv`。
每组当前保存 RealSense BAG、物理真值和设置行，并将 `zed_svo2` 留空。每个 family
保存至少一套 RGB/Depth/Raw Point-Cloud 截图及一个代表 PLY。

正式数据以 `.bag` 为主：它保存同步的 Color、Depth、时间戳、相机内参，并在启用时
保存 IMU 流；Viewer 或 `pyrealsense2` 回放时可重新生成逐帧点云。`.ply` 只是选定
某一帧的点云快照，用于人工检查和展示，不能代替可回放的 BAG。

每条 BAG 固定录 10 秒。场景先摆好、手完全离开并等待 3 秒，再点击 Record；录制
期间不移动物体、不遮挡、不改变灯光，也不点击 3D Measure/Export。停止后等待
2-3 秒再开始下一条。`01` 和 `02` 之间不触碰场景；只在录 `03` 前执行位置 B。

RealSense 的后续比较只回答传感器问题：物体/板 mask 内有效深度比例、板平面
RMSE、median/p95 相对高度、重复间高度离散，以及矮蓝物体能否从蓝板稳定分离。
它不是已完成的 ZED+RealSense 融合算法。

## 9. 可选训练素材

完成 P0-P2 后才做，并放在 `03_training_only_optional`，绝不能并入 42 条测试：

- 红色 upside_down、长侧放、宽侧放各 6 条；
- 黄色 upside_down、侧放各 6 条；
- 蓝圆柱侧放 6 条；有矮蓝积木时再录其合理姿态。

使用中央和近边位置、少量自然 yaw 变化。它们是以后 C1/C2 的训练候选，必须再做
人工 mask，不用于立刻修改 V8.4 分数。

## 10. 离开前检查

- `00_setup` 的安装照片、测量、空板 SVO2、RGB/depth 图齐全；
- 42/42 SVO2 可播放，42/42 清单行完整；
- 所有近边界样本有毫米说明和俯视真值照片；
- P1 期间没有查看算法输出、没有改阈值；
- 18/18 RealSense 配对有 SVO2、BAG、固定设置和截图；
- held-out、sensor pilot、training-only、moved-camera 数据在不同文件夹；
- 所有必须数据已有两份可读取副本，再清理临时 C 盘文件。

## 11. 实验后怎么分析

1. 先冻结人工真值，不先看预测再改标签。
2. 在同一 42 个组件上分别回放 Method A 和 Method B V8.4。
3. 输出 orientation、relation、action 的 accuracy、per-class precision/recall/F1、
   macro-F1、confusion matrix、coverage/rejection rate 和 accepted accuracy。
4. 另外报告 field-micro agreement；严格三字段联合一致率单独报告，不再混叫
   “所有字段完全一致率”。
5. 按 normal、boundary、blue-on-blue、orientation 分条件列成功、失败和原因。
6. 不使用这 42 条录像调 V8.4；任何后续改动必须另建开发集并重新留出测试集。

## 12. 什么才算完成

项目不需要先达到一个随意指定的百分比才允许实验。最低可辩护完成条件是：方法冻结、
独立测试集、人工真值、A/B 同集比较、完整指标、失败/不确定样本保留、固定相机和传感器
限制写明。即使 held-out 结果下降，只要没有隐藏或反向调参，它仍是有效毕业设计结果。

较强的正结果是：Method B 在 held-out 的 relation 和 blue-on-blue 条件显著优于
Method A，同时诚实报告覆盖率。`upside_down` recall 若可靠地大于零会很有价值，但不是
实验有效性的先决条件。
