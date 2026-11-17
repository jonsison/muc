# GNN Hybrid Residual Dataset 实验手册

目标很简单：采到足够好的真实轨迹，让后处理可以训练

```text
真实下一步 = MicroPush 简化物理下一步 + GNN 残差
```

所以实验数据必须同时包含：视频、轨迹、动作、状态标签、protocol/segment、metadata。

## 0. 实验前确认

开始前确认这几件事：

- GUI 右上角能看到 `Load Protocol` 和 `Run Protocol`，不与其他按钮重叠。
- `action_data/residual_protocols/` 里有 6 个默认 `.xlsx`。
- 相机 fps 和生成 protocol 的 fps 一致，默认按 24 fps。
- 先调好 robot/cell mask，再开始正式 recording。
- 开始 recording 前，必须先选中要记录的 robot/cell，否则输出 workbook 可能没有对应 sheet。

默认 protocol 文件：

```text
action_data/residual_protocols/
  robot_static_drift.xlsx
  cell_passive_drift.xlsx
  free_motion_heading_frequency_sweep.xlsx
  stop_go_response.xlsx
  free_motion_predefined_trajectories.xlsx
  multi_cell_threading_open_loop.xlsx
```

如果要重新生成：

```bash
cd magnetoacoustic-microrobotic-system
PYTHONPATH=. python scripts/generate_experiment_protocols.py \
  --output-dir action_data/residual_protocols \
  --fps 24
```

## 1. GUI 怎么用

### A. 跑 open-loop protocol

用于：静置/漂移、无细胞自由运动、频率/方向 sweep、停-走-停、预定义轨迹、多细胞穿行。

步骤：

1. 打开 GUI，启动 camera/video。
2. 调好 robot/cell mask。
3. 左键选择要跟踪的 robot/cell。
4. 点 `Load Protocol`。
5. 选择 `action_data/residual_protocols/*.xlsx`。
6. 点 `Record Video`，开始同步保存视频和 workbook。
7. 点 `Run Protocol`。
8. 等协议跑完，或必要时手动停止。
9. 点 `Stop Record`。
10. 立刻打开输出 workbook，看是否有 `Magnetic Field Actions`、`Robot 1`、`Cell N`、`Recording Metadata`。

### B. 跑闭环 push 实验

用于：单细胞推送、多细胞推送、Queue Push、Hex Batch。

步骤：

1. 启动 camera/video。
2. Robot Mask 模式下左键选 robot。
3. Cell Mask 模式下左键选 cell。
4. 右键选择目标点。
5. 选择 `PID` 或 `MPC`。RMPC 也可以采，但先别只依赖 RMPC。
6. 点 `Record Video`。
7. 点 `Control`。
8. 让系统完成 `approach -> push -> leave`。
9. 点 `Stop Record`。

这类实验不要用 open-loop protocol 代替，因为 push 需要根据实时 cell 位置闭环调整。

## 2. 每个 protocol 有多少数据

按 24 fps：

| Protocol | 时长 | 行数 | 约 transitions |
|---|---:|---:|---:|
| `robot_static_drift` | 120s | 2,880 | 2,879 |
| `cell_passive_drift` | 180s | 4,320 | 4,319 |
| `free_motion_heading_frequency_sweep` | 144s | 3,456 | 3,455 |
| `stop_go_response` | 152s | 3,648 | 3,647 |
| `free_motion_predefined_trajectories` | 153s | 3,672 | 3,671 |
| `multi_cell_threading_open_loop` | 90.5s | 2,172 | 2,171 |

完整一套约 14 分钟，约 20k transitions。

## 3. 实验矩阵

### 必做 1：机器人静置/漂移

Protocol：`robot_static_drift.xlsx`

场景：

- 只跟踪 robot，0 Hz。
- 可重复一次：有 cells，但 robot 离 cells 很远。

目的：

- 测 tracking noise、stage drift、无动作时的假残差。

建议：

- 每个实验 session 跑 1 次。

### 必做 2：细胞静置/漂移

Protocol：`cell_passive_drift.xlsx`

场景：

- 跟踪 1-10 个 cells。
- robot 不在视野内，或在远处且不动。

目的：

- 测 cell passive drift、Brownian/粘附/背景流、cell tracking noise。

建议：

- 每个 cell batch 至少跑 1 次。
- 细胞密度分 sparse / medium / dense 三类。

### 必做 3：无细胞自由运动

Protocols：

- `free_motion_heading_frequency_sweep.xlsx`
- `stop_go_response.xlsx`
- `free_motion_predefined_trajectories.xlsx`

场景：

- 只跟踪 robot，视野里尽量无 cells。

目的：

- 学 robot 的 speed-frequency map、heading bias、启动滞后、停止松弛、曲线运动偏差。

建议：

- 每个 robot 至少跑完整 1 套。
- 同一个 robot 可连续跑 2 次，测重复性。

### 必做 4：单细胞推送

不要用 protocol，使用 GUI 闭环 push。

覆盖：

- 8 个接近方向。
- 频率：4、6、8、10、12、15 Hz。
- 初始 gap：接触/近接触、约 2 um、5 um、8 um、12 um。
- 推法：center push、lateral-offset push、leave/reverse、失败 approach。

目的：

- 学近场耦合、contact/friction、suction/drag、release dynamics。

建议：

- Pilot：20-40 个 push episodes。
- 论文级：100-200 个 push episodes。

### 必做 5：多细胞穿行和推开

Protocol：

- `multi_cell_threading_open_loop.xlsx`

闭环补充：

- Queue Push：一个 cell 旁边有 distractor cells。
- Hex Batch：多个细胞互相靠近、形成局部 chain/cluster。

目的：

- 学 robot-cell、cell-cell、多体拥挤、遮挡和 chain reaction。

建议：

- sparse / medium / dense 三种密度。
- 每种密度至少跑 2 次 threading。
- 再采 30-80 个多细胞 push episodes。

## 4. 跑几次，换不换样本

不用每次都换。分层采更好。

### 同一 robot/cells

- 连续跑 2-3 次相同 protocol。
- 目的：看重复性、短期漂移、局部稳定性。

### 换 robot/cell batch

- 每个 session 至少换 2-4 个 robot 或 cell scenes。
- push/multi-cell 必须换，因为 cell 尺寸、形态、粘附状态会改变动力学。

### 留出测试集

- 至少留一整天，或一整批 robot/cells，完全不参与训练。
- 不要按 frame 随机切 train/test。相邻帧太像，会泄漏。

## 5. 数据量目标

### Pilot

目标：确认整个 pipeline 能工作。

- Open-loop 完整套跑 3 次：约 60k transitions。
- Push episodes：20-40 个。
- 总量：约 60k-100k transitions。

### 第一版可训练 GNN

目标：能训练一个有意义的 residual dynamics model。

- Open-loop 完整套跑 8-12 次：约 160k-240k transitions。
- Single-cell push：100-200 episodes。
- Multi-cell threading/push：30-80 episodes。
- 总量：约 150k-350k transitions。

### 论文级/迁移版

目标：可验证、可迁移、可 rollout。

- 4-8 个实验 session。
- 跨天、跨 robot batch、跨 cell batch、跨 FOV 位置。
- 总量：0.7M-1.2M transitions。

## 6. 推荐一天实验配方

如果今天目标是采一批高质量训练数据：

1. `robot_static_drift`: 1 次。
2. `cell_passive_drift`: sparse/medium/dense 各 1 次。
3. Robot-only free motion 三件套：heading/frequency、stop-go、predefined trajectories。
4. 换一个 robot，再跑 free motion 三件套中的 heading/frequency 和 stop-go。
5. Single-cell push：至少 25-40 episodes。
6. Multi-cell threading：sparse/medium/dense 各 1-2 次。
7. Multi-cell push / Queue / Hex：至少 10-20 episodes。

这一天的数据不要全部用来训练。留一部分完整 episode 做 validation。

## 7. 每次 recording 后马上检查

每个输出 workbook 必须有：

- `Magnetic Field Actions`
- `Robot 1`，如果该实验有 robot
- `Cell 1...N`，如果该实验有 cells
- `Recording Metadata`

关键列必须存在：

- `Frame`
- `Time(s)`
- `Pos X (um)`
- `Pos Y (um)`
- `Vel X (um/s)`
- `Vel Y (um/s)`
- `pixel2um`
- `State`
- `Protocol`
- `Segment`

如果发现下面情况，标记为 bad，不要直接删：

- robot/cell ID swap。
- 物体长时间丢失。
- mask 明显粘连。
- 记录开始前没选对象，导致 sheet 缺失。
- protocol 没跑，action 全是 0，但本来应该有运动。

## 8. 和 MicroPush 的对齐

MicroPush 后续需要这些输入：

- 单位：um、s、Hz。
- 当前状态：robot/cells 的位置、速度、半径。
- 动作：rolling frequency 和等效运动 heading。
- 标签：下一帧真实位置。
- 状态标签：drift/free/approach/push/leave/thread 等。

真实记录里 `Alpha` 是 GUI/hardware 命令；后处理时会把它转换为 MicroPush 的运动 heading。为了避免歧义，protocol 文件同时保存了 `Motion Heading (rad)`，真实记录也保存 `Protocol` 和 `Segment`，方便后面筛选和复现实验条件。

## 9. 最小成功标准

这批数据能不能用来训练 GNN，先看这几个标准：

- 至少 50k transitions 的 pilot 数据完整可读。
- 至少 20 个成功 single-cell push episodes。
- 至少 5-10 个失败/偏移/恢复 push episodes。
- 至少 3 个多细胞密度场景。
- validation/test 按 episode 或 batch 分开。
- 纯 MicroPush rollout 和真实轨迹之间有稳定、可学习的残差，而不是全是 tracking 错误。

如果这些都满足，再进入 residual dataset builder 和 GNN training。
