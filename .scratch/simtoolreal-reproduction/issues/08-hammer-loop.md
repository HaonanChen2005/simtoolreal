Status: ready-for-agent
Blocked by: 06, 07

# 08: 原版羊角锤完整闭环验证

**What to build:** 用 KUKA 与 Sharpa 官方权重执行从原始演示独立生成的羊角锤向下挥动任务。

前置任务　[06](06-baseline.md) · [07](07-eval-inputs.md)

[项目规格](../spec.md) · [ADR-0003](../../../docs/adr/0003-demonstration-sources.md)

## 验收标准

- [x] 核对实际加载的重算网格、碰撞资产、抓取框和目标序列相互对齐。
- [x] 保存运动回放、目标切换、任务进度和终止原因，检查坐标及尺度问题。
- [x] 单列官方轨迹回归结果，不能以此前的 37/37 代替本次实验。

## 实测结果

2026-12-17 使用 KUKA iiwa、Sharpa 左手和同一份官方完整权重，在 Isaac Lab 3.0 的 PhysX 后端各执行一次。两个试验均按顺序到达全部 37 个目标，达到 $d \leq 15\,\mathrm{mm}$ 时切换。任务结束原因为 `max_successes`。

| 输入 | 任务进度 | 策略步 | 仿真时间 | 报告与录像 |
| --- | ---: | ---: | ---: | --- |
| 原始 RGB-D 重算轨迹与 v1 工具 | 37/37（100%） | 901 | 15.02 秒 | [目标切换与结果](../../../outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/reprocessed/eval.json) · [完整回放](../../../outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/reprocessed/replay.mp4) |
| 本次官方轨迹回归 | 37/37（100%） | 540 | 9.00 秒 | [目标切换与结果](../../../outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/official/eval.json) · [完整回放](../../../outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/official/videos/clip_0000.mp4) |

重算组加载 4 个碰撞体。导入后，视觉网格与源网格的包围盒边界最大差为 $3.74\times10^{-9}\,\mathrm{m}$，逐个碰撞网格的最大差为 $5.14\times10^{-9}\,\mathrm{m}$。策略读回的抓取框尺度为 $(2.91052,0.84634,0.53246)$。逐目标读回与重算轨迹的位置最大差为 $2.95\times10^{-8}\,\mathrm{m}$，朝向最大差为 $3.53\times10^{-6}$ 度。最大到达距离为 $14.996\,\mathrm{mm}$。

另用零起始高度偏移读回 37 个目标和起始位姿。机器人基座在世界系中位于 $(0,0.8,0)\,\mathrm{m}$，桌面连杆位于 $(0,0,0.38)\,\mathrm{m}$，与轨迹转换和仿真场景相符。[世界坐标系核对](../../../outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/world-frame.log)

重算组完整录像共 902 帧，官方组共 541 帧。两组均包含零动作预热帧。检查了重算组取锤、抬升和后段挥动的画面。两组使用各自的资产、抓取框和轨迹，耗时差包括这些输入的共同影响。[数值证据与文件散列](../evidence/08-audit.txt)

## Comments

- 2026-12-17 核对 [06 的重算轨迹](../../../docs/reproduction_trajectory.md)和 [07 的输入检查](../../../docs/evaluation_inputs.md)。预检用同一份官方完整存档。重算组选择 v1 视觉网格、4 个碰撞网格、v1 抓取框和由 `fp-03` 生成的 37 个世界系目标。官方组选择官方资产、抓取框和 37 个目标。两组使用默认桌面，起始高度均增加 $3\,\mathrm{cm}$，目标高度保持原值。已核对 20 个输入文件的散列及修改时间。[重算输入](../../../outputs/reproduction/runs/kuka-sharpa/issue08-qk_1domw/reprocessed-inputs.json) · [官方输入](../../../outputs/reproduction/runs/kuka-sharpa/issue08-qk_1domw/official-inputs.json)
- v1 视觉网格在手柄系 $H$ 中的三个方向尺寸约为 $(191.07,93.05,37.96)\,\mathrm{mm}$。碰撞网格与视觉网格的包围盒边界最大差 $1.03\,\mathrm{mm}$。抓取框尺寸 $(116.42,33.85,21.30)\,\mathrm{mm}$ 除以 $40\,\mathrm{mm}$ 后，策略输入尺度为 $(2.91052,0.84634,0.53246)$。轨迹和抓取框都引用同一视觉网格散列。独立相机到机器人标定沿用 06 的待验证状态。[离线轨迹回放](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/trajectories/world-01-review/replay.mp4)
- 提交审查后，复查脚本独立运行两组，检查所有录像分段的总帧数。新增 USD 工具连杆测量，逐个对照源碰撞网格的边界。将 B 阶段网格写入离线 USD 可通过检查。将一个碰撞网格沿 $x$ 平移 $1\,\mathrm{mm}$ 后会报错。
- 用户确认已接受 Omniverse Kit 许可后，实际运行通过。运行引用工作区中已有的 Issue 03 适配。评估报告的 `run.code_sha256` 保存实际源码散列。

## 复查

从仓库根目录运行，使用当前工作区的 [Issue 03 适配](../../../docs/isaac3_baseline.md)。[复查脚本](../evidence/08-audit.py)每次创建独立的结果目录，并检查输入文件在运行前后的散列与修改时间。

```bash
scripts/isaac3.sh .scratch/simtoolreal-reproduction/evidence/08-audit.py --check_inputs
scripts/isaac3.sh .scratch/simtoolreal-reproduction/evidence/08-audit.py
```

仿真运行后，每组的 `eval.json` 保存 `reset`、`trials` 和 `goal_trace`。目标编号从 1 开始。策略步 0 表示零动作预热。目标轨迹中的每项保存仿真器读回的活动目标、激活步、最小关键点距离，以及到达步和到达距离。动作回放每 600 帧分段，总帧数为策略步数加 1。
