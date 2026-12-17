Status: ready-for-agent
Blocked by: 06, 07

# 08: 原版羊角锤完整闭环验证

**What to build:** 用 KUKA 与 Sharpa 官方权重执行从原始演示独立生成的羊角锤向下挥动任务。

前置任务　[06](06-baseline.md) · [07](07-eval-inputs.md)

[项目规格](../spec.md) · [ADR-0003](../../../docs/adr/0003-demonstration-sources.md)

## 验收标准

- [ ] 核对实际加载的重算网格、碰撞资产、抓取框和目标序列相互对齐。
- [ ] 保存运动回放、目标切换、任务进度和终止原因，检查坐标及尺度问题。
- [ ] 单列官方轨迹回归结果，不能以此前的 37/37 代替本次实验。

## Comments

- 2026-12-17 核对 [06 的重算轨迹](../../../docs/reproduction_trajectory.md)和 [07 的输入检查](../../../docs/evaluation_inputs.md)。预检用同一份官方完整存档。重算组选择 v1 视觉网格、4 个碰撞网格、v1 抓取框和由 `fp-03` 生成的 37 个世界系目标。官方组选择官方资产、抓取框和 37 个目标。两组使用默认桌面，起始高度均增加 $3\,\mathrm{cm}$，目标高度保持原值。已核对 20 个输入文件的散列及修改时间。[重算输入](../../../outputs/reproduction/runs/kuka-sharpa/issue08-qk_1domw/reprocessed-inputs.json) · [官方输入](../../../outputs/reproduction/runs/kuka-sharpa/issue08-qk_1domw/official-inputs.json)
- v1 视觉网格在手柄系 $H$ 中的三个方向尺寸约为 $(191.07,93.05,37.96)\,\mathrm{mm}$。碰撞网格与视觉网格的包围盒边界最大差 $1.03\,\mathrm{mm}$。抓取框尺寸 $(116.42,33.85,21.30)\,\mathrm{mm}$ 除以 $40\,\mathrm{mm}$ 后，策略输入尺度为 $(2.91052,0.84634,0.53246)$。轨迹和抓取框都引用同一视觉网格散列。独立相机到机器人标定沿用 06 的待验证状态。[离线轨迹回放](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/trajectories/world-01-review/replay.mp4)
- 启动 Kit 时出现 Omniverse 许可提示。仿真内读回、重算组回放和本次官方轨迹回归等待许可确认。上方三项验收保持待核对。历史 37/37 结果见 [07](07-eval-inputs.md)。
- 提交审查后，复查脚本独立运行两组，检查所有录像分段的总帧数。新增 USD 工具连杆测量，逐个对照源碰撞网格的边界。将 B 阶段网格写入离线 USD 可通过检查。将一个碰撞网格沿 $x$ 平移 $1\,\mathrm{mm}$ 后会报错。实际导入结果等待仿真。

## 复查

从仓库根目录运行，使用当前工作区的 [Issue 03 适配](../../../docs/isaac3_baseline.md)。[复查脚本](../evidence/08-audit.py)每次创建独立的结果目录，并检查输入文件在运行前后的散列与修改时间。

```bash
scripts/isaac3.sh .scratch/simtoolreal-reproduction/evidence/08-audit.py --check_inputs
scripts/isaac3.sh .scratch/simtoolreal-reproduction/evidence/08-audit.py
```

仿真运行后，每组的 `eval.json` 保存 `reset`、`trials` 和 `goal_trace`。目标编号从 1 开始。策略步 0 表示零动作预热。目标轨迹中的每项保存仿真器读回的活动目标、激活步、最小关键点距离，以及到达步和到达距离。动作回放每 600 帧分段，总帧数为策略步数加 1。
