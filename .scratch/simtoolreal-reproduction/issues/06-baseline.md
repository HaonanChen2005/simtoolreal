Status: ready-for-agent
Blocked by: 05

# 06: 外参核实与目标位姿序列生成

> 从 Issue 03 历史记录进入的读者，请查看 [08 原版羊角锤完整闭环验证](08-hammer-loop.md)。旧版 06 已迁至 08。

**What to build:** 将相机坐标系下的羊角锤运动转换为可在仿真中回放的目标位姿序列。

前置任务　[05](05-poses.md)

[项目规格](../spec.md) · [ADR-0004](../../../docs/adr/0004-reprocess-official-demonstrations.md)

## 验收标准

- [x] 记录外参来源、变换方向、单位、四元数顺序及历史位置修正，区分独立标定和官方数据对照。证据不足时标明阻塞。
- [x] 核对 [Issue 04](04-mesh.md) 已在 v1 导出时消除的约 $180^\circ$ 方向差，避免重复翻转。用重算结果验证机器人和世界坐标系下的起始位姿。
- [x] 保留起始位姿，核对离桌 10 cm 截取条件及 3 Hz 采样时刻，回放起止帧并排除重复降采样。

## Comments

- 2026-12-17 使用 Issue 05 的 `fp-03` 及 Issue 04 的 v1 手柄坐标系。外参采用离线矩阵与历史位置修正，已记录来源、方向与单位。重算首帧相对官方机器人位姿差 $3.78\,\mathrm{mm}$、$4.26^\circ$。独立相机到机器人标定缺少拍摄时的标定记录或已知对应点，维持阻塞。[复查方法](../../../docs/reproduction_trajectory.md) · [数值证据](../evidence/06-audit.txt)
- 保留第 0 帧。以首帧深度测得的黑色平台为基准，第 131 帧离台 $9.77\,\mathrm{cm}$，第 132 帧超过 $10\,\mathrm{cm}$。按估算时间生成 37 个 $3\,\mathrm{Hz}$ 目标。最后目标来自第 492 帧，第 494 帧保留在完整位姿与回放中。评估入口预检通过，并拒绝重复降采样。[目标位姿序列](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/trajectories/world-01.json) · [回放](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/trajectories/world-01-review/replay.mp4) · [测试](../evidence/06-tests.txt)
- 提交审查后，导出按源清单校验总帧数，并对实际读取的位姿、外参和清单计算散列。复跑预检直接使用已提交的评估模块。[审查与回归记录](../evidence/06-tests.txt)
- 离线世界系回放、干净检出后的评估预检通过。Isaac Lab 进程内逐目标读回待本次 Omniverse Kit 许可确认。
