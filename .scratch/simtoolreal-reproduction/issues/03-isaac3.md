Status: ready-for-agent
Blocked by: 01

# 03　在 Isaac Lab 3.0 加载原版环境

## 目标

在项目内适配任务注册、资产加载、重置和策略推理。

## 前置条件

[01](01-environment.md)。参见 [ADR-0002](../../../docs/adr/0002-target-isaac3.md) 和[项目规格](../spec.md)。

## 验收标准

记录可复用启动命令。KUKA 与 Sharpa 环境可重置并执行一步。核实原始观测及动作顺序。

## Comments

- 2026-12-17 已核对 [Issue 01](01-environment.md)，开始适配。沿用已有测试入口，按顺序检查 Gymnasium 注册与配置覆盖、KUKA 与 Sharpa 资产加载和环境重置、观测和动作顺序、官方策略推理与步进。羊角锤重算轨迹闭环由 [Issue 06](06-baseline.md) 验收。
- 2026-12-17 **Issue 03 已完成。** [启动命令和字段顺序](../../../docs/isaac3_baseline.md) · [复查脚本](../evidence/03-audit.sh) · [11 项检查结果](../evidence/03-audit.txt) · [录制核对](../evidence/03-video.txt)。在现有 isaac3 中加载 KUKA 与 Sharpa 并完成重置和步进。核对了 Actor 的 140 维观测、Critic 的 162 维状态和 29 维动作。293 个已装包清单及官方输入文件散列保持不变。
- 2026-12-17 修复了合并固定关节时四个指腹网格翻转的问题。保留自碰撞及相邻连杆过滤。相同种子和阈值下，8 个环境各执行 600 步，曾抬起工具的环境从 1 个增至 8 个，到达目标总数从 0 增至 38。
- 2026-12-17 使用官方权重、羊角锤模型和官方向下挥动轨迹，单次回归完成 37/37 个目标，共 540 步、9 秒。[本机回放](../../../outputs/reproduction/runs/kuka-sharpa/issue03-zBUfU1od/recorded/hammer/claw_hammer/swing_down/videos/clip_0000.mp4)。[Issue 06](06-baseline.md) 的 03 前置条件已满足，重算轨迹仍依赖 [Issue 05](05-poses.md)。未启动训练。存档中 Critic 第 153 列与当前源码的关键点距离取值差异见[已知差异](../../../docs/isaac3_baseline.md#导入与回归)。
