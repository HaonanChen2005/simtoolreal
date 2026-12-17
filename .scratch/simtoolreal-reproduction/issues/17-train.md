Status: ready-for-agent
Blocked by: 13, 15, 16

# 17: 完整规模 SAPG 训练

**What to build:** 用 M6S 和 Wuji 从零启动连续训练，输出可恢复的首个存档与训练记录。

前置任务　[13](13-robot-validation.md) · [15](15-reward.md) · [16](16-randomization.md)

[项目规格](../spec.md) · [ADR-0011](../../../docs/adr/0011-training-scale-and-tracking.md)

## 验收标准

- [ ] 核对 24,576 个环境、6 组、每组 4,096、采样长度 16 和两处 98,304 小批量。若资源不足，记录显存及报错，不自行缩减。
- [ ] 核对 120 Hz 物理、60 Hz 策略、SAPG、LSTM 和非对称网络，确认只使用程序化工具与随机目标。
- [ ] 本地配置、权重和 W&B 运行可相互追溯。首个存档可读取后即可开展恢复验证，无需等待训练结束。

## Comments

- 2026-12-18 已在基线 `19ea1fe` 核对 [13 的接触验证](../evidence/13-robot-validation.md)、[14 的观测](../evidence/14-observations.md)、[15 的奖励及课程](../evidence/15-reward.md)和 [16 的随机化](../evidence/16-randomization.md)。按规格和本项验收条件，先通过实际训练命令及 Hydra 输出检查并行规模、两个小批量、步长、网络、从零初始化与训练输入。再对照本地配置、运行标识与 W&B SDK 记录，检查记录间的对应关系和重复运行的保护。仅用完整规模启动仿真，读取训练器、显存、进程内存和首个存档。配置检查不能证明已完成采样、更新或存档。恢复与后续评估分别由 18、20 验证。
