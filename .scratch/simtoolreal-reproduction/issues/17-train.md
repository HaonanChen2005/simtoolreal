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
