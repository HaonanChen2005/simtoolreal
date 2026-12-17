Status: ready-for-agent
Blocked by: 17

# 18: Checkpoint 保存与恢复验证

**What to build:** 从存档恢复同一次实验，验证连续训练所需的状态和历史版本可用。

前置任务　[17](17-train.md)

[项目规格](../spec.md) · [ADR-0011](../../../docs/adr/0011-training-scale-and-tracking.md)

## 验收标准

- [ ] 核对最近存档每 200 轮更新及前一份备份、第 10 轮起的最佳奖励更新、历史存档和最终保存规则。
- [ ] 用恢复运行核对轮次、累计步数、优化器、归一化和可恢复课程状态，报告未恢复状态。
- [ ] 用受控轮次验证保存条件，保护原训练记录，后续图 7 可读取指定历史版本。

## Comments
