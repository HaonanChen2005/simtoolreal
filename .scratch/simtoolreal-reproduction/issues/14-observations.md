Status: ready-for-agent
Blocked by: 12

# 14: 策略观测空间迁移

**What to build:** 从同一机器人状态生成可部署的 Actor 观测与训练专用的 Critic 状态。

前置任务　[12](12-profiles.md)

[项目规格](../spec.md) · [ADR-0008](../../../docs/adr/0008-observations-and-rewards.md)

## 验收标准

- [ ] 以已知姿态验证掌心、指腹、工具关键点和目标误差，检查坐标系及抓取框尺度。
- [ ] 逐字段核对角色、维度、有限值和顺序，列出每个 Actor 字段在真机上的数据来源。
- [ ] 按实际关节数验证网络前向输出，复查原版输入兼容性及已记录的 Critic 字段差异。

## Comments
