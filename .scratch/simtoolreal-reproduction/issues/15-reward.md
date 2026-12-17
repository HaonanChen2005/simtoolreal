Status: ready-for-agent
Blocked by: 14

# 15: 奖励函数与容差课程

**What to build:** 用可复查的抓取和工具运动片段验证奖励随行为变化及到达容差自动收紧。

前置任务　[14](14-observations.md)

[项目规格](../spec.md) · [ADR-0008](../../../docs/adr/0008-observations-and-rewards.md)

## 验收标准

- [ ] 分别检查接近、抬升、关键点跟踪、到达奖励和关节速度惩罚，保留原始权重并记录差异。
- [ ] 验证指尖参考点和姿态误差，检查成功条件满足与未满足时的目标推进。
- [ ] 验证训练容差按课程从 7.5 cm 收紧到 1 cm，评估时独立固定阈值。

## Comments
