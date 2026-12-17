Status: ready-for-agent
Blocked by: 11

# 12: 双平台关节映射与控制

**What to build:** 分别启动两套机器人，按同一动作接口控制各自的独立关节。

前置任务　[11](11-model.md)

[项目规格](../spec.md) · [ADR-0007](../../../docs/adr/0007-joint-actions-and-rates.md)

## 验收标准

- [ ] 按名称验证策略、仿真和设备接口的关节顺序、方向、单位、限位及往返映射。
- [ ] 用已知动作核对臂增量、手绝对目标、平滑和限位，动作维度取决于实际独立关节。
- [ ] 切回 KUKA 与 Sharpa，复查原版策略回归。

## Comments
