Status: ready-for-agent
Blocked by: 22, 25

# 26: 实时视觉感知与跟踪验证

**What to build:** 使用对应工具网格和 ZED 2i 向策略节点提供实时工具位姿及跟踪有效性。

前置任务　[22](22-ros2.md) · [25](25-local-poses.md)

[项目规格](../spec.md) · [ADR-0009](../../../docs/adr/0009-zero-shot-transfer-and-calibration.md)

## 验收标准

- [ ] 逐工具测量静止抖动、运动误差、端到端延迟与实际更新频率，对照 30 Hz 目标。
- [ ] 回放遮挡、失跟、恢复及过期消息，核对无效状态传到策略端并触发约定响应，保存证据。

## Comments
