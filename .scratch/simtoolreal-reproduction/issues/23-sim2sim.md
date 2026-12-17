Status: ready-for-agent
Blocked by: 20, 22

# 23: Sim2Sim 部署验证

**What to build:** 在同一 Isaac Sim 内用仿真节点替代机器人和感知节点，复用目标位姿与策略节点运行选定策略。

前置任务　[20](20-figure7.md) · [22](22-ros2.md)

[项目规格](../spec.md) · [ADR-0012](../../../docs/adr/0012-ros2-and-local-demonstrations.md)

## 验收标准

- [ ] 回放完整任务，验证关节顺序、目标切换、控制频率和端到端时延。
- [ ] 验证异常消息及通信中断的响应，提供未向实机发布控制指令的证据。与正式仿真评估分开记录。

## Comments
