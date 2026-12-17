# SAPG 存档与续训

2026-12-18　[任务 18](../issues/18-checkpoints.md) 的真实续训验收依赖 [17](../issues/17-train.md) 的训练产物。先检查 17 保存首份可恢复存档所需的行为。

## 测试入口与范围

依据[规格的训练与恢复专项验证](../spec.md#testing-decisions)及 [ADR-0011](../../../docs/adr/0011-training-scale-and-tracking.md)，采用以下入口。

- 使用实际 SAPG 配置和仓内 `Runner` 创建独立训练器。通过 `save`、`restore` 和 `train` 的下轮入口核对两套网络、优化器、归一化、计数、上一轮最佳值和新回合起点。受控数据只用于验证写入和读回，不更新网络。
- 通过 `IVecEnv.get_env_state`、`set_env_state`、`reset` 和任务的容差更新检查课程跨回合恢复。CPU 上用带标记的初始观测代替物理场景，无法证明 PhysX 接触可复现。
- 用可控的轮末统计驱动连续动作训练循环。检查真实写入的最近、备份、最佳、历史、最终存档，复核日志和存档的步数。用 [14 的评估入口](../../../deployment/wuji_sapg.py) 读取指定版本。训练产生的存档单独验收。
