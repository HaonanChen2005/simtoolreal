Status: ready-for-agent
Blocked by: 20

# 21: 正式仿真评估

**What to build:** 冻结策略、资产和轨迹，完成 24 个组合各 10 次的正式评估。

前置任务　[20](20-figure7.md)

[项目规格](../spec.md) · [ADR-0010](../../../docs/adr/0010-evaluation-scope.md)

## 验收标准

- [ ] 核对 240 条独立记录、仿真到达判据和输入版本，不混入训练存档评估。
- [ ] 按任务及总体报告平均任务进度、完整轨迹成功率、耗时和失败原因，抽查汇总值能回溯到单次试验。

## Comments

- 2026-12-18 根据[规格的测试决定](../spec.md#testing-decisions)和 [ADR-0010](../../../docs/adr/0010-evaluation-scope.md)，先记录验收入口。20 尚未比较真实存档并冻结策略。正式仿真保持待验收。
  - `dextoolbench.eval_m6s --check-inputs` 在 CPU 上逐项核对机器人、策略、B 评估版及轨迹。它不运行仿真，也不生成试验记录。
  - `dextoolbench.eval_m6s.campaign_report` 和 `verify_formal_campaign` 使用同一份计划及原始文件，核对冻结输入、独立复位、目标推进、终止原因、时间及 240 条记录的汇总。用临时数据测试缺项、混用存档评估和篡改记录。该测试不能证明策略表现。
  - `dextoolbench.trial_report` 保留未测次数及逐次来源。无正式记录时仅列计划，进度、成功率和平均耗时留空。
- 2026-12-18 [CPU 预检与证据](../evidence/21-formal.md)核对了 B 版 691 个文件、24 项任务、958 个目标和训练第 10 轮副本。缺少冻结策略时正式入口拒绝启动。复位、回放、到达判据、逐次来源和汇总检查已接入[原评估流程](../../../docs/checkpoint_evaluation.md)。与 19、20、29、30 的联合复查共通过 404 项。
- 2026-12-18 [真实第 10 轮存档评估](../evidence/21-e10.md)每项 1 次，共 24 次，全部超时。仅两次在零动作预热时到达首个目标。正式验收入口拒绝将这批 `checkpoint` 试验计入 `formal_sim`。仍需多存档比较、选择与冻结。正式仿真已测 $0/240$，两项验收保持待核对。
