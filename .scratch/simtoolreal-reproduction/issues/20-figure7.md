Status: ready-for-agent
Blocked by: 09, 18, 19

# 20: Figure 7 复现与策略选择

**What to build:** 用训练期间多个存档复现论文图 7 的两条仿真曲线并选定部署策略。

前置任务　[09](09-official-set.md) · [18](18-checkpoints.md) · [19](19-metrics.md)

[项目规格](../spec.md) · [ADR-0013](../../../docs/adr/0013-training-evaluation-and-convergence.md)

## 验收标准

- [ ] 用同一版本的 24 条任务评估不同存档，保留逐任务原始表。
- [ ] 按累计训练交互步数对齐回合奖励和平均任务进度，核实日志与存档的计数时点，排除评估步数。
- [ ] 综合曲线、容差与操作表现记录收敛和选模依据。保留首轮结果及调整记录，不新增自动早停。

## Comments

- 2026-12-18 核对了 [09 的审计](../evidence/09-results.md)。原版 23 项可供评估。平锅铲翻面的抬起段仍有失配。先独立修复这项[评估输入](../evidence/20-input.md)，保留原版本及排除记录。存档评估仍需 18 的结果。
- 2026-12-18 已发布 [B 评估版 `b20-v1`](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json)。24 项输入均通过复核，其他 23 项的整条记录未变。平锅铲翻面已逐帧核对 565 帧，原 20 个异常帧的深度差中位数最高为 $11.53\,\mathrm{mm}$。新序列从第 113 帧开始取样，共 46 个目标。保留 [逐帧证据和限制](../evidence/20-input.md)及[清单散列](../evidence/20-release-check.json)。尚未进行训练存档评估或选模。
- 2026-12-18 根据[规格](../spec.md#testing-decisions)、[18 的计数规则](../evidence/18-checkpoints.md)和 [ADR-0013](../../../docs/adr/0013-training-evaluation-and-convergence.md)，先记录以下验收入口。17 正在尝试首轮训练。18 已用受控数据验证接口，尚未交付真实续训证据。
  - 单任务 `dextoolbench.eval_isaacsim` 和批量 `dextoolbench.eval_m6s` 验证资产、配置、存档、B 版输入、条件组、复位、目标推进及逐次记录。未训练存档仅用于回归，不能证明策略表现。
  - `dextoolbench.figure7` 按存档汇总 24 项记录，核对训练日志轮初与轮末计数、奖励、容差、进度及两幅图的横轴。受控样本验证指标和拒收情况，不能证明训练收敛。
  - 通过同一入口显式选择并冻结策略、数据版本和判断依据。复查第 21 号任务能读取冻结结果，拒绝变更的存档、配置和数据。此检查不代替正式评估。
