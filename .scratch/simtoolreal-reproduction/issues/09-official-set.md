Status: ready-for-agent
Blocked by: 08

# 09: B 阶段全部 24 个任务处理

**What to build:** 复用首例流程，将官方原始演示转换为版本固定的评估数据集。

前置任务　[08](08-hammer-loop.md)

[项目规格](../spec.md) · [ADR-0004](../../../docs/adr/0004-reprocess-official-demonstrations.md)

## 验收标准

- [x] 按 6 类、12 件实例、24 个组合核对输入、网格、抓取框、位姿与轨迹的对应关系。
- [x] 逐任务验证回放、坐标变换和数据来源，列出与官方对照的差异及失败项。
- [x] 固定可复用的数据版本，重复处理不会覆盖原件。

## Comments

- 2026-12-17 已核对 [08 的闭环结果](08-hammer-loop.md)。[B 阶段处理和审计入口](../../../docs/reproduction_b.md)复用首例的分割、重建、跟踪和轨迹导出。每件工具保留一套重建资产，每段演示独立分割和跟踪，跨演示引用须匹配同一实例及源文件散列。
- 羊角锤向下和横挥均通过 B 数据审计。横挥原件有 518 对 RGB-D 帧，重算序列给出全部 518 帧位姿和 40 个目标。第 121 帧开始取样，官方从第 125 帧取样。横挥 B 回放的掩码交并比中位数为 0.666，与有效重叠深度的绝对误差中位数为 $3.91\,\mathrm{mm}$。[横挥位姿回放](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_side/b09-v1/tracking/fp-01/reprojection.mp4) · [横挥目标位姿](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_side/b09-v1/trajectories/world-01.json)
- 24 条官方序列已逐条对照。22 条与原版处理规则逐值一致。红刷向右扫与长螺丝刀竖直旋转的官方序列分别对起始位姿和每个目标增加了 $10\,\mathrm{mm}$ 和 $20\,\mathrm{mm}$ 的世界系高度。该对照使用官方位姿或验证过的归档范围，完整 RGB-D 核对另行记录。[逐任务官方位姿对照](../evidence/09-reference.md)
- 24 个官方压缩包均已下载并通过完整审计。51,004 个文件与解压件的散列一致，共有 12,739 对 RGB-D 帧和 954 个官方目标。完整归档再次确认上述两处高度偏移。[官方输入完整审计](../evidence/09-official.json)
- 2026-12-18 **24 个组合均已完成重算和审计。** 23 项通过数据与回放检查。平锅铲翻面仍有 20 帧的深度差中位数超过 $100\,\mathrm{mm}$，目检确认铲面存在朝向和深度偏差。该轨迹保留为诊断，并排除出评估输入。已固定 `b09-v1` 审计版和任务版本选择。完整的 24 项评估数据发布仍受这项排除结果限制。[逐任务结果](../evidence/09-results.md) · [固定审计清单](../../../outputs/reproduction/B/audits/b09-v1.json) · [审查与测试](../evidence/09-10-review.md)
