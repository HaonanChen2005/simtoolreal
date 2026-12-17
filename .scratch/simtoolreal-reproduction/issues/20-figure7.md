Status: ready-for-agent
Blocked by: 09, 18, 19

# 20: Figure 7 复现与策略选择

**What to build:** 用训练期间多个存档复现论文图 7 的两条仿真曲线并选定部署策略。

前置任务　[09](09-official-set.md) · [18](18-checkpoints.md) · [19](19-metrics.md)

[项目规格](../spec.md) · [ADR-0013](../../../docs/adr/0013-training-evaluation-and-convergence.md)

## 验收标准

- [x] 用同一版本的 24 条任务评估不同存档，保留逐任务原始表。
- [x] 按累计训练交互步数对齐回合奖励和平均任务进度，核实日志与存档的计数时点，排除评估步数。
- [ ] 综合曲线、容差与操作表现记录收敛和选模依据。保留首轮结果及调整记录，不新增自动早停。

## Comments

- 2026-12-18 核对了 [09 的审计](../evidence/09-results.md)。原版 23 项可供评估。平锅铲翻面的抬起段仍有失配。先独立修复这项[评估输入](../evidence/20-input.md)，保留原版本及排除记录。存档评估仍需 18 的结果。
- 2026-12-18 已发布 [B 评估版 `b20-v1`](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json)。24 项输入均通过复核，其他 23 项的整条记录未变。平锅铲翻面已逐帧核对 565 帧，原 20 个异常帧的深度差中位数最高为 $11.53\,\mathrm{mm}$。新序列从第 113 帧开始取样，共 46 个目标。保留 [逐帧证据和限制](../evidence/20-input.md)及[清单散列](../evidence/20-release-check.json)。尚未进行训练存档评估或选模。
- 2026-12-18 根据[规格](../spec.md#testing-decisions)、[18 的计数规则](../evidence/18-checkpoints.md)和 [ADR-0013](../../../docs/adr/0013-training-evaluation-and-convergence.md)，先记录以下验收入口。17 正在尝试首轮训练。18 已用受控数据验证接口，尚未交付真实续训证据。
  - 单任务 `dextoolbench.eval_isaacsim` 和批量 `dextoolbench.eval_m6s` 验证资产、配置、存档、B 版输入、条件组、复位、目标推进及逐次记录。未训练存档仅用于回归，不能证明策略表现。
  - `dextoolbench.figure7` 按存档汇总 24 项记录，核对训练日志轮初与轮末计数、奖励、容差、进度及两幅图的横轴。受控样本验证指标和拒收情况，不能证明训练收敛。
  - 通过同一入口显式选择并冻结策略、数据版本和判断依据。复查第 21 号任务能读取冻结结果，拒绝变更的存档、配置和数据。此检查不代替正式评估。
- 2026-12-18 已接通 [M6S 单任务、24 项批量评估、图 7 和显式选模](../../../docs/checkpoint_evaluation.md)。[实测和限制](../evidence/20-evaluation.md) · [复查结果](../evidence/20-evaluation.json)。CPU 预检完成全部 958 个目标。两次 M6S 未训练回归均在第一个目标超时，独立重算 1,198 个动作，最大绝对差为 $1.01\times10^{-7}$。原版 KUKA 的逐次结果和目标切换均与 08 相同，540 步到达全部 37 个目标。四次尝试将回归混入正式或存档评估均被拒绝。
- 2026-12-18 通过 271 项测试和 16 项子测试。按 $24\,576\times16=393\,216$ 次交互对齐轮末计数。用临时记录验证图表、调整记录、指定候选和冻结副本。缺少两套优化器更新记录的控制存档不能用于冻结。17 首轮显存不足，没有真实存档。第二次尝试由 17 单独记录。本次未完成不同训练阶段的真实评估，未判断收敛，未冻结实验策略。三项验收保持待核对。
- 2026-12-18　收到 [17 的第 10 轮真实存档](../evidence/17-epoch10.json)及[首次 24 项评估](../evidence/21-e10.md)。按[规格](../spec.md#testing-decisions)复查以下入口。
  - 用 `dextoolbench.eval_m6s --check-inputs` 及 [17 的只读副本](../evidence/17-save.py)核对启动记录、代码、原始配置和父存档。核对真实恢复前后轮次及文件散列。预检不启动仿真。
  - 用 `campaign_report` 和 [CPU 回放](../evidence/21-e10.py)复算每次策略动作、关键点距离及目标到达时点。分开报告预热和动作后的到达。指腹接近和工具高度只描述运动，不能证明接触或抓取。
  - 用 `dextoolbench.figure7 plot` 核对同一训练分支上的奖励和任务进度。只读取选定父存档及其前缀。保留训练中断前其余轮次的原始记录。不执行选模、冻结或正式试验。
- 2026-12-18　在隔离的第 13 轮归档副本中，把 `run.json` 的恢复方式改成仅加载权重，再更新清单散列。旧版 CPU 预检仍接受。原始归档未改。按[训练恢复与图 7 的要求](../spec.md#testing-decisions)，用 `training_curve`、`training_binding`、`selection_record` 和 `read_frozen_policy` 检查启动、父存档、恢复记录和正式评估读取的一致性。用临时样本检查拒收行为，另核对真实父子记录。两类测试均不重跑训练。
- 2026-12-18　17 将增加独立的 `recovery` 存档，仅用于恢复中断的训练。用 `training_curve` 核对父记录可读，用 `training_binding` 和 `read_frozen_policy` 核对该存档不能直接进入候选或冻结结果。原有最佳、最近、历史和最终存档规则不变。
- 2026-12-18　[第 10 轮存档](../evidence/20-evaluation.md)在 $3\,932\,160$ 次训练交互后评估 24 项。全部超时，平均进度 $0.273297\%$。两次到达都在零动作预热时，随后到达数为 0。[独立回放](../evidence/20-e000010.json)复算 $14\,378$ 个动作，原入口仍逐字节复现 [21 的初始记录](../evidence/21-e10.json)。
- 2026-12-18　修正了图 7 对恢复方式和父存档的核对。第 3 次启动从第 10 轮恢复，源文件重算的 11 项状态散列与[第 13、16 轮归档中的恢复记录](../evidence/20-restart.json)相符。原始存档均通过 CPU 预检。仅加载权重的对照副本被拒绝。供中断恢复的存档不能直接作为候选。[联合测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/19-joint.log)通过 537 项和 16 项子测试，另有 9 条已有接口的弃用警告。
- 2026-12-18　[首版两幅图](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/figure7-e000010-e000016/figure7.png)中，平均进度 $0.273297\%$ 的两个点紧靠零刻度。用 `dextoolbench.figure7 plot` 的 PNG 和两张 CSV 检查数值标注、预热说明与原始数据一致性。保留首版和百分比全量程，不改变到达判据和得分。
- 2026-12-18　已用同一评估程序和 B 版的 24 条轨迹比较[第 10 轮和第 16 轮](../evidence/20-figure7.md)。分别对应 $3\,932\,160$ 和 $6\,291\,456$ 次训练交互。[图 7](../evidence/20-figure7.png)按轮末计数对齐，[两次启动的 TensorBoard 记录](../evidence/20-tensorboard.txt)与逐轮日志相符。首版和标注版的原始数据一致。[48 条逐次记录](../evidence/20-e10-e16-trials.csv)全部超时。两次平均任务进度均为 $0.273297\%$，仅来自两项带柄板擦的预热到达。完整轨迹成功率均为 $0\%$。
- 2026-12-18　[复算第 16 轮](../evidence/20-e000016.json)的 $14\,378$ 个动作，最大绝对差为 $1.79\times10^{-7}$。两个存档在全部 24 项的首个观测相同，首个动作均不同。第 16 轮的 3 项出现指腹进一步靠近工具原点的情况。两次均未观察到工具原点高于复位高度，策略动作后到达数为 0。课程配置容差为 $0.075\,\mathrm m$。保留[逐项对照](../evidence/20-e10-e16-pairs.csv)。尚无收敛证据，未选模或冻结，不计入正式仿真。第三项待后续训练存档复查。
- 2026-12-18　标注版已复核。实测两点均标为 $0.273\%$，星号表示全部到达来自零动作预热。首版图像与原始数据均保留。新增标注测试后，[联合检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/25-joint-labeled.log)通过 539 项和 16 项子测试，另有 [Sim2Sim 冻结副本读取测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/27-offline-labeled.log)通过。
- 2026-12-18　按[规格的闭环和接触验证要求](../spec.md#testing-decisions)复查可达性。用 `20-reach.py` 读取计划、逐任务记录、工具网格、关节位置和目标位姿序列。用原第 10、16 轮评估核对方向、预热到达和保存帧中的几何间隙。用末帧已知的短序列检查终止时的工具、目标和关节记录。旧记录只在显式指定时读取。静态解和几何距离不能证明动态抓取或接触力。另用相同提交的 `dextoolbench.eval_m6s`、CPU 动作复算和 `dextoolbench.figure7 plot` 复查第 10、16、200 轮的实际存档。保留旧结果，不并入正式试验。
- 2026-12-18　[可达性和间距核对](../evidence/20-reach.md)覆盖初版第 10、16 轮评估的 28,756 个保存状态。24 项复位和首目标的工具原点都有手座参考点静态位置解。25 个后续扫刷目标超过固定握法的几何上界。动作后的最小三维碰撞体间距分别为 $105.99$ 和 $106.00\,\mathrm{mm}$。两轮都没有动作后到达。原帧不含终止姿态，不能排除帧间接触。[8 项 CPU 测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/93/10-green.log)通过，复跑输出和逐任务表逐字节一致。
- 2026-12-18　第 10 轮第 60 步有 9 项位置尚未找到无自碰和桌体碰撞的静态解。用同一个 `20-reach.py` 入口复查手指固定时的几何限制。先用已知尺寸的顶点集检查参考点到支撑平面的距离，再用原始 USD 顶点和逐任务坐标复算。只在能从几何边界或通过检查的解得到证据时分类。保留未解决项。
- 2026-12-18　[同一复位手指姿态下的桌面检查](../evidence/20-reach.md#工具靠近桌面后的限制)为 7 项补充了无自碰和桌体碰撞的位置解。其余两项的第 60 步工具原点距桌面分别为 $11.02534$ 和 $8.44559\,\mathrm{mm}$。手座参考点到可用顶点凸包最近面为 $11.24962\,\mathrm{mm}$，即使允许 $0.1\,\mathrm{mm}$ 差异仍无法重合。未排除移动手指或调整手座参考点的握法。[11 项测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/93/15-green.log)通过。复跑输出及 CSV 一致。
