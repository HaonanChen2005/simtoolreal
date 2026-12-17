# 28　系统辨识与仿真校准的离线比较

2026-12-18 · [任务](../issues/28-identify.md) · [ADR-0009](../../../docs/adr/0009-zero-shot-transfer-and-calibration.md) · [离线入口](../../../deployment/identify.py) · [测试](../../../deployment/tests/test_identify.py)

**现场签核批次为 0。** [#27](27-site.md) 只有现场模板。[#26](26-perception.md) 没有对应实物的 ZED 2i 测量。本次只读已归档的仿真和合成数据。没有连接设备、启动仿真或训练、修改模型、随机化配置和策略权重。现场辨识、参数调整、残差复核和重新训练决定均待验收。

## 仿真对照

[诊断程序](28-diagnostic.py)读取 [#13](13-robot-validation.md) 两件工具各 $1{,}151$ 帧的首录和复验。首录经左臂单位往返换算后用作参考。两个仿真输入分别取首录和复验，不改参数。原始数组散列与 [#13 审计](13-audit.json) 相符。两次的关节位置和速度残差均方根分别小于 $1.2\times10^{-16}\,\mathrm{rad}$ 和 $4.5\times10^{-18}\,\mathrm{rad/s}$，接触力残差为零。该结果检查了时间、关节顺序与单位，不能说明实机精度。

| 仅仿真 | 左臂 / 左手最大绝对跟踪误差（弧度） | 左臂 / 左手峰值速度（弧度每秒） | 首次接触 / 接触总时长（秒） | 五个远端指节法向力大小之和的峰值（牛） |
| --- | --- | --- | --- | --- |
| [板擦](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/28/final/eraser/report.json) | $0.006968 / 0.193901$ | $0.12679 / 1.01519$ | $7.717 / 9.700$ | $2.670$ |
| [螺丝刀](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/28/final/screwdriver/report.json) | $0.007042 / 0.189512$ | $0.12679 / 1.02812$ | $8.183 / 9.550$ | $2.635$ |

- #13 在每次物理步进后读取已生效目标和反馈。本次按策略周期 $1/60\,\mathrm{s}$ 构造逻辑时钟，每步取 $16{,}666{,}667\,\mathrm{ns}$，全程舍入误差小于 $384\,\mathrm{ns}$。同戳时先读反馈再发下一条命令。请求和发送共用仿真时刻。该数据没有设备通信或视觉记录。
- [全程拟合](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/28/first.log)会受到持物阻力影响。部分手指的最小误差位于搜索上限。单独选取接近阶段时，手指没有有效动作。[最终拟合](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/28/final.log)包含手指闭合，截止到机器人首次接触工具的前一帧，保留全程跟踪误差和接触统计。
- 用 $0$ 至 $6$ 个策略周期搜索。两段分别有 $456$ 和 $484$ 个可比较样本。臂 7 轴和手 17 轴的最优时移为 $33.3$ 或 $50.0\,\mathrm{ms}$。小指屈曲、近端和远端指间关节的目标变化分别仅 $3.58,1.49,4.17\times10^{-7}\,\mathrm{rad}$ 量级。这 3 轴的拟合值不作物理解释。接触标记只取仿真中远端指节对工具有非零法向力的采样，排除桌面支撑。

## 如何复查

在仓库根目录运行。只用 CPU、NumPy 和 SciPy。末条命令演示怎样把同一份比较计划另存为新报告。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
base="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
export M6S_USD="$base/13/asset/m6s.usdc"
evidence=.scratch/simtoolreal-reproduction/evidence
out=$(mktemp -d "$base/28/recheck-XXXXXXXX")
sha256sum --check --strict "$evidence/28-baseline.sha256"
python3 -m unittest deployment.tests.test_identify deployment.tests.test_tracking_review -v
python3 "$evidence/27-test-batches.py" -v
python3 "$evidence/28-diagnostic.py" "$base/13" "$out"
python3 -m deployment.identify "$out/eraser/plan.json" --output "$out/recheck.json"
cmp "$out/eraser/report.json" "$out/recheck.json"
```

[测试记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/28/validation.log)中，比较入口 18 项、视觉回归 7 项、批次检查 6 项均通过。合成脉冲的请求到发送为 $2\,\mathrm{ms}$，臂、手的响应时移分别为 $10$ 和 $20\,\mathrm{ms}$。接触首帧偏差为 $20\,\mathrm{ms}$，法向力残差均方根为 $2.5\,\mathrm N$。合成视觉的静止位置抖动为 $2\,\mathrm{mm}$，运动位置误差为 $3\,\mathrm{mm}$。两组报告和输入计划的[覆盖检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/28/immutability.log)均拒绝原路径。另存报告与首次输出逐字节一致。

## 获准批次的输入

每个 `batch_id`、`run_id` 单独生成比较计划。保留原始记录，在副本上按 #27 的时钟映射导出连续有效段。保留丢包、拒绝、裁剪和异常区间的原始记录，避免跨中断插值。[计划示例](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/28/final/eraser/plan.json)仅含仿真诊断。现场签核原件、数据许可范围、同步方法和独立参考的可信性由现场人员核对。程序只能检查字段、版本和数值。

| 文件 | 内容 |
| --- | --- |
| `plan.json` | 填 `batch_id`、`run_id`、`clock`、同步不确定度 `sync_error_ns`、从零递增的候选 `lags_ns`、可选闭区间 `lag_window_ns`、同戳时反馈是否在先 `feedback_before_send`、`diagnostic_only`、依据 `rationale` 和 `retraining`。后者取 `review`、`requested` 或 `unchanged`。 |
| `inputs` 中的文件项 | 每项用 `{"path":"相对计划的路径或绝对路径","sha256":"完整散列"}`。提供 `batch`、`usd`、同目录的 `model`（`model.json`）、`reference`、`before`、`after`、`before_config` 和 `after_config`。可附带源配置及模型等文件，逐件核对散列。 |
| 现场 `batch` | 沿用 [#27 批次索引](27-batch-index.json)和[原始签核](27-batch-record.md)。把 `command_feedback_log`、`contact_log`、`vision_log` 登记为相对批次索引的本地附件，并在计划的 `inputs` 登记同一文件。外部编号另保留原件位置与版本。 |
| 现场 `analysis_scope` | 在 `inputs` 引用经核对的数据使用记录。记录含 `batch_id`、`run_id`、`site_signoff`、`permitted_use="offline_identification"`，及 `batch_sha256`、`reference_sha256`、`command_feedback_log_sha256`、`contact_log_sha256`、`vision_log_sha256`。保留批次的 `open_items`。有记录不代表获准操作设备。 |
| 两份配置 | JSON 各含 `model` 与 `domain_randomization` 两个参数表。逐项记录单位、实际值或范围及版本。仿真导出带对应 `config_sha256`。报告 `changes` 保留差异。初始配置和候选配置各自归档。 |
| 三份记录 | `reference` 为参考，`before`、`after` 为同一输入分别回放的仿真。三者均带与计划一致的 `batch_id`、`run_id`、`clock`、`diagnostic_only`。现场比较取 `false`。各自含以下 `arm`、`hand`、`contact` 和 `vision`。 |

1. `arm`、`hand` 分开记录。关节列 `names` 按 [#12](12-profiles.md) 各出现一次。参考臂 `unit=deg`，手和仿真均为 `rad`，速度为同单位每秒。每条实际发送命令提供原请求时刻 `request_ns`、发送时刻 `sent_ns` 和实际位置目标 `target`。独立反馈提供采样时刻 `sample_ns`、`position` 和 `velocity`。时间取相对同一原点的整数纳秒，数值矩阵每行对应一个时刻。
2. `contact` 提供 `sample_ns`、现场标注的布尔数组 `active` 和同口径法向力大小 `normal_n`。没有可比力测量时填 `null`。接触时长取 $\sum_i a_i(t_{i+1}-t_i)$。起始已接触时无法推断首次接触时刻。
3. `vision` 使用 [#26](../../../deployment/tracking_review.py) 的 `meta` 和 `rows`，三者使用同一发布版本及 RGB 采集时刻，`schedule=capture`。参考另带独立位移和转角记录 `truth`，格式见[已知答案](../../../deployment/tests/test_identify.py)。现场参考的 `meta.diagnostic_only` 必须为 `false`。记录 `release_ns` 和 `ready_ns` 代表的端点。仅当二者分别为实际采集和策略收到结果的时刻，才可报告端到端延迟。各版本分别统计更新率、延迟和失跟原因。静止抖动与运动误差的差值只使用三个版本都有有效位姿的采样。

## 残差和 #29 交接

两个仿真版本必须重放相同发送时刻和目标，允许角度换算绝对差 $10^{-7}\,\mathrm{rad}$。在参考采样时刻，对目标和接触标记保持最近值，对位置、速度和力线性插值，不外推。令 $u$ 为发送目标，$q$ 为实际位置，$D$ 为时移候选集。在各时移都有历史命令的相同采样区间 $I$ 上逐轴计算

$$
\hat\tau=\arg\min_{\tau\in D}\sqrt{\frac1{|I|}\sum_{i\in I}(q_i-u(t_i-\tau))^2}.
$$

时移包含执行器动态。目标或反馈静止、最优值并列时记为 `null`。触及搜索上限时标记 `lag_at_upper_limit`。全程跟踪误差用 $q_i-u(t_i)$，不扣除拟合延迟。各仿真版本分别报告相对参考的关节位置、速度、法向力均方根残差。其余带符号差值按仿真减参考计算。

保留 [#13 和 #16 初始配置散列](28-baseline.sha256)。[#16](16-randomization.md) 的动作、整帧和工具专用队列上限为 $3,3,10$ 个策略步。位置、转角与速度噪声尺度分别为 $0.01\,\mathrm m$、$5^\circ$、$0.1\,\mathrm{rad/s}$。拟合时移不能直接代替队列长度。应分开核对发送耗时、执行器动态、真实采样时刻与视觉帧龄。调整依据、适用工具、未解释残差及独立复验记录随候选版本保存。

交给 [#29](../issues/29-real-eval.md) 时，按 `batch_id` 和 `run_id` 核对 `batch_sha256`、`tool_id`、`task_ids`、`checkpoint`、`site_signoff`、C 阶段发布物和现场遗留项。诊断报告不进入正式评估。若触发重训，保留旧实验，重新在仿真中训练与存档，重做 #20 存档评估与选模、#21 正式仿真、#23 仿真部署和对应的 #27、#28 复核。视觉版本有变时复核 #26。另存最终策略散列、配置和 SAPG 组号，再由现场负责人决定适用范围。真机记录不参与策略梯度更新。
