# 95　部署端限幅与第 200 轮中止调查

2026-12-18　[任务](../issues/95-deployment-limits.md) · [运行目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/95) · [旧版诊断](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/qa-gpu-da75d0c/analysis-aEoVALEU)

**两次实际部署均因保护中止。** 已复现并处理首次失败，随后有新的拒收。两份记录保留 `diagnostic_only=true` 和 `status=aborted`。标准 [23 审核](23-audit.py)均拒绝。旧第 10 轮两份复算与已存 JSON 逐字节一致。未修改训练、权重、场景、评估和接收端检查，未连接设备。

## 指令和反馈

- [部署策略](../../../deployment/ros2/nodes.py)仍用 [12](12-profiles.md) 的臂增量、手绝对位置和平滑得到 `requested`。每轴取指令位置范围与上次发送值 $q_s\pm v/60$ 的交集。首帧以测量位置为中心。恢复时同时检查测量位置和上次发送值。后续再取 $q_s\pm v\min(\Delta t_q,\Delta t_s)$ 的交集。$\Delta t_q$ 为反馈源时差，$\Delta t_s$ 从上一包发布完成到本次限幅，取单调时钟。
- `bounded` 是交集中最接近请求的可表示单精度值。`limits` 逐轴列出 `joint_limit`、`target_step`、`target_rate`。`limited_ns` 和 `sent_ns` 记录限幅和发布完成时刻。交集无可表示值时记录 `no_feasible_target`，整包不发。正常下一步 Actor 使用上次实际发出的限幅目标。模拟丢包不更新该值。失跟按原约定重置 LSTM 和观测，以新测量初始化。
- 控制端独立检查消息身份、位置、速度、单步变化、接收时差、跟随误差、超时和锁止。故障注入在策略限幅之后进行。仿真端不改变原始 `steps[].q` 和速度。仅在 URDF 端点也是指令端点时，允许把越界的单精度端点及向外最多两个相邻值映射回原端点，且绝对差不超过 $3\times10^{-7}\,\mathrm{rad}$。`feedback_roundoff` 留下关节名、时戳、原值和发布值。该规则不适用于真实反馈主题、任意双精度近似值或更严格的设备端点。

## 实际 Kit 复测

[原始报告和日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/95/kit-4c5BynBd) · [逐帧复查](95-kit.py) · [检查结果](95-kit.json) · [拒收前的关节轨迹](95-kit.csv)

提交 `40aa415`，工作区干净。沿用种子 42、第 200 轮存档 `afcdfe00…e5751`、组号 0、同一批 B 资产、轨迹和机器人。核对各文件散列。桌面 URDF 仅工作区路径改变。时间从读取状态计到第一个子步的驱动读回。

| 任务 | 到达 | 执行指令 / 物理步 | 墙钟有效频率 | 时延 P95 / 最大 | 拒收 |
| --- | --- | --- | --- | --- | --- |
| 羊角锤向下挥动 | 0 / 37 | 138 / 276 | 48.20 Hz | 18.04 / 20.98 ms | 下一帧无名指 DIP 位置 |
| 带柄板擦擦笑脸 | 1 / 30 | 309 / 618 | 52.31 Hz | 15.92 / 16.74 ms | 第 310 条中指 MCP 跟随误差 |

1. 羊角锤原第 38 步的拇指 IP 原值 $-1.0470002889633179$，比 PhysX 下限低 2 ULP。该次及另 12 次端点表示均映射至 $-1.047\,\mathrm{rad}$。第 138 步无名指 DIP 为 $-1.047000527381897\,\mathrm{rad}$，比 PhysX 端点低 4 ULP。上一帧速度 $-0.183885\,\mathrm{rad/s}$，驱动目标 $-1.04662013\,\mathrm{rad}$。本帧速度降至 $-5.21\times10^{-7}\,\mathrm{rad/s}$。该偏差超出已核对的表示差，保留 `joint_limit`。步号从 0 开始。
2. 板擦首帧无名指 MCP 从 $0.68959224$ 请求 $0.54802614\,\mathrm{rad}$。差值 $0.14156610$ 超过 $8.203/60=0.13671667\,\mathrm{rad}$。实际发送 $0.55287558\,\mathrm{rad}$。仅该轴该步限幅。第 309 步中指 MCP 实测 $-0.27566546$，上一驱动目标 $0.54751998$，新请求 $0.54855591\,\mathrm{rad}$。即使维持上一目标，偏差也有 $0.82318544\,\mathrm{rad}$，已超过 $8.203\times0.1=0.8203\,\mathrm{rad}$。实测位置持续减小，目标持续增大。保留 `following_error`，该包没有写入驱动。
3. 两项各自的受控切换均按第 0、1 步到达。各 5 类故障均触发预期拒绝，故障期间无新指令进入执行器。断流检出为 $100.77$ 至 $104.25\,\mathrm{ms}$。已接受指令与两个 PhysX 子步驱动读回最大差为 0。复查每次隔离、三个节点、订阅端和设备检查。上述结果不能证明实机安全。

## 全部 24 条存档评估轨迹

[只读检查](95-motion.py) · [逐任务计数](95-motion.json) · [首次越界、明显偏移及峰值前后各 3 帧](95-windows.csv)

对 [20 的原始索引](20-figure7-v2-trials.csv)逐项核实第 200 轮评估和运动记录的散列。共 14,394 帧，含 24 个终止帧。非终止帧按 27 轴重算归一化位置，与 Actor 最大差为 $3.55\times10^{-7}$ 以内。`actor_velocity` 是观测值，可能已截断。`actor_previous` 是前一步目标。终止帧缺失的字段留空。`signed_excess` 为位置超出模型边界的有符号差，正值表示越界。窗口按首次越界、首次超过 $10^{-6}$ 和 $0.01\,\mathrm{rad}$、最大越界分别截取，允许重叠。

- [13 的物理读数](13-robot-validation.md)与模型位置端点最大差为 $1.011\times10^{-7}\,\mathrm{rad}$。越界读数中，490 个轴次恰好落在存储端点，413 个轴次在规定的两个单精度间隔内，另 1,405 个轴次不符合该规则且差值不超过 $10^{-6}\,\mathrm{rad}$。
- 全部 24 项均出现更大的越界，合计 5,792 帧、9,311 个轴次。最大值来自 Sharpie 写 C 第 585 步。小指 MCP 外展读数 $-1.56529629$，下限 $-0.698$，上一目标 $-0.57782173\,\mathrm{rad}$。偏差 $0.86729629\,\mathrm{rad}$ 无法用端点存储精度解释。
- 非终止帧有 8,723 个轴次的实测位置与 Actor 前一目标差大于 $0.1v$。这是离线筛查。存档评估不使用 ROS 接收端，不能据此计算实际拒收次数。还需独立核查求解器、碰撞、接触与驱动响应。

## CPU 和异步回放

[节点测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/95/23-api.log)通过 60 项，另两项实时视觉测试需要 GPU，未在 CPU 运行。[冻结接口](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/95/24-frozen.log)通过 1 项。[真实存档 CPU 回放](95-recorded.py)通过 5 项，包含篡改审核、板擦原首帧及故障、羊角锤全部 39 帧。初次分别复现 `target_step` 和 `joint_limit`。前 38 条已接受羊角锤指令逐轴不变。板擦只有首帧，以同一输入复查下一观测与故障。CPU 重放不代表物理步进。

[22 和 26 历史回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/95/17-regression/verified.json)覆盖 2 段正常、15 组故障和 3 段视觉记录。视觉段接收 206 条。原 QA 故障段第 14 条目标晚于更新的反馈 $0.245\,\mathrm{ms}$，控制端在 $50\,\mathrm{ms}$ 时差处拒绝旧目标并锁止。压缩同类时序先复现 `no_current_inputs`。现在[回放](../../../deployment/ros2/replay.py)发下一组样本前以零等待处理当时已就绪的回调。保留原始时戳及反馈计划相位 $2\,\mathrm{ms}$，不等应答。独立乱序测试仍拒绝旧指令。

[实发时序复查](95-replay.py) · [三次独立进程记录](95-replay.json)。正常和故障各发 82、289 包反馈，实发 $60.001$ 至 $60.008\,\mathrm{Hz}$，最大计划迟延 $1.31\,\mathrm{ms}$，最大间隔 $17.42\,\mathrm{ms}$。各接收 13、48 条目标，策略仍分别有 19、53 次时差拒绝。故障段拒绝失跟帧 10、11 和过期帧 12，第 97 帧恢复。未证明持续实时推理。

## 复查命令

```bash
set -euo pipefail
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
O="$T/95"
D="$T/qa-gpu-da75d0c/gpu-hakvohq_"
E=.scratch/simtoolreal-reproduction/evidence
N=$(mktemp -d "$O/review-XXXXXXXX")
scripts/ros2_offline.sh -B "$E/95-recorded.py" "$D" "$N/recorded"
scripts/ros2_offline.sh -B "$E/95-motion.py" "$T" "$N/windows.csv" | cmp - "$E/95-motion.json"
cmp "$N/windows.csv" "$E/95-windows.csv"
scripts/ros2_offline.sh -B "$E/95-kit.py" "$O/kit-4c5BynBd" "$D" "$N/kit.csv" | cmp - "$E/95-kit.json"
cmp "$N/kit.csv" "$E/95-kit.csv"
scripts/ros2_offline.sh -B "$E/95-replay.py" "$O/17-regression/qa" "$O/30-qa" "$O/31-qa" | cmp - "$E/95-replay.json"
```

实际复测使用[隔离命令](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/95/kit.sh)和[部署入口](../../../docs/sim2sim.md)。仅在训练暂停的窗口内，从干净工作区运行 `flock /tmp/simtoolreal-spec-gpu.lock bash "$O/kit.sh"`。脚本新建目录。进程退出码不能代替 `termination` 和故障审核。
