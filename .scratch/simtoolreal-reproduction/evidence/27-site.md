# 27　真机控制接口离线核对

2026-12-18 以集成提交 `0ffcd60` 为核对基线。现场验收和实测记录待现场负责人填写。本次读取项目证据及本机驱动源码，连接设备与现场试验记录均为零。使用[现场批次记录模板](27-batch-record.md)和[批次索引模板](27-batch-index.json)交接。

## 前置证据

| 任务 | 现有证据和待交付内容 |
| --- | --- |
| #10、#12 | #10 已确认组合 URDF 与实装一致。#12 离线检查策略关节顺序、单位和命令区间。天机左臂 1–7 轴用度，Wuji 左手 20 轴用弧度，加上中间保留槽的 NID 映射。现场按当前臂、柜、手和相机身份核对零位、方向、安装、通信端点与固件。[实装核对](10-hardware.md) · [双平台关节映射](12-profiles.md) |
| #22 | 用未训练存档回放两段仿真数据和 15 组故障，控制端只记转换结果。10 次重复的离线发送路径最大时延为 $18.01\,\mathrm{ms}$。此时延从计划采样到控制端接收，不含设备发送和物理响应。[ROS 2 回放](22-ros2.md) · [结果](22-results.json) |
| #23 | 等待选定的训练存档及其完整 Sim2Sim 实测。按批次记录存档散列、SAPG 组号、模型、配置、软件提交、目标位姿序列版本及闭环报告。[仿真部署验证](../issues/23-sim2sim.md) |
| #26 | 合成输入覆盖遮挡、深度缺失、重配准过期和新鲜数据恢复。相机实测覆盖为 0/12 件，C 阶段实录为 0/24 个组合。现场缺相机身份、内外参、真实跟踪误差、端到端延迟及有效更新频率。按同一实物与安装版本交付。[感知诊断](26-perception.md) · [结果](26-results.json) |

## 现有保护和待测边界

天机源码来自 `tianji-wuji-ik` 的 `85d1bbe`，Wuji 源码来自 `tianji_tele` 的 `92a6ee4`。[项目散列](27-baseline.sha256)和[驱动源码散列](27-drivers.sha256)记录本次读取的版本。现场以对应设备、原生库、固件及有效参数复核。

| 项目 | 已有证据 | 现场记录所需证据 |
| --- | --- | --- |
| 独立急停和工作区防护 | 天机 `disable` 请求伺服关闭并用新反馈确认。SDK 断开只释放通信。Wuji 的软件急停由同一节点调用 SDK。#22 定时器与策略共用执行器。独立回路和实际防护效果待现场确认。[天机 client.py](/home/daisy/tianji-wuji-ik/tianji/control/src/tianji_control/client.py#L263) · [Wuji hand2_node.py](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_node.py#L185) | 对应臂、手和控制柜的独立急停、区域防护、停机后的负载状态、复位及重新启动条件。记录控制进程失效时的独立保护验证结果。 |
| 软件使能与控制权 | 天机源码默认关闭运动权限，要求显式使能、当前反馈确认与逐侧配置。Wuji 默认禁止写入且不自动使能，启用前检查 20 个关节的诊断，接收指令时检查发布者唯一，发送前要求关节保持 Enabled。[天机 config.py](/home/daisy/tianji-wuji-ik/tianji/control/src/tianji_control/config.py#L104) · [天机 client.py](/home/daisy/tianji-wuji-ik/tianji/control/src/tianji_control/client.py#L209) · [Wuji hand2_control.py](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_control.py#L142) · [Wuji hand2_node.py](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_node.py#L156) | 核对实际控制路径、独占控制与使能状态。记录由哪个保护层拒绝、何时拒绝和现场人员确认的权限范围。 |
| 映射、位置和耦合 | #22 按关节名排序，拒绝有误的维度、单位换算前的越界和非有限输入。#12 将模型与驱动参考区间取交集。天机客户端对测量值和目标逐轴检查，与上个目标和当前测量值比较变化量。Wuji 核对侧别、序列号、20 轴和 NID，按模型区间裁剪目标，有可用且已启用的固件软限位时再取交集。天机的逐轴检查未覆盖 J6/J7 联合行程。[关节映射](12-profiles.md) · [天机 client.py](/home/daisy/tianji-wuji-ik/tianji/control/src/tianji_control/client.py#L163) · [Wuji hand2_node.py](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_node.py#L65) | 逐轴身份、零点、正向、单位、位置允许区间、Wuji 各轴软限位状态。记录 J6/J7 联合边界的来源和验证结果。区分上游拒绝、驱动裁剪和设备保护。 |
| 速度和相邻目标变化 | #22 回放检查反馈速度、相邻反馈差分和相邻目标变化。天机源码向 SDK 传速度和加速度比例，并检查角度变化量。Wuji 对发送目标有斜坡、速度与单步变化量约束。源码默认手指单步上限 $0.0025\,\mathrm{rad}$，#22 离线日志的最大手指目标变化为 $0.111\,\mathrm{rad}$。两者的差异需要在实际控制链路内量化。源码值和回放值均为核对参考。[ROS 2 回放](22-ros2.md) · [天机 client.py](/home/daisy/tianji-wuji-ik/tianji/control/src/tianji_control/client.py#L209) · [Wuji hand2_control.py](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_control.py#L192) | 用同一时钟关联上游请求、设备实际发送、接收状态和实测响应。记录各轴速度和变化量、被拒绝或裁剪的原因及跟随误差，复核设备有效速度边界。 |
| 通信超时、断流、拒绝与恢复 | #22 拒绝陈旧、失序、非法和超范围的数据。指令超时和非法指令锁定该次回放。天机在调用内检查帧序号、模式和故障，原生调用可能阻塞。发送异常有 `potentially_applied` 状态，后台监控缺失。Wuji 在回调周期内检查指令、反馈、诊断及按配置启用的 MANUS 接收时效，故障时尝试关闭发送并禁用。MANUS 按接收年龄判断，无法识别持续重播。上述源码未证实控制器在主机或通信失效后的动作。[天机 client.py](/home/daisy/tianji-wuji-ik/tianji/control/src/tianji_control/client.py#L114) · [Wuji hand2_control.py](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_control.py#L124) · [Wuji hand2_node.py](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_node.py#L145) | 按现场批准的场景分别记录首条指令缺失、中途断流、重复或过期输入、反馈或诊断中断、主机进程未响应和通信恢复。保留保护发生时间、控制器状态、是否仍有指令生效及现场人员确认的恢复条件。 |
| 视觉丢失与持物异常 | #26 捕获空工具位姿和过期重配准结果，保留原采样时戳。诊断中重配准延迟约 $2.72\,\mathrm s$。恢复时从新关节状态初始化。在正常合成 30 Hz 回放中，时差拒绝仍经常发生。驱动的保持、卸力和异常接触结果待实测。[感知诊断](26-perception.md) | 现场按空载与各实际持物条件记录遮挡、跟踪不可靠、夹持滑移、异常接触、通信失效、断电及其他已批准工况。由负责人在计划中写明每种故障的预期处置，实测后记录物体是否移位、滑落或与防护接触，以及实际恢复结果。 |
| 发送、回读与时钟 | #22 配置为反馈 $60\,\mathrm{Hz}$、视觉 $30\,\mathrm{Hz}$。Wuji 源码默认命令定时器 $120\,\mathrm{Hz}$、反馈发布参数 $1000\,\mathrm{Hz}$。只有待处理目标才触发一次 SDK 发送。其 ROS 消息按发布时钟重新盖戳，SDK 帧的时间戳与序号仅用于去重。天机回读时间为主机读取缓存的时刻。采样时戳、反馈回读和收到的数据需各自核对。[ROS 2 回放](22-ros2.md) · [天机 client.py](/home/daisy/tianji-wuji-ik/tianji/control/src/tianji_control/client.py#L84) · [Wuji hand2_node.py](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_node.py#L112) | 分别记录策略产出、臂与手实际发送、应答和独立反馈采样率、视觉采集与有效位姿频率。保留时钟映射、不同阶段的时戳、帧序号、丢帧和积压记录，再计算延迟和频率。 |

## 批次交接

一件工具或一个替代实物在同一适用设备、部署版本和验收范围内使用一个 `batch_id`。每次记录另有 `run_id`，故障、接触和时序日志沿用这两个键。维护现场分批清单，列出所有计划批次。未采集资料的批次也保留在清单内。填写记录和索引时，保留原始记录编号、位置、版本和散列，开放问题录入 `open_items`。更换设备、工具版本、固件、存档、控制参数或标定时，另建版本并由现场负责人注明适用范围。

- [#28 系统辨识](../issues/28-identify.md)按 `batch_id` 与 `run_id` 关联请求、发送、逐轴反馈、接触和视觉原始记录。保留设备配置、单位、同步方法、标定版本和异常区间，以比较响应延迟、速度、跟随误差、接触和视觉残差。
- [#29 真机评估](../issues/29-real-eval.md)使用同一个 `batch_id` 关联现场结论、适用工具和任务、C 阶段自录版本、#23 部署报告及最终选定存档，并比对 #21 正式仿真版本。关联每次试验编号、到达目标数 $k$、目标数 $K$、耗时和终止原因。保留未测、失败、安全中止和复测记录。[评估规格](../spec.md)

## 只读复查

在仓库根目录检查项目证据和本机只读驱动。计划批次号来自现场分批清单。示例中的 `batch-01`、`batch-02` 是格式占位。

```bash
evidence=.scratch/simtoolreal-reproduction/evidence
sha256sum --check --strict "$evidence/27-baseline.sha256" "$evidence/27-drivers.sha256"
python3 "$evidence/27-test-batches.py" -v
python3 "$evidence/27-check-batches.py" /本地/批次索引目录 batch-01 batch-02
```

每个 `批次号.json` 关联模板规定的字段。检查发现缺失批次、缺字段、待填项或批次号错配时返回非零。返回零表示索引字段齐全，开放项仍会显示。用批次目录中经人工核对的 `SHA256SUMS` 逐件复核索引和附件。签核的真实性、日志的现场含义和设备处置结果由现场负责人确认。
