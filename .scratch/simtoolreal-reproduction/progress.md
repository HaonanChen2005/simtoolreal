# SimToolReal 任务进度

2026-12-18 · 第 200 轮阶段记录 · [实验报告](../../docs/reproduction_results.md) · [原规格和验收条件](spec.md)

下表记录这一阶段已有的证据和缺项。各任务的验收条件见对应编号。

| 任务 | 第 200 轮交接时的进度 | 证据 |
| --- | --- | --- |
| [01 核对软件环境与原版入口](issues/01-environment.md) | 环境及依赖清单已核对 | [记录](evidence/01-audit.txt) |
| [02 分离数据来源并准备羊角锤样本](issues/02-sources.md) | 羊角锤原始帧及官方来源已分离 | [记录](evidence/02-audit.txt) |
| [03 在 Isaac Lab 3.0 加载原版环境](issues/03-isaac3.md) | 原版在现有 Isaac3 环境完成重置、推理和步进 | [记录](evidence/03-audit.txt) |
| [04 独立重建羊角锤与抓取框](issues/04-mesh.md) | 羊角锤从首帧独立重建，已对齐工具坐标轴 | [记录](evidence/04-alignment.txt) |
| [05 FoundationPose 位姿估计与跟踪](issues/05-poses.md) | 495 帧位姿已跟踪并复查重投影 | [记录](evidence/05-audit.txt) |
| [06 外参核实与目标位姿序列生成](issues/06-baseline.md) | 提取 37 个目标，原采集外参缺独立标定证据 | [记录](evidence/06-audit.txt) |
| [07 独立选择评估资产和轨迹](issues/07-eval-inputs.md) | 可独立选择工具、抓取框和轨迹，版本错误会拒绝 | [记录](evidence/07-audit.txt) |
| [08 原版羊角锤完整闭环验证](issues/08-hammer-loop.md) | 重算及官方输入各完成 $37/37$ | [记录](evidence/08-audit.txt) |
| [09 B 阶段全部 24 个任务处理](issues/09-official-set.md) | b09-v1 有 23 项通过。b20-v1 修正版覆盖 24 项 | [记录](evidence/20-input.md) |
| [10 M6S 与 Wuji 型号及物理参数核实](issues/10-hardware.md) | 确认 M6S 与 Wuji 2.2 左手。连接件参数有估算项 | [记录](evidence/10-hardware.md) |
| [11 建立机器人仿真资产](issues/11-model.md) | 导入仿真资产。后续运行采用 13 修正腕部碰撞的版本 | [记录](evidence/11-model.md) |
| [12 双平台关节映射与控制](issues/12-profiles.md) | 核对双平台关节映射与动作含义 | [记录](evidence/12-profiles.md) |
| [13 运动学与接触行为验证](issues/13-robot-validation.md) | 仿真运动学、轴向及两件工具的脚本抓取已验证 | [记录](evidence/13-robot-validation.md) |
| [14 策略观测空间迁移](issues/14-observations.md) | Actor、Critic 和动作分别为 134、156、27 维 | [记录](evidence/14-observations.md) |
| [15 奖励函数与容差课程](issues/15-reward.md) | 复验奖励项、到达判据和课程机制 | [记录](evidence/15-reward.md) |
| [16 域随机化](issues/16-randomization.md) | 核对随机化范围和单位，保留校准前参数 | [记录](evidence/16-randomization.md) |
| [17 完整规模 SAPG 训练](issues/17-train.md) | 旧版运行至第 237 轮已停用。32/1 求解器下从零重启 m6s-20261218-07，W&B 在线同步，看护脚本自动恢复 | [记录](evidence/17-e200.md) |
| [18 Checkpoint 保存与恢复验证](issues/18-checkpoints.md) | 核对保存规则及真实恢复。恢复后新建场景并复位回合 | [记录](evidence/18-checkpoints.md) |
| [19 Task Progress 指标验证](issues/19-metrics.md) | 仿真与真机阈值的等号行为、顺序及中止计分已核对 | [记录](evidence/19-tests.txt) |
| [20 Figure 7 复现与策略选择](issues/20-figure7.md) | 旧实验 v2 结果只作对照。新实验每 2,000 轮只读保存最近存档和一份最佳存档，训练暂停或结束后用新评估器统一评估 | [历史](evidence/20-figure7.md) · [第 200 轮](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000200-v2/campaign.json) |
| [21 正式仿真评估](issues/21-sim-eval.md) | 正式仿真 $0/240$。等待冻结策略 | [记录](evidence/21-formal.md) |
| [22 ROS 2 部署与离线回放](issues/22-ros2.md) | 通过四节点隔离回放与故障复验 | [记录](evidence/92-ros.md) |
| [23 Sim2Sim 部署验证](issues/23-sim2sim.md) | 两项早期存档诊断已运行。等待冻结策略的完整闭环 | [记录](evidence/23-sim2sim.md) |
| [24 ZED 2i 自录人类演示](issues/24-recordings.md) | ZED 2i 实录 $0/24$，等待现场采集 | [记录](evidence/24-recordings.md) |
| [25 自录演示离线处理](issues/25-local-poses.md) | 自录处理 $0/24$，合成样本通过离线流程 | [记录](evidence/25-processing.md) |
| [26 实时视觉感知与跟踪验证](issues/26-perception.md) | 逐工具实测 $0/12$。失跟、恢复及过期消息已离线验证 | [记录](evidence/26-perception.md) |
| [27 真机安全与控制接口验证](issues/27-site.md) | 已准备批次记录。现场急停、防护和设备接口待验收 | [记录](evidence/27-site.md) |
| [28 系统辨识与仿真校准](issues/28-identify.md) | 已完成离线仿真对照。获准批次的真机辨识待测 | [记录](evidence/28-identify.md) |
| [29 真机零样本迁移评估](issues/29-real-eval.md) | 真机试验 $0/120$，现场批次未签核 | [记录](evidence/29-real-eval.md) |
| [30 汇总复现实验结果](issues/30-report.md) | 阶段报告已更新。最终验收依赖 21、29 | [记录](evidence/30-report.md) |

## 独立复核

- [规格评审](evidence/92-spec.md)涵盖 SAPG 重用估值、ROS 2 时间检查、仿真计分及真机耗时。
- [工程规范评审](evidence/92-standards.md)涵盖训练输出保护、版本与来源核查、现场批次字段和课程恢复。
- [新版存档评估入口](../../docs/checkpoint_evaluation.md)记录固定评估版本与命令。复跑的原始结果见[本机产物目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/93)。
