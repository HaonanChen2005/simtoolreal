# SimToolReal 复现实验进度

2026-12-18 · 第 200 轮阶段报告 · 集成基线 `ab8b439` · [30 项任务进度](../.scratch/simtoolreal-reproduction/progress.md) · [复现规格](../.scratch/simtoolreal-reproduction/spec.md)

原版 KUKA 与 Sharpa 在羊角锤任务上完成两次闭环。B 阶段已发布 24 项重算输入。M6S 与 Wuji 的完整规模训练保存到第 200 轮并正常暂停。正式仿真为 $0/240$，真机为 $0/120$。训练尚未收敛，策略仍待选择和冻结。

## 训练与恢复

- 从零训练的第 2 次启动保留第 1–10 轮，第 3 次保留第 11–16 轮，第 4 次保留第 17–200 轮。本分支累计 $200\times24{,}576\times16=78{,}643{,}200$ 次训练交互。另有两段未沿用的分支共 47 个完整轮次。图 7 按轮末存档计数，排除这些分支、样本重用、评估和物理子步。[第 200 轮运行记录](../.scratch/simtoolreal-reproduction/evidence/17-e200.md)
- 前三次分别在首轮 PhysX/Critic、第 32 轮 PhysX 采样、第 43 轮 Actor 反向传播遇到显存不足。清理缓存并按原序列分段重算后，第 4 次启动正常写出存档。整卡显存采样最低仅余 $76\,\mathrm{MiB}$。保留 $24{,}576$ 个环境、6 组各 $4{,}096$ 个环境、采样长度 16、物理 $120\,\mathrm{Hz}$ 和策略 $60\,\mathrm{Hz}$。Actor 与 Critic 配置小批量均为 $98{,}304$，作者实现合并余数后实际末批为 $163{,}840$。训练使用程序化工具与随机目标。[各次启动及错误](../.scratch/simtoolreal-reproduction/evidence/17-train.md) · [实际配置](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-04/resolved.yaml)
- 第 200 轮的 13 个存档文件通过散列复核。课程配置容差仍为 $7.5\,\mathrm{cm}$，本轮平均回合奖励为 $-11.455716$。第 22 轮是第 4 次启动的最佳训练奖励存档。完整恢复比对 11 项状态，包括两套网络和优化器、归一化、混合精度、课程与计数。仿真从新回合开始，LSTM 清零，物理接触与进行中的回合无法恢复。额外的每 25 轮副本专供恢复训练。[第 200 轮只读副本](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-04/verified/epoch-000200-last/m6s-20261218-04/verified.json) · [恢复验证](../.scratch/simtoolreal-reproduction/evidence/18-checkpoints.md)
- 前 200 轮沿用原 SAPG 重用估值。修复后，用真实权重和受控输入核对五种来源组，当前价值、回报和末步估值均与组号 0 的参考结果一致。独立 CPU 恢复已到达第 201 轮采样前。修复版的实际续训仍待开始。[组号修复和恢复边界](../.scratch/simtoolreal-reproduction/evidence/17-transition.md)
- 第 4 次启动的 184 轮有对应的本地 TensorBoard 与离线 W&B 指标。W&B SDK 正常退出，登记上传文件为 0。云端网页可见性待验证。[日志对照](../.scratch/simtoolreal-reproduction/evidence/17-attempt04-metrics.json)

## 新平台的评估覆盖率

| 评估 | 演示和工具 | 到达条件 | 覆盖 | 平均任务进度 | 完整轨迹成功率 | 平均耗时 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 存档评估旧协议 | B 重算输入 | $d\leq1.5\,\mathrm{cm}$ | 第 10、16 轮各 $24/24$，仅供历史诊断 | 各 $0.273297\%$ | 各 $0\%$ | 各 $9.9847\,\mathrm{s}$ |
| 存档评估新版 | B 重算输入 | $d\leq1.5\,\mathrm{cm}$ | 第 200 轮 $24/24$ 已登记。其余候选正在复跑 | $0.273297\%$ | $0\%$ | $9.9792\,\mathrm{s}$ |
| 正式仿真 | B 重算输入 | $d\leq1.5\,\mathrm{cm}$ | $0/240$ | — | — | — |
| 真机闭环 | C 自录，实物型号和替代差异待登记 | $d<3\,\mathrm{cm}$ | $0/120$ | — | — | — |

旧协议两轮均有 24 次超时。各轮的两次到达均发生在零动作预热。原始记录缺少自动复位前的终止位姿，退出新版比较。[历史图 7 与逐次表](../.scratch/simtoolreal-reproduction/evidence/20-figure7.md)

新版固定提交 `cbf260fa142afd413ba2cb061117c176632318dc`，复算按序命中及末步位姿。已核对 `e000200-v2` 的 24 份原始记录、终止帧、输入版本和汇总。有 23 次超时、1 次掉落，全部未完成轨迹。两次到达都在预热。每项一次，种子为 42，SAPG 条件值为 0。其余候选、整批独立复核、新版图 7 和策略冻结仍待完成。[第 200 轮计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000200-v2/plan.json) · [第 200 轮逐次索引与汇总](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000200-v2/campaign.json) · [新版入口](checkpoint_evaluation.md) · [复跑产物](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/93)

正式仿真和真机均无失败或安全中止记录。表中的“—”表示无实测值。[正式仿真空计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/21/21-empty.json) · [真机空计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/29/empty-plan.json)

## 羊角锤原版闭环

[08 实验入口和回放说明](../.scratch/simtoolreal-reproduction/issues/08-hammer-loop.md)使用同一份[原版配置](../pretrained_policy/config.yaml)和[官方存档](../pretrained_policy/model.pth)，在 Isaac Sim 6.2、Isaac Lab 3.0 和 PhysX 中执行。两组均以 $d\leq1.5\,\mathrm{cm}$ 推进目标，按 $60\,\mathrm{Hz}$ 计算策略用时，终止原因为 `max_successes`。

| 输入 | 顺序到达 | 完整轨迹 | 策略步 | 用时 | 单次证据 |
| --- | ---: | ---: | ---: | ---: | --- |
| 从原始 RGB-D 重算的 v1 工具、抓取框和 world-01 轨迹 | 37/37 | 1/1 | 901 | 15.02 秒 | [逐次记录](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/reprocessed/eval.json) · [回放](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/reprocessed/replay.mp4) |
| 官方工具、抓取框和轨迹 | 37/37 | 1/1 | 540 | 9.00 秒 | [逐次记录](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/official/eval.json) · [回放](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/official/videos/clip_0000.mp4) |

两次任务进度均为 $100\%$。两组的工具资产、抓取框和轨迹同时变化，无法由这两次执行单独解释耗时差。[08 的输入、目标推进和文件散列](../.scratch/simtoolreal-reproduction/evidence/08-audit.txt)可供复核。轨迹完成不能证明实际锤击功能已实现。

## 数据、部署和现场验收

| 范围 | 已核对的结果 | 复查入口 |
| --- | --- | --- |
| 01–08 原版环境及视觉 | 保留现有 Isaac3 核心依赖。在 Isaac Sim 6.2、Isaac Lab 3.0 和 PhysX 运行原版。羊角锤从 495 对 RGB-D 帧重算网格和位姿，按 $3\,\mathrm{Hz}$ 提取 37 个目标。使用离线外参与历史位置修正，缺少原采集时的独立标定证据 | [环境](isaac3_environment.md) · [重建](reproduction_mesh.md) · [跟踪](reproduction_poses.md) · [轨迹](reproduction_trajectory.md) |
| 09、20 B 输入 | b09-v1 有 23 项通过。b20-v1 更新平锅铲翻面的轨迹并保留其余 23 项。当前发布版覆盖 6 类、12 件工具、24 项任务，共 12,739 对 RGB-D 帧、958 个目标 | [版本与限制](../.scratch/simtoolreal-reproduction/evidence/20-input.md) · [冻结清单](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json) |
| 10–16 新平台 | 确认 M6S 左臂与 Wuji 2.2 左手。当前 USD 修正腕部碰撞，PhysX 读回 125 个碰撞体。7 轴臂、20 轴手和两件工具的脚本抓取已在仿真验证。Actor、Critic、动作分别为 134、156、27 维。连接件的质量和惯量仍为估算 | [装配](../.scratch/simtoolreal-reproduction/evidence/10-hardware.md) · [当前资产和回放](../.scratch/simtoolreal-reproduction/evidence/13-robot-validation.md) · [观测](../.scratch/simtoolreal-reproduction/evidence/14-observations.md) · [奖励](../.scratch/simtoolreal-reproduction/evidence/15-reward.md) · [随机化](../.scratch/simtoolreal-reproduction/evidence/16-randomization.md) |
| 22、23 部署 | 已隔离复查四节点回放与故障。Sim2Sim 的第 10 轮诊断中，羊角锤为 $0/37$，带柄板擦为 $1/30$，板擦唯一的到达发生在预热。两条均超时。冻结策略的完整闭环仍待验证 | [双时间戳与复验](../.scratch/simtoolreal-reproduction/evidence/92-ros.md) · [Sim2Sim 逐帧记录和时延](../.scratch/simtoolreal-reproduction/evidence/23-sim2sim.md) · [部署入口](sim2sim.md) |
| 24–26 C 输入和跟踪 | ZED 2i 自录和离线处理均为 $0/24$，实物跟踪验证为 $0/12$。合成双面锤已通过离线流程和失跟回放。实际标定、图像及现场抖动和延迟均待测 | [录制](reproduction_c_recordings.md) · [处理](reproduction_c_processing.md) · [感知](reproduction_c_tracking.md) |
| 27–29 现场和真机 | 已准备批次索引、辨识对照和逐次导入。现场未签核，独立急停、设备响应和实际标定仍待测。没有获准的实测辨识批次 | [现场记录](../.scratch/simtoolreal-reproduction/evidence/27-site.md) · [系统辨识](../.scratch/simtoolreal-reproduction/evidence/28-identify.md) · [真机导入和复核](real_trials.md) |

## 评审与复查入口

- 规格评审修复 SAPG 重用行的估值组号、ROS 2 跨主题乱序和失跟恢复、仿真按序计分及终止帧核查、真机报告耗时覆盖。[规格评审与复测](../.scratch/simtoolreal-reproduction/evidence/92-spec.md)
- 工程规范评审修复旧训练目录覆盖、训练来源与评估版本核查、数据原件保护及进度清点。共享仿真场景与现场批次字段，课程恢复由任务负责。[工程规范评审与复测](../.scratch/simtoolreal-reproduction/evidence/92-standards.md)
- 训练使用 `scripts/train_m6s.sh`，恢复使用明确的只读父存档。评估、出图和冻结、正式统计的入口分别为 `dextoolbench.eval_m6s`、`dextoolbench.figure7`、`dextoolbench.trial_report`。新产物保存在集成工作区的 `outputs/spec-tickets/`。运行 B 处理或评估时，使用原仓库的绝对目录 `/home/daisy/Desktop/simtoolreal/outputs/reproduction`。集成工作区保存了 122 份历史文件副本，对应旧文档的 132 处链接。这些文件只供浏览。[训练说明](../.scratch/simtoolreal-reproduction/evidence/17-train.md#运行和复查) · [B 处理](reproduction_b.md) · [评估命令](checkpoint_evaluation.md) · [统计命令](../.scratch/simtoolreal-reproduction/evidence/30-report.md) · [历史文件索引](/home/daisy/.cache/simtoolreal-spec/recheck/evidence-navigation.md)

任务 30 保留最终验收。待新版存档对照、正式仿真和现场评估交付后，用逐次证据更新覆盖率和结论。[任务 30](../.scratch/simtoolreal-reproduction/issues/30-report.md)
