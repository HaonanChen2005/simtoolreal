# SimToolReal 复现实验进度

2026-12-18 · [任务 30](../.scratch/simtoolreal-reproduction/issues/30-report.md) · [规格与验收范围](../.scratch/simtoolreal-reproduction/spec.md) · [复查命令和记录格式](../.scratch/simtoolreal-reproduction/evidence/30-report.md)

原版 KUKA 与 Sharpa 在羊角锤向下挥动任务中，使用重算轨迹和官方轨迹各完成一次闭环。B 阶段已发布 **24 项重算输入**。M6S 与 Wuji 仍缺少存档评估、正式仿真和真机逐次记录，尚不能判断策略泛化能力或零样本真机迁移效果。

## 新平台的评估覆盖率

| 评估 | 演示和工具 | 到达条件 | 已测 / 计划 | 平均任务进度 | 完整轨迹成功率 | 平均耗时 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [训练存档评估](../.scratch/simtoolreal-reproduction/issues/20-figure7.md) | B，重算仿真资产 | $d\leq 1.5\,\mathrm{cm}$ | 0 个存档，每个存档的重复次数待定 | — | — | — |
| [正式仿真](../.scratch/simtoolreal-reproduction/issues/21-sim-eval.md) | B，重算仿真资产 | $d\leq 1.5\,\mathrm{cm}$ | 0 / 240 | — | — | — |
| [真机闭环](../.scratch/simtoolreal-reproduction/issues/29-real-eval.md) | C，实物型号和替代差异待登记 | $d<3\,\mathrm{cm}$ | 0 / 120 | — | — | — |

[本机记录清点及逐任务输入版本](../.scratch/simtoolreal-reproduction/evidence/30-coverage.txt)覆盖原仓库的复现目录与集成工作区的产物目录。29 份评估文件中，26 份带原版回归记录，3 份缺少逐次字段。没有新平台的试验可供统计。正式仿真的 240 次和真机的 120 次均列为缺项。表中的“—”表示没有测量值。尚无失败或安全中止原因可以分析。

[图 7 和选模](adr/0013-training-evaluation-and-convergence.md)仍需[训练](../.scratch/simtoolreal-reproduction/issues/17-train.md)及[存档恢复验证](../.scratch/simtoolreal-reproduction/issues/18-checkpoints.md)的证据。横轴使用累计训练环境交互步数，排除评估步数。两条曲线分别对应程序化工具的平均回合奖励、同一批 24 项 B 输入上各存档的平均任务进度。

## 羊角锤原版闭环

[08 实验入口和回放说明](../.scratch/simtoolreal-reproduction/issues/08-hammer-loop.md)使用同一份[原版配置](../pretrained_policy/config.yaml)和[官方存档](../pretrained_policy/model.pth)，在 Isaac Sim 6.2、Isaac Lab 3.0 和 PhysX 中执行。两组均以 $d\leq1.5\,\mathrm{cm}$ 推进目标，按 $60\,\mathrm{Hz}$ 计算策略用时，终止原因为 `max_successes`。

| 输入 | 顺序到达 | 完整轨迹 | 策略步 | 用时 | 单次证据 |
| --- | ---: | ---: | ---: | ---: | --- |
| 从原始 RGB-D 重算的 v1 工具、抓取框和 world-01 轨迹 | 37/37 | 1/1 | 901 | 15.02 秒 | [逐次记录](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/reprocessed/eval.json) · [回放](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/reprocessed/replay.mp4) |
| 官方工具、抓取框和轨迹 | 37/37 | 1/1 | 540 | 9.00 秒 | [逐次记录](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/official/eval.json) · [回放](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/official/videos/clip_0000.mp4) |

两次任务进度均为 $100\%$。两组的工具资产、抓取框和轨迹同时变化，无法由这两次执行单独解释耗时差。[08 的输入、目标推进和文件散列](../.scratch/simtoolreal-reproduction/evidence/08-audit.txt)可供复核。轨迹完成不能证明实际锤击功能已实现。

## 各阶段的证据和限制

| 任务 | 已核对的结果 | 复查入口 |
| --- | --- | --- |
| 01、03　原版环境 | 293 个包的清单未变。KUKA 与 Sharpa 完成重置、推理和步进。Actor、Critic 和动作分别为 140、162 和 29 维。保留已有依赖冲突及 Critic 字段差异的记录 | [环境预演](isaac3_environment.md) · [启动和回归](isaac3_baseline.md) · [实测](../.scratch/simtoolreal-reproduction/evidence/03-audit.txt) |
| 02、04　原始演示和工具 | 从 495 对 RGB-D 帧生成整件掩码，以首帧独立重建羊角锤。v1 已按官方工具坐标轴换系，保留 4 个凸碰撞体 | [来源](reproduction_sources.md) · [重建](reproduction_mesh.md) · [换系记录](../.scratch/simtoolreal-reproduction/evidence/04-alignment.txt) |
| 05、06　位姿和轨迹 | 使用 fp-03 的 495 帧位姿，从第 132 帧起按 $3\,\mathrm{Hz}$ 取 37 个目标。原片时间按帧率估计。使用离线外参和历史位置修正，缺少原采集时的独立标定证据 | [跟踪](reproduction_poses.md) · [轨迹](reproduction_trajectory.md) · [外参核对](../.scratch/simtoolreal-reproduction/evidence/06-audit.txt) |
| 07、08　评估输入与执行 | 可分别选用工具资产、抓取框与轨迹。实测结果见上表 | [输入检查](evaluation_inputs.md) · [单任务入口](../dextoolbench/eval_isaacsim.py) |
| 09、20　B 评估输入 | b09-v1 审计版通过 23 项。平锅铲翻面的 20 个异常帧经复核后，在 b20-v1 中更新该任务，保留其他 23 项。现有 6 类、12 件工具、24 项任务，共 12,739 对 RGB-D 帧、958 个目标 | [初次审计](../.scratch/simtoolreal-reproduction/evidence/09-results.md) · [修正与限制](../.scratch/simtoolreal-reproduction/evidence/20-input.md) · [冻结清单](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json) |
| 10、11、12　天机与 Wuji | 已确认 M6S 与 Wuji 2.2 左手装配。PhysX 读回 28 个刚体、87 个碰撞体。已核对左臂 7 轴及左手 20 轴的仿真与离线映射。连接件质量和惯量仍为估算值，实机响应待核实 | [装配](../.scratch/simtoolreal-reproduction/evidence/10-hardware.md) · [资产与估算](../.scratch/simtoolreal-reproduction/evidence/11-model.md) · [双平台映射](../.scratch/simtoolreal-reproduction/evidence/12-profiles.md) |
| 14　策略观测与推理 | 新平台的 Actor、Critic 和动作分别为 134、156 和 27 维。已核对六个 SAPG 组的未训练网络前向结果。后续评估应记录实际组号，按训练统计口径选组号 $0$ | [观测与推理](../.scratch/simtoolreal-reproduction/evidence/14-observations.md) · [实测](../.scratch/simtoolreal-reproduction/evidence/14-tests.txt) |
| 19　任务进度 | 已验证两套阈值边界。到达 $8/10$ 后中止保留 $80\%$。空序列及未开始试验无有效分数。隔离测试未连接真机 | [定义与入口](task_progress.md) · [诊断记录](../.scratch/simtoolreal-reproduction/evidence/19-tests.txt) |
| 24、25　C 自录输入 | ZED 2i 实录验收与处理均为 0/24。合成双面锤的 24 帧诊断排除在实录之外 | [现场清单](reproduction_c_recordings.md) · [处理命令](reproduction_c_processing.md) · [诊断结果](../.scratch/simtoolreal-reproduction/evidence/25-processing.md) |

[任务 30](../.scratch/simtoolreal-reproduction/issues/30-report.md)保留待验收。后续核对正式仿真与真机的存档散列和 SAPG 组号，分批关联现场验收记录和实物差异。需保留失败、中止和复测原因。
