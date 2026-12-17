# SimToolReal 跨机器人复现方案

目标是让 Tianji Marvin Pro M6S 左臂和 Wuji 二代左手用同一套策略完成 DexToolBench 的 24 个任务。策略只在仿真中训练。人类演示提供工具应经过的目标位姿，机器人自行决定如何运动。

[项目规格与任务索引](../.scratch/simtoolreal-reproduction/spec.md) · [术语表](../GLOSSARY.md) · [论文](https://arxiv.org/pdf/2602.16863) · [第一个开发任务](../.scratch/simtoolreal-reproduction/issues/01-environment.md)

**当前进度**　原版羊角锤已完成闭环，B 阶段 24 项重算输入已发布。M6S 与 Wuji 完整规模训练已核验至第 200 轮。新版存档评估正在复跑，正式仿真为 $0/240$，真机为 $0/120$。详见[阶段报告](reproduction_results.md)。

![整体复现路线](figures/reproduction.png)

[编辑整体架构图](figures/reproduction.tldraw)

## 1. 先用原版机器人验证羊角锤任务

1. 保留现有 `~/.venvs/isaac3` 核心依赖。官方 Isaac Sim 实现面向 Python 3.11、Isaac Sim 5.x 和 Isaac Lab 2.3.x。本机为 Python 3.12、Isaac Sim 6.2 和 Isaac Lab 3.0。先核对项目及内置 rl_games 的 Python 约束，再在项目内适配 API。
2. 按[数据说明](dextoolbench.md)获取 `hammer/claw_hammer/swing_down` 的 RGB-D 演示和内参。保留官方掩码、位姿和轨迹作对照，从图像独立生成自己的结果。跳过直接执行官方现成轨迹的阶段。
3. 将重算轨迹、抓取框和仿真工具资产对齐到同一个工具坐标系。检查起始姿态、工具尺度、四元数顺序和世界坐标变换。只让官方权重控制 KUKA 与 Sharpa。保存轨迹回放、到达的目标数和失败原因。
4. 确认输入来源和执行过程可追溯，再开始迁移。原版入口保留作回归验证。后续新平台权重与原版分开管理。

## 2. 视觉路线 B → C

![整件工具分割、三维重建、抓取框计算与轨迹提取](figures/human_demo_pipeline.png)

[编辑视觉图](figures/human_demo_pipeline.tldraw) · [视觉步骤和源码依据](human_demo_pipeline.md)

**B 阶段**　从官方原始帧重算全部 24 条轨迹。优先采用作者的 SAM 2、SAM 3D Objects 和 FoundationPose 分支。先核对本机权重与接口，依赖冲突时分开运行。用首帧重建工具，用渲染图分割手柄和头部，再回到原始视频跟踪工具。完整网格供位姿跟踪，抓取框供策略使用。

**C 阶段**　用 ZED 2i 重新录制全部任务。优先使用同型号工具，记录替代品差异。独立标定相机到机器人坐标系的变换。复用 B 的处理流程，按源帧率和时间戳生成 3 Hz 目标序列。任务执行按到达条件切换目标。

| 接口 | 需要验证的内容 |
|---|---|
| 外参 | 官方清单未列出外参。先核实压缩包和标定来源。若借助官方位姿配准，单列说明依赖，不能称为独立恢复外参 |
| 位姿文件 | 从提取结果中明确选取机器人坐标系下的序列。只有相机位姿时先完成坐标变换 |
| 仿真资产 | 将重建网格与碰撞资产对齐，检查手柄坐标轴、尺度和抓取框。不能直接把米制尺寸写成策略尺度 |
| 桌面与轨迹 | 复核原代码的世界坐标偏移和高度阈值。以实际桌高核对离桌 10 cm 的截取条件 |

## 3. 训练路线

![仿真采样、非对称网络与 SAPG 更新](figures/training.png)

[编辑训练图](figures/training.tldraw) · [官方训练入口](../isaacsimenvs/train.py) · [SAPG 配置](../isaacsimenvs/cfg/train/SimToolRealSAPG.yaml)

本机组合 URDF 标注为 M6 与 Wuji Hand 2.2。先核实它与 M6S、实际左手及连接件的差异，补齐连接件碰撞、质量和惯量。保留底座、躯干、安装结构和影响工作空间的碰撞体。固定不参与任务的关节。通过 [训练前验证](adr/0006-model-and-validate-installed-robot.md) 后直接连续训练。

| 项目 | 初始设置 |
|---|---|
| 仿真与控制 | 物理 120 Hz，策略 60 Hz。臂用关节位置增量，手用绝对位置目标，执行平滑和限位 |
| 关节与观测 | 候选模型为臂 7 维、手 20 维。若映射成立，动作 27 维，Actor 134 维，Critic 156 维。按运行时字段复核 |
| 训练输入 | 程序化工具、随机目标和仿真状态。部署时只需 Actor 的可获取观测。重新确定掌心、指腹和奖励所用指尖参考点 |
| 学习方法 | SAPG、LSTM、非对称 Actor-Critic。保留接近、抬升、关键点跟踪、到达奖励及关节速度惩罚 |
| 采样规模 | 24,576 个并行环境，6 组，每组 4,096，每环境 16 步。Actor 和 Critic 小批量均为 98,304，初始学习率为 $10^{-4}$ |
| 训练课程 | 到达容差配置从 7.5 cm 逐渐收紧至 1 cm。沿用原课程，不额外分阶段。评估单独固定阈值 |

按论文参数启动，记录与源码默认值的差异，尤其是抓取框扰动和按质量缩放的外力与力矩。RTX 3090 的 24 GB 显存能否容纳完整规模尚未验证。若资源不足，保留报错与显存报告，不自动缩小实验规模。

## 4. 训练存档、图 7 与模型选择

使用已有 W&B 账号记录训练指标，配置、日志和权重保留在本地。按[官方存档规则](adr/0011-training-scale-and-tracking.md)更新最近、最佳及历史存档，验证恢复时优化器、训练步数和课程状态是否连续。

复现[论文图 7](https://arxiv.org/pdf/2602.16863#page=8)时，两张图都使用仿真数据。横轴为累计训练交互步数，左图绘制平均回合奖励，右图绘制不同存档在同一批 DexToolBench 任务上的平均任务进度。统一输入资产和轨迹版本，记录存档与轮次。若共用显卡，可将待评估存档排队，按其训练步数落点。

保留原训练上限。综合两条曲线、最终课程容差和操作表现判断收敛，不新增自动早停。记录比较过的候选存档及选择依据，区分选模结果与最终报告。首轮表现不佳时按[排查顺序](adr/0013-training-evaluation-and-convergence.md)逐项对比。

## 5. 从仿真部署到真机

![同一套 ROS 2 策略节点和目标位姿节点在仿真及真机中的连接](figures/deployment.png)

[编辑部署图](figures/deployment.tldraw) · [部署决策](adr/0012-ros2-and-local-demonstrations.md)

1. 将作者的 ROS 1 接口迁移到 ROS 2 Humble。在同一 Isaac Sim 中用仿真节点代替机器人和感知节点，验证单位、关节顺序、坐标系、时序、目标切换与异常处理。
2. 真机由感知、目标位姿、策略推理、机器人控制四个节点组成。ZED 2i 跟踪目标为 30 Hz。分开测量策略更新率、设备发送率与反馈率。
3. 在现有节点内验证限位、速度、指令变化量、通信超时和视觉丢失处理。保留独立硬件急停与现场防护。仿真验证不能替代现场安全验收。
4. 完成系统辨识和视觉误差测量后，再校准仿真与随机化参数。若重新训练，保留初始实验。真机交互数据不直接用于策略微调。

## 6. 实验记录

按 [ADR-0010](adr/0010-evaluation-scope.md) 计算每次试验的任务进度。令 $k$ 为按顺序到达的目标数，$K$ 为该轨迹的目标总数。

$$
\mathrm{Task\ Progress}=\frac{k}{K}\times 100\%
$$

| 环境 | 配置容差 | 缩放后的四对关键点最大距离 | 正式评估 |
|---|---:|---:|---:|
| 仿真 | 1 cm | $d\leq 1.5\,\mathrm{cm}$ | 每任务 10 次，共 240 次 |
| 真机 | 2 cm | $d<3\,\mathrm{cm}$ | 每任务 5 次，共 120 次 |

关键点偏移和阈值各缩放一次，系数为 1.5。满足一次即推进。训练中额外的存档评估单独计数。逐任务报告平均任务进度、完整轨迹成功率、耗时和失败原因。对比时标明不同的阈值、演示和工具来源。完成轨迹不能证明实际工具功能已实现。未测试任务保留为待验收项。

## 7. 代码与数据边界

保留原版任务入口。按机器人配置选择模型、关节映射、观测几何和动作转换，共享采样、训练和指标实现。详见 [ADR-0014](adr/0014-robot-profiles-and-data.md)。

官方数据保留在原位置。复现目录默认为 `outputs/reproduction/`，可用 `--root` 指定。每次运行记录源文件、代码版本、参数和输出路径。见 [Issue 02 的样本与数据目录](reproduction_sources.md)。

| 数据 | 位置 |
|---|---|
| 官方原始帧、官方轨迹、官方资产 | `dextoolbench/data/`、`dextoolbench/trajectories/`、`assets/` |
| B 重算结果 | `B/derived/<类别>/<工具>/<任务>/<版本>/` |
| C 自录与派生结果 | `C/raw/`、`C/derived/`，分别保存标定和来源 |
| 训练、存档与评估 | `runs/<平台>/<实验>/`，按存档、环境和任务拆分评估结果 |

原脚本有默认读写路径。实现时让生成脚本显式选择输出目录，让评估脚本显式选择轨迹和资产，避免覆盖官方结果或误用旧数据。

## 8. 讨论与决策索引

| 问题 | 决策记录或交付物 |
|---|---|
| Q1、Q4、Q5 | [在 M6S 左臂和 Wuji 二代左手上复现 SimToolReal](adr/0001-reproduce-on-m6s-wuji.md) |
| Q3 | [在现有 isaac3 环境中适配 SimToolReal](adr/0002-target-isaac3.md) |
| Q2、Q6 | [先处理官方演示，再处理 ZED 2i 自录演示](adr/0003-demonstration-sources.md) |
| Q7–Q10 | [从官方 RGB-D 演示重新生成全部任务轨迹](adr/0004-reprocess-official-demonstrations.md) |
| Q11–Q13 | [用程序化工具训练通用策略，独立处理人类演示](adr/0005-training-and-vision.md) |
| Q14–Q16 | [按实机安装结构建模，在训练前独立验证](adr/0006-model-and-validate-installed-robot.md) |
| Q17–Q19 | [用关节位置目标控制左臂和左手](adr/0007-joint-actions-and-rates.md) |
| Q20–Q22 | [保留非对称 Actor-Critic 架构和原奖励设计](adr/0008-observations-and-rewards.md) |
| Q23–Q26 | [先用论文参数训练，再按实测数据校准仿真](adr/0009-zero-shot-transfer-and-calibration.md) |
| Q27–Q30 | [用任务进度评估主方法，分开报告仿真和真机结果](adr/0010-evaluation-scope.md) |
| Q31–Q34 | [按论文规模启动 SAPG 训练，用 W&B 记录实验](adr/0011-training-scale-and-tracking.md) |
| Q35–Q38 | [用 ROS 2 Humble 部署，重新录制 24 个任务](adr/0012-ros2-and-local-demonstrations.md) |
| Q39–Q41 | [用不同训练阶段的策略复现论文图 7](adr/0013-training-evaluation-and-convergence.md) |
| Q42、Q43 | [保留双平台运行能力，分离官方数据和复现产物](adr/0014-robot-profiles-and-data.md) |
| Q44 | [项目规格和 30 项开发任务](../.scratch/simtoolreal-reproduction/spec.md) |
| Q45 | [整体](figures/reproduction.tldraw) · [训练](figures/training.tldraw) · [视觉](figures/human_demo_pipeline.tldraw) · [部署](figures/deployment.tldraw) |
