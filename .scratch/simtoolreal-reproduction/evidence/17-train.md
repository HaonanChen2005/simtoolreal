# 17　M6S 与 Wuji 的首轮 SAPG 训练

[任务 17](../issues/17-train.md) · [规模和存档要求](../../../docs/adr/0011-training-scale-and-tracking.md) · [训练入口](../../../scripts/train_m6s.sh) · [首轮目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01) · [独立监测记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor)

[第 200 轮核验和资源曲线](17-e200.md) · [SAPG 组号问题及第 200 轮后的版本边界](17-transition.md) · [真实恢复核验](18-checkpoints.md#真实存档恢复通过)

## 首次启动遇到显存不足

[场景日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/console.log)读回 24,576 个环境。创建场景用了 $712.75\,\mathrm s$，启动物理仿真用了 $282.81\,\mathrm s$。程序进入 SAPG 训练器，输出独立价值网络、序列长度 16 和四个小批量。第一轮没有完成。[错误摘录](17-attempt01.txt)和[资源及追溯记录](17-attempt01.json)保留原始读数与散列。

1. 01:57:44，首个错误来自 PhysX 的 GPU 分配器。申请 $67{,}108{,}864$ 字节，即 $64\,\mathrm{MiB}$，返回码 2。随后多个接触和求解器内核失败。包括首次报错共 173 条 PhysX 错误。
2. 训练器随后进入 Critic 更新。首个 ELU 相关的 PyTorch 异常显示还需 $384\,\mathrm{MiB}$，当时可用 $215.06\,\mathrm{MiB}$。PyTorch 已分配 $6.82\,\mathrm{GiB}$，另有 $597.06\,\mathrm{MiB}$ 已保留未分配。CUDA 报告设备可用总量为 $23.53\,\mathrm{GiB}$。没有采信失败后的状态或奖励。
3. 在 [1,006 次采样](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/resources.csv)中，RTX 3090 整卡占用峰值为 $23{,}900\,\mathrm{MiB}$，主进程为 $21{,}812\,\mathrm{MiB}$，整卡最低可用 $192\,\mathrm{MiB}$。主进程常驻内存峰值为 $41.18\,\mathrm{GiB}$，主机最低可用 $9.67\,\mathrm{GiB}$。作用域内存峰值 $40.61\,\mathrm{GiB}$，没有触发主机内存保护。进程于 01:58:22 以状态 1 退出。
4. [W&B 离线记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01/wandb/offline-run-20261218_014053-m6s-20261218-01)中运行标识、版本、配置和资产散列与本地相同。SDK 退出码 1，系统统计 67 条，训练历史 0 条，登记的上传文件 0 个。没有可用权重、有效训练轮次或评估步数。

## 首轮配置与来源

2026-12-18 01:40:51（台北时间）从提交 `8ba3ae5308a71544b0ff8f2fae8cf61d9fcba6df` 启动 `m6s-20261218-01`。前置基线为 `19ea1feabb75720e1086c3883c8d10763ac0724f`。[运行清单](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01/run.json)记录初始版本和散列。[实际解析参数](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01/resolved.yaml)在启动 Kit 前写出，已应用命令行覆盖、设备、种子及训练目录。另保留 [Hydra 原始快照](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01/.hydra/config.yaml)，其中包含未展开的插值和序列化的空间。[逐字段对照](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/diff-initial.txt)确认与 16 的训练快照相比，环境参数完全一致。只改了训练实验名及对应的完整名称，以及探索熵奖励尺度。

| 检查项 | 本次运行 |
|---|---|
| 机器人 | [13 的机器人资产](13-robot-validation.md)和同目录 `model.json`。`robot_profile=m6s-wuji`。初始动作、Actor、Critic 维度为 $27/134/156$。组号另占一列，[网络输入](14-observations.md)为 $135/157$ |
| 仿真与控制 | Isaac Sim 6.2.0.0、PhysX、`cuda:0`。环境日志读回物理步长 $1/120\,\mathrm s$，策略步长 $1/60\,\mathrm s$。命令指定 `--headless --viz none` |
| 并行与采样 | $24{,}576=6\times4{,}096$ 个环境。采样长度和序列长度均为 16。Actor 与 Critic 的 `minibatch_size` 均为 $98{,}304$，各设为每轮更新两遍 |
| 网络 | Actor 为单层 $\mathrm{LSTM}(1024)$ 后接 $\mathrm{MLP}(1024,1024,512,512)$。独立 Critic 用同宽 MLP，读取仿真状态 |
| SAPG | 使用 `rl_games_sapg_cfg_entry_point`。`ppo=true`，`use_others_experience=lf`，`off_policy_ratio=1`，`expl_type=mixed_expl_learn_param`，`fixed_sigma=coef_cond`。两网初始学习率均为 $10^{-4}$，$\gamma=0.99$，$\tau=0.95$，策略裁剪参数 $0.1$ |
| 训练与评估分离 | 种子 42。`--checkpoint` 未指定，`load_checkpoint=false`，`load_path` 为空。没有输入官方权重、DexToolBench 工具或演示。`fixed_start_pose` 和 `fixed_goal_pose` 为空，未设固定轨迹。随机首目标，后续按 `delta` 采样 |
| 奖励与课程 | 沿用 [15 的规则](15-reward.md)。初始配置容差 $0.075\,\mathrm m$，目标 $0.01\,\mathrm m$，不使用评估容差。保留原版上限 $1{,}000{,}000$ 轮。没有新增早停条件 |

[论文表 I](/home/daisy/Desktop/simtoolreal/SimToolReal.pdf#page=18)和[随预训练权重发布的历史配置](../../../pretrained_policy/config.yaml#L416)给出的探索熵奖励尺度为 $0.005$。当前 [Isaac Gym 启动器](../../../isaacgymenvs/launch_training.py#L100) 与 [Isaac Lab SAPG 配置](../../../isaacsimenvs/cfg/train/SimToolRealSAPG.yaml#L129)为 $0.002$。本次只在 M6S 命令中显式设为 $0.005$。保留 `entropy_coef=0`。按[训练器代码](../../../rl_games/rl_games/common/a2c_common.py#L323)，六组条件值为 $(50,40,30,20,10,0)$，对应的探索系数为 $(0.0025,0.002,0.0015,0.001,0.0005,0)$。原版入口与 YAML 保持不变。配置里仍有原版默认的 `robot_urdf` 字段。[机器人选择](../../../simtoolreal_shared/robot_profile.py#L154)与[场景加载](../../../isaacsimenvs/tasks/simtoolreal/utils/scene_utils.py#L1795)对 M6S 使用 `m6s_usd` 和配套参数。

[程序化工具](../../../isaacsimenvs/tasks/simtoolreal/utils/generate_objects.py#L302)由 6 类、12 种分布各采 100 件。实际生成了 1,200 个 URDF。刷子 400 件，锤子、螺丝刀和锅铲各 200 件，板擦和笔各 100 件。[首轮工具压缩包](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/generated-tools.tar.gz)中的名称和内容已逐一对照[生成时的散列](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/tools.sha256)。保留 [16 的随机化](16-randomization.md)和最多 64 次初始位姿重采样。训练期间需同时查看掉落、首次抬升与到达统计。工具静止时仍可能获得连续抬升奖励，松手后也可能获得关键点跟踪奖励。

## 小批量与步数

[独立 CPU 检查](17-batches.py)使用本次解析参数和合成行号，调用原版 [filter_leader](../../../rl_games/rl_games/common/custom_utils.py#L53) 与 [PPODataset](../../../rl_games/rl_games/common/datasets.py#L25)。[五个移位选择的实测切片](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/batch-probe.txt)一致。这个检查没有运行环境或优化器。

- 每个完整采样轮次有 $24{,}576\times16=393{,}216$ 次新交互。Leader 再用一组 $4{,}096\times16=65{,}536$ 个样本，合计 $458{,}752$ 行。数据集按整除取批数，把余数放入末批。两个分支每遍的切片大小均为 $(98{,}304,98{,}304,98{,}304,163{,}840)$。保留作者设置和数据处理，不把末批写成固定大小。
- [原版训练循环](../../../rl_games/rl_games/common/a2c_common.py#L1556)先获取本轮日志的 `frame`，再累加本轮交互。若从零开始，完成第 $k$ 轮时，TensorBoard 的横轴为 $(k-1)\times393{,}216$，对应存档计数为 $k\times393{,}216$。用于图 7 时按轮次对齐。重用样本、离线检查和评估都不增加交互步数。
- 原版 `rewards/step` 只统计最后一组的回合奖励。组条件值为 0。[任务 18](../issues/18-checkpoints.md)负责恢复测试和存档条件，[任务 20](../issues/20-figure7.md)负责策略表现。训练奖励不代表任务进度。首轮代码尚未包含 18 的补丁。按源码，旧存档缺少独立 Critic 的优化器状态和 Lab 课程状态，不能视为完整恢复点。

## 保持采样和更新规模的显存调整

首次失败后合入 [18 的存档和课程修复](18-checkpoints.md)。完整配置在同一台 RTX 3090 上复查。[控制检查摘要](17-controls.txt)记录输入、输出和各次比较的 SHA-256。[网络检查](17-rollout.py)沿用训练器、环境包装、两张网络和 SAPG 数据集。Gym 边界给出已知输入，其中包含局部终止、超时和继续采样。所有测试均在 Adam 写入权重前截停。测试产生的记录单独保存在 [17 产物根目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17)，没有混入训练日志或图 7。

1. [原采样循环](../../../rl_games/rl_games/common/a2c_common.py)在每个策略步额外复制 Actor 的两个 LSTM 状态，仅在非独立价值网络计算重用样本时才需要这份副本。非对称 Critic 的 `get_values` 直接使用仿真状态。保留 Actor 的实时状态和每段序列起点，去掉未使用的副本。对照 $24{,}576$ 行、16 步和一次 Leader 重用，原始与重用行、回报、动作及首末 LSTM 状态共 25 个摘要逐一相同。采样结束后的附加常驻分配由 $3{,}849{,}879{,}552$ 降至 $628{,}654{,}080$ 字节，恰好节省 $2\times16\times24{,}576\times1{,}024\times4=3\,\mathrm{GiB}$。
2. 数据重排后释放不再用的展平数组。两张网络启用[激活重算](../../../rl_games/rl_games/algos_torch/network_builder.py)。反向传播时按原有序列边界重算 LSTM 和 MLP 所需的中间量。输入归一化留在重算范围外。仅在此进程为 PyTorch 分配器设置 `expandable_segments:True`。使用 $163{,}840$ 行的真实末批大小执行前向和反向，拦截优化器写入。对照组已经去掉第 1 项副本。Critic 的 PyTorch 峰值由 $6{,}921$ 降至 $4{,}710\,\mathrm{MiB}$，Actor 由 $8{,}428$ 降至 $5{,}593\,\mathrm{MiB}$。31 个参数梯度和 12 个归一化缓冲区的内容逐一相同。此检查不包含物理场景或后续 Adam 状态。
3. 每轮重用结束后释放采样工作区，下一轮只重建工作区，不复位真实回合或 LSTM。保留用于日志的奖励。Critic 更新完成后释放独占的状态行。用两轮连续采样在更新前核对全部小批量和 LSTM 终态，共 148 项摘要相同。此前每轮采样结束后占用 $2{,}033{,}406{,}464$ 和 $2{,}134{,}528{,}512$ 字节。调整后为 $1{,}238{,}716{,}928$ 和 $1{,}339{,}838{,}976$ 字节。两轮各减少约 $758\,\mathrm{MiB}$。没有拆分小批量、更改梯度归约或减少 Adam 更新次数。
4. 第二次启动的 [训练错误检查](../../../isaacsimenvs/utils/training_run.py)采用 Python 回调订阅 Kit 的 PhysX 错误。创建场景后、每个策略步返回后和参数更新前都会检查。初次出错即拒绝相关采样。通过 [当时的 Kit 诊断日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/physics-guard-final.log)核对首个重放错误，普通警告没有中止，分配失败则在更新前抛出异常。错误一旦出现就不能继续使用本次回合状态。
5. [首轮 USD 归档](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/baked-tools.tar)含工具、目标和桌面共 14,406 个 USD 文件。[逐字节检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/baked-verified.txt)未见缺失或差异，11,804 个引用均在包内解析。[重试入口](../../../isaacsimenvs/tasks/simtoolreal/m6s/training_tools.py)先用原种子重建全部程序化 URDF，用排好序的名称及源文件散列清单和归档字节计算联合 SHA-256。通过后按当前生成器的打乱顺序装载工具和目标。桌面仍走原版转换。[检查](../../../isaacsimenvs/tests/test_m6s_training_pool.py)覆盖全部 1,200 对工具和目标。一份 URDF 改变即拒绝复用。

## 第二次启动

2026-12-18 02:06:35（台北时间），从 `efdd18b1a217f68a3970354bc4f338592dc009f4` 启动 [m6s-20261218-02](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-02/run.json)。使用新的离线 W&B 标识和输出目录，从零初始化，没有恢复失败运行的权重。对照[第二次配置](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-02/resolved.yaml)，除缓存路径及其校验值、两个激活重算开关、工作区释放开关和输出路径外，各项与首轮一致。保留原来的 125 个机器人碰撞体、目标刚体、PhysX 接触缓冲区和所有初始随机化配置。

[第二次场景日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-02-monitor/console.log)显示全部 1,200 对工具与目标的验证和读取在场景启动后 $3.01\,\mathrm s$ 完成。实际创建 24,576 个环境用时 $99.21\,\mathrm s$。用本次 Hydra 快照复查 18 的 12 项 CPU 控制测试，另有 6 项 Wuji 部署测试和原版 KUKA 推理通过。

### 已验证的第 10 轮存档

从 02:06:35 启动到首次写出存档约 $464.33\,\mathrm s$。02:14:19 首次成功写入，02:14:20 完成首次独立读回。[第 10 轮核对结果](17-epoch10.json)使用[独立副本](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-02/verified/epoch-000010-best/m6s-20261218-02/0_m6s_wuji_sapg/nn/0_m6s_wuji_sapg.pth)。存档 SHA-256 为 `6ec31d6297f39b944e0e7fda4367a38e42c9a2c3585040095eb434fddabf1dc1`。[只读目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-02/verified/epoch-000010-best/m6s-20261218-02)保存了原始配置、实际解析参数、启动清单、逐轮及存档记录的对应前缀。9 项文件散列全部相同。使用组号 0 的部署播放器，两张网络读入后返回有限的 $(1,27)$ 动作和 $(1,1)$ 价值。存档中的原始输入分别为 $(24{,}576,135)$ 和 $(24{,}576,157)$，包含组号。

- 第 10 轮平均训练奖励为 $-2.29258$。轮初日志横轴为 $3{,}538{,}944$。权重和记录中的轮末步数均为 $3{,}932{,}160$。课程计数为 160 步，已完成回合的上次到达数总和为 0，容差仍为 $0.075\,\mathrm m$。
- [状态检查](17-tensorboard.txt)中，Actor 的 20 组 Adam 参数都执行了 79 次更新。Critic 的 11 组都执行了 80 次。Actor 的混合精度缩放值为 $32{,}768$，增长计数为 63。这与第 3 轮跳过一次非有限梯度更新的情形一致。原始日志没有直接记录跳过指令。
- 第 3 轮，TensorBoard 在 `auxiliary_stats/off_on_grad_similarity` 中报告一次非有限值。该辅助统计使用梯度日志计算，没有作为奖励或损失输入。其余记录的标量有限。原始警告保留，没有用零替换。

### 第 32 轮物理求解失败

[按轮记录](17-attempt02-epochs.jsonl)有 31 个完整轮次，共 $12{,}189{,}696$ 次交互。第 1 轮尚无已结束回合，奖励为空。第 31 轮平均奖励为 $-20.94691$，容差仍为 $0.075\,\mathrm m$。[故障摘录](17-attempt02.txt)显示该轮记录完成后，在下一轮采样期间，PhysX 申请 $48\,\mathrm{MiB}$ 失败。未记录第 32 轮。第 11 至 31 轮的原始记录保留供复查。可恢复的最后一次写盘是第 10 轮。

- [资源审计](17-attempt02.json)显示显存采样峰值为整卡 $24{,}020\,\mathrm{MiB}$、训练进程 $21{,}932\,\mathrm{MiB}$，最低可用 $72\,\mathrm{MiB}$。主进程常驻内存峰值约 $43.47\,\mathrm{GiB}$，主机最低可用 $6.91\,\mathrm{GiB}$。作用域峰值 $43.05\,\mathrm{GiB}$，低于该次 $44.90\,\mathrm{GiB}$ 上限。没有发生主机内存耗尽事件。
- 第二次启动使用的 Kit 日志回调在受控错误重放中通过。实测失败时，主线程停在 `futex_wait_queue`，没有再返回策略步。无法从日志区分驱动等待与回调等待。先核对用户名下的进程号、工作目录、解释器、进程组、运行标识和第 31 轮记录。超过 60 秒仍无进展，只向这个失效进程发送 SIGINT。13 秒后没有退出，再向同一进程发送 SIGTERM。退出状态 143。[处置日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-02-monitor/failed-teardown.log)
- [TensorBoard 对照](17-tensorboard.txt)的 31 条轮次和 30 条回合奖励均与逐轮记录相符。离线 W&B 中有 2,451 条历史记录和 39 条系统统计，训练标识及散列一致。程序被终止后，W&B 没有正常退出记录。其 31 个轮次的三项损失和 KL 都与 TensorBoard 相符，回合奖励只保留到第 30 轮。第 31 轮以本地记录为准。
- 此后，[错误检查](../../../isaacsimenvs/utils/training_run.py)直接读取当前作业的控制台输出，不再从物理工作线程回调 Python。警告允许通过。初始化、每一步结束和更新前都检查 PhysX 错误。用两次原始错误中的片段检查跨写入边界的读取和错误锁存。

![首次启动和第二次启动的主机内存及整卡与进程显存](17-resources.png)

由[绘图程序](17-resources.py)读取两次各自的 `resources.csv`。横轴起点和量程按各次启动计算。图中常驻内存和作用域内存按不同口径统计。虚线是整个作用域上限。

## 第三次启动与第 43 轮故障

2026-12-18 02:28:17 从提交 `b53d465` 启动 [m6s-20261218-03](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-03/run.json)。按[第 18 项的真实恢复记录](18-checkpoints.md#真实存档恢复通过)从第 10 轮继续训练。逐一核对存档和新进程的 11 项状态，包括优化器、归一化及课程。第 11 轮起沿用原实验标识 `m6s-20261218-02`。第 13、16 轮的最佳版本另存为只读副本。第三次运行共完成 32 个轮次，第 42 轮结束时计数 $16{,}515{,}072$，平均奖励 $-17.39765$。第 43 轮没有完成，未计入下一次恢复的训练曲线。原始[运行审计](17-attempt03.json)、[指标对照](17-attempt03-metrics.json)和[错误摘录](17-attempt03.txt)分别保留。

- 这次在采样前和更新 Actor 前把 PyTorch 未用的保留显存还给驱动。每轮用 [cuda.jsonl](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-03/0_m6s_wuji_sapg/cuda.jsonl)核对。采样前归还量的中位数为 $4{,}410\,\mathrm{MiB}$，最大为 $5{,}566\,\mathrm{MiB}$。第 43 轮采样前，可用显存从 $81$ 升至 $4{,}393\,\mathrm{MiB}$。PhysX 没有报告分配失败。第 43 轮已完成 Critic 更新，在 Actor 反向传播的 LSTM 重算中失败。PyTorch 报告还需 $102\,\mathrm{MiB}$，当时空闲 $145.06\,\mathrm{MiB}$，已分配 $4.71\,\mathrm{GiB}$，已保留但未分配 $108.59\,\mathrm{MiB}$。不能仅凭空闲量断定失败原因。
- 对同一时点的 CUDA 总量减去空闲量和 PyTorch 保留量。所得剩余部分在第 33 轮更新 Actor 前为 $17{,}383\,\mathrm{MiB}$，到第 43 轮升至 $19{,}009\,\mathrm{MiB}$。增长发生在采样期间，该差值还包含桌面、驱动和其他库的用量，不能全归因于 PhysX。第 43 轮更新 Actor 前，PyTorch 保留量与空闲量合计 $5{,}081\,\mathrm{MiB}$。第 42 轮 Actor 的保留峰值为 $5{,}102\,\mathrm{MiB}$。
- 本次没有执行第 200 轮前的手动暂停请求。程序因显存不足退出，保留之前的存档和全部记录。[第 16 轮副本](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-03/verified/epoch-000016-best/m6s-20261218-03/verified.json)的权重 SHA-256 为 `b071e0eeed1443c50acfb1add259ba0ca50419d53620c7a72ba5e8439f2deae8`。两套 Adam 的参数更新计数分别为 126 和 128。下一轮日志从 $6{,}291{,}456$ 开始，课程计数为 256。

## 运行和复查

本机 `isaac3` 的 Python 版本为 3.12.14，PyTorch 为 2.11.0+cu130，NumPy 为 2.3.1。Isaac Lab 工作树的标签为 `v3.0.0`，提交为 `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`。`run.json` 中的 `isaaclab=28.0.0` 是本机 Python 分发包的元数据版本。使用项目内的 `rl_games`。启动前后各 293 条已装包记录逐字节相同，SHA-256 为 `30af8179869b108ee3160910cb243303ae70a3b1a0829484cf14826c97880250`。13 的 USD、模型参数及原版策略和配置散列均未改变。原作者论文使用 Isaac Gym，见 [README](../../../README.md#3-train-a-policy)。

[SDK 检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/auth-sdk.txt)没有发现已登录会话、用户或项目配置、API 密钥、身份令牌或 `netrc` 凭据。本次使用独立目录中的 W&B 0.26.1 和离线模式，没有修改账号。实验清单和 W&B 使用同一个运行标识。只记录指标、版本号和散列等配置摘要。未使用旧观察器的源代码和差异上传。[离线检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/telemetry-verified.txt)通过 TensorBoardX 写入两个独立诊断值，读回步数和值相符，文件记录为零。该检查单独存放，不计入训练。

[监测脚本](17-monitor.py)在共享 GPU 锁内启动独立的临时用户作用域。启动前主机可用内存为 $52{,}434{,}756\,\mathrm{KiB}$，交换空间接近耗尽。只对训练作业设置 `MemoryMax=48324481024` 字节、`MemorySwapMax=0` 和 `nice=5`。上限取启动时可用内存减 $5\,\mathrm{GiB}$。未修改主机持久设置。约每秒分别读取整卡显存与利用率、主进程显存与常驻内存、主机可用内存和作用域内存。整卡读数包含桌面等其他进程，采样峰值可能低于瞬时峰值。

首次启动使用提交 `8ba3ae5` 的工作树。沿用本机原有 Kit 许可。下方 `run` 是首轮的实际目录。重跑时换用未占用的目录名，以保留首轮。完整命令另见 [launch.json](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/launch.json)。

```bash
base="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
asset="$base/13/asset/m6s.usdc"
out="$base/17"
run="$out/m6s-20261218-01"
evidence=.scratch/simtoolreal-reproduction/evidence
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES
uv --no-config pip install --offline --python "$HOME/.venvs/isaac3/bin/python" \
  --target "$out/sdk" --no-deps wandb==0.26.1
export PYTHONPATH="$out/sdk" WANDB_MODE=offline
M6S_USD="$asset" M6S_TEST_DIR="$out" flock /tmp/simtoolreal-spec-gpu.lock \
  scripts/isaac3.sh isaacsimenvs/tests/test_m6s_training_run.py -v

mkdir -m700 -- "$run-tmp"
export TMPDIR="$run-tmp" HYDRA_FULL_ERROR=1
flock /tmp/simtoolreal-spec-gpu.lock python3 "$evidence/17-monitor.py" "$asset" "$run"
```

仅复查现有产物时，在设置 `base`、`out`、`run`、`evidence` 和 `PYTHONPATH` 后运行以下命令。[运行审计](17-audit.py)读取已结束实验的本地记录。无需启动 Kit。

```bash
CUDA_VISIBLE_DEVICES='' scripts/isaac3.sh "$evidence/17-batches.py" "$run/resolved.yaml"
CUDA_VISIBLE_DEVICES='' scripts/isaac3.sh "$evidence/17-audit.py" "$run"
```

第二次启动在提交 `efdd18b` 的工作树中执行。复用上方的 `asset`、`out`、`evidence`、`OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`PYTHONPATH`、`OMNI_KIT_ACCEPT_EULA`、`WANDB_MODE` 和 `HYDRA_FULL_ERROR`。重跑时选新目录。工具缓存可省略，此时从头转换。

```bash
run="$out/m6s-20261218-02"
export M6S_TOOL_CACHE="$out/m6s-20261218-01-monitor/baked-tools.tar"
export M6S_TOOL_CACHE_SHA256=13da3efed657581d9cf929bbfe92c90ba092f81d2f6bbcdb015690ecfef0da79
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -m700 -- "$run-tmp"
export TMPDIR="$run-tmp"
flock /tmp/simtoolreal-spec-gpu.lock python3 "$evidence/17-monitor.py" "$asset" "$run"
```

复查第二次启动的独立控制试验时，使用与第二次启动相同的环境变量。清除 `TMPDIR` 或改到新目录，避免把诊断文件混入训练目录。GPU 或 Kit 启动均使用同一把锁。

```bash
export M6S_USD="$asset" M6S_TEST_DIR="$out"
export M6S_TRAIN_CONFIG="$out/m6s-20261218-02/resolved.yaml"
check_dir=$(mktemp -d "$out/controls-XXXXXXXX")
export TMPDIR="$check_dir"
CUDA_VISIBLE_DEVICES='' scripts/isaac3.sh isaacsimenvs/tests/test_m6s_training_pool.py -v
flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh isaacsimenvs/tests/test_m6s_training_run.py -v
flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh isaacsimenvs/tests/test_physx_training_guard.py
export CUBLAS_WORKSPACE_CONFIG=:4096:8
flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh "$evidence/17-rollout.py" \
  --output "$check_dir/gradients.json" --reference "$out/rollout-original.json" \
  --gradients --gradient-reference "$out/gradient-initial.json"
flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh "$evidence/17-rollout.py" \
  --output "$check_dir/two-windows.json" --repeat --reference "$out/live-original.json"
```

### 完整恢复与显式暂停

[独立核验命令](17-save.py)从训练日志选择写出过的指定版本。若该版本的文件已被后续最佳或最近存档替换，须提供同一 SHA-256 的 `--source` 副本。核验程序禁止覆盖原有只读副本。以下选用第二次启动的第 10 轮。已保存该目录时，只需运行校验。

```bash
parent_run="$out/m6s-20261218-02"
parent="$parent_run/verified/epoch-000010-best/m6s-20261218-02"
checkpoint="$parent/0_m6s_wuji_sapg/nn/0_m6s_wuji_sapg.pth"
(cd "$parent" && sha256sum -c SHA256SUMS)
```

恢复使用原项目的 `--checkpoint_load_mode resume`，不会只载入 Actor。训练器比较存档和新进程中模型、归一化状态、两个优化器、课程、混合精度缩放器和计数器的 SHA-256。配置仍以原上限为准。重新构建的场景从新回合开始，初始观测重新获取，LSTM 和未结束的回合奖励清零。保留已经结束的回合统计与课程进度。没有恢复故障前的物理场景、部分动作序列或随机数状态。

```bash
run="$out/m6s-20261218-03"
mkdir -m700 -- "$run-tmp"
export TMPDIR="$run-tmp"
flock /tmp/simtoolreal-spec-gpu.lock python3 "$evidence/17-monitor.py" "$asset" "$run" --resume "$checkpoint"
```

单卡评估需要交出显卡时，在另一终端手动请求当前运行于下一次计划中的最近存档后暂停。文件内容必须与运行目录名相同。没有请求时不会暂停。该轮所有常规存档写完后，训练器读回本轮 `last/model.pth`，核对散列、运行标识、轮次、交互数和课程状态。核对通过才写 `pause.jsonl` 并将请求移到 `pause-accepted`。失败则延后，不改变训练上限。

```bash
run="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-03"
printf '%s\n' "$(basename "$run")" > "$run/pause-after-rolling"
```
