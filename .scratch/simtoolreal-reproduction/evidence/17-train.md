# 17　M6S 与 Wuji 的首轮 SAPG 训练

[任务 17](../issues/17-train.md) · [规模和存档要求](../../../docs/adr/0011-training-scale-and-tracking.md) · [训练入口](../../../scripts/train_m6s.sh) · [首轮目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01) · [独立监测记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor)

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

## 运行和复查

本机 `isaac3` 的 Python 版本为 3.12.14，PyTorch 为 2.11.0+cu130，NumPy 为 2.3.1。Isaac Lab 工作树的标签为 `v3.0.0`，提交为 `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`。`run.json` 中的 `isaaclab=28.0.0` 是本机 Python 分发包的元数据版本。使用项目内的 `rl_games`。原作者论文使用 Isaac Gym，见 [README](../../../README.md#3-train-a-policy)。

[SDK 检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/auth-sdk.txt)没有发现已登录会话、用户或项目配置、API 密钥、身份令牌或 `netrc` 凭据。本次使用独立目录中的 W&B 0.26.1 和离线模式，没有修改账号。实验清单和 W&B 使用同一个运行标识。只记录指标、版本号和散列等配置摘要。未使用旧观察器的源代码和差异上传。[离线检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/telemetry-verified.txt)通过 TensorBoardX 写入两个独立诊断值，读回步数和值相符，文件记录为零。该检查单独存放，不计入训练。

[监测脚本](17-monitor.py)在共享 GPU 锁内启动独立的临时用户作用域。启动前主机可用内存为 $52{,}434{,}756\,\mathrm{KiB}$，交换空间接近耗尽。只对训练作业设置 `MemoryMax=48324481024` 字节、`MemorySwapMax=0` 和 `nice=5`。上限取启动时可用内存减 $5\,\mathrm{GiB}$。未修改主机持久设置。约每秒分别读取整卡显存与利用率、主进程显存与常驻内存、主机可用内存和作用域内存。整卡读数包含桌面等其他进程，采样峰值可能低于瞬时峰值。

在任务工作树根目录执行。沿用本机原有 Kit 许可。下方 `run` 是首轮的实际目录。重跑时换用未占用的目录名，以保留首轮。完整命令另见 [launch.json](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/launch.json)。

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
