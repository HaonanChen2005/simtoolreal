# SAPG 存档与续训

2026-12-18　[任务 18](../issues/18-checkpoints.md) 的真实续训验收依赖 [17](../issues/17-train.md) 的训练产物。先检查 17 保存首份可恢复存档所需的行为。

## 测试入口与范围

依据[规格的训练与恢复专项验证](../spec.md#testing-decisions)及 [ADR-0011](../../../docs/adr/0011-training-scale-and-tracking.md)，采用以下入口。

- 使用实际 SAPG 配置和仓内 `Runner` 创建独立训练器。通过 `save`、`restore` 和 `train` 的下轮入口核对两套网络、优化器、归一化、计数、上一轮最佳值和新回合起点。受控数据只用于验证写入和读回，不更新网络。
- 通过 `IVecEnv.get_env_state`、`set_env_state`、`reset` 和任务的容差更新检查课程跨回合恢复。CPU 上用带标记的初始观测代替物理场景，无法证明 PhysX 接触可复现。
- 用可控的轮末统计驱动连续动作训练循环。检查真实写入的最近、备份、最佳、历史、最终存档，复核日志和存档的步数。用 [14 的评估入口](../../../deployment/wuji_sapg.py) 读取指定版本。训练产生的存档单独验收。

## 受控验证

用 17 首次运行 `m6s-20261218-01` 的 [Hydra 快照](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01/.hydra/config.yaml) 解析算法配置。保留 $24\,576$ 个环境、每组 $4\,096$、采样长度 $16$、两处 $98\,304$ 小批量和完整网络。只将训练器设备切到 CPU，另设临时输出。训练器使用真实的 Lab 和 rl_games 两层包装。场景替身只允许重置。执行场景步进或任一 Adam 的 `step` 都会使测试失败。注入的统计、权重和优化器参数只用于对照，临时存档在检查后清除。

[12 项控制测试](../../../isaacsimenvs/tests/test_sapg_checkpoints.py)通过，另有 [6 项加载器测试](../../../deployment/tests/test_wuji_sapg.py)通过。原版 KUKA 与 Sharpa 的官方预训练策略在 CPU 上接收 $140$ 维全零输入，输出的 $29$ 个动作都为有限数。未重跑物理闭环。[日志摘要](18-tests.txt) · [各次检查日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/18)

| 受控输入 | [连续动作循环](../../../rl_games/rl_games/common/a2c_common.py)的实测结果 |
|---|---|
| 第 $9$ 至 $13$ 轮原始奖励依次为 $99,20,20,19,30$ | 从第 $10$ 轮开始比较。第 $10$ 和 $13$ 轮写入最佳存档，持平与下降不更新。当前循环不使用 YAML 里的 `save_best_after: 100` |
| 第 $199,200,201,400$ 轮，原最佳为 $10$，第 $200$ 轮达到 $23$ | 第 $200$ 轮的 `last/model.pth` 与最佳存档都记录最佳值 $23$。第 $400$ 轮奖励 $22$，更新最近存档，`last/model.pth.old` 的 SHA-256 与第 $200$ 轮最近存档相同。最佳仍为第 $200$ 轮 |
| 第 $3000,6000,12000$ 轮有已完成回合统计 | 每 $200$ 轮的最近存档照常更新。仅 $3000,12000$ 另写 `nn/last_*_ep_*`，符合 $3000n^2$。后续写入未改变首份历史存档。用 `WujiSapgPlayer(group_id=0)` 回读第 $3000$ 轮，得到 $1\,179\,648\,000$ 次交互 |
| 未完成回合，分别达到原轮数上限 $1\,000\,000$、测试步数上限 $1\,179\,648$ | 两次均另写最终存档，未写最近存档。读取已达上限的状态后直接返回，没有增加一轮。测试步数上限只在控制用例中设置 |

[写入器](../../../rl_games/rl_games/algos_torch/torch_ext.py)先在目标文件系统内写完临时文件，再替换目标。备份不经过 shell。旧版的独立硬链接在替换后仍可读取，含空格的路径通过核对。未模拟断电。M6S 训练器拒绝复用已有记录的实验目录，也拒绝将存档写到这次运行之外。损坏的指定文件会报错。要读备份，必须显式选 `.old`。

## 恢复边界

- 保持 `model` 和 `assymetric_vf_nets` 可严格加载。新增同级 `central_value_train`，记录独立 Critic 的 Adam、学习率、轮次和交互步数。逐项核对两套网络、Adam 的步数和一阶、二阶矩、Actor 自适应学习率、Critic 学习率、各网络的输入和价值归一化均值、方差、计数，以及最佳奖励和三份已完成回合统计。AMP 只测了 CPU `GradScaler` 的读写。训练实际使用 Critic 的价值归一化。优势按批标准化。
- [环境适配器](../../../isaacsimenvs/utils/m6s_training_env.py)记录并核对平台、环境数、课程规则、容差、累计策略步数、上次收紧时点和每个环境上一回合的到达数。恢复后首次重置保留上回合数据。距上次更新 $2999$ 步且平均到达数为 $3$ 时，下一次课程更新将配置容差从 $0.0675\,\mathrm m$ 收紧至 $0.06075\,\mathrm m$。错误平台、张量、计数、组号和课程配置会被拒绝。
- 在第 $200$ 轮状态读回后，训练器于下一轮采样前停下。轮次为 $201$，累计交互仍为 $78\,643\,200$。环境重置一次，读取新场景的 Actor 和 Critic 观测。LSTM 的 $h,c$ 归零，所有环境带新回合标记，未完成回合的奖励、变换后奖励及长度清零。存档里的观测只用于检查组号和宽度。
- 没有恢复物理接触、进行中的轨迹、延迟队列、扰动、观察器缓存或随机数序列。不能保证逐步复现。旧版 Lab 存档缺独立 Critic 训练状态和课程快照时，无法据此完整续训。`weights` 模式只初始化网络，不能计为同次实验恢复。

## 任务 20 的计数与版本

[记录器](../../../rl_games/rl_games/common/checkpoint_log.py)在 Hydra 目录的 `0_m6s_wuji_sapg/` 下追加以下 JSONL 文件。`experiment_id` 取首次运行 ID。每次启动独立指定新的 Hydra 目录，`attempt_id` 取其目录名，与 [17](../issues/17-train.md) 的 `run.json` 中 `run_id` 对应。恢复测试验证了源文件散列和父运行 ID。

| 文件 | 对齐方法 |
|---|---|
| `epochs.jsonl` | 记录 `epoch`、`log_frame`、`frame`、原始 `mean_reward` 和未乘关键点比例的 `success_tolerance`。未有完成回合时奖励为 `null` |
| `checkpoints.jsonl` | 记录 `kind`、`epoch`、`frame`、相对于 Hydra 目录的 `path` 和写入后的 `sha256`。滚动路径会更新，使用前复核散列。优先选择独立的 `history` |
| `resume.jsonl` | 从同一打开的文件读取并计算 SHA-256。`parent` 记录源 `attempt_id`、轮次、步数、绝对路径和散列。沿父存档选择分支，保留其他分支的原始记录 |

单卡、单智能体每轮实际交互数为 $B=24\,576\times16=393\,216$。第 $e$ 轮的 TensorBoard `info/epochs` 和 `rewards/step` 使用轮初 `log_frame` $=F_{e-1}$。存档使用轮末 `frame` $=F_e=F_{e-1}+B$。控制测试读取了真实事件文件。第 $10$ 轮两者分别为 $3\,538\,944$ 和 $3\,932\,160$。按运行 ID 和轮次配对，再用 $F_e$ 作图。物理子步、复用样本和评估步都不计入。奖励来自本轮参数更新前的采样，存档保存更新后的策略。

日志统计最后一组 $4096$ 个环境，条件值为 $0$。奖励统计器的有效容量为 $3000$，达到上限后按新旧批量加权。已有统计但本轮没有新完成回合时可能沿用旧值。不要用乘过 $0.01$ 的奖励代替原始回合奖励。任务进度另按 [20](../issues/20-figure7.md) 的固定输入评估。

## 复查命令

在任务工作区根目录执行。命令不启动仿真、W&B 或训练采样。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
export TMPDIR="$base/18"
export M6S_TRAIN_CONFIG="$base/17/m6s-20261218-01/.hydra/config.yaml"
export M6S_USD="$base/13/asset/m6s.usdc"
scripts/isaac3.sh -m unittest -v isaacsimenvs.tests.test_sapg_checkpoints
scripts/isaac3.sh deployment/tests/test_wuji_sapg.py -v
scripts/isaac3.sh - <<'PY'
import torch
from deployment.rl_player import RlPlayer
policy = RlPlayer(140, 29, "pretrained_policy/config.yaml", "pretrained_policy/model.pth", "cpu")
actions = policy.get_normalized_action(torch.zeros(1, 140))
assert actions.shape == (1, 29) and torch.isfinite(actions).all()
PY
```

## 待验收

17 的首次训练进程使用提交 `8ba3ae5`，早于本次存档修复。上表使用受控输入。真实训练的存档、同一实验的恢复运行、恢复后的采样和参数更新仍待核对。以上结果不能作为训练奖励曲线、收敛或任务进度的证据。
