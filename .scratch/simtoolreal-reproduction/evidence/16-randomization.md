# 16　M6S 与 Wuji 训练的域随机化

2026-12-18 用 [13 的 USD 和参数](13-robot-validation.md)、[14 的观测](14-observations.md)、Isaac Lab 3.0、Isaac Sim 6.2 和 PhysX 验证[任务 16](../issues/16-randomization.md)。本地论文 [SimToolReal.pdf](/home/daisy/Desktop/simtoolreal/SimToolReal.pdf) 的 SHA-256 为 `81b7344438334f107f397b3d5aaa6899d6ac5cf9b3653e1d05250f1dd40b32fb`。依据第 5 页、第 17 页附录 C、D 和第 18 页表 I。未启动训练或使用实机。

## 交给 17 的入口

- [独立的训练配置](../../../isaacsimenvs/cfg/task/SimToolRealM6S.yaml)在 [Gym 注册](../../../isaacsimenvs/tasks/simtoolreal/__init__.py)时指定配置工厂。工厂先合并类型默认值和 M6S 配置，Hydra 最后应用命令行覆盖。17 使用下列三个参数，保留 13 的 USD 和同目录的 `model.json`。原入口 `Isaacsimenvs-SimToolReal-Direct-v0` 保留 KUKA 和显式选择平台的诊断与评估用途。只在旧入口改机器人名称不会载入本训练配置。
- [实际 Hydra 配置](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/merged-train-cfg/.hydra/config.yaml)含 $24{,}576$ 个环境、程序化工具、随机目标和 $27/134/156$ 维动作、Actor、Critic。没有指定 DexToolBench 工具或演示。[未过滤初始位姿的对照配置](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/merged-baseline-cfg/.hydra/config.yaml)只有 `env.reset.tool_pose_attempts=0` 这一处不同。后续校准须另存一份配置。这两个快照只用来核对本任务的环境参数。SAPG 网络、训练规模、探索系数和资源验收归 17。

```bash
--task Isaacsimenvs-SimToolReal-M6S-Direct-v0 \
--agent rl_games_sapg_cfg_entry_point \
env.assets.m6s_usd=/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/asset/m6s.usdc
```

## 动作、观测和抓取框

[实测数据及参数](16-measurements.json)来自[程序化工具 Gym 测试](../../../isaacsimenvs/tests/test_m6s_randomization.py)。用种子 16 创建 48 个独立环境，12 件工具各出现 4 次。物理步长为 $1/120\,\mathrm s$，策略步长为 $1/60\,\mathrm s$。噪声和延迟分开测量，避免把目标移动或机器人运动当成噪声。

| 信号 | 论文和 M6S 训练 | 原版代码默认值 | 实测结果 |
|---|---|---|---|
| 动作延迟 | 最大 3 步 | 3 个队列槽，最多 2 步 | $0$ 至 $3$ 步，最长 $50\,\mathrm{ms}$ |
| 整帧 Actor 延迟 | 最大 3 步 | 最多 2 步 | $0$ 至 $3$ 步，最长 $50\,\mathrm{ms}$ |
| 工具专用延迟 | 最大 10 步 | 10 个槽，最多 9 步 | $0$ 至 $10$ 步，最长 $166.7\,\mathrm{ms}$ |
| 工具总延迟 | 两个队列串联 | 最多 11 步 | $0$ 至 $13$ 步，最长 $216.7\,\mathrm{ms}$ |
| 位置误差 | 各轴独立，$\sigma=1\,\mathrm{cm}$ | 同左 | 三轴标准差分别为 $9.83,10.01,10.07\,\mathrm{mm}$，分量范围 $[-38.63,35.28]\,\mathrm{mm}$ |
| 旋转误差 | 随机轴的有符号转角取零均值高斯，$\sigma=5^\circ$ | 有界均匀分布 $[-5^\circ,5^\circ]$ | 角距离均方根 $5.069^\circ$，绝对值 $0.00043^\circ$ 至 $17.695^\circ$ |
| 关节速度误差 | 各轴高斯，$\sigma=0.1\,\mathrm{rad/s}$ | 当前任务相同，历史存档为 $0.01\,\mathrm{rad/s}$ | 标准差 $0.1002\,\mathrm{rad/s}$，范围 $[-0.4140,0.4100]\,\mathrm{rad/s}$ |
| 抓取框三轴全长 | 论文未列幅度。沿用作者启动器，各轴独立乘 $U[0.9,1.1]$ | Gym 和 Lab 的任务默认值均为 $1$ | 比值 $0.900001$ 至 $1.099951$，同一回合内不变 |

- 延迟使用逐环境、逐步独立的离散均匀采样。先取旧工具状态，再加位姿噪声，按当时的掌心和目标生成相对量，最后对完整 Actor 帧采样。用单调变化的第一轴动作和每步移动 $4\,\mathrm{mm}$ 的工具位置标记时间，从执行器位置目标和观测的四个关键点反推各自的时间。每种模式去掉前 13 步，保留 $48\times59=2{,}832$ 组。启用时各个延迟值均出现。关闭后全为 0，Actor 和 Critic 共享字段相同。单独使偶数环境超时，复位时只用新回合的首帧填充队列。奇数环境保留旧历史。
- 复位后读取 $48\times64=3{,}072$ 组真实姿态和观测。高斯分布没有硬上限，表中范围只覆盖本次样本。论文没有给出旋转噪声的参数化方式。这里沿用 Lab 的均匀球面轴，在世界侧左乘旋转。原版 Gym 归一化正八分体内的随机向量并右乘。框估计误差只改 Actor 的尺度与工具、目标关键点，不移动中心，也不改实际尺寸、惯量、奖励或 Critic。与 14 中的已知尺寸试验一致。
- 参考[原版 Gym 启动器](../../../isaacgymenvs/launch_training.py#L115)、[Gym 任务](../../../isaacgymenvs/tasks/simtoolreal/env.py#L2891)、[Lab 观测](../../../isaacsimenvs/tasks/simtoolreal/utils/obs_utils.py)和[复位逻辑](../../../isaacsimenvs/tasks/simtoolreal/utils/reset_utils.py)。

## 外力与力矩

论文仅列 $5\,\mathrm N$ 和 $0.5\,\mathrm{N\,m}$ 两个尺度。沿用原版三个轴独立的高斯分量，将表 I 的值解释为每个分量在触发时的绝对标准差。令 $\xi,\eta$ 为独立标准正态三维向量，$m$ 为以千克计的实测质量。

$$
F_\mathrm{M6S}=5\xi\,\mathrm N,\quad
\tau_\mathrm{M6S}=0.5\eta\,\mathrm{N\,m},\qquad
F_\mathrm{legacy}=20m\xi\,\mathrm N,\quad
\tau_\mathrm{legacy}=2m\eta\,\mathrm{N\,m}.
$$

[现行 Gym 任务](../../../isaacgymenvs/cfg/task/SimToolReal.yaml#L49)及 [Lab 原配置](../../../isaacsimenvs/cfg/task/SimToolReal.yaml#L159)的系数单位为 $\mathrm{N/kg}$ 和 $\mathrm{N\,m/kg}$。只有在 $m=0.25$ 时两种公式的分量标准差相同。论文没有指定参考质量。随预训练策略发布的历史配置另列外力系数 2、衰减 0.99，未列力矩系数。

| 读回的工具质量 | 训练配置的 $\sigma_F$ | 训练配置的 $\sigma_\tau$ | 原版质量缩放的 $\sigma_F$ | 原版质量缩放的 $\sigma_\tau$ |
|---:|---:|---:|---:|---:|
| $32.77\,\mathrm g$ | $4.992\,\mathrm N$ | $0.499\,\mathrm{N\,m}$ | $0.673\,\mathrm N$ | $0.0658\,\mathrm{N\,m}$ |
| $271.67\,\mathrm g$ | $5.036\,\mathrm N$ | $0.485\,\mathrm{N\,m}$ | $5.423\,\mathrm N$ | $0.557\,\mathrm{N\,m}$ |

- [扰动实现](../../../isaacsimenvs/tasks/simtoolreal/utils/action_utils.py)沿用作者的触发规则。每回合各环境分别采样 $p_F,p_\tau\sim\mathrm{LogUniform}[0.001,0.1]$。每个策略步分别做一次伯努利试验。上一策略步已越过抬升阈值才会生效，之后降低工具仍保留标志。先抬升，再测量 128 步，实际触发比例分别为 $1.61\%$ 与 $2.60\%$。两项默认衰减为 0。没有新事件时下个策略步清零。
- 诊断时把两个概率固定为 1，直接从 Isaac Lab 的世界系质心力和力矩缓冲区读取数据。越过阈值的当步仍为 0，下一步两者均生效。单独复位偶数环境后，该组的力、力矩和抬升标志清零，另一组继续受力。上表每个质量、每种配置使用 $4\times128\times3$ 个标量。
- 独立核对物理响应时，让物体远离手和桌面，每次先置于单位朝向、零速度。保留 $5\,\mathrm N$ 力尺度，诊断力矩降至 $10^{-4}\,\mathrm{N\,m}$ 以避开角速度限制。用 $F=m(\Delta v/\Delta t-g)$、$\tau\approx I\Delta\omega/\Delta t$ 反算两个物理子步的输入，$\Delta t=1/60\,\mathrm s$。最大分量误差分别小于 $2.87\times10^{-6}\,\mathrm N$ 和 $4.65\times10^{-7}\,\mathrm{N\,m}$。关闭后只剩重力，首步竖直速度 $-0.1635\,\mathrm{m/s}$。力和力矩是持续作用量，计算冲量时才乘持续时间。

## 初始状态、目标和场景

- 表 I 给出关节初始范围 $\pm0.1\,\mathrm{rad}$。训练从 $[q_0-0.1,q_0+0.1]$ 与关节限位的交集独立均匀采样。3,072 组读数中，27 轴均覆盖 $[-0.098,0.098]\,\mathrm{rad}$ 两端附近，全部偏差为 $[-0.099995,0.099999]\,\mathrm{rad}$。原版采用 $0.9q_0+0.1U[q_{\min},q_{\max}]$。载入 13 的原始运动学和碰撞模型，对另 2,000 组候选姿态进行复查，最小自碰和桌面间隙为 $2.20$ 和 $96.78\,\mathrm{mm}$。[离线抽样记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/clearance-sample.log)
- 桌面高度实测 $[0.520007,0.539981]\,\mathrm m$，工具原点始终高出桌面 $0.10\,\mathrm m$。原版另加竖直扰动 $\pm0.02\,\mathrm m$。工具初始 $X,Y$ 分别实测 $[-0.09959,0.09988]$ 和 $[-0.09999,0.09983]\,\mathrm m$。论文未给出关节复位速度，保留代码的 $\pm0.5\,\mathrm{rad/s}$。不增加重力、质量、刚度和摩擦随机化。工具密度与几何仍由[原程序化工具池](../../../isaacsimenvs/tasks/simtoolreal/utils/object_size_distributions.py)决定。工具、桌面和普通机器人连杆的摩擦系数仍为 0.5，指尖为 1.5。论文还提到限制手指外展和内收。此处保留 13 已核对的 Wuji 限位及驱动参数，实机增益与关节保护待 27、28 验证。
- 随机首目标相对当次桌面中心的采样范围为 $[-0.35,0.35]\times[-0.10,0.20]\times[0.15,0.52]\,\mathrm m$，实测各边界均在 $1\,\mathrm{mm}$ 内。后续目标在半径 $0.10\,\mathrm m$ 的球内均匀取位移，再裁到任务空间，保留论文 $90^\circ$ 上限。48 次实际切换中，最大位移为 $99.71\,\mathrm{mm}$，最大转角为 $89.48^\circ$。原代码在任务坐标系固定取 $Y\in[-0.2,0.2]\,\mathrm m$、$Z\in[0.60,0.95]\,\mathrm m$，后续在各轴独立取 $\pm0.10\,\mathrm m$。新规则不作用于指定目标或固定轨迹。[目标采样](../../../isaacsimenvs/tasks/simtoolreal/utils/goal_sampling.py)
- 首轮测试发现一个会影响并行训练的问题。Lab 3 按原型分组复制 USD 节点，轮转复用工具时，场景遍历顺序与网格原点顺序不同。48 个环境中有 34 个序号错位，[31 个在首步终止](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/red-delays2.log)。[修正](../../../isaacsimenvs/tasks/simtoolreal/utils/scene_utils.py)先用 Lab 的 `usd_replicate` 按编号创建 M6S 环境根节点。PhysX 实测 48 个环境的基座、工具、桌子、目标顺序、质量和 Critic 抓取框全部对应。用 [24,576 个空场景和 1,200 个原型的 USD 拓扑对照](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/usd-clone-layout-full.log)，错位数由 23,374 降至 0。该拓扑检查没有载入完整质量、网格或物理场景。

## 为何训练要重采样工具初始位姿

直接在 $SO(3)$ 均匀采样时，长工具的头部可能已插入桌内或手内。[复位采样器](../../../isaacsimenvs/tasks/simtoolreal/m6s/reset.py)启动时读取 125 个机器人碰撞体，以及程序化工具的长方体和胶囊体。复位时，先写关节状态，再读回刷新后的连杆位姿。把包围盒投影至任务坐标系，工具与桌面或机器人之间预留 $0.1\,\mathrm{mm}$ 的数值余量。对重叠样本重新采样 $X,Y$ 及朝向，保留桌高、工具高度、关节初值和工具编号。每行最多尝试 64 次。无解时明确报错。固定初始位姿和评估工具不走此分支。

[独立复算程序](16-reset-audit.py)用第 13 项的原始 URDF、Pinocchio 运动学、USD 凸包和 Coal 距离核对实际形状。[抽样及显存记录](16-clearance.json)中，工具池使用作者的种子 42，共 12 种分布，每种 100 件。用 NumPy 种子 26 生成候选关节和工具位姿，用 Torch 种子 16 重试。每件工具至少检验一次。

| 1,200 件工具的复位检查 | 直接采样 | 训练重采样 |
|---|---:|---:|
| 与桌面重叠 | 270 | 0 |
| 与机器人重叠 | 17 | 0 |
| 任一重叠，按工具去重 | 286 | 0 |
| 手柄最长的 120 件中有重叠 | 59 | 0 |
| 轮廓伸出桌面边缘 | 118 | 150 |
| 质心投影落在桌面之外 | 3 | 3 |

- 包围盒与整张水平面检查较保守，共替换了 328 个候选位姿。重采样后最小工具到桌面间隙为 $0.107\,\mathrm{mm}$，最小工具到机器人间隙为 $3.73\,\mathrm{mm}$。另从实际 Gym 的 3,072 组复位记录独立重算，均未发现重叠。最小间隙分别为 $0.181$ 和 $6.65\,\mathrm{mm}$。这些结果只覆盖本次样本。
- 重采样改变了方向分布。令 $u$ 为工具正 $X$ 轴在世界正 $Z$ 轴上的投影。均值从 $-0.014$ 变为 $0.147$。把 $[-1,1]$ 分为十个等宽区间，全部工具仍覆盖十个区间，但最长的 120 件只覆盖六个。工具编号和数量不变。保留未过滤的对照配置，以便复查偏差。
- 另在实际 PhysX 环境中固定复位后的关节目标，关闭外力与力矩扰动。对每种模式用种子 16 至 19，分别运行 $4\times48$ 次，每次 90 个策略步。直接采样时有 14 次掉落，22 次没有主动抓取却触发了抬升标志。重采样后有 1 次掉落，0 次触发抬升。仍有 32 件未提前终止的工具在 $1.5\,\mathrm s$ 时质心速度超过 $0.01\,\mathrm{m/s}$。初始无穿透不能保证工具随后停稳或不滚落。17 应同时查看掉落和抬升统计。
- 单独在 RTX 3090 运行 GPU 采样器。把 1,200 组输入轮转至 24,576 行，按每批最多 1,024 行处理。PyTorch 在输入已载入后增加的常驻分配为 $61{,}952$ 字节，附加峰值为 $30{,}941{,}696$ 字节，约 $29.51\,\mathrm{MiB}$。一次全批耗时约 $236\,\mathrm{ms}$，包括首次执行开销。显存读数不含输入、物理场景、网络、优化器或缓存保留量，不能用于推断整套训练能否运行。另将工具原点置于桌面内，64 次均无解时采样器报错。

## 合并后的复查

合入 15 后，重新运行[训练配置](../../../isaacsimenvs/tests/test_m6s_training_cfg.py)、[奖励配置](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/merged-reward-cfg.log)、[随机化](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/merged-randomization.log)和[固定轨迹切换](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/merged-reward.log)。动作、观测、复位和物理扰动报告及[复位记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/merged-randomization.npz)与合并前逐字节一致。复位记录的 SHA-256 是 `d75fc75f432f5b7fa27f3539fb0630e9b23f9f90189a45c44b11b251204456dc`。

[14 的观测测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/merged-observations.log)中，134 列 Actor 与独立重算的最大绝对差为 $7.60\times10^{-7}$。[原版预训练 KUKA](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/16/merged-kuka.log)的 8 个环境各运行 600 步，全部曾抬升，累计到达 38 个目标，每步平均奖励 9.047，与 13、15 一致。

## 复查命令

在任务仓库根目录运行。沿用主机已有 Kit 许可。下列命令只运行配置与仿真测试，未使用训练器。第 13 项产物目录包括 `asset/model.json` 和 `validated/axes/axes.npz`，也可用 [13 的命令](13-robot-validation.md#复查命令)重建。

```bash
base="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
asset="$base/13/asset/m6s.usdc"
urdf="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
out=$(mktemp -d "$base/16/recheck-XXXXXXXX")
evidence=.scratch/simtoolreal-reproduction/evidence
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' scripts/isaac3.sh isaacsimenvs/tests/test_gym_register.py
CUDA_VISIBLE_DEVICES='' scripts/isaac3.sh isaacsimenvs/tests/test_m6s_training_cfg.py \
    env.assets.m6s_usd="$asset" hydra.run.dir="$out/initial"
CUDA_VISIBLE_DEVICES='' scripts/isaac3.sh isaacsimenvs/tests/test_m6s_training_cfg.py \
    env.assets.m6s_usd="$asset" env.reset.tool_pose_attempts=0 hydra.run.dir="$out/unfiltered"
SIMTOOLREAL_TASK=Isaacsimenvs-SimToolReal-M6S-Direct-v0 CUDA_VISIBLE_DEVICES='' \
    scripts/isaac3.sh "$evidence/15-config.py" env.assets.m6s_usd="$asset" hydra.run.dir="$out/reward"
check_dr() {
    OMNI_KIT_ACCEPT_EULA=YES flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh "$@"
}
check_dr isaacsimenvs/tests/test_m6s_randomization.py --m6s_usd "$asset" --report "$out/measurements.json"
check_dr "$evidence/16-reset-audit.py" --usd "$asset" --urdf "$urdf" \
    --axes "$base/13/validated/axes/axes.npz" --gym "$out/measurements.npz" \
    --cuda --report "$out/clearance.json"
check_dr isaacsimenvs/tests/test_wuji_rewards.py --asset "$asset"
check_dr isaacsimenvs/tests/test_pretrained_rollout.py
check_dr isaacsimenvs/tests/test_wuji_observations.py --m6s_usd "$asset" --urdf "$urdf"
```
