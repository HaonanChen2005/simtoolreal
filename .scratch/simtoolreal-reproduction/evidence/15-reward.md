# M6S 与 Wuji 的奖励和到达容差

2026-12-18 在本机用 Isaac Lab 3.0、Isaac Sim 6.2、PhysX 和 [13 的最终机器人及桌面起始姿态](13-robot-validation.md)复查[任务 15](../issues/15-reward.md)。保留原奖励项、权重、训练命中规则和容差课程。修正新平台在命中时漏算进步奖励、沿用旧目标误差、重复奖励指尖接近及评估覆盖训练容差的问题。以下为受控仿真，不含训练、任务进度评估或设备控制。

[实测摘要与散列](15-tests.txt) · [原始日志、配置和回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/15) · [Gym 验证](../../../isaacsimenvs/tests/test_wuji_rewards.py) · [离线复算](15-replay.py) · [配置核对](15-config.py)

## 抓取及工具运动

[板擦回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/15/eraser-01/replay.npz)和[螺丝刀回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/15/screwdriver-01/replay.npz)分别使用 13 的归一化动作。由物理仿真器计算工具运动和关节反馈。每件工具重放 1,151 步，计 $19.18\,\mathrm s$。复用 13 的 $30\,\mathrm s$ 诊断上限，关闭复位扰动、动作延迟、随机外力和力矩。保留重力、碰撞和摩擦。两次重放的关节目标、关节位置和速度、工具位姿、接触法向力及摩擦力均与 13 的记录逐值相同。悬停期间最小抬升分别为 $209.40$ 和 $209.39\,\mathrm{mm}$。

下表列出 Gym 返回的原始奖励。每格为整个片段的累加值。两件工具采用同一个远处目标，均未到达。到达和切换单独用已知位姿验证。

| 奖励项 | 板擦 | 螺丝刀 |
|---|---:|---:|
| 指尖接近 | 43.4568 | 43.6519 |
| 连续抬升 | 859.5387 | 814.8301 |
| 首次抬升 | 300 | 300 |
| 关键点跟踪 | 8.7671 | 11.8267 |
| 到达 | 0 | 0 |
| 机械臂关节速度 | −6.1656 | −6.1686 |
| 手指关节速度 | −1.0615 | −1.1431 |
| 总奖励 | 1204.5356 | 1162.9970 |

![两个工具的抬升与奖励分量，以及螺丝刀松手时接触力归零后的跟踪奖励](15-rewards.png)

左侧显示全部采样，右侧放大螺丝刀松手片段。[绘图程序](15-plot.py)直接读取两次回放记录。

- 从源 URDF、关节反馈及基座位姿独立计算五个 `*_tip` 原点，并与[指腹观测点](14-observations.md)对照。使用指尖点时，两段接近奖励的最大逐步误差分别为 $1.47\times10^{-4}$ 和 $1.46\times10^{-4}$。改用指腹计算，误差增至 $0.03380$ 和 $0.03825$。其余分量最大误差均小于 $3\times10^{-5}$。独立复算同时核对 Critic 第 146 至 152 列，列号从 0 起。
- 接近阶段分别贡献 $40.46$ 和 $40.49$ 的指尖奖励。屈指阶段手指速度惩罚增大，移动机械臂时手臂速度惩罚增大。两件工具复位高度均为 $0.560\,\mathrm m$。采样序号从 0 开始。板擦在序号 761、螺丝刀在序号 767 首次高于 $0.660\,\mathrm m$，分别得到一次 $300$ 分。之后不再给接近和抬升奖励。
- 现有实现有两项需要在 [17](../issues/17-train.md) 中留意。即使工具在桌面上静止，连续抬升奖励仍约为每步 $0.880$ 和 $0.798$。螺丝刀松手阶段另得 $3.488$ 分跟踪奖励。其中 $1.207$ 分出现在序号 1063 至 1066，所有机器人连杆对工具的接触法向力读数均为零。每秒采样 60 次，未推断两次采样之间的接触。工具曾经抬升，释放后关键点误差仍可能刷新最小值。本次保留原规则。

## 系数和实现差异

依据[论文附录 A 式 (3) 至 (9) 和表 I](/home/daisy/Desktop/simtoolreal/SimToolReal.pdf#page=14)、[Isaac Gym 原实现](../../../isaacgymenvs/tasks/simtoolreal/env.py)、[Isaac Lab 奖励](../../../isaacsimenvs/tasks/simtoolreal/utils/reward_utils.py)及 [Hydra 实际配置](15-tests.txt)。所有距离用米，关节速度用弧度每秒。以下为 Lab 的默认规则。设 $L_t$ 表示本回合截至当前步是否抬升过，$z_0$ 为当次复位工具原点的实际高度。

| 项目 | 实际计分 | 与论文或原平台的差异 |
|---|---|---|
| 关节速度 | $-0.03\lVert\dot q_{\rm arm}\rVert_1-0.003\lVert\dot q_{\rm hand}\rVert_1$ | 使用关节速度反馈。沿用日志名 `kuka_actions_penalty`。新平台为 7 轴手臂、20 轴手指，原平台手指为 22 轴 |
| 指尖接近 | $50(1-L_t)\sum_{i=1}^{5}\max(0,m_{i,t-1}-d_{i,t})$。$d_{i,t}$ 为指尖至工具原点距离，$m_i$ 为本回合该指的最小距离 | 论文先对五指取平均，再比较历史最佳均值。Lab 和 Gym 对各指分别比较、求和，且只奖抬起前的改善。Wuji 用厂家指尖，Lab 的 Sharpa 用末节刚体原点，Gym 用偏移点 |
| 抬升 | $h_t=0.05+z_t-z_0$。当 $h_t>0.15$ 时置 $L_t=1$ 并保持至回合结束。连续项为 $20(1-L_t)\operatorname{clip}(h_t,0,0.5)$，另加 $300(L_t-L_{t-1})$ | 论文取正高度差，名义初高 $0.63$，在 $z_t\ge0.73$ 时抬起。Lab 参考实际复位高度，保留 $0.05$ 偏移。Gym 的参考高度只计桌高扰动 |
| 关键点跟踪 | $200L_t\max(0,D^*_{t-1}-D_t)$。$D^*$ 是当前目标的最小关键点误差，换目标后重新记录 | 论文式 (8) 给出最佳距离的改善，系数 $200$ 见表 I。代码在抬升前也更新最小误差，抬升后才给这一项 |
| 到达 | 每个目标奖金 $1000$。Lab 训练默认分 10 次，每次 $100$ | 论文把整个目标项放在抬升条件下，单次 $D_t<\epsilon$ 推进。Lab 和 Gym 在未抬升时也允许命中、记分及切换目标 |

每项距离第一次采样时都只记录初值。代码还将单个指尖和关键点的单步改善量分别限制在 $10$ 和 $100\,\mathrm m$ 以内。本次未触及上限。

录制的 `episode_cumulative` 是 Gym 每一步的奖励分量。[训练器](../../../rl_games/rl_games/common/a2c_common.py)另按 [SAPG 配置](../../../isaacsimenvs/cfg/train/SimToolRealSAPG.yaml)中的 `reward_shaper.scale_value` 将学习用奖励乘 $0.01$。原始回合奖励单独累计。本次没有运行训练器。

## 目标切换和姿态误差

[Isaac Lab 3 的步进代码](/home/daisy/IsaacLab-3.0/source/isaaclab/isaaclab/envs/direct_rl_env.py#L423)先判断回合结束，再算奖励，最后自动复位。原版本在判断成功时就切换目标并清除距离。命中步的进步奖励变为 0，旧目标距离又写回了新目标的最小值。

新平台在判断成功时计数并重新开始超时计时。按旧目标结算奖励后，仍在进行的环境才取得下一目标。将关键点最小距离设为 $-1$，用下一次实测值开始比较。新目标的首次测量不产生进步奖励。五个指尖的最小距离保留到整个回合结束。终止步保留最终到达数，完整复位后两组距离均恢复为 $-1$。原版 KUKA 和 Sharpa 保留既有计分顺序作回归对照。

固定序列还暴露了一个独立问题。[复位代码](../../../isaacsimenvs/tasks/simtoolreal/utils/reset_utils.py)原先把绝对随机采样与回合开始视为同一种情况。当配置为 `goal_sampling_type=absolute` 时，每次命中都会重新选择序列并回到首个目标。现在明确区分回合开始与回合内推进。只有实际进入新回合时才重新选择固定序列。随机目标仍按原来的绝对或相对模式采样。

- 两个并行环境从距目标 $0.20\,\mathrm m$ 开始。下一步距离分别为 $0.01$ 和 $0.08\,\mathrm m$。命中者的跟踪奖励由修复前的 0 恢复至 $38$，另得 $1000$。另一环境保持 $24$，不换目标。新目标下前三次跟踪奖励依次为 $0$、$28$、$46$。最后一步计入终止奖励。另一次未抬升试验在命中后退远再回到既有指尖距离，两个环境的重复接近奖励均为 0。
- 位姿 $(p,R)$ 的第 $i$ 个关键点为 $p+R(1.5\,b\odot c_i/2)$。$D_t$ 是四对对应点欧氏距离的最大值。固定全长 $b=(0.141,0.03025,0.0271)$，符号向量依次为 $(1,1,1),(1,1,-1),(-1,-1,1),(-1,-1,-1)$。论文采用 $(0.14,0.03,0.03)$，没有代码中的 $1.5$ 缩放。Actor 的工具抓取框与固定奖励尺寸分开。
- 工具原点与目标重合，分别绕 $X$ 和 $Y$ 轴转 $90^\circ$ 时，$D_t$ 分别为 $43.077$ 和 $152.290\,\mathrm{mm}$。角度降到 $20^\circ$ 后，误差分别为 $10.579$ 和 $37.399\,\mathrm{mm}$，跟踪奖励为 $6.500$ 和 $22.978$。只有绕长轴的环境达到仿真评估阈值。
- 在训练配置中，前 9 步命中，第 10 步偏离，随后再次命中 10 步。默认允许间断，故在第 11 步推进。[当前 Gym 启动器](../../../isaacgymenvs/launch_training.py)启用连续命中。切换至此模式后，第 10 步清空计数，到第 20 步才推进并一次给 $1000$。两个模式都未给始终偏离的并行环境记成功。

## 容差课程与评估

记 $\tau$ 为配置容差。训练时每次 `env.step` 只推进一次课程计时。上次收紧后至少经过 3,000 步，且所有环境各自上个已结束回合的到达数均值至少为 3 时才收紧。没有已完成回合的环境初值为 0。未达标的检查不会重新计时。连续达标时，第 $n$ 次收紧对应

$$
\tau_n=\max(0.01,0.075\times0.9^n)\,\mathrm m,
\qquad D_t\le1.5\tau_n.
$$

控制试验用两个无重力环境，让工具保持在固定目标，以实际命中和回合复位推动课程。没有修改内部计数器。测试只检验规则，不能据此推断策略表现。

- [完整课程](15-tests.txt)保留全部训练容差和成功参数。两个环境各跑 63,000 步。每个目标累计命中 10 步，每回合达到 50 个目标。第 2,999 步为 $0.075\,\mathrm m$，第 3,000 步为 $0.0675\,\mathrm m$。第 59,999 步仍为 $0.01013139\,\mathrm m$。第 60,000 步第 20 次收紧，达到 $0.01\,\mathrm m$。第 63,000 步仍为 $0.01\,\mathrm m$。配置容差从 $7.5$ 收紧到 $1\,\mathrm{cm}$，对应实际最大关键点误差从 $11.25$ 收紧到 $1.5\,\mathrm{cm}$。按计划的 24,576 个并行环境换算，连续达标时最早需 $60{,}000\times24{,}576=1{,}474{,}560{,}000$ 次环境交互。
- 另一次试验首个间隔仍为 3,000 步，后续间隔缩为 60 步。第 3,060 步两环境上次到达数为 $(2,2)$，未收紧。第 3,101 步为 $(4,2)$，立即收紧到 $0.06075\,\mathrm m$。临时使用固定评估容差 61 步后，训练保持 $0.06075\,\mathrm m$，再过 60 个训练步才收紧。评估期间不更新训练容差或课程计时。正式训练和评估仍分开创建环境。
- [正式仿真评估](../../../dextoolbench/eval_isaacsim.py)固定 $\tau=0.01\,\mathrm m$，以 $D_t\le0.015\,\mathrm m$ 单次推进。取单精度 $0.015$ 及其相邻的下、上两个值，按从小到大次序得到“到达、到达、未到达”。将无进展时限缩短为 2 步，最后一步恰好达到阈值的环境继续，超出阈值的并行环境超时。[真机规则](../../../docs/adr/0010-evaluation-scope.md)另用 $D_t<0.03\,\mathrm m$。47 项共享任务进度测试已在本机通过。未接入实机。
- 新平台 6 个环境逐列复核观测，Actor 最大绝对误差为 $7.60\times10^{-7}$，Critic 的历史距离最大误差为 $6.15\times10^{-7}\,\mathrm m$。原版 KUKA 和 Sharpa 的任务注册通过。预训练策略在 8 个环境中各执行 600 步。全部曾抬升，累计达到 38 个目标，平均每步奖励为 $9.047$。与 [13 的基线](13-tests.txt)一致。

[测试和证据脚本](15-tests.txt)通过 Ruff 和 ty。对照合入 22 后的基线 `33e1463`，本次修改的 5 个环境模块没有新增静态诊断。仍有 7 项既有类型诊断，涉及 Isaac Lab 的动态属性、复位和观测接口、四元数转换的联合返回类型。另有 2 项既有导入和导出排序提示。

## 复查命令

在任务工作区根目录执行。沿用主机已有的 Kit 许可记录。每次新建输出目录。用 [13 的复查命令](13-robot-validation.md#复查命令)也可生成独立的动作输入。

```bash
base="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
asset="$base/13/asset/m6s.usdc"
urdf="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
out=$(mktemp -d "$base/15/recheck-XXXXXXXX")
evidence=.scratch/simtoolreal-reproduction/evidence
export OMP_NUM_THREADS=1
check_rewards() {
    OMNI_KIT_ACCEPT_EULA=YES flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh "$@"
}
CUDA_VISIBLE_DEVICES='' scripts/isaac3.sh "$evidence/15-config.py" \
    env.assets.robot_profile=m6s-wuji env.assets.m6s_usd="$asset" hydra.run.dir="$out/hydra"
check_rewards isaacsimenvs/tests/test_wuji_rewards.py --asset "$asset"
check_rewards isaacsimenvs/tests/test_wuji_rewards.py --asset "$asset" --course short
check_rewards isaacsimenvs/tests/test_wuji_rewards.py --asset "$asset" --course full
for tool in eraser screwdriver; do
    source_dir="$base/13/validated/$tool"
    check_rewards isaacsimenvs/tests/test_m6s_grasp.py --asset "$asset" --tool "$tool" \
        --output "$out/$tool" --replay "$source_dir/replay.npz" || break
    scripts/isaac3.sh "$evidence/15-replay.py" --asset "$asset" --urdf "$urdf" \
        --reference "$source_dir" --trial "$out/$tool" || break
done
MPLBACKEND=Agg scripts/isaac3.sh "$evidence/15-plot.py" \
    --eraser "$out/eraser" --screwdriver "$out/screwdriver" --output "$out/15-rewards.png"
CUDA_VISIBLE_DEVICES='' scripts/isaac3.sh isaacsimenvs/tests/test_gym_register.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q simtoolreal_shared/tests/test_task_progress.py
check_rewards isaacsimenvs/tests/test_wuji_observations.py --m6s_usd "$asset" --urdf "$urdf"
check_rewards isaacsimenvs/tests/test_pretrained_rollout.py
```
