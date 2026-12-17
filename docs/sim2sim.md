# 用 Isaac Sim 和 ROS 2 验证 M6S 与 Wuji 的部署闭环

[任务 23](../.scratch/simtoolreal-reproduction/issues/23-sim2sim.md) · [节点和消息](../.scratch/simtoolreal-reproduction/evidence/22-ros2.md) · [存档与冻结](checkpoint_evaluation.md) · [验收记录](../.scratch/simtoolreal-reproduction/evidence/23-sim2sim.md)

## 运行一次完整任务

从仓库根目录运行。使用本机已有授权的 Isaac Sim 6.2、Isaac3 自带的 Humble、[13 的机器人](../.scratch/simtoolreal-reproduction/evidence/13-robot-validation.md) 和 [B 评估版](../.scratch/simtoolreal-reproduction/evidence/20-input.md)。下例的 `POLICY` 是任务 20 冻结目录的绝对路径。先设置该变量。将 `TASK` 换成清单中的任务键，可逐项复查。

```bash
set -euo pipefail
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
URDF="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
TASK=hammer/claw_hammer/swing_down
WORK=$(mktemp -d "$T/23/check-XXXXXXXX")
RUN=(scripts/ros2_offline.sh --sim2sim --task "$TASK" --urdf "$URDF")
SOURCE=(--frozen-policy "$POLICY/policy.json")
"${RUN[@]}" "${SOURCE[@]}" --check-inputs > "$WORK/inputs.log" 2>&1
flock /tmp/simtoolreal-spec-gpu.lock "${RUN[@]}" "${SOURCE[@]}" \
    --output "$WORK/deployment" > "$WORK/console.log" 2>&1
scripts/ros2_offline.sh .scratch/simtoolreal-reproduction/evidence/23-audit.py \
    "$WORK/deployment" > "$WORK/audit.json"
```

- 启动器沿用调用方的 `OMNI_KIT_ACCEPT_EULA`。本机使用任务 13 已确认的许可，在运行前设置 `export OMNI_KIT_ACCEPT_EULA=YES`。不继承系统 Humble 和其他 ROS 工作区的路径。离线资产根目录默认为 `/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2`。也可用 `ISAACSIM_ASSET_ROOT` 指向本机完整的 6.2 资产目录。需要其中的 `Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1` 和两个材质文件。CPU 预检核对文件并记录散列，不启动 Kit。
- 正常部署用 `read_frozen_policy` 核对选模记录、训练身份、机器人、数据集、配置和权重。只能使用冻结副本。若只做训练阶段诊断，将上面的 `SOURCE` 改为下方数组，使用独立的新目录。`TRAIN` 指向原训练运行，`CHECKPOINT` 指向与训练日志散列一致的存档。保留原件。

```bash
SOURCE=(--diagnostic --config "$TRAIN/.hydra/config.yaml" --checkpoint "$CHECKPOINT"
    --m6s-usd "$T/13/asset/m6s.usdc"
    --dataset "$HOME/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json")
```

## 核对闭环

1. [启动器](../scripts/ros2_offline.sh)创建私有网络、IPC、挂载命名空间和 `/dev/shm`。只启用回环接口。每次启动选用独立 ROS 域，每次回合使用新前缀。启动和终止时检查图。仅保留 `simulation`、`goal`、`policy` 三个节点。`target` 的唯一订阅者为 `simulation`。两次进程快照检查已加载的已知设备模块和当前打开的设备文件。全程没有实机控制出口。
2. [场景适配器](../deployment/ros2/isaac.py)复用 M6S 环境。按 B 版起始位姿加 $0.03\,\mathrm m$ 高度，固定种子 42，执行一次零动作预热。策略侧清空 LSTM，用预热后的实测关节位置初始化前一目标。手柄系网格、抓取框和整条轨迹保持同版。抓取框使用三条完整边长。
3. [仿真节点](../deployment/ros2/nodes.py)发布同戳的关节位置、速度和工具位姿。位姿顺序是 $(x,y,z,q_x,q_y,q_z,q_w)$。世界位置减去环境原点后得到任务系位置。位置、角度和角速度分别用米、弧度、弧度每秒。`GoalNode` 按固定四点最大距离 $d\leq 0.015\,\mathrm m$ 逐帧推进。`PolicyNode` 生成 27 维绝对目标，使用 SAPG 条件值 0。新版 `target` 使用标准 `JointTrajectory` 单点消息。起点为工具和目标采样时刻。Sim2Sim 的关节反馈与两者同戳，故 `time_from_start` 为零。见[指令格式与复测](../.scratch/simtoolreal-reproduction/evidence/92-ros.md)。
4. [部署循环](../deployment/ros2/sim2sim.py)只消费一次有效目标。按名称重排，直接交给位置执行器。每个策略周期运行两个 $1/120\,\mathrm s$ 物理步。每个子步从 PhysX 的 `get_dof_position_targets()` 读回实际驱动目标。若相邻反馈的物理步数、指令或校验结果异常，则中止。每个目标允许 600 个策略周期。预热占首个周期。边界时刻到达仍可推进并重置计数。完成、超时、物体掉落或手离开过远时保留末帧，停止发出新目标。
5. 每次运行保留 `selection.json` 和七个回合文件。只有 `task.json` 使用完整目标序列执行常规闭环。另存 `switch.json`，将初始位姿及其正下方 $20\,\mathrm{mm}$ 设为受控目标。此时物体可在重力作用下进入目标范围。该记录只检查切换与停止。另五个文件记录失跟、过期、目标越界、反馈中断及指令中断。故障段暂停物理步进，保持 ROS 的单调时钟和超时检查。断流测试连续丢弃 7 包，每包间隔约 $20\,\mathrm{ms}$，随后恢复正常发布一次。
6. 在 `task.json` 中核对 `termination`、`summary` 和 `faults`。程序写出报告时，任务仍可能因保护中止。用 [CPU 复查脚本](../.scratch/simtoolreal-reproduction/evidence/23-audit.py)逐样本重算到达、推理、关节目标、时序、隔离和恢复。输出范围固定为 `sim2sim`，与图 7、正式仿真和实机试验分开。所有诊断和故障回合另标 `diagnostic_only=true`。

## 部署限幅和中止记录

策略在平滑后按指令位置范围、单步变化和源时差、发送时差限速。查看每条动作的 `requested`、`bounded`、`limits` 和 `sent_ns`。正常下一步 Actor 使用实际发送的限幅目标。接收端仍按自身接收时差、跟随误差和输入身份独立检查。故障注入在限幅之后。

`steps[].q` 保留原始位置。仿真节点按名称记录 `feedback_roundoff`，只处理模型端点及向外最多两个单精度间隔，绝对差不超过 $3\times10^{-7}\,\mathrm{rad}$。设备范围更窄时不处理。参见[限幅公式、第 200 轮的两次保护中止和复查方法](../.scratch/simtoolreal-reproduction/evidence/95-deployment.md)。

## 时间口径

仿真时间用实际物理步数除以 $120$。起点取预热结束。墙钟时间使用本机单调时钟。每次采样至少间隔一个 $1/60\,\mathrm s$ 周期，遇到迟延不补发旧指令。

- `receive_latency_ms` 从开始读物理状态计至仿真节点接收并通过指令检查。`latency_ms` 继续计至第一个物理子步结束、驱动目标读回主机。分别报告中位数、P95 和最大值。`over_one_period` 是后者超过一个策略周期的次数。
- `source_hz`、`accepted_hz`、`applied_hz` 分别统计采样、通过检查和实际执行频率。对于有 $N\geq2$ 个事件的流，频率为 $(N-1)/(t_N-t_1)$，时间以秒计。`effective_hz` 是实际执行的指令数除以从首次采样到停止的总墙钟秒数。
- 这些值包含本机 ROS 2 调度、CPU 推理和仿真开销。相机、设备驱动、现场延迟与持物安全需由任务 26–28 独立验证。
