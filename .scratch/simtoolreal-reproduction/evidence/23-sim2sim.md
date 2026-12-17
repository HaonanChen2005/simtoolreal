# 23　M6S 与 Wuji 的 Isaac Sim 和 ROS 2 部署闭环

2026-12-18　[任务](../issues/23-sim2sim.md) · [运行方法与时间口径](../../../docs/sim2sim.md) · [羊角锤复算](23-hammer.json) · [带柄板擦复算](23-eraser.json) · [本机完整记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23)

**这是训练第 10 轮的部署诊断。** [20](../issues/20-figure7.md) 尚未冻结策略。两个 B 任务均从重置运行到超时。预热后只有带柄板擦进入第一个目标范围。没有证据表明该存档学会了抓取或抬升。两次运行均使用 `scope=sim2sim` 和 `diagnostic_only=true`。任务 30 的存档评估及正式仿真汇总入口均拒绝两份记录。

## 输入和反馈

- 工作区无改动，使用提交 `015526768ba717ef477b43b67f42734f1b4b91bf`，已合并 `ba27a3e`。运行时为 Python 3.12.14、Isaac Sim 6.2.0.0、Isaac Lab 3 的 PhysX、PyTorch 2.11.0+cu130 及 Isaac3 自带的 ROS 2 Humble。单个 CUDA 环境运行物理仿真。策略在 CPU 上做单样本确定性推理。
- [训练第 10 轮存档](17-epoch10.json)来自 `m6s-20261218-02`。累计交互 $3\,932\,160$ 次。条件值为 0。存档 SHA-256 为 `6ec31d6297f39b944e0e7fda4367a38e42c9a2c3585040095eb434fddabf1dc1`。两次均核对了训练配置、轮次、原存档散列、两个优化器的更新记录、[13 的机器人](13-robot-validation.md)、FK 组合 URDF 及 [B 评估版 b20-v1](20-input.md)。每项保留输入和代码散列、起始位姿、抓取框及完整目标序列。种子均为 42。
- [部署入口](../../../deployment/ros2/sim2sim.py)复用 [22 的目标、策略和仿真节点](../../../deployment/ros2/nodes.py)。每个有效工具帧最多推进一个目标。策略使用 134 维观测和 27 维动作。首次推理以预热后的关节测量值作为前一步目标。[物理适配器](../../../deployment/ros2/isaac.py)把绝对目标按名称重排到仿真关节顺序。除一次归一化零动作预热外，直接写入位置执行器，每个目标保持两个 $1/120\,\mathrm s$ 物理步。
- [复查程序](23-audit.py)逐帧用四对固定关键点独立计算距离。核对到达、下一目标、输入时间戳、各次接受指令、实际物理步计数、执行时间和终止原因。两次受控切换另用初始位姿和正下方 $20\,\mathrm{mm}$ 两个目标。重力使物体靠近第二个目标。两次均在第 0 帧和第 1 帧先后到达，只执行一条指令。此项只验证目标切换和停止。

## 两条 B 轨迹

| 任务与逐帧记录 | 按序到达 | 策略指令 | 物理步 | 仿真时间（秒） | 墙钟时间（秒） | 终止 |
|---|---:|---:|---:|---:|---:|---|
| [羊角锤向下挥动](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/e10-hammer-01/task.json) | $0/37$ | 599 | 1198 | 9.9833 | 10.1713 | 目标 1 超时 |
| [带柄板擦 · 擦除笑脸](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/e10-eraser-01/task.json) | $1/30$ | 600 | 1200 | 10.0000 | 10.3175 | 目标 2 超时 |

以上时间和步数从零动作预热后开始统计。羊角锤到目标 1 的最小距离为 $85.957\,\mathrm{mm}$。板擦预热后到目标 1 的距离为 $11.586\,\mathrm{mm}$，满足 $d\leq15\,\mathrm{mm}$。第一条策略指令已经使用目标 2。后续到目标 2 的最小距离为 $61.182\,\mathrm{mm}$。两项均与 [20 的第 10 轮评估](21-e10.md)到达数、切换步和超时步数一致。ROS 的前一步目标初始化方式与训练评估不同，未要求两条动作序列逐值相同。

![两项任务开头 11 帧的目标切换与全部指令的端到端时延](23-timing.png)

[绘图程序](23-plot.py)从两份复查结果核对原始记录散列。以下频率为墙钟实测。每组时延依次给出中位数、P95 和最大值，单位为毫秒。开始采样至接收包括读状态、DDS 回调、推理及目标检查。到驱动读回还包括写入、首个物理子步和同步读回。有效频率为实际指令数除以整个回合墙钟秒数。

| 任务 | 采样 / 接收 / 驱动（Hz） | 有效频率（Hz） | 采样至接收 | 采样至驱动读回 | 超过 $1/60\,\mathrm s$ |
|---|---:|---:|---:|---:|---:|
| 羊角锤 | 58.96 / 58.96 / 58.96 | 58.89 | 8.39 / 9.40 / 17.42 | 12.25 / 13.74 / 21.96 | 3 |
| 带柄板擦 | 58.21 / 58.22 / 58.22 | 58.15 | 8.69 / 10.47 / 13.68 | 12.90 / 14.97 / 18.37 | 4 |

物理时钟对应 $120\,\mathrm{Hz}$，策略时钟对应 $60\,\mathrm{Hz}$。墙钟未持续达到 $60\,\mathrm{Hz}$。两次最长采样间隔分别为 $26.94$ 和 $22.24\,\mathrm{ms}$。两条常规轨迹都没有保护拒收。驱动读回确认了目标值，关节达到该角度仍需要物理响应时间。

## 关节与坐标复核

1. 两条任务共 $1199$ 条指令、$2398$ 个物理子步。策略按手指分组，PhysX 将多根手指的同层关节排在一起。逐名比较 ROS 绝对目标、仿真输入和每个子步的 PhysX 驱动读回，最大绝对差为 $0\,\mathrm{rad}$。27 个关节均有实际位移。按每轴最大值减最小值计算，最小变化范围分别为 $0.00752$ 和 $0.00591\,\mathrm{rad}$。
2. 用 PhysX 实测法兰和模型固定变换复核部署 FK。对照掌心位置与腕部朝向，最大误差分别为 $0.962\,\mu\mathrm m$ 和 $1.80\times10^{-6}\,\mathrm{rad}$。复查关节归一化、速度、前一步目标、工具四元数和抓取框。对照目标节点的顺序和到达记录。
3. 分别清空 LSTM 并在 CPU 上从逐帧观测重新推理。最大归一化动作差为 $1.05\times10^{-7}$ 以内。按臂增量、手绝对目标、平滑和限位独立复算。与 ROS 指令的最大差为 $1.61\times10^{-7}\,\mathrm{rad}$ 以内。没有重复缩放和平滑。

## 隔离和 10 段故障记录

两个运行分别使用 DDS 域 75 和 12。网络、IPC、挂载命名空间及共享内存都与父进程隔离。只有回环接口，IPv4 主路由表为空。共 14 个回合，每个回合在采样前和结束时核对真实节点、主题和订阅关系。四个业务主题均在该回合的私有前缀中。唯一的 `target` 发布者为 `policy`，唯一的订阅者为 `simulation`。另一个节点只负责 `goal`。没有实机订阅者。每个回合的两次进程检查均未发现已知设备 SDK 模块或打开的串口、摄像头、HID 及 USB 设备文件。本次未启动实机、相机或驱动。

每段故障先执行一条健康指令。故障段暂停物理步进，保持单调计时和节点回调。两套工具在故障期均无新指令进入执行器。两项断流分别丢弃 7 包，最后恢复一次正常发布。超时时间从上一个正常状态开始采样计至仿真节点记录拒收。

| 输入异常 | 两个任务的实测响应 |
|---|---|
| 失跟或过期 $200\,\mathrm{ms}$ | 目标、策略和仿真节点拒收。下一组新鲜样本恢复，首步前一目标等于测量位置 |
| 所有关节目标置为 $9\,\mathrm{rad}$ | 按位置限值拒绝。恢复正常发包后仍锁定 |
| [羊角锤反馈中断](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/e10-hammer-01/feedback_drop.json)及[板擦反馈中断](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/e10-eraser-01/feedback_drop.json) | 约 $101.69$ 和 $100.07\,\mathrm{ms}$ 检出。反馈和指令都超时，恢复发包后仍锁定 |
| [羊角锤指令中断](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/e10-hammer-01/target_drop.json)及[板擦指令中断](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/e10-eraser-01/target_drop.json) | 反馈持续发布。约 $100.78$ 和 $100.75\,\mathrm{ms}$ 检出指令超时，随后拒绝恢复包 |

故障测试只证明本次软件闭环的响应。暂停仿真不能反映真机持物、惯性或停止距离。策略与超时检查共用执行器。硬件保护、独立急停、相机延迟和现场操作仍需单独验证。

## 过程与复跑

- [第一次诊断](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/diag-01.log)在加载 Kit 前退出。隔离环境没有保留调用方原有许可标志。改为显式传递该值。[第二次](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/diag-02.log)在离线环境等待远端缓存检查，尚未发送反馈。停止该进程，改用本机 6.2 地面资产和材质。最终[羊角锤](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/e10-hammer-01.log)和[板擦](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/e10-eraser-01.log)均正常退出。日志保留无显示器、已有 gRPC 注册、Kit 接口版本和设备枚举警告。
- 合并后[原节点](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/offline-postmerge1.log)通过 23 项，[三节点](../../../deployment/tests/test_sim2sim.py)通过 [7 项](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/three-node-postmerge1.log)，包括关节名异常后的下一回合、物理时钟停滞及驱动读回错序。[冻结副本读取](../../../deployment/tests/test_sim2sim_frozen.py)用 20 的隔离临时 CPU 夹具验证了选中的副本及改动后拒绝，[1 项通过](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/frozen-test-postmerge1.log)。未用测试夹具生成部署结论。[录制状态 CPU 回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/recorded-cpu-only.log)也未计入物理闭环结果。
- 按[运行说明](../../../docs/sim2sim.md)用新的输出目录重新诊断。训练目录为 `$T/17/m6s-20261218-02`。存档为 `$T/17/m6s-20261218-02-monitor/first-readable-10-6ec31d6297.pth`。两项任务键为 `hammer/claw_hammer/swing_down`、`eraser/handle_eraser/wipe_smile`。正式冻结后须换用 `--frozen-policy` 并重新运行。

只在 CPU 上核对两组原始记录和图，保留原文件。

```bash
set -euo pipefail
E=.scratch/simtoolreal-reproduction/evidence
O="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/23"
for tool in hammer eraser; do
    scripts/ros2_offline.sh "$E/23-audit.py" "$O/e10-$tool-01" | cmp - "$E/23-$tool.json"
done
work=$(mktemp -d "$O/replot-XXXXXXXX")
scripts/ros2_offline.sh "$E/23-plot.py" "$work/timing.png"
cmp "$E/23-timing.png" "$work/timing.png"
```

复查 [31 项 CPU 测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/23/check-31-final.log)时，在隔离进程中显式加载本机已有的测试依赖。冻结测试只在临时目录中运行。

```bash
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
export M6S_USD="$T/13/asset/m6s.usdc"
export M6S_URDF="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
C="$T/17/m6s-20261218-02/.hydra/config.yaml"
D="$HOME/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json"
scripts/ros2_offline.sh deployment/tests/test_ros2_offline.py -v
scripts/ros2_offline.sh deployment/tests/test_sim2sim.py -v
scripts/ros2_offline.sh -c '
import os,sys
os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",M6S_TRAIN_CONFIG=sys.argv[1], M6S_DATASET=sys.argv[2])
sys.path.insert(0,sys.argv[3])
import pytest
sys.exit(pytest.main(["-q", "-rs", "-o", "tmp_path_retention_policy=none", *sys.argv[4:]]))
' "$C" "$D" "$HOME/Desktop/simtoolreal/.cache/issue04/test-deps" deployment/tests/test_sim2sim_frozen.py
```
