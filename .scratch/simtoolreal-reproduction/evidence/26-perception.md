# 26　逐帧跟踪与策略端故障回放

2026-12-18 · [任务](../issues/26-perception.md) · [使用方法](../../../docs/reproduction_c_tracking.md) · [数值、散列与各次结果](26-results.json) · [检查程序](26-diagnostic.py) · [完整产物](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26)

## 验收范围

- 已在隔离的 Humble 四节点中验证遮挡、失跟、恢复和过期消息。未接入相机、设备 SDK、机械臂或灵巧手。策略使用 [22](22-ros2.md) 的未训练存档。关节反馈是合成输入。控制端只记录转换结果。
- [24](24-recordings.md) 尚未交付本项目实录。当前逐工具的 ZED 2i 实测为 **0/12**，实录组合为 **0/24**。以下诊断不能证明真机精度、实时性、策略能力或持物安全。未使用 B 数据补齐实录。
- 输入为 [25](25-processing.md) 的合成双面锤 `synthetic-01`，版本 `diag-v3`。完整网格、抓取框、采集记录、内外参和掩码通过发布包复查。相机编号 `NO-CAMERA`，源时钟 `synthetic`。每帧均从图像运行真实 FoundationPose。首帧预配准，逐帧重投影。未把离线估计作为参考真值。

## 计时与质量

RTX 3090 在共享锁内运行。每次测量使用同一套已核对散列的权重和完整手柄系网格。记录 $640\times480$ 图像的读取、深度换算、掩码读取、推理、重投影及换系时间。掩码由 #25 提前生成。相机曝光、数据传输、在线分割和现场标定耗时均未测。预配准在模型加载后计时，先对首帧配准一次，正式计时再从第 0 帧跟踪。没有把配准耗时计入稳定跟踪。

| 诊断输入 | 几何有效帧 | 首次配准（秒） | 输入频率（Hz） | 有效输出（Hz） | 从计划采样到位姿就绪的中位数 / P95 / 最大（毫秒） |
|---|---:|---:|---:|---:|---:|
| [原始间隔](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/first.jsonl) | 24/24 | 3.017 | 17.54 | 17.69 | 24.36 / 47.21 / 54.05 |
| [独立 30 Hz 合成时钟](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/pace-1.jsonl) | 144/144 | 2.995 | 30 | 30.15 | 23.41 / 24.62 / 47.81 |
| [30 Hz 加遮挡与缺深度](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/fault-2.jsonl) | 62/144 | 2.993 | 30 | 12.86 | 24.59 / 43.14 / 2717.58 |

- [连续处理](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/continuous.jsonl) 不等待采样间隔。24 帧耗时约 $0.583\,\mathrm{s}$，吞吐量为 $41.19$ 帧每秒。只用于测量离线处理能力。
- 令 $t_i$ 为各帧处理完成或标记跳过的单调时刻。有效输出频率为 $\sum_{i=1}^{N-1}\mathbb{1}[\text{位姿有效}]/(t_{N-1}-t_0)$。首帧耗时较长时，短段的该值可略高于输入频率。延迟统计只包含实际处理的帧，跳过帧会降低有效输出频率。几何有效不代表到达策略端时仍在有效期内。
- 为单独检查 $30\,\mathrm{Hz}$，在开头加 120 个首帧副本，再按原顺序处理 24 帧。另存原始帧号和采集纳秒。按[独立生成器](25-synthetic.py)的时间和位移核对。122 个静止样本的位置、角度抖动均方根为 $0.099\,\mathrm{mm}$ 和 $0.138^\circ$。22 个运动样本相对首帧的位移、角度误差均方根为 $1.191\,\mathrm{mm}$ 和 $1.046^\circ$。相同图像的重复处理没有相机噪声。运动为竖直平移，工具没有实际转动，无法据此评价转动跟踪。
- 原始间隔的 24 帧只有 2 帧完全静止。其余 22 帧的相对位移、角度误差均方根为 $1.124\,\mathrm{mm}$ 和 $0.888^\circ$。相对误差不能说明绝对配准偏差。重投影也不能排除对称工具绕柄翻转。

## 故障和恢复

1. 第 10 帧同时修改 RGB、深度及掩码，加入遮挡。整件网格轮廓交并比降到约 $0.173$。第 11 帧保留图像和掩码，将工具深度置零。两帧分别记录 `occluded` 和 `insufficient_depth`。两次均清除跟踪状态，并经 `PerceptionNode.publish_tracking` 发布空位姿。
2. 第 12 帧重新配准。结果几何有效，但延迟约 $2.72\,\mathrm{s}$，超过 #22 的 $100\,\mathrm{ms}$。感知、目标、策略和控制端均以原采集时戳拒绝该帧。没有重新盖戳。
3. [第一次按积压顺序补算](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/fault-1.jsonl)时，末帧仍滞后 $1423.20\,\mathrm{ms}$。[故障回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/ros-2/fault-1/report.json)从第 12 帧到第 143 帧共拒绝 132 个过期结果。改为优先处理最新可用帧后，清楚记录并跳过第 13–92 帧共 80 帧。末帧滞后降到 $24.25\,\mathrm{ms}$。
4. 第 93 帧开始重新收到新鲜工具位姿。受反馈与工具时差限制，第 96 帧才生成并接收新的关节目标。首个恢复动作的前一目标等于当前测得关节位置。6 次回放中，从策略端收到首个失跟状态到控制端恢复接收，间隔 $2.880$ 至 $2.882\,\mathrm{s}$。这段时间内没有使用失效或过期工具位姿生成新指令。

## 隔离的 ROS 2 回放

图像处理和消息传递在两个独立运行时内完成。按实测就绪时间向 [22 的四个节点](../../../deployment/ros2/replay.py)交付姿态，保留采集时戳相对起点的差值。帧龄从计划采样算到策略节点收到工具消息，包含复现的处理延迟和本次回放调度。两阶段回放不能测量相机到策略的现场端到端延迟。

策略配置另存副本，仅将基座位姿设为合成标定的 $T_{WR}$。输入使用对应抓取框和 3 个目标。控制端以 $60\,\mathrm{Hz}$ 重复发布各关节允许指令区间的中点，速度为零。反馈独立计时。工具运动由图像决定，指令不影响工具。每次均核对隔离网络、节点、订阅关系、工具时戳、Actor 规范化四元数与控制接收记录。使用组号 0，训练轮次和步数均为零。

下表汇总 5 次独立进程及合并后的 1 次复测，共 18 段。每行累计 6 次回放的有效工具消息计算帧龄。目标完成后策略停止接收。各次按时戳逐条核对动作及接受记录，共 $6\times(18+137+51)=1236$ 条。没有修改时戳、限位、速度、时差、超时或锁止条件。

| 输入 | 策略端帧龄中位数 / P95 / 最大（毫秒） | 每次收到的有效工具帧 | 每次动作 / 控制端接受 | 每次因时差拒绝 |
|---|---:|---:|---:|---:|
| 原始间隔 | 25.35 / 27.98 / 49.33 | 20 | 18 / 18 | 19 |
| 合成 30 Hz | 24.25 / 26.04 / 48.93 | 140 | 137 / 137 | 139 |
| 合成 30 Hz 加故障 | 25.75 / 44.59 / 53.74 | 57 | 51 / 51 | 56 |

**当前限制**　约 $24\,\mathrm{ms}$ 的视觉延迟叠加帧间隔。部分 $60\,\mathrm{Hz}$ 关节样本和最新工具的时差超过 $40\,\mathrm{ms}$。策略与控制端分别拒绝，清空输入并复位。正常合成回放中几乎每帧都会遇到一次时差拒绝。未验证持续 $60\,\mathrm{Hz}$ 推理或连续的 LSTM 状态。进入现场前仍需实测采集、分割、通信和设备响应，并验证多速率输入的时序。

### 保留的失败与处理

- [首次异步回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/ros-1/fault-2/report.json)中，迟到的视觉触发了使用上一条关节反馈的推理。控制端收到更新的反馈后拒绝首条指令，后续 55 条均保持锁止。另一次检查曾直接比较相反符号的等价四元数，现按 Actor 的规范符号核对。
- 改为只有新关节反馈才触发异步推理。控制端最初也按接收顺序判断。[不等间隔回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/ros-2/first/report.json)中，机器人先收反馈后收目标，策略端顺序相反，控制端拒绝了第 14 条指令并保持锁止。修正后控制端按三项当前输入和时间戳核对。Sim2Sim 仍允许同戳消息以任意顺序到达。
- [重复运行](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/ros-6/pace-1/report.json)时，有 3 条反馈积压。第 76 条目标与当前反馈时戳不符，后续 61 条保持锁止。Humble 每次改变等待参数都会重建就绪回调迭代器。改用同一 `TimeoutObject` 更新剩余等待时间。此后上述 18 段没有目标拒绝。短时结果不能保证持续实时执行。锁止后不会在同一回放中自动重启。

## 复查

在仓库根目录执行。先参考[逐帧跟踪](../../../docs/reproduction_c_tracking.md)生成新的视觉记录，或直接选择本次已保留的记录。不要覆盖原件。下列命令只回放本次合成输入。

```bash
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
D="$T/26"
export SIMTOOLREAL_VISION="$HOME/Desktop/simtoolreal/.cache/issue04"
export SIMTOOLREAL_TRACKER="$HOME/Desktop/simtoolreal/.cache/issue05"
export SIMTOOLREAL_C_DIAGNOSTIC="$T/25/final-diagnostic/C/raw/hammer/mallet_hammer/swing_down/synthetic-01"
export M6S_USD="$T/13/asset/m6s.usdc"
export M6S_URDF="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
NEW=$(mktemp -d "$D/recheck-XXXXXXXX")
RUN=(flock /tmp/simtoolreal-spec-gpu.lock scripts/stream_tracking.sh --recording "$SIMTOOLREAL_C_DIAGNOSTIC" --version diag-v3)
"${RUN[@]}" --output "$NEW/first.jsonl"
"${RUN[@]}" --output "$NEW/continuous.jsonl" --unpaced
"${RUN[@]}" --output "$NEW/pace-1.jsonl" --diagnostic-30hz
"${RUN[@]}" --output "$NEW/fault-2.jsonl" --diagnostic-30hz --occlude-frame 10 --lose-depth-frame 11
scripts/ros2_offline.sh .scratch/simtoolreal-reproduction/evidence/26-diagnostic.py \
  --output "$NEW/ros" --config "$T/22/native/config.yaml" \
  --checkpoint "$T/22/native/untrained.pth" --urdf "$M6S_URDF" \
  "$NEW"/{first,pace-1,fault-2,continuous}.jsonl
scripts/ros2_offline.sh deployment/tests/test_ros2_offline.py -v
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$SIMTOOLREAL_VISION/test-deps" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ./scripts/isaac3.sh -m pytest -q deployment/tests/test_{tool_tracking,tracking_review}.py \
  dextoolbench/tests/test_{track_poses,local_recordings,reprocess_local}.py
```

代码提交 `9f1bb16`。合并集成版本 `19ea1fe` 后，[视觉与录制回归](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/post-merge-tracking.log)通过 136 项和 16 个子测试，另有 2 项需要显式 GPU 输出路径。两项已分别在[原始时序](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/first.log)与[遮挡回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/fault-2.log)中运行通过。[隔离 ROS 测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/post-merge-ros.log) 23 项通过。[22 的两段正常及 15 组故障](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/post-merge-22/summary.json)通过。另用[本次记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/26/post-merge/summary.json)复核测量和消息路径。
