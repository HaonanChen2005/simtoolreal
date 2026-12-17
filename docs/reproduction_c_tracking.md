# C 阶段工具位姿跟踪与故障回放

[任务 26](../.scratch/simtoolreal-reproduction/issues/26-perception.md) · [准备录制与工具网格](reproduction_c_processing.md) · [隔离四节点](../.scratch/simtoolreal-reproduction/evidence/22-ros2.md) · [本次测量](../.scratch/simtoolreal-reproduction/evidence/26-perception.md)

## 输入

选择已通过 `reprocess_local verify` 的一条录制和一个版本。保留整份发布包。程序重新核对原件、标定、内参、时间、掩码、完整网格、抓取框和目标。跟踪器逐帧读取 RGB-D 和本帧的可见工具掩码。离线位姿只用于原发布包的一致性检查。目标节点另读该版本的目标位姿序列。

[ToolTracker.observe](../deployment/tool_tracking.py) 每次接收同一左目光学系下的一对采集时戳、RGB、光轴深度和掩码。时戳是整数纳秒。RGB 用 `uint8`，深度用浮点米，无效深度为零，掩码用布尔数组。回放入口在读图时把 16 位毫米换成米。每次更换工具、标定或时钟都要新建跟踪器。现场接入还需提供实时采集、同步和掩码。本程序不启动相机或驱动。

## 逐帧测量

在项目根目录运行。输出目录放在录制、派生版本和 `/tmp` 之外。跟踪器在独立的临时文件和网络命名空间中执行。使用与[离线处理](reproduction_c_processing.md)相同的 `SIMTOOLREAL_VISION` 和 `SIMTOOLREAL_TRACKER` 环境变量。

```bash
REC=/path/to/reproduction/C/raw/hammer/mallet_hammer/swing_down/take-01
V=c01
OUT=$(mktemp -d "$HOME/tracking-XXXXXXXX")
RUN=(flock /tmp/simtoolreal-spec-gpu.lock scripts/stream_tracking.sh --recording "$REC" --version "$V")
"${RUN[@]}" --output "$OUT/capture.jsonl"
"${RUN[@]}" --unpaced --output "$OUT/continuous.jsonl"
./scripts/isaac3.sh -m deployment.tracking_review --trace "$OUT/capture.jsonl"
./scripts/isaac3.sh -m deployment.tracking_review --trace "$OUT/continuous.jsonl"
```

预配准使用第 0 帧，单独记录耗时。正式回放再从第 0 帧开始，保留原始的整数时差。每行写入源帧号、RGB 与深度时戳、计划到达时间、实际处理起止时间、重投影检查、任务系位姿或失跟原因。输入速度超过处理速度时，记录未处理帧 `superseded`，只处理当前最新的一帧。不会用新时间戳重发旧结果。`--unpaced` 连续处理全部帧，只测吞吐量，不用于策略回放。

- FoundationPose 在完整手柄系网格上配准，比较前 12 个候选的掩码和深度。后续每帧精化 2 次。位置用米，四元数为 $[q_x,q_y,q_z,q_w]$。任务系位姿满足 $T_{WH}=T_{WR}T_{RC}T_{CH}$。
- 无掩码、时戳倒序、配对超差、图像不合格、位姿无效或重投影不合格时，输出空位姿，清除跟踪状态。下一个可用帧重新配准。默认要求掩码中至少 4 个且至少一半像素有深度，轮廓交并比至少 $0.5$，重叠区深度绝对误差中位数不超过 $30\,\mathrm{mm}$。这些是诊断筛查值，需逐工具校准。轮廓不符也可能是漂移。对称工具可能绕柄翻转而通过筛查。
- `--occlude-frame N` 在内存中用较近的矩形面遮住右侧约八成工具像素，同时修改 RGB、深度和掩码。`--lose-depth-frame M` 清除掩码内深度。帧号从零开始。选不同帧。若指定帧在积压时被跳过，报告会显示 `superseded`，不能计为该故障已测。
- 仅对 `diagnostic_only=true` 的合成录制，`--diagnostic-30hz` 在开头重复首帧 120 次，再顺序回放原图。使用独立的 $30\,\mathrm{Hz}$ 合成时钟。原始帧号和时戳另外保留。

## 静止和运动误差

为每个工具单独准备时间对齐的独立参考。用 `--reference /path/to/reference.json` 追加到测量命令。没有独立参考时，抖动和运动误差字段为 `null`。参考数据不能从同一跟踪器的输出反推。

| JSON 字段 | 内容 |
|---|---|
| `manifest_sha256`、`description` | 对应 `trajectories/manifest.json` 的散列、参考设备或生成方法 |
| `static_rgb_stamp_ns` | 一段工具保持同一姿态的 RGB 时戳。至少两个有效样本才能计算抖动 |
| `origin_rgb_stamp_ns` | 运动参考起点对应的 RGB 时戳 |
| `motion` | 每项含 `rgb_stamp_ns`、`delta_xyz_m` 和 `delta_xyzw`。以任务系表示相对起点的平移 $p_i-p_0$ 和旋转 $R_iR_0^{-1}$ |

静止位姿相对位置均值和平均旋转计算偏差。运动位姿按时戳比较实测相对运动和参考相对运动。角差取相对旋转的最小转角。只统计有效配对，保留请求数和有效数。若参考起点失跟，不报告运动误差。报告给出均方根、中位数、P95 和最大值。

## 向隔离的四个节点回放

准备一个静止关节样本 JSON，字段为 `name`、`position`、`velocity`。按名称提供 27 个关节的位置和速度，单位分别为弧度和弧度每秒。该诊断在独立 $60\,\mathrm{Hz}$ 时钟上重复关节样本。可加 `--paired`，仅作为与视觉同戳的对照。使用与标定 $T_{WR}$ 一致的策略基座位姿、对应配置和检查点。以下示例选取 SAPG 系数组号 0。

```bash
set -o noclobber
./scripts/isaac3.sh -m deployment.tracking_review --trace "$OUT/capture.jsonl" \
  --feedback /path/to/static-feedback.json > "$OUT/playback.json"
scripts/ros2_offline.sh -m deployment.ros2.replay --source "$OUT/playback.json" \
  --output "$OUT/receipts.json" --config /path/to/config.yaml \
  --checkpoint /path/to/policy.pth --urdf /path/to/tianji_dual_wuji.urdf --group-id 0
```

回放将视觉处理的实测完成时间映射到 ROS 时钟，消息仍使用采集时刻。检查 `faults`、`receipts`、`actions` 和 `accepted`。逐条核对[新版位置指令](../.scratch/simtoolreal-reproduction/evidence/92-ros.md)的 `tool_ns` 和 `stamp_ns`。前者为工具及当前目标的采样时戳，后者为关节反馈时戳。跟踪丢失、过期或时差超限时清空策略输入。只有新的有效工具、目标和反馈齐备才能恢复。恢复时仍按上次已接受指令检查变化量和速度。控制指令被拒或超时后，控制端保持锁止到本次回放结束。该程序只记录指令，不驱动机器人。相机曝光、取流、在线分割、驱动响应和持物安全仍须另测。
