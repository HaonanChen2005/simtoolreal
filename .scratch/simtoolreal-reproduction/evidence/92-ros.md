# 22、23、26 双时间戳指令与失跟恢复

2026-12-18　[规格评审](92-spec.md) · [逐段核对](92-ros.json) · [控制端](../../../deployment/ros2/nodes.py)

## 消息版本

旧版 `target` 使用只有一个时戳的 `sensor_msgs/msg/JointState`。[首次记录](22-ros2.md)保留原格式。提交 `96b04b5` 起，策略和控制端共同使用 Humble 标准 `trajectory_msgs/msg/JointTrajectory`。只有一个位置点。关节反馈仍为 `JointState`。节点和业务主题数不变。旧目标消息与新版接收端类型不兼容。

- 工具及当前目标共用采样时刻 $t_v$。取该时刻作为轨迹起点 `header.stamp`。坐标系仍为 `task`。
- 唯一点的 `time_from_start` 是关节反馈时间与轨迹起点之差 $\Delta t=t_q-t_v$。控制端重建 $t_q=t_v+\Delta t$，分别匹配当前工具、目标和反馈的采样时刻。允许 $0\leq\Delta t\leq40\,\mathrm{ms}$。Sim2Sim 按同戳匹配。已测两个边界均通过，低 1 ns、高 1 ns 和 1 s 均拒绝。
- 只接收策略顺序下 27 个绝对关节位置。速度、加速度与力矩数组必须为空。报告中的 `tool_ns` 和 `stamp_ns` 分别记录 $t_v$ 和 $t_q$。原有鲜度、超时与锁止检查保留。
- 提交 `46fefa4` 起，失跟清空输入、LSTM 和待下发指令，独立保留上次通过检查的指令、反馈时戳及单调接收时刻。恢复时还需满足相对新测量位置的一步限制。失跟不允许跳过相邻指令变化量与速度检查。

## 隔离复测

四节点回放只在私有回环网络内运行，未调用设备。逐包核对了接收者、工具和反馈两项采样时戳、单调性和最大允许时差。

| 输入 | 结果 |
| --- | --- |
| [22 回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/ros22-v2/summary.json) | 板擦、螺丝刀各 12 条正常指令，另 15 组故障，全部符合原有预期。合计接收 44 条，最大采样时差 33 ms |
| [26 异步回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/ros26-v2/summary.json) | 原时间、30 Hz 诊断及故障段分别接收 18、137、51 条。206 条全部与策略两项时戳一致，最大时差 38.666667 ms。另有一段不定速记录只做视觉复算 |
| 跟踪异常 | 失跟帧 10、11 和过期帧 12 未参与推理。直至帧 96 恢复，约 2793.6 ms 没有新指令。恢复首条通过 |
| [节点测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/ros-tests.log) | 34 项通过。含同一关节反馈下目标先于旧指令到达、失跟前后源时戳仅差 5 ms 的跨步检查及 Sim2Sim 录制场景 |
| [策略冻结接口](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/ros-frozen.log) | 1 项隔离 CPU 控制通过。使用临时未训练权重和受控优化器状态，不用于评价部署表现 |

以上试验使用已存数据。未连接硬件，也没有测量相机吞吐量、底层保护和实际停止行为。选定策略的 Kit 闭环另由 23 验证。

```bash
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
E=.scratch/simtoolreal-reproduction/evidence
export M6S_USD="$T/13/asset/m6s.usdc"
export M6S_URDF="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
python3 "$E/92-ros.py" "$T/92" | cmp - "$E/92-ros.json"
scripts/ros2_offline.sh -m unittest -v deployment.tests.test_ros2_offline deployment.tests.test_sim2sim
D=$(mktemp -d)
scripts/ros2_offline.sh "$E/22-replay.py" --usd "$M6S_USD" --urdf "$M6S_URDF" \
    --data "$T/13/validated" --output "$D/ros22-v2"
scripts/ros2_offline.sh "$E/26-diagnostic.py" --output "$D/ros26-v2" --config "$T/22/native/config.yaml" \
    --checkpoint "$T/22/native/untrained.pth" --urdf "$M6S_URDF" "$T"/26/{first,pace-1,fault-2,continuous}.jsonl
python3 "$E/92-ros.py" "$D"
```
