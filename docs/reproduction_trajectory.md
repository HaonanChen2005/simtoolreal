# Issue 06　羊角锤外参核实与目标位姿序列

[任务](../.scratch/simtoolreal-reproduction/issues/06-baseline.md) · [轨迹 JSON](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/trajectories/world-01.json) · [回放 MP4](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/trajectories/world-01-review/replay.mp4) · [数值复查](../.scratch/simtoolreal-reproduction/evidence/06-audit.txt)

## 外参与起始位姿

使用 [Issue 05](reproduction_poses.md) 的 495 条独立相机位姿。外参采用官方离线代码中的 $T_{RC}$，将光学相机系 $C$ 转到 KUKA 基座系 $R$。导出的机器人位置另加历史修正 $\delta_R=(0.005,0,0.010)\,\mathrm m$。世界系 $W$ 相对机器人系的转换沿用评估场景，平移 $(0,0.8,0)\,\mathrm m$，旋转为单位矩阵。完整矩阵、方向、来源和样本散列见[外参记录](../dextoolbench/calibration/claw_hammer_swing_down.json)与[原始数据核实](reproduction_sources.md#4-外参线索)。[作者的旧版位置修正](https://github.com/kushal2000/FoundationPose/blob/a775233edd6a213c7a6e67422d4a419da4915fec/process_all_human_videos.py#L314-L322)

以齐次矩阵表示，$T_{RH}=T_{RC}T_{CH}$，保存机器人位姿时再将 $\delta_R$ 加到平移列。$T_{WH}=T_{WR}T_{RH}$ 使用修正后的 $T_{RH}$。各位置单位为米，四元数按 $[q_x,q_y,q_z,q_w]$ 排列。[Issue 04](reproduction_mesh.md) 已将 v1 网格转到对齐的手柄系 $H$，本次仅改变参考坐标系。第 0 帧的 $+x$ 指向锤头，$+y$ 指向羊角。再次绕柄翻转 $180^\circ$ 会使起始角误差从 $4.26^\circ$ 增至 $176.24^\circ$。

| 第 0 帧 | 位置（m） | 四元数（xyzw） |
| --- | --- | --- |
| 机器人系 | $(0.09001,-0.72012,0.54071)$ | $(0.08304,-0.99593,0.00814,0.03411)$ |
| 仿真世界系 | $(0.09001,0.07988,0.54071)$ | $(0.08304,-0.99593,0.00814,0.03411)$ |

| 外参条件 | 首帧位置差 | 495 帧位置差中位数 | 末帧位置差 |
| --- | ---: | ---: | ---: |
| 离线矩阵与历史修正 | 3.78 mm | 11.95 mm | 24.38 mm |
| 离线矩阵 | 14.80 mm | 16.58 mm | 30.55 mm |
| FoundationPose 示例矩阵 | 41.51 mm | 49.10 mm | 58.98 mm |

这些差值来自重算结果与官方机器人位姿的逐帧对照。官方位姿只在审计步骤读取。以上选择支持原场景的离线复现。**独立相机到机器人标定仍阻塞**，官方包缺少采集时的标定原件、标定靶或一组相机与基座之间的已知对应点。首帧深度平面只检查外参下竖直轴的方向和平台高度。第 05 项记录的遮挡和跟踪误差也计入上述差值。[Issue 05 的重投影](reproduction_poses.md)

## 离桌截取和采样

首帧显示工具放在黑色平台上。取青色框内的 10,400 个有效深度点，转到 $W$ 后的平台高度中位数为 $0.52583\,\mathrm m$。另一块平台区域得到 $0.52546\,\mathrm m$，下方木桌为 $0.48736\,\mathrm m$。两个平台区域拟合的法线与 $W$ 的竖直轴分别差 $0.41^\circ$ 和 $0.51^\circ$。用工具原点相对这块平台的竖直距离判定抬升。距离在应用历史位置修正前计算。假定平台水平，阈值相当于未修正的世界高度 $z_W > 0.62583\,\mathrm m$。官方处理脚本的固定阈值为 $z_W\ge0.65\,\mathrm m$，官方输入下从第 134 帧取样。[论文附录 A-D](https://arxiv.org/html/2602.16863#A1.SS4) · [原版处理脚本](../dextoolbench/process_poses.py)

| 帧号 | 相对时间（s） | 工具原点离台高度 | 用途 |
| --- | ---: | ---: | --- |
| 0 | 0.000 | 0.49 cm | 起始位姿 |
| 131 | 4.367 | 9.77 cm | 截取前一帧 |
| 132 | 4.400 | 10.63 cm | 第一个目标 |
| 492 | 16.400 | 16.48 cm | 第 37 个目标 |
| 494 | 16.467 | 16.49 cm | 最后一帧，保留在完整位姿和回放中 |

用 $t_k=t_{132}+k/3\,\mathrm s$ 选离各采样时刻最近的源帧。本样本的目标恰好每隔 10 帧。原始包没有实际采集时间戳，本次沿用 Issue 05 的估算时间 $t_i=i/30\,\mathrm s$。最后一帧位于采样网格之外，回放单独展示。评估入口对带 `sampling_hz` 的轨迹要求 `--downsample_factor 1`。

![起始、首个目标、最后一个目标和最后源帧。上排为源画面，下排为世界坐标系回放。](../.scratch/simtoolreal-reproduction/evidence/06-keyframes.png)

## 复跑和交接

在仓库根目录执行，使用新运行名。导出会核对跟踪记录和 H 网格散列，拒绝覆盖已有轨迹。轨迹保留 `start_pose`、`goals`、全部 `poses_robot` 和 `poses_world`、时间、选帧记录和外参来源。

```bash
W=outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1
C=dextoolbench/calibration/claw_hammer_swing_down.json
E=.scratch/simtoolreal-reproduction/evidence
PY="$HOME/.venvs/isaac3/bin/python"

"$PY" -m dextoolbench.target_trajectory \
  --tracking-dir "$W/tracking/fp-03" --calibration "$C" --run world-03
PYTHONPATH=. "$PY" "$E/06-audit.py" "$W/trajectories/world-03.json" \
  --replay-dir "$W/trajectories/world-03-review"

"$PY" -m dextoolbench.eval_isaacsim \
  --object_category hammer --object_name claw_hammer --task_name swing_down \
  --object_urdf "$W/mesh/mesh_handle_frame/mesh_handle_frame_decomposed.urdf" \
  --grasp_box "$W/mesh/grasp_box.json" \
  --trajectory_path "$W/trajectories/world-03.json" \
  --check_inputs --z_offset 0 --downsample_factor 1
```

预检用 `--z_offset 0` 核对原始起始位姿。按评估入口的默认普通桌面计算，实测起始位姿下碰撞网格的最低点比仿真桌面低 $2.49\,\mathrm{mm}$。评估入口默认抬高起始位姿 $3\,\mathrm{cm}$。碰撞、抓取和策略闭环由 [Issue 08](../.scratch/simtoolreal-reproduction/issues/08-hammer-loop.md) 核对。实际运行 [Isaac 端点复查脚本](../.scratch/simtoolreal-reproduction/evidence/06-sim.py)需要本机 Issue 03 的 Isaac Lab 3 适配和对应依赖。
