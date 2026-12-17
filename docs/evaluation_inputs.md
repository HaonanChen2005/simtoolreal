# Issue 07　选择 Isaac Sim 评估输入

[任务](../.scratch/simtoolreal-reproduction/issues/07-eval-inputs.md) · [原版入口](isaac3_baseline.md) · [B 阶段网格与抓取框](reproduction_mesh.md) · [输入检查](../.scratch/simtoolreal-reproduction/evidence/07-tests.txt) · [仿真记录](../.scratch/simtoolreal-reproduction/evidence/07-audit.txt)

## 复跑与检查

从仓库根目录执行。先按[环境说明](isaac3_baseline.md)处理 Isaac Sim 的许可。当前可用的平台是 `kuka-sharpa`。选择尚未配置的 M6S 与 Wuji 会报错。

```bash
# 只检查输入、存档的观测和动作维数，不启动 Isaac Sim
scripts/isaac3.sh dextoolbench/eval_isaacsim.py \
  --object_category hammer --object_name claw_hammer --task_name swing_down \
  --check_inputs

# 复跑两组输入。每次在 outputs/reproduction/runs/kuka-sharpa/ 下新建目录
scripts/isaac3.sh .scratch/simtoolreal-reproduction/evidence/07-audit.py
```

[复查脚本](../.scratch/simtoolreal-reproduction/evidence/07-audit.py)会打印本次运行目录。下表列出 2026-12-17 在 Isaac Lab 3.0 中的回归结果。

| 输入 | 碰撞体数 | 策略实际接收的抓取框尺度 | 逐次结果 |
|---|---:|---|---|
| [官方默认入口](../outputs/reproduction/runs/kuka-sharpa/issue07-ui_6jmfj/default/eval.json) | 5 | $(2.5, 0.5625, 0.375)$ | 37/37，540 个策略步，9 秒 |
| [B 阶段 v1 资产和诊断轨迹](../outputs/reproduction/runs/kuka-sharpa/issue07-ui_6jmfj/diagnostic/eval.json) | 4 | $(2.91052, 0.84634, 0.53246)$ | 两次均为 2/2，各 1 个策略步 |

[本次录屏](../outputs/reproduction/runs/kuka-sharpa/issue07-ui_6jmfj/recorded/videos/clip_0000.mp4)和 03 的原版录屏逐字节一致。开启录屏后，评估清单只有输出路径和录屏开关两项发生变化。见[录屏检查](../.scratch/simtoolreal-reproduction/evidence/07-video.txt)。

诊断用的存档只保留官方 Actor。存档文件不同，Actor 参数相同。两个测试目标在起始位姿附近。零动作预热步到达第一个目标，随后一个策略步到达第二个目标。计时沿用原版入口，只统计策略步。本项检查选择和重置行为。重算的人类演示轨迹由 [06](../.scratch/simtoolreal-reproduction/issues/06-baseline.md) 导出，闭环由 [08](../.scratch/simtoolreal-reproduction/issues/08-hammer-loop.md) 验收。

## 指定各项输入

省略可选参数时，入口沿用官方配置、权重、工具、抓取框和目标。下面的命令使用本机的[诊断轨迹](../outputs/reproduction/runs/kuka-sharpa/issue07-ui_6jmfj/diagnostic.json)。复跑后可将 `run` 改为复查脚本打印的新目录。

```bash
mesh=outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/mesh
run=outputs/reproduction/runs/kuka-sharpa/issue07-ui_6jmfj
scripts/isaac3.sh dextoolbench/eval_isaacsim.py \
  --platform kuka-sharpa --scope regression \
  --object_category hammer --object_name claw_hammer --task_name swing_down \
  --config_path pretrained_policy/config.yaml --checkpoint_path pretrained_policy/model.pth \
  --object_urdf "$mesh/mesh_handle_frame/mesh_handle_frame_decomposed.urdf" \
  --grasp_box "$mesh/grasp_box.json" --trajectory_path "$run/diagnostic.json" \
  --check_inputs
```

要实际运行，将最后的 `--check_inputs` 换成 `--viz none --output_dir "$run/example"`。请使用新的输出目录。程序拒绝覆盖已有的 `eval.json`、录像目录及官方输入。评估结果不能写入 B 或 C 的派生目录、C 的原始数据目录或训练存档目录。通过链接访问这些目录也会报错。存档损坏时终止，不加载旁边的 `.old`。预检核对 KUKA 与 Sharpa 的 140 维观测和 29 维动作。如配置声明了观测、动作或状态维数、字段顺序、关节平滑或速度系数，入口会与 KUKA 和 Sharpa 任务配置核对。仿真时再严格加载网络参数。

- 只换轨迹时，可保留官方工具。选择自定义工具时，需同时指定抓取框和轨迹。与官方轨迹交叉检查时，显式传入该任务的官方轨迹路径。抓取框中的 `reference_urdf_sha256` 必须指向该工具的官方分解 URDF。
- 自定义 URDF 使用单连杆，名称与工具实例一致。视觉和碰撞网格使用同一个工具坐标系 $H$，单位为米，缩放为 1，原点和轴向与连杆一致。为检测明显的尺度和坐标错配，程序检查两组网格的轴对齐包围盒。各边界之差不得超过视觉网格最长边的 $1\%$。这是输入筛查，接触精度另行验证。
- 抓取框沿用 04 的 `grasp_box.json`。检查 `frame`、`mesh_sha256`、`collision_parts` 和尺寸。策略接收 $s=\mathrm{size}_{\mathrm{m}}/0.04$，只使用顶层的 `policy_scale`。官方尺度来自 `dextoolbench/objects.py` 的 `NAME_TO_OBJECT`。

## 供 Issue 06 导出的目标位姿序列

自定义轨迹使用 JSON。每个位姿依次为 $(x,y,z,q_x,q_y,q_z,q_w)$。保留以下字段，另可附处理记录。

| 字段 | 取值 |
|---|---|
| `task` | 任务全名，如 `hammer/claw_hammer/swing_down` |
| `frame`、`tool_frame` | `world`、`H`，表示工具在仿真世界坐标系下的位姿 |
| `position_unit`、`quaternion_order` | `m`、`xyzw` |
| `mesh_sha256` | 所选 URDF 引用的完整视觉网格的 SHA-256 |
| `start_pose`、`goals` | 原始起始位姿、按顺序排列的非空目标列表 |

官方原路径的轨迹沿用原有两个位姿字段。所有位姿都必须是有限数值，四元数须归一化。默认 `--z_offset 0.03` 仅给起始高度增加 $3\,\mathrm{cm}$。目标高度不变。已按 $3\,\mathrm{Hz}$ 采样的序列保持 `--downsample_factor 1`。

## 结果

`eval.json` 保留原有平均值和逐次列表。`inputs` 保存所选文件的绝对路径与 SHA-256、坐标系、尺度来源、起始高度修正和采样参数。`table_urdf` 标识实际桌面。默认使用普通桌面。指定 `--no-force_table_urdf` 时按工具类别选择桌面。每次重置都核对仿真器实际加载的工具、碰撞体数、起始位姿、首个目标和观测尺度。`reset` 保存最后一次重置的读数。

`trials` 记录每次正常结束的试验，包括完成或失败、计数、用时和终止原因。`--scope` 可选 `regression`、`checkpoint` 或 `formal_sim`。默认使用回归分类。脚本在所有回合结束后写结果。受控中止和缺项的统计示例见 [19](../.scratch/simtoolreal-reproduction/issues/19-metrics.md)。

`run` 在启动仿真前保存运行参数、输出路径、代码提交和相关文件的 SHA-256。本次使用了工作区中已有的 Issue 03 适配。记录中的 `local_changes` 为 `true`。复查时同时核对源码散列。受控中止时保留已完成记录，将未开始的试验单列为缺项，详见[任务进度核验](task_progress.md)。
