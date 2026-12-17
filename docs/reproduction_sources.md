# Issue 02　数据来源与羊角锤样本

2026-12-17 · [任务](../.scratch/simtoolreal-reproduction/issues/02-sources.md) · [数据边界](adr/0014-robot-profiles-and-data.md) · [下载清单](../.scratch/simtoolreal-reproduction/evidence/02-downloads.tsv) · [复查脚本](../.scratch/simtoolreal-reproduction/evidence/02-audit.py)

## 1. 准备样本

在仓库根目录执行以下命令。下载脚本使用 Python 标准库。样本准备另用 Pillow。现有 `isaac3` 已满足要求。

```bash
PY="$HOME/.venvs/isaac3/bin/python"
"$PY" download_dextoolbench_data.py --list
"$PY" download_dextoolbench_data.py --object-category hammer --object-name claw_hammer --task-name swing_down
"$PY" download_pretrained_policy.py
"$PY" -m dextoolbench.prepare_sources --version v1
```

[样本准备命令](../dextoolbench/prepare_sources.py)默认选择 `hammer/claw_hammer/swing_down`。用 `--task 类别/工具/任务` 选择其他已下载的演示。用 `--root` 更改复现目录。默认目录为 `outputs/reproduction/`，已由 Git 忽略。

**Issue 04 使用命令打印的 `DEMO_DIR` 和 `OUTPUT_DIR`。** [作者的脚本](https://github.com/tylerlum/segment-anything-2-real-time/blob/309907a5099be73561eb2f8cad38055f9f55e4a6/run_mesh_pipeline.sh#L32-L38)会在演示目录下写入掩码。B 的工作副本只含彩色图、深度图和内参。它与原件不共享文件，不包含官方掩码、位姿或目标位姿序列。

| 用途 | 目录或文件 |
|---|---|
| 本次下载的两个原始压缩包 | `downloads/official/` 下按服务器相对路径保存，供离线复查 |
| 官方原始输入 | `dextoolbench/data/<类别>/<工具>/<任务>/{rgb/,depth/,cam_K.txt}` |
| 官方对照数据 | 保留压缩包原有的 `masks/` 和 `poses.json`。世界坐标系的目标位姿序列在 `dextoolbench/trajectories/<类别>/<工具>/<任务>.json` |
| 官方工具与场景 | `assets/urdf/dextoolbench/<类别>/<工具>/` 和 `assets/urdf/dextoolbench/environments/<类别>/<工具>/` |
| KUKA 与 Sharpa 的官方策略 | `pretrained_policy/{config.yaml,model.pth}` |
| B 阶段 | 复现目录下的 `B/derived/<类别>/<工具>/<任务>/<版本>/`。使用 `demo/` 作为工作副本，`mesh/` 作为重建输出。来源记录在 `sources.json` |
| C 阶段 | 复现目录下的 `C/raw/<类别>/<工具>/<任务>/<录制编号>/` 保留原件和标定。处理结果写入 `C/derived/<类别>/<工具>/<任务>/<版本>/` |
| 训练与评估 | 复现目录下的 `runs/<平台>/<实验>/`。训练存档与评估结果分别放在 `checkpoints/`、`evals/`。此处只约定目录，训练和评估入口由后续任务接入 |

下载先写临时目录。解压和必需文件检查通过后才移入新目录。目标已存在时，保留原件。缺少必需文件时报告错误。本机离线解压时，可给两条下载命令加上 `--download-url "file://$PWD/downloads/official"`，并用 `--data-folder` 指定新的数据目录或策略目录。下载命令本身不保留临时压缩包。

准备命令核对帧号、尺寸、编码、内参和逐文件 SHA-256。同版本输入或副本有变化时停止。需要保留新版本时用 `--version v2`。已有 B 掩码不会被准备命令改写。

[轨迹处理命令](../dextoolbench/process_poses.py)要求用 `--destination-dir` 指定独立目录，拒绝覆盖已有文件。输入格式见[处理说明](data_collection_and_processing.md#step-4-process-poses-into-task-trajectory)。外部工具不受这些检查保护。C 阶段使用独立的离线导入和只读校验入口。每次自录使用新的录制编号。见[自录批次与导入契约](reproduction_c_recordings.md)。

## 2. 官方清单

源码基准为 `313d5aea1f507c6cfe097b672b62945d7b0bbff5`。按[任务定义](../dextoolbench/metadata.py)检查了 6 类、12 件工具、12 对原始与分解 URDF、173 个分解碰撞网格引用、24 个任务场景和 24 条目标位姿序列。表中数字为各序列的目标数，不含起始位姿。

| 类别 | 工具 | 任务一 | 任务二 |
|---|---|---|---|
| hammer | claw_hammer | swing_down · 37 | swing_side · 40 |
| hammer | mallet_hammer | swing_down · 36 | swing_side · 32 |
| marker | sharpie_marker | draw_smile · 36 | write_c · 25 |
| marker | staples_marker | draw_smile · 49 | write_c · 29 |
| eraser | flat_eraser | wipe_smile · 33 | wipe_c · 35 |
| eraser | handle_eraser | wipe_smile · 29 | wipe_c · 31 |
| brush | blue_brush | sweep_forward · 34 | sweep_right · 21 |
| brush | red_brush | sweep_forward · 38 | sweep_right · 38 |
| spatula | flat_spatula | serve_plate · 33 | flip_over · 45 |
| spatula | spoon_spatula | serve_plate · 48 | flip_over · 40 |
| screwdriver | long_screwdriver | spin_vertical · 100 | spin_horizontal · 31 |
| screwdriver | short_screwdriver | spin_vertical · 76 | spin_horizontal · 38 |

[演示下载入口](../download_dextoolbench_data.py)不加筛选条件会下载全部 24 个压缩包，共 13,844,015,781 字节。本次只取[羊角锤向下挥动](https://download.cs.stanford.edu/juno/simtoolreal/dextoolbench/data/hammer/claw_hammer/swing_down.zip)和[预训练策略](https://download.cs.stanford.edu/juno/simtoolreal/pretrained_policy.zip)。其余 23 个地址只用 HTTP HEAD 检查，均返回 200，尚未检查包内数据。

## 3. 羊角锤向下挥动

样本有 495 对 RGB-D 帧，编号从 `frame_0000` 到 `frame_0494`。分辨率为 $960\times540$ 像素。每帧有 PNG 和 JPG 两种彩色文件。[SAM 2](https://github.com/tylerlum/segment-anything-2-real-time/blob/309907a5099be73561eb2f8cad38055f9f55e4a6/video_sam2.py#L115-L141)优先读 JPG，[SAM 3D Objects](https://github.com/tylerlum/sam-3d-objects/blob/9afa095816b2c4de7a5c3ad6a741b6d42f9fd7a3/run_inference.py#L118-L137)和 FoundationPose 读 PNG。两种彩色文件按同一帧号配对。

深度为单通道 16 位 PNG。按[官方读取方式](../dextoolbench/visualize_demo.py#L316-L320)，$z_{\mathrm m}=d_{\mathrm{mm}}/1000$。全部帧中 90.26% 的像素深度非零。排除零值后，全序列的深度中位数为 1.139 m，首帧为 1.154 m，首帧官方掩码内为 0.947 m。

`cam_K.txt` 给出的相机内参以像素为单位。

$$
K=\begin{bmatrix}
693.6513671875 & 0 & 480.1080322265625 \\
0 & 693.6513671875 & 282.767578125 \\
0 & 0 & 1
\end{bmatrix}
$$

包内没有时间戳、实测帧率或独立外参文件。[可视化脚本](../dextoolbench/visualize_demo.py#L224-L231)默认按 30 Hz 回放。该值不能证明采集时每帧等间隔。

官方对照包含 495 张掩码和 495 条机器人坐标系下的工具位姿。`poses.json` 的顶层是列表，每行为 $[x,y,z,q_x,q_y,q_z,q_w]$，位置单位为米。按[原版处理函数](../dextoolbench/process_poses.py#L37-L76)在内存中检查，世界坐标系的 $y$ 增加 $0.8\,\mathrm{m}$。起始位姿取第 0 号帧。首个满足 $z\ge0.65\,\mathrm{m}$ 的是第 134 号帧。每 10 帧取一个目标，直到第 494 号帧。所得起始位姿和 37 个目标与[仓库轨迹](../dextoolbench/trajectories/hammer/claw_hammer/swing_down.json)逐值一致。该检查只核对官方文件之间的关系，B 的目标位姿序列仍待独立生成。

## 4. 外参线索

令 $T_{RC}$ 把相机坐标转换到机器人坐标。**优先核查离线处理脚本中的矩阵，并单独检查保存位姿时的位置修正。**

- [可视化脚本](../dextoolbench/visualize_demo.py#L18-L48)和作者旧版[离线跟踪代码](https://github.com/kushal2000/FoundationPose/blob/a775233edd6a213c7a6e67422d4a419da4915fec/fp_tracking_from_video.py#L244-L249)的矩阵一致，平移约为 $(-0.500205,-1.438572,1.020189)\,\mathrm m$。
- [FoundationPose 示例](https://github.com/kushal2000/FoundationPose/blob/75d331c71e5e2f94825a4eb4ecd5733be5a6d390/calibration/T_RC_example.txt)与[早期实时跟踪脚本](https://github.com/kushal2000/FoundationPose/blob/6b061e51a00769fafe15437d0e7f37c2ebdb6c76/live_tracking_with_ros.py#L294-L299)一致。它与上述离线矩阵的旋转在文件精度内相同。示例平移减去离线平移约为 $(30,-30,0)\,\mathrm{mm}$。
- 旧版[批处理脚本的首帧](https://github.com/kushal2000/FoundationPose/blob/a775233edd6a213c7a6e67422d4a419da4915fec/process_all_human_videos.py#L314-L322)和[后续帧](https://github.com/kushal2000/FoundationPose/blob/a775233edd6a213c7a6e67422d4a419da4915fec/process_all_human_videos.py#L356-L364)在坐标变换后，对机器人坐标系中的位置另加 $\delta=(0.005,0,0.010)\,\mathrm m$。当前[离线提取脚本](https://github.com/kushal2000/FoundationPose/blob/75d331c71e5e2f94825a4eb4ecd5733be5a6d390/extract_poses.py#L138-L142)只做矩阵乘法。旧版脚本没有标明本样本的执行记录。

用官方网格和 495 条官方位姿做对照。先将工具位姿变换到相机坐标系，再用内参投影网格三角面，与同帧官方掩码计算交并比（IoU）。检查位置修正时，先从保存的位置减去 $\delta$，再应用 $T_{RC}^{-1}$。没有拟合矩阵或偏移量。

| 对照条件 | 首帧 IoU | 495 帧 IoU 中位数 | 末帧 IoU |
|---|---:|---:|---:|
| FoundationPose 示例 | 0.094 | 0.141 | 0.140 |
| 离线矩阵 | 0.513 | 0.452 | 0.476 |
| 离线矩阵，先撤销旧版位置修正 | 0.912 | 0.613 | 0.641 |

第三组与官方处理结果最吻合。遮挡、网格和跟踪误差都会影响 IoU。结果依赖官方位姿和掩码，不能证明已经独立恢复外参。[Issue 06](../.scratch/simtoolreal-reproduction/issues/06-baseline.md)仍需用重算结果核实。不能套用 C 阶段的标定。当前[离线加载代码](https://github.com/kushal2000/FoundationPose/blob/75d331c71e5e2f94825a4eb4ecd5733be5a6d390/extract_poses.py#L57-L69)调用 `np.load`，不能直接传入纯文本示例。

## 5. 权重来源

| 用途 | 来源与本机状态 |
|---|---|
| KUKA 与 Sharpa 的目标位姿到达策略 | [下载脚本](../download_pretrained_policy.py)与[原版评估入口](../dextoolbench/eval_isaacsim.py#L53-L54)使用 `pretrained_policy/config.yaml`、`model.pth`。配置为单层 LSTM，隐藏单元 1,024，关闭特权动作。M6S 与 Wuji 另行从零训练 |
| SAM 2 | [作者脚本](https://github.com/tylerlum/segment-anything-2-real-time/blob/309907a5099be73561eb2f8cad38055f9f55e4a6/video_sam2.py#L68-L72)使用 [sam2_hiera_large.pt](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt)。本机仅找到 `sam2.1_hiera_large.pt`，未替换 |
| SAM 3D Objects | [作者安装说明](https://github.com/tylerlum/sam-3d-objects/blob/9afa095816b2c4de7a5c3ad6a741b6d42f9fd7a3/doc/setup.md#L32-L55)要求先获 [模型访问权限](https://huggingface.co/facebook/sam-3d-objects)。本机未找到 `checkpoints/hf/pipeline.yaml` 和该套权重。未代申请权限 |
| FoundationPose | [官方权重](https://github.com/NVlabs/FoundationPose#data-prepare)在 `~/robot-perception-data/models/FoundationPose/weights/`。精化模型为 `2023-10-28-18-33-37`，评分模型为 `2024-01-11-20-02-45`。[本机散列与加载依据](isaac3_environment.md#4-ros-2-与视觉工具) |

保留官方配置原文。其 `task.env.asset.kukaAllegro` 仍指向旧的 `urdf/kuka_allegro_description/`。当前 [Isaac Sim 环境配置](../isaacsimenvs/tasks/simtoolreal/simtoolreal_env_cfg.py)使用仓库内的 `assets/urdf/kuka_sharpa_description/`。评估时显式传入本地配置和权重路径。策略加载与推理由 [Issue 03](../.scratch/simtoolreal-reproduction/issues/03-isaac3.md) 验证。

## 6. 验收与复查

[核对记录](../.scratch/simtoolreal-reproduction/evidence/02-audit.txt)列出压缩包、原始输入、官方对照数据、配置和策略的 SHA-256，以及两组外参矩阵。校验值在本机计算。羊角锤包的 1,982 个文件和策略包的 2 个文件均与解压结果逐一匹配。`model.pth` 内部的 159 项通过 CRC 检查。存档记录 `epoch=218836`、`frame=86049816576`。本项只读取存档元数据，未执行策略。

[重复运行记录](../.scratch/simtoolreal-reproduction/evidence/02-repeat.txt)表明，原始包、官方样本、工具资产、轨迹、策略和 B 工作副本的文件内容、大小、文件编号及修改时间均未变化。本次 `C/raw` 为空。[目录隔离测试](../dextoolbench/tests/test_sources.py)另用临时自录样本验证了非空目录。两个压缩包、解压文件和 B 副本只保存在本机。

在本机仓库根目录运行以下命令。外参对照使用同级仓库 `../simtoolreal_FoundationPose/calibration/T_RC_example.txt`。第二条复查命令会再次执行两个下载入口及样本准备命令。已有完整数据时不发起下载。

```bash
PY="$HOME/.venvs/isaac3/bin/python"
EVIDENCE=.scratch/simtoolreal-reproduction/evidence
PYTHONPATH=. "$PY" "$EVIDENCE/02-audit.py"
PYTHONPATH=. "$PY" "$EVIDENCE/02-repeat.py"
python3 -m pytest -q dextoolbench/tests simtoolreal_shared/tests
```
