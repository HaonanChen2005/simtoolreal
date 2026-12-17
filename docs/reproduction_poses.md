# Issue 05　羊角锤的相机位姿与重投影

[任务](../.scratch/simtoolreal-reproduction/issues/05-poses.md) · [04 的手柄坐标系](reproduction_mesh.md) · [逐帧位姿](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/tracking/fp-03/poses.json) · [完整回放](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/tracking/fp-03/reprojection.mp4) · [复核记录](../.scratch/simtoolreal-reproduction/evidence/05-audit.txt)

## 结果

使用 B 阶段 `hammer/claw_hammer/swing_down/v1` 的 495 对原始 RGB-D 工作副本和 04 的完整网格。FoundationPose 在第 0 帧配准，在第 1 至 494 帧跟踪。495 帧都有相机位姿。按下文的失跟判据，标记了 0 帧。未读取官方位姿，也未使用外参。

![首帧、抬起、末帧和三帧误差复核。绿色是 SAM 2 可见掩码，橙色是完整网格投影。](../.scratch/simtoolreal-reproduction/evidence/05-reprojection.png)

| 帧号 | 画面 | 轮廓 IoU | 有效重叠像素 | 深度绝对误差中位数 | 第 95 百分位 |
|---:|---|---:|---:|---:|---:|
| 0 | 工具在桌面上 | 0.759 | 2,409 | 7.41 mm | 14.23 mm |
| 140 | 工具已抬起，手遮住部分握持段 | 0.498 | 1,328 | 5.86 mm | 25.11 mm |
| 494 | 末帧 | 0.525 | 2,186 | 3.66 mm | 294.82 mm |

**与 04 的首帧差异。** 用相同内参和网格，比较每条像素射线的第一交点。04 的可见表面配准得到 IoU 0.746 和深度绝对误差中位数 $2.81\,\mathrm{mm}$。05 的轮廓更接近掩码，但深度误差较大。05 的手柄原点减去 04 的结果，在相机系中为 $(9.91,0.26,-7.44)\,\mathrm{mm}$，距离 $12.39\,\mathrm{mm}$，旋转相差 $4.80^\circ$。04 直接拟合首帧可见深度，05 用网络精化和评分选择初始位姿。两者均为估计值。跟踪没有用 04 的复核位姿初始化或修正结果。

**遮挡和深度异常。** 重投影包含完整锤柄，SAM 2 掩码只覆盖可见部分。全序列轮廓 IoU 中位数为 0.529，最低为第 432 帧的 0.377。各帧深度绝对误差中位数的中位数为 $5.08\,\mathrm{mm}$，最大为第 64 帧的 $12.72\,\mathrm{mm}$。仅统计掩码与投影相交且实测深度有效的像素。第 439 帧有 105 个像素的误差超过 $100\,\mathrm{mm}$，其中 104 个距掩码边界不超过 3 像素。末帧也有 233 个这样的像素，其中 98 个靠近边界。保留这些像素及其误差，未裁去离群值。

## 交给 Issue 06 的数据

本机输出目录为 `outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/tracking/fp-03/`。[运行清单](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/tracking/fp-03/run.json)记录本仓库提交、相关源码散列、实际输出目录和位姿文件散列。

- [poses.json](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/tracking/fp-03/poses.json) 中的 `poses_cam[i]` 对应原始 `frame_{i:04d}.png`，依次为 $[x,y,z,q_x,q_y,q_z,q_w]$。位置单位为米。$p_C=T_{CH}p_H$。光学相机系 $C$ 的 $x$ 向右、$y$ 向下、$z$ 向前。当前手柄系 $H$ 的 $+x$ 指向锤头、$+y$ 指向羊角。04 已完成换系，**不要再应用 `T_H_H0.npy` 或手动翻转**。
- [原始样本](reproduction_sources.md#3-羊角锤向下挥动)没有采集时间戳或实测帧率。`timestamps_s[i]` 为估算的相对时间 $t_i=i/30\,\mathrm{s}$，从 0 到 $16.4667\,\mathrm{s}$。`timebase.source` 为 `nominal_fps`。回放共 $16.5\,\mathrm{s}$。保留全部帧。第 140 帧仅用于展示抬起画面。外参核实、离桌判定和 $3\,\mathrm{Hz}$ 采样见 [06](../.scratch/simtoolreal-reproduction/issues/06-baseline.md)。
- [reprojection.json](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/tracking/fp-03/reprojection.json) 记录帧号、相对时间、IoU、有效重叠像素数、深度绝对误差中位数、第 95 百分位和失跟原因。`poses.json` 的 `lost_frames` 汇总失跟帧。失跟位姿为 `null`，时间位置保留。不得用官方位姿补齐。

**失跟判据。** 配准未建立跟踪状态、输出没有有效刚体变换或工具原点位于相机后方时，当前帧无效。后续帧没有可复用的跟踪状态。逐帧复核另外检查投影是否与 B 掩码相交，以及是否有至少 4 个有效重叠像素的光轴深度误差在工具包围盒对角线长度内。4 个像素沿用配准器的最低深度样本数。对角线用于排查明显的前后错位。这是保守筛查，不能排除局部漂移、遮挡和绕手柄轴的姿态偏差。

## 复跑

在仓库根目录执行。默认使用上述 v1。当前结果为 `fp-03`，复跑对照为 `fp-04`。每次选新运行名。发布时同时保存位姿、逐帧复核、视频和三张原分辨率叠加图。已有目录、源文件错配或处理异常会阻止发布。

```bash
scripts/track_poses.sh --version v1 --run fp-05 --lift-frame 140 --fps 30
E=.scratch/simtoolreal-reproduction/evidence
MPLBACKEND=Agg PYTHONPATH=. .cache/issue04/sam3d/bin/python "$E/05-audit.py" --run fp-05
```

[跟踪入口](../dextoolbench/track_poses.py)核对 `sources.json`、`segment.json`、`reconstruction.json` 和 `grasp_box.json`，检查帧号、文件散列、网格变换、纹理和轴向。深度为 16 位 PNG，按 $z_{\mathrm m}=d_{\mathrm{mm}}/1000$ 读取。图像为 $960\times540$，焦距为 $693.6514$ 像素，主点为 $(480.1080,282.7676)$ 像素。使用 `mesh/mesh_handle_frame/mesh_handle_frame.obj`。只将 `demo/masks/frame_0000.png` 送给配准器。其余掩码仅供[重投影](../dextoolbench/pose_review.py)复核。

新生成的整件掩码在 `segment.json` 中记录 `sources.json` 的 SHA-256。已有 v1 的分割记录早于该字段。读取旧记录时，只接受 [04 结果包](../.scratch/simtoolreal-reproduction/evidence/04-export.txt)内 `SHA256SUMS.txt` 已配对的分割和源文件清单。另核对首帧掩码内的深度中位数。将其他演示或版本的完整网格和掩码一起复制过来也会报错。

本机使用作者的 [FoundationPose 离线分支](https://github.com/kushal2000/FoundationPose/blob/75d331c71e5e2f94825a4eb4ecd5733be5a6d390/extract_poses.py)和[已核对的评分、精化权重](isaac3_environment.md#4-ros-2-与视觉工具)。随机种子为 0。配准精化 5 次，跟踪每帧精化 2 次。运行前验证提交、受版本控制的文件和 4 份配置与权重的 SHA-256。使用本地 CUDA 扩展 `mycpp` 和 `nvdiffrast`。命令用 `bwrap` 隔离上游程序在 `/tmp` 写入的同名材质文件，用 FFmpeg 编码回放。

### 在本机重建跟踪环境

已有 `.cache/issue05/` 时无需执行。以下命令需要 04 的 [SAM 3D Objects 环境](reproduction_mesh.md#分支和权重)、CMake、Boost、Eigen 3 和同级的 FoundationPose 源码。Python 依赖仅安装到独立目录。`transformations` 沿用作者固定的版本，安装器会提示该发行版因版本号有误被撤回。

```bash
F="$PWD/.cache/issue05"
PY="$PWD/.cache/issue04/sam3d/bin/python"
git clone --no-hardlinks ../simtoolreal_FoundationPose "$F/FoundationPose"
git -C "$F/FoundationPose" checkout --detach 75d331c71e5e2f94825a4eb4ecd5733be5a6d390
ln -s "$HOME/robot-perception-data/models/FoundationPose/weights" "$F/FoundationPose/weights"
uv pip install --python "$PY" --target "$F/deps" --link-mode copy --no-deps \
  kornia==0.7.2 kornia-rs==0.1.9 ruamel.yaml==0.18.6 \
  ruamel.yaml.clib==0.2.12 transformations==2024.6.1
cmake -S "$F/FoundationPose/mycpp" -B "$F/FoundationPose/mycpp/build" \
  -DPYTHON_EXECUTABLE="$PY" -Dpybind11_DIR="$("$PY" -m pybind11 --cmakedir)"
cmake --build "$F/FoundationPose/mycpp/build" --parallel 3
```
