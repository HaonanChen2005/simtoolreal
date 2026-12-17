# C 阶段　处理自录演示

[Issue 25](../.scratch/simtoolreal-reproduction/issues/25-local-poses.md) · [录制与导入](reproduction_c_recordings.md) · [B 阶段处理](reproduction_b.md) · [诊断证据](../.scratch/simtoolreal-reproduction/evidence/25-processing.md) · [跟踪与故障回放](reproduction_c_tracking.md)

## 选择录制和版本

每次只处理一条已封存的录制。命令从 `C/raw/<类别>/<工具>/<任务>/<录制编号>/manifest.json` 取得任务和批次。输出固定在同一根目录下的 `C/derived/<类别>/<工具>/<任务>/<版本>/`。每个任务独立重建工具。录制、原始标定、提示点或模型参数改变时用新版本。保留失败版本供检查。

从仓库根目录运行。使用 [SAM 2 和 SAM 3D Objects](reproduction_mesh.md) 与 [FoundationPose](reproduction_poses.md) 的独立环境。若缓存位于另一工作区，在当前 shell 中设置 `SIMTOOLREAL_VISION` 和 `SIMTOOLREAL_TRACKER`，分别指向相应的 `.cache/issue04` 与 `.cache/issue05`。跟踪脚本用 `bwrap` 隔离临时文件。输入、输出和工具应在 `/tmp` 外。回放需要 FFmpeg 和 ffprobe。

以下路径和编号是占位示例。把 `REC` 指到实际导入的目录。提示点文件另外保存。

```bash
REC=/path/to/reproduction/C/raw/hammer/mallet_hammer/swing_down/take-01
VERSION=c01
P=/path/to/annotations/take-01.json
LOCAL=(./scripts/isaac3.sh -m dextoolbench.reprocess_local --recording "$REC" --version "$VERSION")
WORK=$("${LOCAL[@]}" prepare)
sha256sum "$REC/manifest.json" "$WORK/demo/rgb/frame_0000.png"
```

`prepare` 逐文件核对原件和采集记录，复制 RGB PNG、毫米深度 PNG 和 `cam_K.txt`。SAM 2 在临时目录内由 PNG 转成 JPEG，避免使用预览图。重复准备时核对来源清单和工作副本。发现链接、额外图像、外借资产记录、缺帧、散列变化或录制不符时停止。

## 生成网格和抓取框

1. 查看 `demo/rgb/frame_0000.png`。在 `P` 指定的 JSON 文件中写入下表的前四项。每组用两个点。每个点为 $[u,v,l]$，原点在图像左上角，$u$ 向右，$v$ 向下。第一个点选中对象，$l=1$。第二个点可选中另一处，也可用 $l=0$ 排除干扰区域。
2. 执行 `vision`。检查整件掩码、重建尺度和 `orbit/mesh_orbit.mp4`。打开 `orbit/rgb/frame_0000.png`。确认握持段和工作端在该视角可见。
3. 在同一份 JSON 中加入后三项，执行 `parts`。用环绕画面的部位掩码反投影，建立手柄系 $H$，保留完整网格、碰撞分解和抓取框。

| 字段 | 取值 |
|---|---|
| `task` | 原件的完整任务键 |
| `recording_manifest_sha256` | 原件 `manifest.json` 的 SHA-256 |
| `first_rgb_sha256` | 原始首帧 PNG 的 SHA-256 |
| `object` | 原始首帧上的整件工具提示点 |
| `orbit_first_rgb_sha256` | 本次重建的环绕首帧 PNG 的 SHA-256 |
| `handle` | 环绕首帧上的预期握持区提示点 |
| `head` | 环绕首帧上的工具工作端提示点 |

```bash
flock /tmp/simtoolreal-spec-gpu.lock "${LOCAL[@]}" vision --prompts "$P" --bake-view-size 512
sha256sum "$WORK/orbit/rgb/frame_0000.png"
# 从环绕图取得部位提示点，更新 P 后再运行下一条。
flock /tmp/simtoolreal-spec-gpu.lock "${LOCAL[@]}" parts --prompts "$P"
```

纹理烘焙视图默认边长为 $1024$ 像素。上例改用 $512$ 像素以减少显存占用。分割默认对两个部位分别运行 SAM 2。连续形状或握持范围难以分开时，可用 B 阶段已有的 `long_axis_plane` 或 `grasp_band` 处理方法并记录标注依据。C 拒绝 `align_to_official`。手柄 $+x$ 从握持段指向工作端。局部坐标系与官方工具可能不同。

## 跟踪、选帧和回放

从本次原始 RGB 序列中选一个可辨识的抬起帧。下面假定它的编号是 $15$。此帧用于目检。首个目标由台面高度计算。

```bash
flock /tmp/simtoolreal-spec-gpu.lock "${LOCAL[@]}" track --lift-frame 15 --render-batch-size 32
"${LOCAL[@]}" export
"${LOCAL[@]}" verify
```

- `track` 使用完整的 $H$ 系网格、相机内参、原始 RGB-D 和配准帧的整件掩码。默认在第 $0$ 帧配准。可用 `--registration-frame` 选可见性更好的帧，按两个时间方向跟踪。可用 `--registration-candidates 12` 或 `24` 比较候选的掩码与深度，用 `--tracking-iterations 4` 增加逐帧精化次数。跟踪记录固定抓取框、部位记录和完整工具资产的散列。
- `export` 用本次录制的独立标定和桌面高度转换位姿。检查位姿、帧时间、部位掩码、回放和工具资产。失跟时保留回放及失跟原因，停止导出。验证通过后一次发布 `trajectories/`。
- `verify` 只读复查。再次检查原件和派生文件，按跟踪结果重算轨迹并比较，解码回放的每帧时间。命令打印复核清单路径。需要重新处理时选新版本。

令 $C$、$R$、$W$ 和 $H$ 分别表示左目光学系、机器人基座系、任务世界系和手柄系。用列向量，位置以米表示，四元数为 $[q_x,q_y,q_z,q_w]$。$T_{RH}=T_{RC}T_{CH}$，$T_{WH}=T_{WR}T_{RH}$。历史位置修正为零。重建模块内部的 $W$ 仅表示 SAM 3D Objects 网格的局部系。

保留第 $0$ 帧起始位姿。从首个满足 $z_{WH}>z_{\mathrm{table}}+0.10\,\mathrm{m}$ 的帧 $i$ 开始，取离 $t_i+k/3\,\mathrm{s}$ 最近的源帧，$k=0,1,\ldots$。时间来自 `frames.csv` 的左目采集时间，先用整数纳秒减去起点再转换为秒。若起始帧已超过抬起阈值、全程未抬起，或相邻采样时刻会选中同一帧，则停止导出。视频用可变帧间隔，播放时间精度为 $1\,\mu\mathrm s$。JSON 保留源时刻。

## 交付与人工复核

| 文件 | 核对内容 |
|---|---|
| `sources.json` | 任务、版本、批次、工具、方向、原件路径与散列、采集时钟、内参和标定 |
| `mesh/mesh_handle_frame/mesh_handle_frame.obj` | 带纹理的完整工具。保留同目录的材质和纹理 |
| `mesh/mesh_handle_frame/mesh_handle_frame_decomposed.urdf`、`mesh/grasp_box.json` | 碰撞几何、抓取框中心、边长和策略尺度 |
| `tracking/fp-01/poses.json`、`run.json` | 相机系工具位姿、时刻、失跟、模型参数和文件散列 |
| `tracking/fp-01/reprojection.mp4`、`reprojection.json` | 整段回放与逐帧掩码交并比、重叠有效像素和深度误差 |
| `trajectories/world-01.json`、`calibration.json` | 全部机器人系及世界系工具位姿、起始位姿、目标、选帧时间与标定副本 |
| `trajectories/manifest.json`、`processing.json`、`review_*.png` | 版本与代码、文件散列、三帧的手柄轴方向和抓取框投影 |

查看首帧、抬起帧和末帧，随后播放整段视频。青色线是可见掩码，橙色线是完整网格，白色线是抓取框。红、绿、蓝分别表示 $H$ 系的 $+x,+y,+z$。各轴长 $0.04\,\mathrm m$。核对抓取区域、工作端、绕柄角、动作方向和遮挡。对称工具仅凭轮廓可能无法判断翻转。

按批次另存人工复核记录。每行写任务、录制编号、版本、`trajectories/manifest.json` 的 SHA-256、工具和差异、三帧与整段回放结论、轴向、待重录或重处理项、复核人和日期。保留派生目录原样。清单的 `pending_human_review` 表示等待人工判断。标有 `diagnostic_only` 的合成测试始终排除在实录验收之外。
