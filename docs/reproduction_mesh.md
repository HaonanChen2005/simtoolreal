# Issue 04　从羊角锤向下挥动的首帧重建工具

[任务](../.scratch/simtoolreal-reproduction/issues/04-mesh.md) · [输入来源](reproduction_sources.md) · [人类演示处理流程](human_demo_pipeline.md) · [ADR-0004](adr/0004-reprocess-official-demonstrations.md)

## B 阶段 v1 的结果

2026-12-17 已原位更新 B 阶段 v1。**当前网格已对齐官方羊角锤，后续不要再翻转。** 握持段指向锤头为 $+x$，羊角朝 $+y$，锤面朝 $-y$，$+z$ 由右手规则确定。

**后续配准请用 [H 系完整网格](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/mesh/mesh_handle_frame/mesh_handle_frame.obj) 和 [B 首帧掩码](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/demo/masks/frame_0000.png)。** OBJ、MTL 和 PNG 保持在同一目录。仿真时配套使用 [B 碰撞 URDF](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/mesh/mesh_handle_frame/mesh_handle_frame_decomposed.urdf) 和 [抓取框](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/mesh/grasp_box.json)。`handle_mesh_handle_frame/` 仅用于检查裁出的手柄。

[本机结果包](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/issue04-claw-hammer-v1.zip) · [带纹理的 GLB](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/mesh/mesh_handle_frame/mesh_handle_frame.glb) · [环绕视频](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/orbit/mesh_orbit.mp4) · [首帧与提示点](../.scratch/simtoolreal-reproduction/evidence/04-first-frame.png) · [分割和抓取框](../.scratch/simtoolreal-reproduction/evidence/04-parts.png) · [碰撞几何叠加](../.scratch/simtoolreal-reproduction/evidence/04-collision.png)

[交互图](../.scratch/simtoolreal-reproduction/evidence/04-roll.html) · [首帧掩码对照](../.scratch/simtoolreal-reproduction/evidence/04-iou.png) · [坐标变换验收](../.scratch/simtoolreal-reproduction/evidence/04-alignment.txt)

![官方网格与当前 B 网格在相同坐标和比例下的侧视图](../.scratch/simtoolreal-reproduction/evidence/04-orientation.png)

| 检查项 | 实测结果 |
|---|---|
| 整件工具 | 495 帧均有非空掩码。第 0 帧掩码内 2,820 个像素有有效深度，中位数 $0.947\,\mathrm m$。重建后与官方掩码对照，首帧 IoU 为 0.9936，全序列中位数为 0.9939 |
| 完整网格 | 96,939 个带纹理的顶点，170,864 个三角面。手柄系下外形尺寸为 $191.07\times93.05\times37.96\,\mathrm{mm}$。顶点从手柄系变回重建系后，双向最近点最大误差为 $1.39\times10^{-8}\,\mathrm m$ |
| 预期抓取区域 | 选择较粗的黑色握持段，排除靠近锤头的细颈。细颈保留在完整网格和碰撞几何中。120 个视角均有手柄和锤头的有效深度，两组掩码没有重叠像素 |
| 抓取框 | 作者点云算法给出 $116.42\times33.85\times21.30\,\mathrm{mm}$。框中心在 $H$ 系约为 $(8.32,-1.36,0.41)\,\mathrm{mm}$。传给策略的三个无量纲数值为 $(2.91052,0.84634,0.53246)$ |
| 独立复核 | 裁出的手柄网格尺寸为 $116.43\times32.34\times19.76\,\mathrm{mm}$。多视角表面复核为 $113.21\times32.34\times19.76\,\mathrm{mm}$。保留作者的点云结果，并另存这两组对照 |

**已应用的换系。** 原手柄测量系 $H_0$ 与官方连杆系 $A$ 的刚体拟合给出 $179.85^\circ$ 的旋转，平移约为 $(-1.09,-1.85,0.06)\,\mathrm{mm}$。已将完整变换 $Q=T_{H H_0}$ 应用到手柄和整件网格、碰撞体、质心、惯量和抓取框。位姿乘以逆变换，保持相机中的锤子位置与朝向不变。

$$
p_H=Qp_{H_0},\qquad T_{CH}=T_{CH_0}Q^{-1},\qquad
T_{CH}p_H=T_{CH_0}p_{H_0}.
$$

[复核结果](../.scratch/simtoolreal-reproduction/evidence/04-compare.json)显示，当前网格与官方网格重新拟合后的旋转差为 $0.0107^\circ$，平移差为 $0.0123\,\mathrm{mm}$。这是两个局部坐标系之间的拟合残差，不能代表重建精度。两把锤子的手柄粗细和羊角形状仍有差异。三组首帧位姿换算前后均有 0 个投影像素改变。

[独立读取 URDF](../.scratch/simtoolreal-reproduction/evidence/04-urdf.txt)确认，B 的 4 个凸碰撞体与完整网格共用连杆原点、轴向和单位缩放。官方资产有 5 个凸碰撞体。B 的碰撞与视觉网格在各轴包围盒边界上最大相差 $1.03\,\mathrm{mm}$。质量保持 $0.057452\,\mathrm{kg}$。用测试位姿在 Isaac Sim 加载 B 的 URDF 后，4 个碰撞体、策略尺度、重置及单步检查均通过。尚未验证实际抓取和轨迹闭环。

## 首帧投影和深度复核

模型给出的初始投影向右下偏移。原始估计已换算到当前手柄系，并仅用首帧掩码、内参、深度和重建网格做两次独立的刚体配准。两次都固定网格尺度，未使用官方位姿或外参。

![羊角锤首帧轮廓和可见表面深度误差](../.scratch/simtoolreal-reproduction/evidence/04-depth.png)

| 首帧位姿 | 射线轮廓 IoU | 深度有效的重叠像素数 | 深度绝对误差中位数 | 第 95 百分位 |
|---|---:|---:|---:|---:|
| SAM 3D Objects 原始输出 | 0.281 | 1,261 | 11.77 mm | 32.19 mm |
| 最近表面配准 | 0.827 | 2,606 | 17.27 mm | 27.34 mm |
| 可见表面配准 | 0.746 | 2,338 | 2.81 mm | 10.55 mm |

表中按每条相机射线的第一个交点计算轮廓和光轴深度。误差只统计掩码与渲染相交且实测深度有效的像素。用三角形栅格化轮廓时，原始和最近表面配准的 IoU 分别为 0.285 和 0.824。两种算法对边缘像素的取法不同。

合并纹理接缝处的重合顶点后，网格有封闭的外层和内层。外层包含内层全部 110,690 个顶点与三角面中心采样点。最近表面配准允许匹配内层或背面，因此轮廓重合度提高时，相机实际看到的深度误差可能增大。可见表面配准只匹配第一交点。该位姿下手柄端部仍有投影偏差，部分像素深度误差达到 $42.38\,\mathrm{mm}$。

这三组值都来自同一帧，不能证明外参正确或跟踪稳定。[Issue 05](../.scratch/simtoolreal-reproduction/issues/05-poses.md) 仍需用 FoundationPose 独立完成首帧配准和视频跟踪。[Issue 06](../.scratch/simtoolreal-reproduction/issues/06-baseline.md) 负责核实外参和生成目标位姿序列。复核结果不写入 `poses.json`。

## 运行流程

在仓库根目录运行。默认任务为 `hammer/claw_hammer/swing_down`。已有结果保存在 `outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/`。下列命令用新的版本目录复跑，首次执行会准备一份新的工作副本。

```bash
scripts/mesh.sh object      --version v2
scripts/mesh.sh reconstruct --version v2
scripts/mesh.sh render      --version v2
scripts/mesh.sh parts       --version v2
scripts/mesh.sh review      --version v2
```

[运行入口](../scripts/mesh.sh)按阶段选择独立的 Python 环境。每步完成后才发布该步的目录。目标已存在时停止。更改输入、提示点或模型时使用新版本。若只需检查已有结果，见下文的复查命令。

| 阶段 | 输入与操作 | 版本目录内的主要输出 |
|---|---|---|
| `object` | 在工作副本上按帧号读取 JPG，SAM 2 从两个正提示点传播整件掩码 | `demo/masks/frame_0000.png` 至 `frame_0494.png`、`segment.json` |
| `reconstruct` | 只用第 0 帧的 PNG、掩码、实测深度和相机内参。深度由毫米转成米 | `reconstruction/mesh/mesh.obj`、`T_C_W.npy`、`reconstruction.json` |
| `render` | 按作者的相机轨道环绕网格，渲染 120 个视角，仰角 $30^\circ$ | `orbit/{rgb,depth}/`、`cam_K.txt`、`cam_poses.npy`、`mesh_orbit.mp4` |
| `parts` | 先独立分割、反投影和生成凸碰撞体。最后用官方视觉网格作刚体配准，统一坐标 | `mesh/{handle_masks,head_masks}/`、`T_H_H0.npy`、`T_W_H.npy`、`T_H_W.npy`、`T_C_H.npy`、`grasp_box.json`、`mesh_handle_frame/` |
| `review` | 核对完整网格、重投影、实测深度、手柄轴向和 URDF 碰撞体。独立复核与官方资产的残差 | `review/{first_frame,parts,collision}.png`、`measurements.json`、`T_A_H.npy` |

[提示点文件](../dextoolbench/prompts/claw_hammer_swing_down.json)中，每个点按 $[u,v,l]$ 记录。图像左上角为原点，$u$ 向右、$v$ 向下，单位为像素。$l=1$ 选中，$l=0$ 排除。整件提示点在原始首帧上，两个部位的提示点在环绕渲染的第 0 帧上。其他演示须指定 `--task 类别/工具/任务 --prompts 文件.json`。先检查原始首帧，再检查新网格的 `orbit/rgb/frame_0000.png`，两种图像的提示点不能混用。

| 对象 | 图像尺寸（像素） | 正提示点 | 负提示点 |
|---|---|---|---|
| 整件羊角锤 | $960\times540$ | $(684,335)$、$(750,318)$ | 无 |
| 握持段 | $800\times600$ | $(400,158)$ | $(399,357)$ |
| 锤头 | $800\times600$ | $(400,463)$ | $(400,158)$ |

## 坐标和单位

采用列向量。$T_{XY}$ 把 $Y$ 系的点变到 $X$ 系。平移、网格坐标和抓取框边长均以米表示。

- $W$ 是 [SAM 3D Objects 的米制网格](https://github.com/tylerlum/sam-3d-objects/blob/9afa095816b2c4de7a5c3ad6a741b6d42f9fd7a3/run_inference.py#L22-L65)所在的局部坐标系。不能把它当作 Isaac Sim 世界坐标系。
- $H_0$ 是换系前的手柄测量系。按[作者的后处理](https://github.com/tylerlum/segment-anything-2-real-time/blob/309907a5099be73561eb2f8cad38055f9f55e4a6/process_mesh.py#L143-L193)，原点为过滤后的手柄点云均值，$+x$ 从手柄指向锤头。
- $H$ 是当前导出的手柄系。启用 `align_to_official` 时，先按本次重建结果计算 $Q$，再统一换系。`mesh/T_H_H0.npy` 记录已经应用的变换。官方网格只提供坐标参考，不提供几何替换、抓取框、轨迹或伸缩系数。导出完整网格时用 $T_{HW}=T_{WH}^{-1}$。
- $C$ 是原始首帧的光学坐标系，$x$ 向右、$y$ 向下、$z$ 向前。模型四元数按 $[w,x,y,z]$ 保存。按作者的行向量约定转置旋转，再将 PyTorch3D 的 $x,y$ 两轴反向。保存 $T_{CH}=T_{CW}T_{WH}$，只用它检查首帧重投影。
- $A$ 是官方羊角锤 URDF 的连杆坐标系。$T_{AH}$ 是两件网格表面的刚体拟合，保留尺度和手性。用 8 个绕手柄轴的初始角度执行双向 ICP，每轮排除距离最大的 5% 对应点。当前 `review/T_A_H.npy` 仅记录复核残差，不再应用到导出的网格或位姿。URDF 的惯性原点不能再加到几何体上。

**抓取框。** `center_m` 为手柄点云包围框中心相对 $H$ 系原点的位置。点云均值和包围框中心通常不同。`R_H_box` 的列向量是在 $H$ 系中表达的三个框轴。`size_m` 是沿框轴测得的完整边长。换系时保持同一组物理角点，避免重新取轴对齐包围框导致边长增大。[策略尺度](../dextoolbench/objects.py)按 $s=\ell/(0.04\,\mathrm m)$ 换算一次，存入 `policy_scale`。不再缩放已经带有物理尺度的 OBJ 或 URDF。

**边界复核。** 作者用去除离群点后的手柄点云极值计算包围框。深度突变处的少量误分仍可能扩大边界。另在网格顶点和 50,000 个按面积采样的表面点上复核。用环绕相机投影每个点，按毫米深度图判断可见性。渲染器截断小数，复核时使用所在深度区间的中点并允许前后各一个深度区间。只有至少 3 个视角且超过半数可见视角投票为手柄时才保留该点。结果单独保存在 `surface_check`。这项复核不改变网格或手柄坐标系。

## 分支和权重

本机工具目录为 `.cache/issue04/`，可用 `SIMTOOLREAL_VISION` 指定等价目录。两份作者源码保留在 `src/` 下。脚本在运行前检查提交和受版本控制文件的差异。模型和依赖只保存在本地。未修改 `isaac3` 的核心包。

| 模块 | 实际使用的来源 | 本机环境 |
|---|---|---|
| SAM 2 | [SimToolReal 分支 309907a](https://github.com/tylerlum/segment-anything-2-real-time/tree/309907a5099be73561eb2f8cad38055f9f55e4a6)，[sam2_hiera_large.pt](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt) 与 `sam2_hiera_l.yaml` | [sam2 包清单](../.scratch/simtoolreal-reproduction/evidence/04-sam2.txt)。Python 3.10.12，PyTorch 2.11.0+cu128。用 CUDA 12.8 编译并实测 `sam2._C` |
| SAM 3D Objects | [SimToolReal 分支 9afa095](https://github.com/tylerlum/sam-3d-objects/tree/9afa095816b2c4de7a5c3ad6a741b6d42f9fd7a3)，[Meta 发布版 2e73555](https://huggingface.co/facebook/sam-3d-objects/tree/2e73555018d2741ccd486e56c24fac41155a1dc6/checkpoints) | [sam3d 包清单](../.scratch/simtoolreal-reproduction/evidence/04-sam3d.txt)。Python 3.11.16，PyTorch 2.5.1+cu121。使用作者的外部深度接口和纹理导出，生成器及纹理采样种子均为 42 |
| 图像与深度模型 | [DINOv2 ViT-L/14 reg4](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth)、[MoGe ViT-L](https://huggingface.co/Ruicheng/moge-vitl/tree/ad326bfb61facd6c52b5a825bc1e34d7c97d9672) | 分别缓存于 `torch/hub/` 和 `hfhome/hub/`。作者的外部深度分支会调用 MoGe 做调试对照，实际输入点云来自首帧深度和内参 |

本机原 Hugging Face 登录已过期。实际下载使用附带相同 [SAM License](https://github.com/facebookresearch/sam-3d-objects/blob/main/LICENSE) 的[公开再分发包 a3dc36e](https://huggingface.co/tuandao-zenai/sam-3d-objects/tree/a3dc36e24bcbc71deabea8fd507ff070ff2c558a/checkpoints)。只取 `pipeline.yaml` 与它引用的 6 个配置、6 个权重。[核对清单](../dextoolbench/sam3d_weights.json)中，权重的 SHA-256 来自 Meta 的 LFS 元数据。配置先与 Meta 的 Git blob ID 核对，再记录 SHA-256。未使用再分发包的其他文件执行推理。没有代为登录或提交申请。

无界面入口调用作者的分割、推理、网格导出、渲染及手柄坐标系函数，省去交互选点和常驻查看器。稠密注意力使用 SDPA，稀疏注意力使用 xFormers。按[仓库的 CoACD 参数](../dextoolbench/generate_collision_meshes.py)分解 B 网格。沿用羊角锤仿真密度 $400\,\mathrm{kg/m^3}$，实际质量未测量。

[环境与编译记录](../.scratch/simtoolreal-reproduction/evidence/04-runtime.txt)列出两个分支、CUDA 扩展来源和 GPU 检查结果。[文件标识对照表](../.scratch/simtoolreal-reproduction/evidence/04-weight-sources.tsv)记录两处模型仓库中的文件标识和权重散列。工具目录约占 36 GiB，包含两个虚拟环境、源码、编译依赖和权重。该目录和 `outputs/` 由 Git 忽略。

本机的 `sam2/bin/python` 运行分割、渲染和几何检查。作者分支从 `src/segment-anything-2-real-time/checkpoints/sam2_hiera_large.pt` 读取分割权重。`sam3d/bin/python` 用于重建和射线复核。其主配置为 `checkpoints/hf/pipeline.yaml`，其余 12 个推理文件放在同一目录。重建时使用本机缓存的 DINOv2 和 MoGe。RTX 3090 上的首帧重建约用 120 秒。PyTorch 的峰值分配量约为 17.0 GiB。按秒采样的整卡占用最高为 23,331 MiB，含桌面等其他进程。

## 复查 v1

以下命令在仓库根目录执行。[输入与导出检查](../.scratch/simtoolreal-reproduction/evidence/04-audit.txt)核对了作者分支、模型文件和各阶段结果。[碰撞检查](../.scratch/simtoolreal-reproduction/evidence/04-urdf.py)使用项目的 `yourdfpy` 加载器，关闭碰撞体合并，逐件检查坐标和凸性。

```bash
D=.cache/issue04
E=.scratch/simtoolreal-reproduction/evidence
PYTHONPATH=. "$D/sam2/bin/python" "$E/04-audit.py"
scripts/isaac3.sh "$E/04-urdf.py"
MPLBACKEND=Agg PYTHONPATH=. "$D/sam3d/bin/python" "$E/04-depth.py"
MPLBACKEND=Agg PYTHONPATH=. "$D/sam3d/bin/python" "$E/04-compare.py"
PYTHONPATH=. "$D/sam2/bin/python" "$E/04-repeat.py"
PYTHONPATH=. "$D/sam2/bin/python" "$E/04-export.py"
```

[可见表面检查](../.scratch/simtoolreal-reproduction/evidence/04-depth.py)先对齐投影质心，再沿观察方向修正深度中位差。随后用每条射线的第一交点做 24 次点到平面迭代，Huber 权重的转折点为 $3\,\mathrm{mm}$。该脚本另存 `visible_check/T_C_H_visible.npy`、`first_hit.json` 和深度叠加图。[射线结果](../.scratch/simtoolreal-reproduction/evidence/04-depth.txt)和[最近点结果](../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/review/measurements.json)分开记录。

[合成手柄测试](../.scratch/simtoolreal-reproduction/evidence/04-synthetic.py)用已知直径 $24\,\mathrm{mm}$ 的圆柱检查极值误差。仅少量边缘像素误分就使点云估计宽度达到 $96.30\,\mathrm{mm}$。多视角表面复核得到 $24.00\times24.01\,\mathrm{mm}$ 的截面，详见[测试输出](../.scratch/simtoolreal-reproduction/evidence/04-synthetic.txt)。实测羊角锤的两种估计相近，未替换作者的结果。

[自动测试](../.scratch/simtoolreal-reproduction/evidence/04-tests.txt)覆盖网格、位姿、碰撞和重复执行。Python 3.12 使用项目内的测试依赖目录。`isaac3` 的 293 个包在执行前后保持一致。[重复执行记录](../.scratch/simtoolreal-reproduction/evidence/04-repeat.txt)核对各目录的文件内容、大小、文件编号和修改时间。[导出检查](../.scratch/simtoolreal-reproduction/evidence/04-export.txt)核对结果包，并在新目录解压后加载 OBJ、GLB、纹理和碰撞体。结果包不含模型权重或完整原始视频。
