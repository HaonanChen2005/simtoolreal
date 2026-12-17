# Issue 25　自录演示离线处理证据

2026-12-18 · [任务](../issues/25-local-poses.md) · [C 阶段录制契约](../../../docs/reproduction_c_recordings.md) · [处理与交付](../../../docs/reproduction_c_processing.md)

## 实录验收

现场交付和验收均为 **0/24**。原仓库的 `outputs/reproduction/C/raw/` 为空。[Issue 24](24-recordings.md) 尚未交付本项目 24 个组合的实录。未使用 B 演示、官方位姿或其他工具的录制填补。未连接相机、机器人、驱动或控制节点。

## 诊断输入与方法

[合成输入生成器](25-synthetic.py) 用针孔投影生成 24 帧带深度的组合长方体双面锤，图像尺寸为 $640\times480$。工具先静置，再上升和下降。源时间间隔不等，最大为 $74\,\mathrm{ms}$。受测路径与实录相同，因此元数据采用 Issue 24 的相机格式。序列号为 `NO-CAMERA`，时钟为 `synthetic`，批次为 `diagnostic-only`，`diagnostic_only=true`。图像、时间和标定均为合成输入，不能衡量现场精度。

在独立产物目录 `/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/25/` 重建。首轮调试发现，跟踪后只修改抓取框中心时，原有的网格散列不足以发现不一致。加入完整资产及部位记录的散列后，以全新合成输入和版本 `diag-v3` 复跑。初始调试目录 `diagnostic/` 保留供排查。复核只使用 `final-diagnostic/`。

整件提示点为 $(242,241)$ 和 $(417,226)$。环绕图握持段正点为 $(397,110)$，负点为 $(400,256)$。工作端正点为 $(401,411)$，负点为 $(396,111)$。使用真实 SAM 2、SAM 3D Objects、部位分割、CoACD 和 FoundationPose。纹理烘焙视图边长为 $512$ 像素。跟踪按每批 32 个候选渲染，以独立深度和掩码复核前 12 个配准候选。配准起点为第 0 帧，目检抬起帧为第 15 帧。

合成相机向下观察。旋转 $R_{RC}=\operatorname{diag}(1,-1,-1)$，平移 $(0.13,-0.21,1.00)\,\mathrm m$。机器人到世界的旋转为绕 $+z$ 轴转 $90^\circ$，平移为 $(0.21,0.18,0.45)\,\mathrm m$。桌面高度为 $0.45\,\mathrm m$。因而 $z_{WH}-z_{\rm table}=1\,\mathrm m-z_{CH}$。检查位姿逆变换、起始帧、首次越过 $0.10\,\mathrm m$ 的时刻和 $3\,\mathrm{Hz}$ 时间网格上的最近帧。未套用官方位置修正。

## 复跑

从仓库根目录运行。为每次诊断选择空的新目录。第一条命令生成诊断输入和 `vision.json`。完成 `vision` 后用新的环绕首帧选点。[本次提示点](25-diagnostic-prompts.json) 只适用于本次文件散列。即使使用相同的合成输入和随机种子，两次重建的纹理和顶点数也可能不同。

```bash
E=.scratch/simtoolreal-reproduction/evidence
export SIMTOOLREAL_VISION=/home/daisy/Desktop/simtoolreal/.cache/issue04
export SIMTOOLREAL_TRACKER=/home/daisy/Desktop/simtoolreal/.cache/issue05
D=/path/to/new-diagnostic
REC=$(./scripts/isaac3.sh "$E/25-synthetic.py" "$D")
LOCAL=(./scripts/isaac3.sh -m dextoolbench.reprocess_local --recording "$REC" --version diag-v3)
flock /tmp/simtoolreal-spec-gpu.lock "${LOCAL[@]}" vision --bake-view-size 512 --prompts "$D/vision.json"
# 复核环绕图，按处理文档补全部位提示点，另存到 "$D/parts.json"。
flock /tmp/simtoolreal-spec-gpu.lock "${LOCAL[@]}" parts --prompts "$D/parts.json"
flock /tmp/simtoolreal-spec-gpu.lock "${LOCAL[@]}" track --lift-frame 15 --render-batch-size 32 --registration-candidates 12
"${LOCAL[@]}" export
"${LOCAL[@]}" verify
```

## 诊断结果

原始合成导出包包含 52 个文件。封存后逐文件检查，内容相同，文件相互独立。原仓库与集成工作区的 C 原件目录均无合格录制。此诊断仅在上面指定的独立目录运行。

[诊断数值与散列](25-diagnostic.json) · [首帧](25-review-0000.png) · [抬起帧](25-review-0015.png) · [末帧](25-review-0023.png)

- 24 张整件掩码、120 张手柄掩码、120 张工作端掩码均非空。完整手柄系网格含 102,736 个顶点、182,240 个三角面，外形尺寸约 $296.12\times41.09\times140.90\,\mathrm{mm}$。抓取框边长为 $115.15\times40.68\times39.51\,\mathrm{mm}$。
- CoACD 生成 4 个凸碰撞体。按既有检查方法，从凸体表面采样的 5,000 个点到视觉网格的最大距离为 $14.4\,\mathrm{mm}$。整体轴对齐包围盒的边界最大差为 $1.57\,\mathrm{mm}$。两种检查量不同。接触与实际抓取仍需另外检查。
- 24 个位姿均通过重投影筛查。全段交并比中位数为 $0.901$，逐帧深度绝对误差中位数的中位数为 $4.31\,\mathrm{mm}$。三帧的白框均覆盖蓝色握持段，红色 $+x$ 指向锤头，蓝色 $+z$ 朝图像上方，绿色 $+y$ 接近光轴方向。双面锤近似对称，轮廓不能证明绕柄转角准确。
- 第 7、8 帧离台高度分别为 $90.79$、$105.06\,\mathrm{mm}$。首个目标取第 8 帧。目标帧为 $8,14,20$，源时刻为 $0.451,0.778,1.136\,\mathrm{s}$。ffprobe 解码的 24 个播放时间与诊断输入时间逐一相等。首帧保留为起始位姿，末帧完整保留在位姿与回放中。
- `resolve_inputs` 以 `z_offset=0` 核对本次 URDF、抓取框和目标序列。该入口读到同一完整视觉网格、4 个碰撞体和 3 个目标。此处只检查输入兼容性。没有运行策略或真机闭环。

| 目检帧 | 相对时间（秒） | 高出台面（毫米） | 轮廓 IoU | 深度绝对误差中位数（毫米） |
|---:|---:|---:|---:|---:|
| 0 | 0.000 | 27.70 | 0.906 | 3.07 |
| 15 | 0.834 | 188.31 | 0.893 | 4.67 |
| 23 | 1.311 | 93.13 | 0.901 | 4.45 |

## 回归与只读复查

```bash
OUT=/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/25
export SIMTOOLREAL_C_DIAGNOSTIC="$OUT/final-diagnostic/C/raw/hammer/mallet_hammer/swing_down/synthetic-01"
./scripts/isaac3.sh -m dextoolbench.reprocess_local verify --recording "$SIMTOOLREAL_C_DIAGNOSTIC" --version diag-v3
export PYTHONPATH=/home/daisy/Desktop/simtoolreal/.cache/issue04/test-deps
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
./scripts/isaac3.sh -m pytest -q dextoolbench/tests simtoolreal_shared/tests
```

跟踪和轨迹导出代码为 `ade1031`，运行记录中的相关源文件均无未提交更改。完成后合并集成版本 `5ec9d45`，包含 B 阶段平锅铲的修正版本 `eb3dbd7`。源录制、跟踪、位姿精化、选帧及 C 处理共 137 项测试通过。另有 495 帧可变间隔视频测试，逐帧检查实际播放时间。隔离副本分别改动抓取框、碰撞体、跟踪视频或抬起帧检查图，导出或复查均拒绝错误输入。

复核命令执行前后，比较原件和派生目录中 664 个文件的 SHA-256、字节数和修改时间，均无变化。以 `isaac3` 加载现有的独立测试依赖执行全套离线回归，366 项通过，保留 5 条 OmegaConf 警告。[全套日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/25/pytest-final-all.log)

额外使用系统 Python 时，系统 OpenCV 与用户环境的 NumPy 二进制接口不兼容。将 `refine_poses` 的 OpenCV 与投影库导入放到需要视觉计算的函数中，未改精化算法、权重或系统依赖。系统 Python 的同一测试目录中 180 项通过、78 项跳过，保留 9 条数组转换警告。实测视觉流程使用项目独立环境。[系统 Python 日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/25/pytest-final-system.log)
