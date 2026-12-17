# B 阶段 DexToolBench 数据

[Issue 09](../.scratch/simtoolreal-reproduction/issues/09-official-set.md) · [ADR-0004](adr/0004-reprocess-official-demonstrations.md) · [首例闭环](../.scratch/simtoolreal-reproduction/issues/08-hammer-loop.md)

## 输入和工具资产

[官方任务目录](../dextoolbench/metadata.py)列出 6 类、12 件工具实例，每件工具有两个动作。[官方数据审计](../.scratch/simtoolreal-reproduction/evidence/09-official.py)核对样本包与解压件、原始位姿与随仓库发布的目标、视觉与碰撞网格、抓取框尺度及场景。官方帧、掩码、位姿、目标和资产保留原样。B 的工作副本只包含原始 RGB-D 和内参。

从 Stanford 下载 [24 个固定来源](../.scratch/simtoolreal-reproduction/evidence/09-sources.tsv)。下载器会续传已有的部分归档，再校验大小和 CRC。已发布的归档与解压目录原样保留。

```bash
E=.scratch/simtoolreal-reproduction/evidence
PY="$HOME/.venvs/isaac3/bin/python"
PYTHONPATH=. "$PY" "$E/09-fetch.py" --workers 4
PYTHONPATH=. "$PY" "$E/09-official.py"
```

[提示点](../dextoolbench/prompts/issue09/)来自每段原始首帧的可见工具。原始首帧文件的 SHA-256 与提示点保存在同一记录。桌面区域以像素记载。预览用的抬起帧是人工选取的示例，实际截取由实测深度和位姿判定。

每段演示重新分割整件工具并独立跟踪。每件工具从其中一段演示重建米制网格、抓取区域和碰撞体。同一件工具的另一段演示可引用这份 B 资产。引用记录固定重建来源、视觉网格、纹理、碰撞体和抓取框的散列。跟踪仍使用当前演示的相机内参、RGB-D 和首帧掩码。通过重投影检查同一资产是否适合两段演示。羊角锤使用 [Issue 04 的 v1 网格](reproduction_mesh.md)。

其余工具保留部位分割建立的独立手柄坐标系。对照时，审计可以用刚体拟合把 B 位姿换到官方工具系，另列对照残差。拟合不写入 B 网格、抓取框、跟踪位姿或目标序列。

## 处理一个组合

从仓库根目录运行。以羊角锤横挥为例，四步分别准备数据并分割、绑定同一件羊角锤的 B 资产、生成相机系位姿及回放、导出世界系目标。

```bash
PY="$HOME/.venvs/isaac3/bin/python"
TASK=hammer/claw_hammer/swing_side
ASSET=hammer/claw_hammer/swing_down
"$PY" -m dextoolbench.reprocess_official vision --task "$TASK" --asset-task "$ASSET"
"$PY" -m dextoolbench.reprocess_official parts --task "$TASK" --asset-task "$ASSET"
"$PY" -m dextoolbench.reprocess_official track --task "$TASK"
"$PY" -m dextoolbench.reprocess_official export --task "$TASK"
```

重建工具资产的演示执行 `vision` 与 `parts` 时省略 `--asset-task`。`vision` 会生成网格环绕图。先查看 `orbit/rgb/frame_0000.png`，再把握持段和工具头各自的两个提示点写到提示点文件。然后执行 `parts`。负责独立重建的演示默认使用 `b09-v1`，沿用的羊角锤向下挥动使用 `v1`。参见[重建参数和依赖](reproduction_mesh.md)。

调整部位标注时，可在同一任务上执行 `fork-vision --from-version b09-v1 --version b09-v2`。该步骤核对两版的原始 RGB-D 散列，复制一致的整件工具掩码、网格重建和环绕视图，并在新记录中固定旧版来源。再从 `parts` 继续。

平板擦和平锅铲的部位掩码出现错分。处理时在 SAM 2 整件掩码内，用观测到的握持端和工作端确定分割平面。带柄板擦与蓝刷则保留 SAM 2 部位掩码，再按原始演示中的握持范围裁出抓取区域。平面、观测帧和掩码散列随结果保存。[目检记录](../.scratch/simtoolreal-reproduction/evidence/09-visual-review.md)

显存不足可用新版本重跑 `vision --bake-view-size 512`。此参数缩小纹理烘焙使用的视图，保留重建网格和输出纹理尺寸。跟踪时可用 `track --render-batch-size 32` 分批渲染候选位姿。原始候选数、顺序、完整网格和评分方法均保留。实际参数记录在各自的重建或跟踪清单。

首帧配准失稳时，可在新版本的提示点文件中指定视野较清楚的 `registration_frame`。跟踪从该帧向前和向后执行，再按原始帧号保存。可用 `tracking_iterations` 调整每步的精化次数，也可用 `registration_candidates` 根据独立掩码和实测深度复核 FoundationPose 的前若干个配准候选。位姿文件记录所用帧、掩码散列和候选评分。

外参沿用 [Issue 06 核对的离线矩阵和历史修正](reproduction_trajectory.md)，状态为 `official_comparison`。每段演示用首帧深度计算实际支撑面高度，记录深度覆盖、平面倾角和高度分位数。每段先保留起始位姿，再从工具原点首次高出支撑面 $0.10\,\mathrm{m}$ 的时刻起按 $3\,\mathrm{Hz}$ 选取目标。按 $30\,\mathrm{Hz}$ 估算原始帧的相对时间。官方原件未提供独立标定和采集时间戳。

## 核对与固定版本

```bash
"$HOME/.venvs/isaac3/bin/python" -m dextoolbench.official_b_release
"$HOME/.venvs/isaac3/bin/python" -m dextoolbench.official_b_release --task hammer/claw_hammer/swing_side
"$HOME/.venvs/isaac3/bin/python" -m dextoolbench.official_b_release --publish b09-v1
```

审计将世界系位姿逆变换到机器人系和相机光学系，核对三系位置、朝向、起点、首个抬升目标、采样时间和回放帧数。用评估入口核对网格、碰撞体、抓取框和目标能作为同一组选用。报告逐任务给出与官方机器人位姿的位置和朝向差、官方与 B 目标数、抓取框尺寸、碰撞体数量、URDF 质量、重投影交并比和深度偏差。位置和角度也是两套网格及其局部坐标差异的结果。对称形状的绕轴角差需要结合重投影判断。

新跟踪记录固定回放、逐帧检查数据和预览帧的散列。审计解码实际回放并统计可读帧数。对早期只有位姿散列的羊角锤记录，[回放核对脚本](../.scratch/simtoolreal-reproduction/evidence/09-replay-binding.py)用同一组位姿、掩码和网格重渲染，再逐文件核对散列。

抓取框保留其在工具系中的中心和三根轴。当前评估入口向原版策略传入三条边长除以 $0.04\,\mathrm{m}$ 得到的尺度。审计同时记录中心和轴向，供检查抓取区域与策略输入之间的差异。

`--publish` 在全套 24 项通过检查后写入 `outputs/reproduction/B/datasets/`。`--snapshot` 可固定含失败项的审计结果，写入 `outputs/reproduction/B/audits/`。两种清单都记录实际使用的文件和散列，并保护已有的同名版本。用 `--version-map` 指定逐任务的版本。审计自动读取[已记录的目检排除项](../.scratch/simtoolreal-reproduction/evidence/09-visual-rejections.json)。可用 `--visual-rejections` 增补按版本记录的排除项。

```bash
E=.scratch/simtoolreal-reproduction/evidence
"$HOME/.venvs/isaac3/bin/python" -m dextoolbench.official_b_release \
  --version-map "$E/09-versions.json" \
  --snapshot b09-v1
```

依据本阶段的回放确认输入后，再由 [Issue 21](../.scratch/simtoolreal-reproduction/issues/21-sim-eval.md) 进行正式策略评估。
