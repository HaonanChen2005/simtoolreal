# Issue 20 评估输入

2026-12-18。仅修复 `spatula/flat_spatula/flip_over`。保留 [09 审计](09-results.md)、[目检排除项](09-visual-rejections.json)及其他 23 个组合。这里记录评估数据。训练存档、图 7 和选模由 [20](../issues/20-figure7.md) 另行验收。

[逐帧记录](20-frames.csv) · [新旧叠图](20-flat-flip.png) · [完整回放](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b20-v1/tracking/fp-01/reprojection.mp4) · [目标位姿](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b20-v1/trajectories/world-01.json)

## 测试入口

- 通过相机系跟踪入口 `refine_track` 重放已知几何、掩码和深度，检查位姿的方向、尺度和时间顺序。合成样本不能验证真实遮挡下的精度。
- 通过版本化的 `refine_tracking` 和 `reprocess_official export` 检查来源绑定、拒绝复写、完整重投影和目标采样。散列只能确认文件一致。
- 通过 `official_b_release` 复核 24 个组合及既有目检排除项。逐帧检查平锅铲翻面的原始 RGB-D、掩码和网格轮廓，保留遮挡与重建误差。不据此判断策略表现。

## 修复方法

保留 `b09-v3` 的 565 对原始 RGB-D、相机内参、SAM 2 掩码和 FoundationPose 输出。沿用 `serve_plate/b09-v2` 的完整网格、纹理、碰撞体和抓取框。新建 `b20-v1`。逐项核对输入散列后，仅修正刚体位姿 $T_{C\leftarrow H}$。复用 B 阶段的配准与跟踪，未读取官方位姿或目标来生成候选、调整权重或选帧。

从原始第 200 帧开始，按两个时间方向[逐帧细化](../../../dextoolbench/refine_poses.py)。在当前图像中投影两种初值，分别来自本帧的 FoundationPose 和相邻已细化帧。用 $s=\mathrm{IoU}/(1+\frac{e}{15\,\mathrm{mm}})$ 比较，其中 $e$ 是重叠区有效深度绝对差的中位数。若本帧得分超过相邻帧的 $1.1$ 倍，选本帧。第 197、198、200、242、243、244 帧使用 FoundationPose 初值，含配准帧。

每帧用完整网格的第一交点求解 10 次刚体增量。联合拟合可见轮廓与网格轮廓的双向距离、深度点到网格切平面的距离，并约束相邻位姿的变化。掩码外实测深度比网格近 $20\,\mathrm{mm}$ 以上时，拟合不使用这个被遮挡的轮廓点。缺少观测或已标记失跟时停止。未插值、删帧或更改原有回放检查。原始运行和细化参数写在[相机位姿文件](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b20-v1/tracking/fp-01/poses.json)。

[21 次 CPU 试跑](20-trials.csv)全部保留在[诊断目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/90/)。试跑 01–07 对比轮廓及深度权重，08–14 增加相邻帧约束，15–20 比较带符号距离和双向匹配。试跑 03 的深度差较小，但最大相邻位移达 $38.28\,\mathrm{mm}$。试跑 15 的部分握柄投影在手掌内终止。最终采用试跑 21，沿用 18 的双向匹配并排除前景遮挡。以提交 `42be4a8` 再运行一次，565 个相机位姿与试跑 21 逐值一致。

## 回放与目检

重新渲染新旧两版的每一帧，所有深度和轮廓统计均与各自的运行记录逐值一致。逐帧查看[14 张回放叠图](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/90/recheck/)。下表按第 09 号任务的原定义使用未加权的有效重叠区域。

| 检查项 | `b09-v3` | `b20-v1` |
| --- | ---: | ---: |
| 全序列 IoU 中位数 | 0.532 | 0.583 |
| 逐帧深度差中位数的中位数 | $7.25\,\mathrm{mm}$ | $3.89\,\mathrm{mm}$ |
| 逐帧深度差中位数的最大值 | $130.01\,\mathrm{mm}$ | $14.22\,\mathrm{mm}$ |
| 逐帧深度差中位数超过 $100\,\mathrm{mm}$ 的帧数 | 20 | 0 |
| 原 20 帧的铲面中部覆盖率中位数 | $30.8\%$ | $87.9\%$ |
| 相邻帧最大位移 | $49.49\,\mathrm{mm}$ | $5.34\,\mathrm{mm}$ |
| 首个抬升目标的帧号 | 120 | 113 |
| 目标数 | 45 | 46 |

- 第 0–90 帧可见手指逐渐遮挡握柄。第 101、117、132、137 帧的铲板均恢复宽面。第 113–123 和 136–144 帧对应先前的 20 个异常帧。新版在这 20 帧的深度差中位数最高为 $11.53\,\mathrm{mm}$。铲面始终位于左端，取可见工具水平跨度从左起 $10\%$ 至 $31\%$ 的条带，以网格覆盖的掩码像素数除以条带内掩码像素数。
- 第 197–201 帧宽面转向相机。最大相邻旋转发生在第 198 到 199 帧，为 $13.40^\circ$。第 228–251 帧铲面逐渐侧转，再露出另一面。第 241 帧最小 IoU 为 0.390。把同一位置和柄轴的网格再绕局部 $x$ 轴转 $180^\circ$，565 帧的 IoU 均降低，深度差中位数均增大。此对照支持当前朝向。相同掩码和深度也用于拟合，不能据此给出独立三维真值误差。
- 第 252–377 帧铲面随手下移。第 378–461 帧可见食物和锅沿局部遮挡铲端。第 462–564 帧铲面离开锅面。握柄和铲端投影在部分帧仍比实物短。回放能核对动作，无法确认每个接触点。
- 重叠区共 1,883,236 个有效像素，其中 21,611 个的绝对深度差仍大于 $100\,\mathrm{mm}$。第 242 帧铲面接近侧视。1,043 个有效像素中有 97 个超过此值。这 97 个像素的实测深度中位数为 $2.105\,\mathrm{m}$，网格深度中位数为 $0.811\,\mathrm{m}$。该帧全部有效像素的绝对深度差第 95 百分位为 $1.270\,\mathrm{m}$。所有数值均保留。
- 沿用 B 阶段的离线外参和 $30\,\mathrm{Hz}$ 估计时间。首帧深度测得支撑面高度为 $0.5251\,\mathrm{m}$。第 112 和 113 帧工具原点相对支撑面高度分别为 $99.84\,\mathrm{mm}$ 和 $102.74\,\mathrm{mm}$。保留起始位姿，按原规则从首次超过 $100\,\mathrm{mm}$ 的第 113 帧开始，以 $3\,\mathrm{Hz}$ 取到第 563 帧。第 112 帧接近阈值，起点对高度误差敏感。

![依次为原图、旧版、新版和深度残差。青线为 SAM 2 掩码，橙线为网格。绿色表示深度绝对差小于 30 毫米，红色表示原始深度较远，蓝色表示原始深度较近。](20-flat-flip.png)

## 复核命令

在集成仓库根目录运行。用原仓库的绝对路径读取 B 工作副本，保留清单中已固定的路径。执行[逐帧复核](20-review.py)和[发布后检查](20-check-release.py)时只读数据。

```bash
E=.scratch/simtoolreal-reproduction/evidence
R=/home/daisy/Desktop/simtoolreal
B="$R/outputs/reproduction"
PY="$HOME/.venvs/isaac3/bin/python"
TASK=spatula/flat_spatula/flip_over
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
./scripts/isaac3.sh "$E/20-review.py" --root "$B" --out "$(mktemp -d)/review"
./scripts/isaac3.sh "$E/20-check-release.py" --root "$B"
```

下列命令记录首次生成过程。`fork-vision` 和全量发布从原仓库加载第 09 号任务保留的程序与原件。新细化入口从本分支运行。已有同名版本会拒绝复写。若要再次生成，使用新版本号并另存[版本映射](20-versions.json)，保留旧文件。

```bash
PYTHONPATH="$R" "$PY" -P -m dextoolbench.reprocess_official fork-vision \
  --root "$B" --task "$TASK" --from-version b09-v3 --version b20-v1
PYTHONPATH="$R" "$PY" -P -m dextoolbench.reprocess_official parts \
  --root "$B" --task "$TASK" --version b20-v1 \
  --asset-task spatula/flat_spatula/serve_plate --asset-version b09-v2
./scripts/isaac3.sh -m dextoolbench.refine_poses \
  --root "$B" --task "$TASK" --from-version b09-v3 --version b20-v1
./scripts/isaac3.sh -m dextoolbench.reprocess_official export \
  --root "$B" --task "$TASK" --version b20-v1
PYTHONPATH="$R" "$PY" -P -m dextoolbench.official_b_release \
  --root "$B" --version-map "$E/20-versions.json" --publish b20-v1
```
