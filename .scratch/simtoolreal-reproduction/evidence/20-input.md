# Issue 20 评估输入

2026-12-18。仅修复 `spatula/flat_spatula/flip_over`。保留 [09 审计](09-results.md)、[目检排除项](09-visual-rejections.json)及其他 23 个组合。这里记录评估数据。训练存档、图 7 和选模由 [20](../issues/20-figure7.md) 另行验收。

[逐帧记录](20-frames.csv) · [新旧叠图](20-flat-flip.png) · [完整回放](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b20-v1/tracking/fp-01/reprojection.mp4) · [目标位姿](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b20-v1/trajectories/world-01.json)

## 发布结果

[评估数据集 `b20-v1`](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json) 覆盖 6 类、12 件工具、24 个组合，共 12,739 帧和 958 个目标。清单的 SHA-256 为 `83907479f7239bdb9c16ebb61a0849fccf300b233e05d0b07666291e8cb99e92`。清单内的 `work_path` 相对于 `/home/daisy/Desktop/simtoolreal/outputs/reproduction`。

[发布后复核](20-release-check.json)逐项比对两个清单。23 个组合的整条记录与 `b09-v1` 完全一致。两份清单引用的 691 个不同文件均与散列一致。用 `resolve_inputs` 读取全部 24 套工具、抓取框和目标位姿。重复发布时原入口拒绝覆写。重复细化和导出前后，新版目录下 2,273 个文件的散列不变。原入口复查 `b09-v3` 时仍报告 `failed_visual_review`。

正式导出后才在审计中与官方位姿对照。沿用第 09 号任务的网格刚体拟合，位置差中位数从 $18.93\,\mathrm{mm}$ 降到 $12.15\,\mathrm{mm}$，旋转差中位数从 $6.45^\circ$ 降到 $5.43^\circ$。这个坐标变换仅用于对照。

## 测试入口

- 通过相机系跟踪入口 `refine_track` 重放已知几何、掩码和深度，检查位姿的方向、尺度和时间顺序。合成样本不能验证真实遮挡下的精度。
- 通过版本化的 `refine_tracking` 和 `reprocess_official export` 检查来源绑定、拒绝复写、完整重投影和目标采样。散列只能确认文件一致。
- 通过 `official_b_release` 复核 24 个组合及既有目检排除项。逐帧检查平锅铲翻面的原始 RGB-D、掩码和网格轮廓，保留遮挡与重建误差。不据此判断策略表现。

## 修复方法

保留 `b09-v3` 的 565 对原始 RGB-D、相机内参、SAM 2 掩码和 FoundationPose 输出。沿用 `serve_plate/b09-v2` 的完整网格、纹理、碰撞体和抓取框。新建 `b20-v1`。逐项核对输入散列后，仅修正刚体位姿 $T_{C\leftarrow H}$。复用 B 阶段的配准与跟踪，未读取官方位姿或目标来生成候选、调整权重或选帧。

从原始第 200 帧开始，按两个时间方向[逐帧细化](../../../dextoolbench/refine_poses.py)。在当前图像中投影两种初值，分别来自本帧的 FoundationPose 和相邻已细化帧。用 $s=\mathrm{IoU}/(1+\frac{e}{15\,\mathrm{mm}})$ 比较，其中 $e$ 是重叠区有效深度绝对差的中位数。若本帧得分超过相邻帧的 $1.1$ 倍，选本帧。第 197、198、200、242、243、244 帧使用 FoundationPose 初值，含配准帧。

每帧用完整网格的第一交点求解 10 次刚体增量。联合拟合可见轮廓与网格轮廓的双向距离、深度点到网格切平面的距离，并约束相邻位姿的变化。掩码外实测深度比网格近 $20\,\mathrm{mm}$ 以上时，拟合不使用这个被遮挡的轮廓点。缺少观测或已标记失跟时停止。未插值、删帧或更改原有回放检查。原始运行和细化参数写在[相机位姿文件](/home/daisy/Desktop/simtoolreal/outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b20-v1/tracking/fp-01/poses.json)。

[21 次 CPU 试跑](20-trials.csv)全部保留在[诊断目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/90/)。试跑 01–07 对比轮廓及深度权重，08–14 增加相邻帧约束，15–20 比较带符号距离和双向匹配。试跑 03 的深度差较小，但最大相邻位移达 $38.28\,\mathrm{mm}$。试跑 15 的部分握柄投影在手掌内终止。最终采用试跑 21，沿用 18 的双向匹配并排除前景遮挡。用提交 `42be4a8` 正式运行，合并集成分支后再复算。两次的 565 个相机位姿均与试跑 21 逐值一致。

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
- 拟合后再从原始 RGB 灰度图提取 [Canny 边缘](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/90/edge_examples.png)。在同一条带内，逐列取投影最上和最下的点，计算到最近亮度边缘的距离。原 20 帧逐帧改善，距离中位数从 $8.39$ 降至 $1.20$ 像素。全序列从 $3.60$ 降至 $2.00$ 像素。394 帧改善，43 帧相同，128 帧变差。第 555 帧从 $4.30$ 增至 $9.79$ 像素。该帧的铲端投影偏短，暗背景中的铲面上边缘也没有被连续检出。
- 第 197–201 帧宽面转向相机。最大相邻旋转发生在第 198 到 199 帧，为 $13.40^\circ$。第 228–251 帧铲面逐渐侧转，再露出另一面。第 241 帧最小 IoU 为 0.390。把同一位置和柄轴的网格再绕局部 $x$ 轴转 $180^\circ$，565 帧的 IoU 均降低，深度差中位数均增大。此对照支持当前朝向。相同掩码和深度也用于拟合，不能据此给出独立三维真值误差。
- 第 252–377 帧铲面随手下移。第 378–461 帧工具靠近锅沿和食物。第 458 帧掩码延伸到铲端前方的黑锅。第 462–564 帧铲面离开锅面。握柄和铲端投影在部分帧仍比实物短。回放能核对动作，无法确认每个接触点。
- 重叠区共 1,883,236 个有效像素，其中 21,611 个的绝对深度差仍大于 $100\,\mathrm{mm}$。第 242 帧铲面接近侧视。1,043 个有效像素中有 97 个超过此值。这 97 个像素的实测深度中位数为 $2.105\,\mathrm{m}$，网格深度中位数为 $0.811\,\mathrm{m}$。该帧全部有效像素的绝对深度差第 95 百分位为 $1.270\,\mathrm{m}$。所有数值均保留。
- 沿用 B 阶段的离线外参和 $30\,\mathrm{Hz}$ 估计时间。首帧深度测得支撑面高度为 $0.5251\,\mathrm{m}$。第 112 和 113 帧工具原点相对支撑面高度分别为 $99.84\,\mathrm{mm}$ 和 $102.74\,\mathrm{mm}$。保留起始位姿，按原规则从首次超过 $100\,\mathrm{mm}$ 的第 113 帧开始，以 $3\,\mathrm{Hz}$ 取到第 563 帧。第 112 帧接近阈值，起点对高度误差敏感。

![依次为原图、旧版、新版和深度残差。青线为 SAM 2 掩码，橙线为网格。绿色表示深度绝对差小于 30 毫米，红色表示原始深度较远，蓝色表示原始深度较近。](20-flat-flip.png)

## 测试结果

先用合成薄板检查光轴跳变、两向跟踪、遮挡和快速移动。另检查丢帧、错误时间或单位、版本混用、文件链接和覆写。合并集成分支 `f41f571` 后，`./scripts/isaac3.sh -m pytest -q dextoolbench/tests` 通过 287 项，保留 5 条 OmegaConf 既有警告。[测试日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/90/merged-dextoolbench-pytest.log) · [合并后位姿复算](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/90/merged-pose-repeat.log)

## 复核命令

在集成仓库根目录运行。用原仓库的绝对路径读取 B 工作副本，保留清单中已固定的路径。执行[逐帧复核](20-review.py)和[发布后检查](20-check-release.py)时只读数据。

```bash
E=.scratch/simtoolreal-reproduction/evidence
R=/home/daisy/Desktop/simtoolreal
B="$R/outputs/reproduction"
PY="$HOME/.venvs/isaac3/bin/python"
TASK=spatula/flat_spatula/flip_over
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export PYTHONPATH="$R/.cache/issue04/test-deps:$PWD" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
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
