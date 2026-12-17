# 图 7 的第 10 轮和第 16 轮

2026-12-18　[任务 20](../issues/20-figure7.md) · [评估和复查命令](../../../docs/checkpoint_evaluation.md) · [第 10 轮逐项结果](21-e10.md) · [恢复记录核对](20-restart.json)

新版评估增加自动复位前的终止帧。见[同一新版代码下第 10、16、200 轮的完整对照](20-figure7-v2.md)。本文保留首轮评估及其复查方法。

## 两个早期存档的结果

原始平均回合奖励从 $-2.292584$ 回升至 $0.889829$。两次评估的平均任务进度均为 $0.273297\%$，完整轨迹成功率均为 $0\%$。每项各测一次，两个存档合计 48 次，全部超时。

![图 7 早期结果。左图是第 1 至 16 轮的原始平均回合奖励。右图是第 10 轮和第 16 轮的平均任务进度，两点均为 0.273297%。](20-figure7.png)

每个存档只有带柄板擦的两项到达了首个目标。擦笑脸为 $1/30$，擦字母 C 为 $1/31$，其他 22 项为 0。两次到达都发生在第 0 步零动作预热时，距离分别为 $11.586$ 和 $10.437\,\mathrm{mm}$。保留原始进度。策略动作开始后，两份存档均未再到达任何目标。图中的两点不能证明策略已经学会抓取或操作。

[16 轮奖励和容差](20-e10-e16-epochs.csv) · [48 次逐项结果](20-e10-e16-trials.csv) · [第 10 轮原始报告](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/e000010/campaign.json) · [第 16 轮原始报告](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/e000016/campaign.json) · [原始图表与散列](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/figure7-e000010-e000016/figure7.json)

[逐项复核](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/e10-e16-check.txt)从原始文件重算两轮的目标数、到达时点、策略步数和平均进度。每轮 $14\,378$ 个策略步，平均用时 $9.984722\,\mathrm s$。固定评估版本与更新后的读取器分别生成了[首版图像](20-figure7-original.png)和两张 CSV。三份文件各自逐字节一致。为让接近零刻度的两个点便于辨认，[标注版](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/figure7-e000010-e000016-labeled/figure7.json)标出实际进度和预热说明。两版均保留完整纵轴，数据点和两张 CSV 相同。仓内 CSV 副本只将换行符转成 LF，逐字段核对一致。

## 训练分支与计数

[初次启动](17-train.md)没有完成一轮训练。第 2 次启动 `m6s-20261218-02` 从零训练。第 10 轮写入最佳存档，随后又完成了 21 轮，但未保存这 21 轮的权重。第 3 次启动 `m6s-20261218-03` 从[第 10 轮的只读副本](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-02/verified/epoch-000010-best/m6s-20261218-02/verified.json)恢复。第 16 轮写入[新的最佳存档](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-03/verified/epoch-000016-best/m6s-20261218-03/verified.json)。第 3 次启动[继续完成 32 轮](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-03/0_m6s_wuji_sapg/epochs.jsonl)，第 43 轮因[显存不足](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-03-monitor/console.log)中断。

- 两个候选都属于 `m6s-20261218-02`。图中第 1 至 10 轮取自该次启动，第 11 至 16 轮取自第 3 次启动。保留[第 2 次启动的第 11 至 31 轮](17-attempt02-epochs.jsonl)，不并入恢复后的分支。第 3 次启动的第 17 至 42 轮晚于本次选取的最后一个评估点。
- 评估所用的第 10 轮存档与恢复所用的独立副本逐字节一致。第 3 次启动的清单和恢复记录都指向该副本。从文件重算的 11 项状态散列与[恢复前后的记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-03/0_m6s_wuji_sapg/restore-state.jsonl)逐项相同。第 13 和第 16 轮的日志均能还原该分支。第 13 轮只做 CPU 预检。恢复时重新开始仿真回合，不保证继续中断时的接触或随机序列。
- 每轮采集 $24\,576\times16=393\,216$ 次环境交互。第 $e$ 轮的训练日志使用轮初计数 $(e-1)\times393\,216$，两幅图使用轮末存档计数 $e\times393\,216$。不计复用样本、物理子步及评估中的预热和策略步。原始平均回合奖励来自参数更新前的采样。存档保存更新后的权重。第 1 轮没有完成回合，奖励留空。第 11 轮原始奖励值与第 10 轮相同。

| 训练轮次 | 启动 | 轮初计数 | 轮末计数 | 原始平均回合奖励 | 课程配置容差 |
|---:|:---:|---:|---:|---:|---:|
| 10 | 02 | 3,538,944 | 3,932,160 | −2.292584 | $0.075\,\mathrm m$ |
| 11 | 03 | 3,932,160 | 4,325,376 | −2.292584 | $0.075\,\mathrm m$ |
| 16 | 03 | 5,898,240 | 6,291,456 | 0.889829 | $0.075\,\mathrm m$ |

[TensorBoard 逐项对照](20-tensorboard.txt)核对了两次启动的全部 63 条轮次记录和 62 条回合奖励。两次启动中相同的横坐标分别按运行编号核对。原文件中没有补零或删除重复轮次。

## 对照条件与复核

[第 10 轮命令](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/e000010.launch)和[第 16 轮命令](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/e000016.launch)使用同一份无本地改动的评估程序 `1f69a04493fdf0c8e881622107d860bcfc0ebcc3`。两次的 Hydra 配置、机器人 USD、模型参数、`b20-v1` 清单和全部 24 条目标序列的 SHA-256 一致，共 958 个目标。每项运行一次，种子 42，条件值 0。仿真以四对关键点的最大距离 $d\leq0.015\,\mathrm m$ 为到达判据。训练课程容差不参与评分。

| 轮次 | 存档 SHA-256 | 试验计划 |
|---:|---|---|
| 10 | `6ec31d6297f39b944e0e7fda4367a38e42c9a2c3585040095eb434fddabf1dc1` | [计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/e000010/plan.json) |
| 16 | `b071e0eeed1443c50acfb1add259ba0ca50419d53620c7a72ba5e8439f2deae8` | [计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/e000016/plan.json) |

[复跑脚本](20-campaign.py)从原命令提取参数，每次只改配置和权重的路径、评估编号及输出目录。脚本先核对原命令、代码、归档清单、训练记录及父存档，再由固定版本执行。当前[图 7 读取器](../../../dextoolbench/figure7.py)复查恢复方式和来源。对照试验只改动第 13 轮的隔离副本，把恢复方式改成仅加载权重并更新清单。旧版预检仍接受，当前[复核已拒绝该副本](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/20-actual-binding.txt)。[原始第 13 轮归档的预检](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/e13-real-preflight.json)通过。

## 动作复算与操作表现

[第 10 轮回放核对](20-e000010.json) · [第 16 轮回放核对](20-e000016.json) · [按任务配对的距离、高度与首个动作](20-e10-e16-pairs.csv)

| 存档 | 预热到达数 | 策略开始后到达数 | CPU 复算动作数 | 动作最大绝对差 | 关键点距离最大误差 |
|---|---:|---:|---:|---:|---:|
| 第 10 轮 | 2 | 0 | 14,378 | $1.34\times10^{-7}$ | $6.77\times10^{-8}\,\mathrm m$ |
| 第 16 轮 | 2 | 0 | 14,378 | $1.79\times10^{-7}$ | $6.77\times10^{-8}\,\mathrm m$ |

1. **初始观测和动作。** 每项复位 LSTM，用记录的 Actor 观测重算动作。共核对 28,756 次，另从工具位姿和目标重算四对关键点的最大距离。24 项的第一个 134 维观测在两轮间逐值相同。第一个 27 维归一化动作均不同。各任务最大分量差的范围为 $0.1254$ 至 $0.1797$。
2. **靠近。** 按[观测定义](14-observations.md)，将五个指腹相对掌心的位置分别加上掌心位置，计算各指腹到工具原点的最小距离。以第 0 步为起点，比较后续可观测动作步的最小值。第 10 轮无一项更近。第 16 轮有 3 项更近，分别为 Sharpie 画笑脸、长螺丝刀竖直旋转和短螺丝刀竖直旋转。三项最小距离分别为 $214.05$、$206.80$ 和 $199.87\,\mathrm{mm}$。另见[离线复算的手臂、手部与工具表面间距](20-reach.md)。没有接触力记录，无法据此确认抓取。
3. **抬升和操作。** 两轮所有任务中，动作后的工具原点最高时仍比复位高度低 $5.62\,\mathrm{mm}$。终止步会自动复位，回放未保存终止前的最后一帧位姿。记录范围内没有工具高于复位高度的证据，也没有策略动作后按序到达目标的记录。

## 阶段判断

两点的任务进度相同，全部进度来自预热。第 16 轮后，第 3 次启动的原始平均回合奖励再度下降，[第 42 轮为 $-17.397646$](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/attempt03-metrics.json)。该轮没有对应的独立评估存档。配置容差仍为 $0.075\,\mathrm m$，未达到 $0.01\,\mathrm m$。当前证据不足以判断收敛或选择部署策略。保留[首轮失败和显存调整记录](17-train.md)，不增加自动早停条件。48 次试验均属训练存档评估，未计入正式仿真。

## 本机复查

从集成工作区运行。以下命令仅在 CPU 上复查 **旧版** 结果，生成新的复查目录。保留首次绘图和试验目录。旧回放未保存终止姿态，须使用初版评估提交 `1f69a04493fdf0c8e881622107d860bcfc0ebcc3` 及标注版绘图提交 `891e139ce34c21094cf36c8de5fa4a35c284efad`。工作区路径可换成同一提交的干净检出。新版使用[独立评估协议](../../../docs/checkpoint_evaluation.md)，不将新旧回放混在同一张图里。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
C="$T/20/campaigns"
E=.scratch/simtoolreal-reproduction/evidence
LEGACY="$HOME/.cache/simtoolreal-spec/wt-20"
GRAPH="$HOME/.cache/simtoolreal-spec/wt-91"
test "$(git -C "$GRAPH" rev-parse HEAD)" = 891e139ce34c21094cf36c8de5fa4a35c284efad
test -z "$(git -C "$GRAPH" status --porcelain)"
V10="$T/17/m6s-20261218-02/verified/epoch-000010-best/m6s-20261218-02/verified.json"
V16="$T/17/m6s-20261218-03/verified/epoch-000016-best/m6s-20261218-03/verified.json"
scripts/isaac3.sh "$E/20-campaign.py" audit "$V10" --legacy --evaluator "$LEGACY" | cmp - "$E/20-e000010.json"
scripts/isaac3.sh "$E/20-campaign.py" audit "$V16" --legacy --evaluator "$LEGACY" | cmp - "$E/20-e000016.json"
work=$(mktemp -d "$T/20/checks/figure7-XXXXXXXX")
"$GRAPH/scripts/isaac3.sh" -m dextoolbench.figure7 plot \
    --campaign "$C/e000010/campaign.json" "$C/e000016/campaign.json" \
    --output-dir "$work/figure7"
for file in epochs.csv trials.csv figure7.png; do
    cmp "$work/figure7/$file" "$C/figure7-e000010-e000016-labeled/$file"
done
```

[联合复查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/25-joint-labeled.log)通过 539 项测试和 16 项子测试。9 条警告来自已有的 OmegaConf、PyTorch JIT 和 AMP 接口。合并任务 23 后，在隔离环境用临时 CPU 存档运行[冻结副本读取测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/27-offline-labeled.log)，另 1 项通过。测试副本没有进入图 7 或正式试验。

[版面检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/checks/26-layout.log)用临时数据覆盖 3、6、7 个候选点和 3,000 轮奖励。检查较近的标签、仅标首尾的长序列和标注后的原始数值。临时数据单独存放，未用于评价策略。
