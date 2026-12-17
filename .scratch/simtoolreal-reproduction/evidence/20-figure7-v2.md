# 图 7 的第 10、16、200 轮存档评估

2026-12-18　[任务 20](../issues/20-figure7.md) · [首次两轮结果](20-figure7.md) · [评估协议](../../../docs/checkpoint_evaluation.md) · [可达性与间距](20-reach.md)

三个存档的平均任务进度均为 $0.273297\%$，完整轨迹成功率均为 $0\%$。每轮仅有带柄板擦的两项在零动作预热时到达首目标。第 200 轮的手部已能接近工具，但仍未观察到稳定抬升或动作后到达目标。当前证据不足以判断收敛，未选模或冻结策略。

![图 7 的第 10、16、200 轮。左图为原始平均回合奖励，右图为平均任务进度。三个星号均表示只在预热时到达。](20-figure7-v2.png)

[逐轮日志](20-figure7-v2-epochs.csv) · [72 次逐项试验](20-figure7-v2-trials.csv) · [原始图表和文件散列](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/figure7-e000010-e000016-e000200-v2/figure7.json) · [独立核对结果](20-figure7-v2-check.json)

| 训练轮次与 CPU 复算 | 预热到达 | 动作后到达 | 完整轨迹 | 终止原因 | 平均策略时间 |
|---|---:|---:|---:|---|---:|
| [10](20-e000010-v2.json) | 2 | 0 | 0/24 | 24 次超时 | 9.9847 s |
| [16](20-e000016-v2.json) | 2 | 0 | 0/24 | 24 次超时 | 9.9847 s |
| [200](20-e000200-v2.json) | 2 | 0 | 0/24 | 23 次超时，1 次掉落 | 9.9792 s |

每轮擦笑脸为 $1/30$，擦字母 C 为 $1/31$，其余 22 项为零。按任务等权平均，进度为 $100\%\times(1/30+1/31)/24$。这 72 次都是存档评估，71 次超时，1 次掉落。不计入正式仿真或真机试验。

## 评估条件

这组试验在自动复位前记录最后一个评分状态。每个任务先执行一次零动作预热。第 0 步记录预热后的状态，再发出第一个策略动作。若策略发出 $N$ 个动作，则有 $N+1$ 个评分状态，最后一个没有后继动作。首次评估没有保存终止位姿。本次用同一程序重跑三个存档，旧结果和新结果分别保存，不合并计数。

- 评估提交 `cbf260fa142afd413ba2cb061117c176632318dc`。每份计划和每条任务记录都绑定同一无本地修改的提交，核对 63 份文件的 SHA-256。[复跑脚本](20-campaign.py)取自提交 `7c4facc8c918fe1601fab2d029069caff0898a97`，从旧版命令提取协议。实际先运行第 200 轮，再运行第 10、16 轮。绘图按训练步数排列。
- 平台为 M6S 左臂与 Wuji 二代左手。使用 [13 的 USD](13-robot-validation.md)、[B 版 `b20-v1`](20-input.md) 的 24 条序列和 958 个目标。保持任务方向，起点高度加 $30\,\mathrm{mm}$，目标不加。每项一次，种子 42，SAPG 条件组 0，每项复位 LSTM。策略频率 $60\,\mathrm{Hz}$，以四对固定关键点最大距离 $d\leq 15\,\mathrm{mm}$ 推进目标。各任务等权平均。训练课程容差不参与评分。
- 第 10、16 轮的 Hydra 配置散列均为 `27fba1a56de716a28d4662ac23630ff3c9c59a276ce0514467268047f78a85b9`。第 200 轮为 `22c4b9c11d0b16173ede9cf1ca57698566cd62f992544d1c1e57fe3ee71994cb`。逐行比较只有第 4 次启动增加的训练恢复存档间隔 `recovery_interval: 25`。环境配置逐字段相同。

| 轮次 | 存档 SHA-256 | 计划和原始汇总 |
|---:|---|---|
| 10 | `6ec31d6297f39b944e0e7fda4367a38e42c9a2c3585040095eb434fddabf1dc1` | [计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000010-v2/plan.json) · [汇总](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000010-v2/campaign.json) |
| 16 | `b071e0eeed1443c50acfb1add259ba0ca50419d53620c7a72ba5e8439f2deae8` | [计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000016-v2/plan.json) · [汇总](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000016-v2/campaign.json) |
| 200 | `afcdfe00264f00bf71a3df2f223c76ddbffb43c2697dbaf2423f521dc92e5751` | [计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000200-v2/plan.json) · [汇总](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000200-v2/campaign.json) |

## 训练分支与计数

[首轮训练及后续调整](17-train.md)保留原记录。这三个存档属于实验 `m6s-20261218-02`。图中第 1 至 10 轮取自第 2 次启动，第 11 至 16 轮取自第 3 次启动。第 4 次启动从第 16 轮的独立存档恢复，提供第 17 至 200 轮。先前启动中超出所选父存档的训练记录不进入这条曲线。

每轮采样 $24\,576\times16=393\,216$ 次环境交互。训练日志记录第 $e$ 轮的轮初计数 $(e-1)\times393\,216$。两个横轴都使用轮末计数 $e\times393\,216$。奖励来自更新前采样，存档保存更新后策略。评估步数、物理子步和样本复用不增加横轴计数。

| 训练轮次 | 轮初交互数 | 轮末交互数 | 原始平均回合奖励 | 课程配置容差 |
|---:|---:|---:|---:|---:|
| 10 | 3,538,944 | 3,932,160 | −2.292584 | 75 mm |
| 16 | 5,898,240 | 6,291,456 | 0.889829 | 75 mm |
| 200 | 78,249,984 | 78,643,200 | −11.455716 | 75 mm |

第 1 轮还没有完成回合，奖励留空。第 11、17 轮的奖励数值均与各自的前一轮相同。第 22 轮奖励为 $2.332944$，第 54 轮降到 $-44.486954$，第 200 轮回升到 $-11.455716$。第 22 轮只对评估入口做了 CPU 预检，没有将其画成任务进度点。所选 200 轮的课程配置容差始终是 $0.075\,\mathrm m$，尚未达到 $0.01\,\mathrm m$。

第 4 次启动后，第 54、91、129、166 轮分别覆盖恢复后的第 $600$、$1\,200$、$1\,800$、$2\,400$ 个策略步。[这四轮的 TensorBoard 摘录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/e201-preflight-VegRcQ1g/baseline-timeouts.txt)显示，平均回合长度均超过 590 步，超时标志均值均超过 $96\%$。该标志来自[最后一组环境](../../../rl_games/rl_games/common/a2c_common.py)中最近至多 [3,000 个已完成回合](../../../isaacsimenvs/utils/rlgames_utils.py)。它不能给出这四轮单独的超时次数。这一时间关系不足以证明奖励下降的原因。

## 独立复算

[曲线核对](20-figure7-check.py)直接读取三次启动的 TensorBoard 事件，按启动编号对照原始轮次和奖励日志。三次启动分别记录 31、32、184 轮，共 247 个轮次及 246 条回合奖励。只取对应训练分支的 200 轮和 199 个奖励点。逐任务从原始目标记录重新统计预热与动作后的到达数，并核对逐次试验表。

| 训练轮次 | 重算策略动作数 | 评分状态数 | 末帧数 | 归一化动作最大绝对差 | 关键点距离最大误差 |
|---:|---:|---:|---:|---:|---:|
| 10 | 14,378 | 14,402 | 24 | $1.34\times10^{-7}$ | $6.77\times10^{-8}\,\mathrm m$ |
| 16 | 14,378 | 14,402 | 24 | $1.79\times10^{-7}$ | $6.77\times10^{-8}\,\mathrm m$ |
| 200 | 14,370 | 14,394 | 24 | $1.13\times10^{-6}$ | $6.77\times10^{-8}\,\mathrm m$ |

[CPU 回放](21-e10.py)每项复位 LSTM，按原始 Actor 观测逐步重算动作。三轮合计 $43\,126$ 次动作，$43\,198$ 个评分状态。第 10、16 轮与旧版的 48 份 `motion.jsonl.gz` 解压后逐字节相同。新记录把终止帧放在 `eval.json` 的 `trials[].terminal_frame`，不追加虚构的观测或动作。

三个存档对每项任务的第一个 134 维 Actor 观测逐值相同。相同输入下，第 16 轮和第 200 轮的第一个 27 维动作与第 10 轮均不同。各任务中，首个动作最大分量差分别为 $0.1254$ 至 $0.1797$、$1.1317$ 至 $1.1901$。按各次实际抓取框长度重算 Actor 工具和目标两组关键点，最大分量误差小于 $0.19\,\mu\mathrm{m}$。评分另用固定尺寸，未将抓取框尺度和判定尺度混用。

## 第 200 轮的接近、抬升和操作

![三轮碰撞体间距及第 200 轮的相交帧和工具位移](20-reach-v2.png)

[逐任务数值](20-reach-v2.csv) · [完整复算](20-reach-v2.txt) · [几何方法与限制](20-reach.md)

1. **接近。** 用每帧记录的 27 个关节角重算掌心和 5 个指腹的位置，包含自动复位前的终止帧。第 200 轮所有 24 项的指腹到工具原点最小距离均低于各自的预热值。各任务最近指腹距离的中位数从 $194.53$ 降至 $20.95\,\mathrm{mm}$。掌心相对预热时的最大下降量中位数为 $240.63\,\mathrm{mm}$。CPU 动作复算文件只对存在 Actor 观测的帧计算指腹距离，本文的几何统计另含终止帧。
2. **几何相交。** 用保存的网格和位姿离线重建碰撞体。在第 200 轮的 $14\,370$ 个动作后状态中，$7\,584$ 个状态出现手部与工具凸包相交，涉及 22 项。13 项出现拇指和至少一根其他手指在同一帧各自与工具相交，共 $2\,395$ 帧。平锅铲和勺形锅铲装盘未见交叠，最小间距分别为 $3.612$ 和 $0.279\,\mathrm{mm}$。没有测量接触力，未重现 PhysX 内部的碰撞网格处理。几何相交不能确认稳定握持。
3. **抬升。** 从第 60 步算起，工具原点的最大竖直增量为 $16.19\,\mathrm{mm}$，出现在 Sharpie 画笑脸。工具倾斜也能使原点升高。对每一帧取整件工具碰撞网格的最低顶点，再减去桌面平面高度。第 60 步以后，24 项的最大差值仅为 $0.074\,\mathrm{mm}$。没有看到整件工具稳定离桌。所有动作后的工具原点都低于复位高度。按[训练奖励](../../../isaacsimenvs/tasks/simtoolreal/utils/reward_utils.py)的抬升条件 $0.05\,\mathrm m+z-z_{\mathrm{reset}}>0.15\,\mathrm m$ 复查，没有一项达到条件。该条件不参与图 7 的任务进度评分。
4. **移动和终止。** 相对第 60 步，工具原点最大水平位移的任务中位数为 $49.26\,\mathrm{mm}$。[Sharpie 写 C](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000200-v2/marker/sharpie_marker/write_c/eval.json)的水平位移最大，为 $294.07\,\mathrm{mm}$。第 590 步工具原点高度约为 $113\,\mathrm{mm}$，第 591 步降至 $57.885\,\mathrm{mm}$，低于[掉落判据](../../../isaacsimenvs/tasks/simtoolreal/utils/termination_utils.py)的 $100\,\mathrm{mm}$。此次为 $0/25$。这一终止状态没有后继动作，不能从第 590 步直接确定掉落。

## 阶段判断

第 10 和第 16 轮动作后，手部及左臂到工具的最小三维间距分别为 $105.99$ 和 $106.00\,\mathrm{mm}$。第 200 轮的间距明显缩小，工具会发生水平移动。未见稳定握持、抬升和按序跟踪的证据。平均任务进度没有随接近行为的变化而提高，课程尚未到最终容差。每个存档的每个任务只测一次，不能估计同一任务跨种子的波动。保留这些存档作后续比较，未选定部署策略，未添加自动早停条件。

[固定手座参考点的静态检查](20-reach.md)表明 24 个首目标的位置都有解。后续扫刷目标在特定握法下有几何限制，但不能解释当前首目标前的失败。上述证据未排除真实抓取姿态、路径或动力学方面的限制。

## 本机复查

从集成仓库根目录执行。以下命令只用 CPU，不启动训练或仿真。按[评估工作区的准备步骤](../../../docs/checkpoint_evaluation.md)使用固定版本的干净检出。已有的工作区保持原样。修改 `EV` 可以换用同一版本的其他路径。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
C="$T/20/campaigns-v2"
E=.scratch/simtoolreal-reproduction/evidence
EV="$HOME/.cache/simtoolreal-spec/eval-cbf260fa142afd413ba2cb061117c176632318dc"
work=$(mktemp -d "$T/20/checks/v2-XXXXXXXX")
V10="$T/17/m6s-20261218-02/verified/epoch-000010-best/m6s-20261218-02/verified.json"
V16="$T/17/m6s-20261218-03/verified/epoch-000016-best/m6s-20261218-03/verified.json"
V200="$T/17/m6s-20261218-04/verified/epoch-000200-last/m6s-20261218-04/verified.json"
for epoch in 10 16 200; do
    variable="V$epoch"
    id=$(printf "e%06d-v2" "$epoch")
    scripts/isaac3.sh "$E/20-campaign.py" audit "${!variable}" --evaluator "$EV" --root "$C" > "$work/20-$id.json"
    cmp "$work/20-$id.json" "$E/20-$id.json"
done
for epoch in 10 16; do
    id=$(printf 'e%06d' "$epoch")
    folder="$C/${id}-v2"
    old="$T/20/campaigns/$id"
    recordings=("$folder"/*/*/*/motion.jsonl.gz)
    test "${#recordings[@]}" = 24
    for motion in "${recordings[@]}"; do
        relative=${motion#"$folder/"}
        gzip --test "$motion" "$old/$relative"
        cmp <(gzip -cd "$old/$relative") <(gzip -cd "$motion")
    done
done
reports=("$C"/e{000010,000016,000200}-v2/campaign.json)
"$EV/scripts/isaac3.sh" -m dextoolbench.figure7 plot --campaign "${reports[@]}" --output-dir "$work/figure7"
for file in epochs.csv trials.csv figure7.png; do
    cmp "$work/figure7/$file" "$C/figure7-e000010-e000016-e000200-v2/$file"
done
scripts/isaac3.sh "$E/20-figure7-check.py" "$C/figure7-e000010-e000016-e000200-v2/figure7.json" \
    | cmp - "$E/20-figure7-v2-check.json"
PXR_WORK_THREAD_LIMIT=1 "$HOME/.venvs/isaac3/bin/python" -B "$E/20-reach.py" \
    --campaign "${reports[@]}" --audit-dir "$work" --output "$work/reach.csv" \
    --panel "$work/reach.png" > "$work/reach.txt"
for ext in csv txt png; do cmp "$work/reach.$ext" "$E/20-reach-v2.$ext"; done
```

重新进行仿真时，在同一检出中指定全新的结果根目录，对三个真实存档依次执行 `20-campaign.py run`。该命令先预检，再持有共享 GPU 锁运行 24 个任务。命令会拒绝已有的结果目录。只做复查时使用上面的 `audit` 命令。
