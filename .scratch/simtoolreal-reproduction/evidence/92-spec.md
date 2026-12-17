# 规格复核

对照 `f330d4d..ad68a26` 的独立评审，在 `d7b07b7` 起修正。已运行的训练和存档保持原样。

## 17 回放组号与小批量

原实现给回放训练行写入组号 0，但非对称 Critic 对当前及下一状态使用来源组。对分组值分别为 $50,40,30,20,10$ 的五个来源组，旧实现都给出来源组的估值。新实现只在推理块中替换组号。回放两步时令价值为时间加组号，组号 0 应返回当前价值 $[1,2]$、回报 $[2,3]$。五组 CPU 测试均通过。修正不反推先前存档的表现。

沿用作者两处小批量配置 $98{,}304$。每轮采样 $24{,}576\times16=393{,}216$ 条，另给组号 0 加入 $4{,}096\times16=65{,}536$ 条回放。两种数据集共 $458{,}752$ 行，各自每遍执行四次优化，实际批次为 $[98{,}304,98{,}304,98{,}304,163{,}840]$。末批合并余数。未改变采样、更新次数或切分方式。该差异不能证明此前显存错误的原因。

可在空闲 CPU 上复查。配置取第 4 次训练的解析文件。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
scripts/isaac3.sh -m unittest isaacsimenvs.tests.test_sapg_replay
scripts/isaac3.sh .scratch/simtoolreal-reproduction/evidence/17-batches.py \
  "$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-04/resolved.yaml"
```

[第 200 轮原权重对照](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/replay-baseline-qFyhj3rP/control.json)和[修正后对照](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/replay-corrected-3Cw28xXW/control.json)均使用同一批受控输入。五种移位共检查 $327{,}680$ 条回放。修复前，当前价值有 $325{,}654$ 条偏离独立组号 0 估值，回报有 $309{,}614$ 条偏离。修复后，两类最大绝对误差和末步估值误差均为 0。原采样前缀和来源张量保持不变。没有执行物理步或优化。第 200 轮及更早的权重来自修正前训练。

## 22 跨主题乱序与恢复

原控制端只核对关节反馈时戳。新目标先到而关节反馈未变时，旧指令仍可通过。另一项反例在 5 ms 内失跟再恢复，旧控制端丢失前一条指令及接收时间。已通过隔离 Humble 的实际消息复现。新版同时核对两项源时间，恢复时按新测量值和上一条通过检查的指令分别检查。两项反例均拒绝。见[消息格式、时间边界及 22 和 26 复跑](92-ros.md)。

## 20、21 按序计分与末步证据

原存档汇总可接受与工具运动相矛盾的计数。原正式核验仅重算动作前的位姿。通过 [4b81391 的终止记录](../../../dextoolbench/eval_isaacsim.py)和[共同核验入口](../../../dextoolbench/eval_m6s.py)，两类试验均检查每次复位、按序激活、命中、最小距离及最后一次判断。终止帧在自动复位前取得，另记 27 个关节位置，不增加策略动作。拒绝缺帧、用复位位姿代替末帧、伪造进度和更换回放。

[固定评估版](../../../docs/checkpoint_evaluation.md)为 `cbf260fa142afd413ba2cb061117c176632318dc`。第 200 轮[羊角锤向下试验](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns-v2/e000200-v2/hammer/claw_hammer/swing_down/eval.json)有 599 个策略动作，另有一个无动作的终止状态。新协议重测由 20 单独报告。旧版第 10、16 轮试验各有 24 次，均缺终止位姿。只保留其[历史统计](30-coverage-reviewed.txt)，不进入新比较或正式仿真。

## 29 真机耗时

原导入器接受相隔 10 s 的两个样本与仅 0.1 s 的报告时长。现按纳秒舍入后，报告时长至少覆盖首末样本。差 1 ns 的反例和相等的边界均已测试。没有样本序列的记录仍以 `verified_samples=null` 标明。见[导入测试](../../../dextoolbench/tests/test_real_trials.py)。

## 范围

回放组号问题来自原算法，末批合并是作者实现的已有行为。测试不证明显存峰值、策略收敛、实机操控或现场保护。正式 240 次仿真、120 次真机及在线 W&B 均须另有实测证据。
