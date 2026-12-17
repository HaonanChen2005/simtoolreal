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
