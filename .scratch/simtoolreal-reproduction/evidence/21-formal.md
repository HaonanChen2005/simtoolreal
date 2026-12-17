# 21　正式仿真评估前的核对

2026-12-18　[任务](../issues/21-sim-eval.md) · [正式运行与复核命令](../../../docs/checkpoint_evaluation.md) · [评估范围](../../../docs/adr/0010-evaluation-scope.md) · [空计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/21/21-empty.json)

| 范围 | 计划 | 已测 | 待测 | 平均任务进度 | 完整轨迹成功率 | 平均耗时 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 正式仿真 | $24\times10=240$ | 0 | 240 | `null` | `null` | `null` |

[第 10 轮的试验](21-e10.md)属于 [20 的存档评估](../issues/20-figure7.md)。尚未比较多份真实存档并冻结策略。未开始正式仿真。没有将未测任务列为成功、失败或零进度。两项验收均待核对。

## 已核对的输入

- 使用 [13 的机器人](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/asset/m6s.usdc) 和 [B 评估版](20-input.md)。独立核对 691 个文件，结果与[发布记录](20-release-check.json)逐字节相同。覆盖 6 类工具、12 件工具实例、24 个任务组合及 958 个目标。
- 用 [17 的第 10 轮只读副本](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-02-monitor/first-readable.json)和原训练运行的 Hydra 配置完成 [CPU 存档预检](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/21/e10-preflight.json)。核对训练运行编号、存档散列、两套优化器更新、组号 0、动作 27 维、Actor 134 维和 Critic 156 维。轮末累计 $3\,932\,160$ 次交互。
- [仅检查输入的计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/21/diagnostic-plan.json)用 `regression` 范围和种子 42 至 51 检查 24 套文件。每条轨迹与存档预检的 SHA-256 一致。预检没有创建运行目录。未提供冻结清单时，[真实第 10 轮存档的正式预检](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/21/unselected.stderr)返回 2，未产生报告。

## 复核行为及限制

[正式验收入口](../../../dextoolbench/eval_m6s.py)沿用 [20 的冻结清单](../../../dextoolbench/figure7.py)、[19 的判据](../../../docs/task_progress.md)和 [30 的统计](30-report.md)。先核对策略、输入、24 份任务记录、每次复位、动作回放及目标顺序，再重算逐任务和总体结果。任务 29 调用 `verify_formal_campaign` 复查原始报告。复核文件和回放的一致性不能证明策略表现或现场条件。

[临时测试](../../../dextoolbench/tests/test_formal_sim.py)使用 24 条 B 轨迹，控制 6 项各完成 5 次，另 210 次在首个目标前跌落。预期完整轨迹成功率为 $30/240=12.5\%$，总耗时 $30\times1+210\times2/60=37\,\mathrm s$。按单次来源和 SHA-256 回查羊角锤的第 5 次试验。测试拒绝混用存档、修改资产、串用回放、重复或缺失决策、错误目标和非法终止原因。上述受控记录只存在于测试临时目录。

[联合复查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/21/16-integration.log)通过 401 项，[另 3 项 CPU 存档测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/21/17-cpu-controls.log)均通过。后者使用 18 的仅复位场景，不执行物理步或参数更新。保留 4 条 PyTorch 接口弃用警告。

## CPU 复查命令

以下命令从仓库根目录执行。读入原路径文件，不改动训练目录。正式评估须等 20 完成比较、审阅和策略冻结，随后使用[单独的正式命令](../../../docs/checkpoint_evaluation.md#复核正式仿真的-240-次试验)。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$HOME/Desktop/simtoolreal/.cache/issue04/test-deps"
export TMPDIR=$(mktemp -d)
export MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/mpl"
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
R="$HOME/Desktop/simtoolreal/outputs/reproduction"
E=.scratch/simtoolreal-reproduction/evidence
export M6S_USD="$T/13/asset/m6s.usdc" M6S_DATASET="$R/B/datasets/b20-v1.json"
export M6S_TRAIN_CONFIG="$T/17/m6s-20261218-02/.hydra/config.yaml"
E10="$T/17/m6s-20261218-02-monitor/first-readable-10-6ec31d6297.pth"
scripts/isaac3.sh "$E/20-check-release.py" --root "$R" | cmp - "$E/20-release-check.json"
scripts/isaac3.sh -m dextoolbench.trial_report --scope formal_sim --dataset "$M6S_DATASET" \
    | cmp - "$T/21/21-empty.json"
ARGS=(scripts/isaac3.sh -m dextoolbench.eval_m6s --check-inputs --eval-seed 42 --num-episodes 10
    --m6s-usd "$M6S_USD" --dataset "$M6S_DATASET"
    --config-path "$M6S_TRAIN_CONFIG" --checkpoint-path "$E10")
"${ARGS[@]}" --scope checkpoint --run-id issue21-e10-check-only \
    --output-dir "$T/21/e10-not-executed" | cmp - "$T/21/e10-preflight.json"
"${ARGS[@]}" --scope regression --run-id issue21-inputs-only \
    --output-dir "$T/21/unused" | cmp - "$T/21/diagnostic-plan.json"
scripts/isaac3.sh -m pytest -q -rs -o tmp_path_retention_policy=none -p no:cacheprovider \
    dextoolbench/tests/{test_real_trials,test_real_import,test_trial_report,test_formal_sim,test_figure7}.py \
    simtoolreal_shared/tests/test_task_progress.py
```
