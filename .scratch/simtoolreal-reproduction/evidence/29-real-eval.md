# 29　真机试验离线复查与缺项

2026-12-18　[任务](../issues/29-real-eval.md) · [导入和记录格式](../../../docs/real_trials.md) · [逐任务清点](29-coverage.txt) · [空计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/29/empty-plan.json)

## 当前覆盖

| 计划 | 已测 | 完整轨迹 | 失败 | 安全中止 | 待测 | 平均任务进度、完整轨迹成功率和平均耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| $24\times5=120$ | 0 | 0 | 0 | 0 | 120 | 均为 `null` |

查阅了 `/home/daisy/Desktop/simtoolreal/outputs/reproduction` 和 `/home/daisy/Desktop/simtoolreal-integration/outputs`。前者有 29 份原版回归或旧格式的 `eval.json`。后者有 [#20 两份回归记录](20-evaluation.md)，其中 M6S 使用未训练策略。4 份 C 清单都是诊断数据。清点时两个目录均未发现 `policy.json`、`campaign.json` 或 `analysis_scope.json`。空计划只用于列出计划位置。现场签核、实测结果和记录真实性仍需现场负责人核实。

[#27](27-site.md) 尚无已签核批次。[#28](28-identify.md) 尚无获准的现场辨识结果。[#21](../issues/21-sim-eval.md) 尚无正式仿真报告。真机与仿真的实际策略一致性、[自录版本及工具差异](../../../docs/reproduction_c_processing.md)、现场判据和逐次结果均待核实。本次没有启动设备、ROS、仿真或训练，也没有发布正式评估文件。

## 可复查的离线行为

- [单次和批次测试](../../../dextoolbench/tests/test_real_trials.py)按 [#19](../../../docs/task_progress.md) 的四对关键点复算。取 $0.03\,\mathrm m$ 的相邻浮点值及阈值本身，只有下方的值推进。分别检查转动、目标顺序、重复采样时刻、逐帧计数和终止计数。安全中止保留 $8/10=80\%$。不提供位姿序列时，批次列表单列直接采用现场计数的实测编号。
- [完整导入测试](../../../dextoolbench/tests/test_real_import.py)使用临时的冻结文件、240 条仿真记录和现场格式样本。检查与 #21 正式报告、#27 索引、#28 辨识、数据使用范围、实物和 C 文件的对应关系。换错权重、配置、组号或轨迹时拒绝导入。第二批有误时不写出第一批的部分报告。复测保留新编号与原因。首次安全中止仍计入平均值。
- 全部 120 个计划位置的算术测试固定每项 1 次完成、1 次失败、3 次中止，进度依次为 $100\%$、$0\%$ 和 3 个 $80\%$。复算得到 $68\%$ 平均任务进度和 $20\%$ 完整轨迹成功率。仅为测试已知答案。实际覆盖见上表。

## 复跑

以 `5a2f6fe` 为集成基线，离线执行[不依赖 #21 的 255 项检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/29/base-tests.log)。空计划与 [#30](30-report.md) 输出逐字节一致。#21 的 `verify_formal_campaign` 在提交 `21d9211`。交接前从该提交只读提取 `dextoolbench/eval_m6s.py` 和 `dextoolbench/tests/test_formal_sim.py` 到本任务的缓存，在隔离 Python 进程中优先读取这两份文件。[跨任务复验](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/29/validation-final.log) 294 项通过。#21 未合入前，带计划的导入缺少正式复核入口，命令行返回 2。以下末条命令用于 #21 合入后直接复跑。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$(mktemp -d -t issue29-XXXXXXXX)
D="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/29"
python3 -m dextoolbench.real_trials | cmp - "$D/empty-plan.json"
python3 -m dextoolbench.trial_report --scope real | cmp - "$D/empty-plan.json"
python3 -m pytest -q dextoolbench/tests/{test_real_trials,test_trial_report}.py \
    simtoolreal_shared/tests/test_task_progress.py
export M6S_DATASET="$HOME/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json"
export PYTHONPATH="$HOME/Desktop/simtoolreal/.cache/issue04/test-deps"
export MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/mpl"
scripts/isaac3.sh -m pytest -q -rs -o tmp_path_retention_policy=none \
    dextoolbench/tests/{test_real_trials,test_real_import,test_trial_report,test_formal_sim}.py \
    simtoolreal_shared/tests/test_task_progress.py
```
