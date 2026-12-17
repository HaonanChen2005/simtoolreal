# 30　逐次记录汇总与复查

[实验进度](../../../docs/reproduction_results.md) · [首次清点](30-coverage.txt) · [滚动清点](30-coverage-reviewed.txt) · [任务](../issues/30-report.md) · [任务进度判据](../../../docs/task_progress.md)

## 当前证据

2026-12-18 从两个本机产物目录只读清点。按 [08 审计](08-audit.txt)复核两份羊角锤报告的 SHA-256。另用 [20 的发布检查](20-check-release.py)重查 691 个文件，输出与[发布记录](20-release-check.json)逐字节相同。B 评估版为 `b20-v1`，共 24 项、958 个目标。C 的 4 份清单属于诊断输入和派生产物。

复核时，第 10、16 轮的历史评估各含 24 次试验，均超时，平均任务进度各为 $0.273297\%$。各有两次命中，均发生在零动作预热。原始数据缺少复位前终止位姿。这两份历史统计按原始报告、计划与单任务散列核对，保留为早期结果。新评估另用编号。此时正式仿真与真机分别为 $0/240$、$0/120$。

从仓库根目录执行。[第一条复核命令](30-coverage.py)按评估范围和运行编号分列结果。完整仿真会重查逐帧运动。未生成汇总的运行标为部分记录。原版与诊断回归不进入试验。非诊断 C 清单单列待核对。新增试验后清点输出会随之变化。第二条复核全部 B 输入。两条命令都不运行策略。

```bash
set -o pipefail
E=.scratch/simtoolreal-reproduction/evidence
R=/home/daisy/Desktop/simtoolreal/outputs/reproduction
O=/home/daisy/Desktop/simtoolreal-integration/outputs
B="$R/B/datasets/b20-v1.json"
scripts/isaac3.sh "$E/30-coverage.py" --root "$R" --outputs "$O"
scripts/isaac3.sh "$E/20-check-release.py" --root "$R" | cmp - "$E/20-release-check.json"
```

## 20、21、29 的汇总入口

[只读模块](../../../dextoolbench/trial_report.py)使用[24 项任务键](../../../dextoolbench/prepare_sources.py)和 [trial_record](../../../simtoolreal_shared/task_progress.py)。每次调用只读同一次评估的文件。省略文件时只列计划，`trials` 为空。当前可用以下命令复查三个范围。

```bash
REPORT=(scripts/isaac3.sh -m dextoolbench.trial_report)
"${REPORT[@]}" --scope checkpoint --dataset "$B"
"${REPORT[@]}" --scope formal_sim --dataset "$B"
"${REPORT[@]}" --scope real
```

有试验后在命令末尾列出该次评估的各个 `eval.json`。存档评估还要加 `--trials-per-task N`，以实际计划替换 `N`。每个存档单独运行，保留训练运行编号、存档路径、轮次和累计训练步数供 [20](../issues/20-figure7.md) 对齐图 7。正式仿真每项固定 10 次，真机每项固定 5 次。分批时可传某一批的文件，未列出的任务仍在 24 项总计划中。全量复查时传入各批次的原始文件，避免对批次均值再次求平均。

Python 入口为 `summarize(paths, *, scope, dataset=None, trials_per_task=None)`。从 `dextoolbench.trial_report` 导入。文件参数使用 `pathlib.Path`。命令行向标准输出打印相同的 JSON。校验失败时退出码为 2，不输出部分汇总。

## 单任务文件

沿用 [仿真入口](../../../dextoolbench/eval_isaacsim.py)的 `run`、`inputs`、`trials`。M6S 与 Wuji 的存档评估与正式仿真共用[该版协议](../../../docs/checkpoint_evaluation.md)。汇总不加载权重或连接设备。

| 位置 | 记录和核对方法 |
| --- | --- |
| `run` | `scope` 为 `checkpoint`、`formal_sim` 或 `real`。同一次评估各任务共用 `run_id`，每次评估取新编号。仿真命令的 `--run_id` 对存档评估和正式仿真必填。原版 `regression` 沿用原调用。每份文件的 `num_episodes` 等于本文件的逐次记录数，含显式缺项。保留代码散列 `code_sha256` |
| `run.group_id` | 记录实际 [WujiSapgPlayer](../../../deployment/wuji_sapg.py) 的 `player.group_id`。六组的整数条件值为 $50,40,30,20,10,0$。按 [14 的统计口径](14-observations.md)显式选末组 $0$。汇总不推断组号。原版 KUKA 回归使用 $50$，单独保留 |
| `inputs` | `platform=m6s-wuji`、`task=类别/工具/任务`、`goal_count`。配置 `config`、存档 `checkpoint`、轨迹 `trajectory`、工具网格 `visual_mesh` 和抓取框 `grasp_box` 沿用 `path` 和 `sha256`。同一次评估核对运行编号、组号、配置、权重和记录的代码散列 |
| 仿真附加字段 | `run.control_hz=60`、`inputs.downsample_factor=1`，各任务采用一致的 `z_offset_m`。按 B 清单逐项比较目标数、轨迹、网格、抓取框、`object_urdf`、`collision_meshes` 和 `table_urdf` 的散列。输出保留清单路径、版本、散列和各任务的工具来源 |
| 真机附加字段 | `inputs.local_manifest` 保存 [C 阶段](../../../docs/reproduction_c_processing.md) 的 `trajectories/manifest.json` 绝对路径 `path` 和 `sha256`。按清单复核任务、批次、版本、录制编号、工具型号、替代差异、目标数、轨迹、网格和抓取框。同一任务只用同一版 C 输入。诊断清单排除。该检查不替代实录目检和现场验收 |
| `trials` | 按 [19 的记录字段](../../../docs/task_progress.md)保留每一次试验，`checkpoint` 和 `trajectory` 用 `sha256:` 加 64 位十六进制散列。仿真另存 `policy_steps`，未开始时为 `null`。同一任务的 `trial` 从 1 开始且不可重复。中止保留已达目标数。复测另存运行编号和原因，保留首次结果 |

## 输出解释

- `tasks[任务键]` 和 `overall` 分别给出逐任务和总体统计。按任务名及 `trial` 查找 `trials`，由 `source` 追溯到原文件。用 `sources` 核对文件散列。真机按 `inputs.batch_id` 查批次。
- `measured` 为 `completed`、`failed`、`aborted` 之和。`missing` 包含明确标为缺项的记录和没有记录的 `unrecorded`。只有实际记录的终止原因才进入 `termination_reasons`。安全中止看 `aborted` 及其具体原因。覆盖率为 $100\%\times N_{\text{measured}}/N_{\text{planned}}$。
- 设已测次数为 $n$，第 $i$ 次按序到达 $k_i$ 个目标，目标总数为 $K_i$。`mean_progress_pct` 为 $\frac{100\%}{n}\sum_i k_i/K_i$，`completion_pct` 为 $100\%\times N_{\text{completed}}/n$，`mean_elapsed_sec` 为 $\sum_i t_i/n$。每次试验等权，失败和中止按实测值计入。缺项不进入这三项。若 $n=0$，三项均为 `null`。
- [29](../issues/29-real-eval.md) 应将真机与 [21](../issues/21-sim-eval.md) 的 `campaign.checkpoint_sha256`、`config_sha256` 和 `group_id` 分别对照。两套阈值、演示、实物差异和现场验收证据分开报告。统计只能说明轨迹到达情况。

## 离线测试

[汇总与命令行测试](../../../dextoolbench/tests/test_trial_report.py)在临时目录构造受控记录。检查部分进度、缺项、失败、中止、权重和工具版本、组号、阈值、重复编号及追溯路径。[仿真入口测试](../../../dextoolbench/tests/test_eval_inputs.py)检查运行编号传递。临时数据未计入实验。

```bash
export PYTHONPATH=/home/daisy/Desktop/simtoolreal/.cache/issue04/test-deps
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export M6S_USD="$O/spec-tickets/11/asset/m6s.usdc"
export SIMTOOLREAL_C_DIAGNOSTIC="$O/spec-tickets/25/final-diagnostic/C/raw/hammer/mallet_hammer/swing_down/synthetic-01"
scripts/isaac3.sh -m pytest -q -rs dextoolbench/tests simtoolreal_shared/tests deployment/tests/test_wuji_sapg.py
```

合并集成提交 `4db47c7` 后，[离线复查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/30/merged-offline.log)通过 482 项测试，另有 49 项子测试。无跳过项。保留 5 条 OmegaConf 警告和 1 条 hppfcl 弃用警告。未训练、未启动 Kit 或控制设备。

用 [08 的重算组记录](/home/daisy/Desktop/simtoolreal/outputs/reproduction/runs/kuka-sharpa/issue08-v3c3l3sh/reprocessed/eval.json)尝试汇入正式仿真，汇总入口[按预期拒绝](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/30/invalid.stderr)，退出码为 2，标准输出为空。原版默认输入预检仍选用 KUKA、37 个目标和 08 的同一存档。三个范围的空计划均未生成试验记录。

[存档评估计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/30/checkpoint.json) · [正式仿真计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/30/formal_sim.json) · [真机计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/30/real.json)
