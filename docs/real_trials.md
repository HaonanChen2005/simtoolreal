# M6S 与 Wuji 真机试验的离线复查

[任务 29](../.scratch/simtoolreal-reproduction/issues/29-real-eval.md) · [当前覆盖与验证记录](../.scratch/simtoolreal-reproduction/evidence/29-real-eval.md) · [导入入口](../dextoolbench/real_trials.py) · [任务进度](task_progress.md)

从仓库根目录运行。命令只读已获准分析的本地导出，不连接设备、不运行策略。签核真伪、实际使用的设备与版本、现场保护效果和数据使用范围由现场负责人核实。

## 查看计划和导入

不带参数时，命令向标准输出打印全部 $24\times5=120$ 个位置的空计划，不查找现有记录，不写评估文件。

```bash
python3 -m dextoolbench.real_trials
```

有获准批次后，`PLAN` 指向本次导入计划，`OUT` 指向新目录。分批复核时，在新计划中列出本次要一起统计的所有批次。保留之前的结果。最后两行用 [#30](../.scratch/simtoolreal-reproduction/evidence/30-report.md) 从逐次文件独立复算。

```bash
set -euo pipefail
python3 -m dextoolbench.real_trials --plan "$PLAN" --output-dir "$OUT"
OUT=$(realpath "$OUT")
python3 -m dextoolbench.trial_report --scope real "$OUT"/*/*/*/eval.json | \
    python3 -c 'import json,sys; assert json.load(sys.stdin) == json.load(open(sys.argv[1]))' "$OUT/campaign.json"
```

成功时标准输出是汇总 JSON。输入核验失败时退出码为 2，错误写入标准错误。只在所有批次和任务都通过核验后发布目录。Python 入口为 `import_trials(plan, output)`，两个参数均用 `pathlib.Path`。

## 关联原始记录

文件引用采用 `{"path":"/绝对路径/文件名","sha256":"完整小写散列"}`。用 `realpath` 和 `sha256sum` 核对文件。所有编号和证据均来自已归档的现场记录。下列字段说明适用于一次真机评估。

| 导入计划字段 | 资料来源 |
| --- | --- |
| `run_id` | 本次评估的新编号。所有批次共用。与候选评估和正式仿真分开 |
| `frozen_policy` | [#20 冻结的 policy.json](checkpoint_evaluation.md)。保留配置、权重、机器人、B 数据集及选模记录。使用 `read_frozen_policy` 复核 |
| `formal_sim` | #21 的 `campaign.json`。保留同目录的 `plan.json` 和逐次原件。用 `verify_formal_campaign` 复查 240 次正式仿真，并核对冻结清单、配置、权重和 SAPG 条件值 |
| `batches` | 非空数组。每项含下表四个文件引用。一个批次对应同一实物和部署版本。任务范围不重叠 |

| 批次字段 | 核对内容 |
| --- | --- |
| `batch` | [#27 索引](../.scratch/simtoolreal-reproduction/evidence/27-batch-index.json)。填写全部字段。`checkpoint` 使用 `sha256:` 加冻结权重的散列作为可追溯编号。`task_ids` 填本批次同一工具的完整任务键。`c_release` 引用 [C 阶段人工复核](reproduction_c_processing.md#交付与人工复核)。保留 `open_items` 和签核原件 |
| `identification` | [#28 辨识报告](../.scratch/simtoolreal-reproduction/evidence/28-identify.md)。核对现场索引和散列、机器人 USD 及配套模型、实测与两份回放的臂、手、接触和视觉结果。正式导入只接收 `diagnostic_only=false` 且 `retraining="unchanged"` 的最终报告。重训后先复验新策略 |
| `analysis_scope` | 现场确认的数据使用记录。填 `permitted_use="offline_real_evaluation"`、`run_id`、`batch_id`、`site_signoff`、`c_release`、`identification_run_id`，以及 `batch_sha256`、`identification_sha256`、`log_sha256`。`reviewed_manifests` 按完整任务键保存本次日志采用的各份 C 清单散列。#28 的辨识用途记录只适用于辨识 |
| `log` | 本批次的现场评估导出，见下表。保留原始时序、异常和处置记录 |

## 现场评估导出

| 日志字段 | 内容 |
| --- | --- |
| `scope`、`platform`、`diagnostic_only` | `real`、`m6s-wuji`、`false`。诊断记录排除 |
| `run_id`、`batch_id`、`tool_id`、`deployment_version` | 本次评估、适用现场批次、实物和部署版本 |
| `checkpoint_sha256`、`config_sha256`、`group_id`、`code_sha256` | 实际使用的冻结权重和配置散列，整数条件值 $0$，以及部署文件名到散列的映射。同一次评估共用这些版本 |
| `tool` | 与 C 清单一致的实物记录，含 `make_model` 和 `match`。同型号填 `same_model`，替代工具填 `substitute` 并保留 `differences` |
| `frame`、`tool_frame`、`position_unit`、`quaternion_order` | 统一用 `world`、`H`、`m`、`xyzw`。位姿为 $[x,y,z,q_x,q_y,q_z,q_w]$ |
| `tolerance_m`、`keypoint_scale`、`threshold_m`、`comparison` | 分别为 $0.02$、$1.5$、$0.03$ 和 `<`。判断四对关键点的最大距离 $d<0.03\,\mathrm m$。相等时不推进 |
| `tasks` | 以 `类别/工具/任务` 为键。每项包含 `local_manifest` 文件引用和非空 `trials` 数组。按需另存 `retests` 数组。未录入的任务留在总计划中 |

`local_manifest` 指向本任务 `trajectories/manifest.json`。保留同一派生目录的 `trajectories/world-01.json`、完整网格和抓取框。检查任务、实物差异、批次、录制、版本、目标序列和文件散列。原始 RGB-D、标定、回放和投影按 #25 单独复核。

### 每次试验

- `trial` 为任务内的计划编号 $1$ 至 $5$。`trial_id` 在本次导入中唯一。记录 `goals_reached`、`total_goals`、`elapsed_sec`、`status`、非空 `termination_reason` 和 `samples`。有异常时在 `anomaly` 说明。
- `completed` 指全部目标按序到达。`failed` 为失败。`aborted` 记录安全中止和具体原因。失败或中止均保留实际耗时及已达目标数。`missing` 只标记未开始的位置，计数填 $0$，耗时和 `samples` 填 `null`。
- 有位姿序列时，`samples` 按时间保存目标节点实际接受的观测。每项含严格递增的非负整数纳秒 `stamp_ns` 和 `pose`。若有逐帧累计到达数，附上 `reached`。每条观测只判断当前目标一次。失跟等无效观测留在原始故障记录中。已知没有有效观测时用空数组。没有留存序列时用 `null`，此时只能核对现场报告的计数和判据字段。
- 复测保留原 `trial`，另取 `trial_id` 和 `run_id`。用 `retest_of` 关联同任务的首次实测编号，并写明 `retest_reason`。复测不占用新计划位置，不覆盖首次结果，不计入首次均值。

## 查阅结果

- `类别/工具/任务/eval.json` 保留输入、`handoff` 现场交接引用、首次记录和复测。`verified_samples` 为实际回放的样本数，无序列时为 `null`。
- `campaign.json` 由 `trial_report.summarize(..., scope="real")` 生成。每次按 $P=100\%\times k/K$ 计算任务进度。平均任务进度、完整轨迹成功率及平均耗时只使用实测次数。未测时三项均为 `null`。轨迹完成不能证明实际工具功能完成。
- `review.json` 保留导入计划、冻结策略、正式仿真和现场资料的文件引用。逐批列出计划、已测、已完成、失败、安全中止、缺项、复测次数和现场遗留项。`reported_only` 列出未能回放的实测编号。`unassigned_tasks` 列出尚未分配到本次导入批次的组合。
