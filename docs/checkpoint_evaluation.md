# M6S 与 Wuji 的存档评估和策略冻结

[任务 20](../.scratch/simtoolreal-reproduction/issues/20-figure7.md) · [图 7 和收敛判断](adr/0013-training-evaluation-and-convergence.md) · [19 的任务进度](task_progress.md) · [30 的汇总格式](../.scratch/simtoolreal-reproduction/evidence/30-report.md)

本页定义任务 20、21、23 和 29 共用的命令和文件。示例中的训练存档和冻结目录须取自实际实验。未训练诊断只用于 `regression`。当前进度见[实验结果](reproduction_results.md)。

## 每个训练存档单独评估

从仓库根目录运行。评估入口会核对 Git 提交、代码清单和每个文件的 SHA-256。评估依赖需已提交且无本地修改。跨存档比较时保持同一提交、机器人、工具、轨迹、次数和种子。每次使用新的运行编号和输出目录。以下变量 `TRAIN`、`CHECKPOINT`、`RESULTS`、`EVAL_ID` 和 `N` 分别指定一次训练的 Hydra 目录、该运行的独立存档、评估根目录、该存档的评估编号和每项任务的试验次数。图 7 的重复次数由实验计划明确指定。正式仿真固定每项 10 次。

```bash
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
USD="$T/13/asset/m6s.usdc"
B="$HOME/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
BATCH=(scripts/isaac3.sh -m dextoolbench.eval_m6s --dataset "$B" --m6s-usd "$USD" --eval-seed 42)
CANDIDATE=(--scope checkpoint --run-id "$EVAL_ID" --num-episodes "$N"
    --config-path "$TRAIN/.hydra/config.yaml" --checkpoint-path "$CHECKPOINT"
    --output-dir "$RESULTS/$EVAL_ID")
"${BATCH[@]}" "${CANDIDATE[@]}" --check-inputs
flock /tmp/simtoolreal-spec-gpu.lock "${BATCH[@]}" "${CANDIDATE[@]}"
```

- `--check-inputs` 在 CPU 上预检，不启动 Kit，也不创建结果目录。输入为 [B 评估版 b20-v1](../.scratch/simtoolreal-reproduction/evidence/20-input.md) 的 24 项、958 个目标及 [13 的 USD](../.scratch/simtoolreal-reproduction/evidence/13-robot-validation.md) 和同目录 `model.json`。B 清单的 SHA-256 为 `83907479f7239bdb9c16ebb61a0849fccf300b233e05d0b07666291e8cb99e92`。保留清单相对于复现目录的文件布局。
- 用 [WujiSapgPlayer](../deployment/wuji_sapg.py) 读取训练配置和选定的存档。按条件值 `group_id=0` 推理。存档须有 Actor 和 Critic 的 Adam 更新记录。拒绝测试或诊断标记。逐段核对续训来源，排除固定工具、固定目标位姿和固定轨迹。核对 [18 的逐轮及存档日志](../.scratch/simtoolreal-reproduction/evidence/18-checkpoints.md)、运行编号和文件散列。优先使用 `history`。滚动存档先复制到独立文件并核对 SHA-256。禁止把改名的旧版本当成当前存档。
- 每项任务在独立进程里执行。复位 LSTM 和仿真环境。第 $i$ 次试验的种子为 $42+i-1$，从 1 开始编号。保持起始工具高度偏移 $0.03\,\mathrm m$，完整目标顺序和 $60\,\mathrm{Hz}$ 控制频率。用固定尺寸的四对关键点，以 $d\leq 0.015\,\mathrm m$ 推进目标。预热的零动作单独执行一次，不计入策略步。
- `plan.json` 保存运行编号、评估范围、输入、存档和种子。单任务记录位于 `类别/工具/任务/eval.json`。保留 `run.run_id`、`run.group_id`、`run.policy`、`resets`、`trials`、`goal_trace` 和旁边的 `console.log`。每份 `motion.jsonl.gz` 按决策记录回合、策略步、实际关节位置、工具位姿、到达距离、Actor 观测和动作。切换时 `goal_index` 是刚判定的目标，`action_goal_index` 是下一次决策使用的目标。每次终止还在 `trials[].terminal_frame` 中保存自动复位前的步号、目标编号、工具位姿、目标位姿、27 个关节位置和关键点距离。终止帧没有动作。执行 $N$ 个策略动作时共有 $N+1$ 个判定状态，含预热后第 0 步。
- 全量完成后生成 `campaign.json`，内容与 [trial_report.summarize](../dextoolbench/trial_report.py) 相同。用 `dextoolbench.eval_m6s.campaign_report` 读取 `plan.json` 解析后的字典，可以核对回放、种子和策略来源并重算汇总。缺项不填零。中断后保留已完成文件，使用 `trial_report` 清点缺项。首次结果和复测原因各自保留。

单任务共用入口为 `scripts/isaac3.sh -m dextoolbench.eval_isaacsim`。选项使用下划线。给出 `--platform m6s-wuji --scope checkpoint --run_id ... --m6s_usd ... --dataset ... --config_path ... --checkpoint_path ... --object_category hammer --object_name claw_hammer --task_name swing_down --num_episodes ... --eval_seed 42 --output_dir ...`。仿真加 `--viz none`，只预检时改用 `--check_inputs`。KUKA 与 Sharpa 保持原有的 `regression` 入口和条件值 50。

## 固定评估版本和复跑

第 10、16 轮[首次评估](../.scratch/simtoolreal-reproduction/evidence/20-figure7.md)使用提交 `1f69a04493fdf0c8e881622107d860bcfc0ebcc3`，缺少终止位姿。保留当时的结果。新比较统一使用 `cbf260fa142afd413ba2cb061117c176632318dc`，目录和运行编号增加 `-v2`，旧记录不能进入新版图 7 或正式验收。

[复跑脚本](../.scratch/simtoolreal-reproduction/evidence/20-campaign.py)读取[原命令](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/e000010.launch)，核对散列，沿用每项一次、种子 42 和条件值 0。原工作树可移除。从集成仓库可在任意新目录重建干净工作树。以下命令用本机已备好的只读输入和运行依赖。

```bash
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
E="$PWD/.scratch/simtoolreal-reproduction/evidence"
V="$T/17/m6s-20261218-02/verified/epoch-000010-best/m6s-20261218-02/verified.json"
EV=$(mktemp -d)/evaluation
git worktree add --detach "$EV" cbf260fa142afd413ba2cb061117c176632318dc
mkdir -p "$EV/.cache" "$EV/dextoolbench/data" "$EV/pretrained_policy"
for name in isaac3-deps isaac3-video; do
    ln -s "$PWD/.cache/$name" "$EV/.cache/"
done
for name in dextoolbench/data pretrained_policy; do
    ln -s "$PWD/$name/"* "$EV/$name/"
done
RUN=("$EV/scripts/isaac3.sh" "$E/20-campaign.py")
OPTS=(--evaluator "$EV" --root "$T/20/campaigns-v2")
"${RUN[@]}" preflight "$V" "${OPTS[@]}"
```

预检使用 CPU，不会创建试验目录。对未运行的存档，确认 GPU 可用后执行 `"${RUN[@]}" run "$V" "${OPTS[@]}"`。脚本自行取得共享 GPU 锁，已有结果会被拒绝。用 `"${RUN[@]}" audit "$V" "${OPTS[@]}"` 独立复算动作和位姿。正式仿真使用下文的单独入口。

旧协议只支持预检和复查。按上面的工作树准备步骤把提交切换为旧版，用另一新目录 `LEGACY`。从集成仓库执行 `scripts/isaac3.sh "$E/20-campaign.py" audit "$V" --legacy --evaluator "$LEGACY"`。旧版复查不能证明末次位姿，不能代替新版重跑。

续训时，`run.json` 必须指定 `resume`，其父存档路径和 SHA-256 须与 `resume.jsonl` 及父文件一致。核对 `restore-state.jsonl` 中两张网络、优化器、课程和计数等 11 项恢复前后的散列。沿父存档取截至该轮的记录。保留父存档、启动记录、解析配置和各段日志的原路径，供绘图、冻结及正式评估复查。

仅供中断恢复的 `kind=recovery` 存档可以作为训练分支的父存档。不能将它直接用于图 7 评估、策略冻结或正式仿真。

## 图 7 和选模

至少给出两个同一训练分支、不同轮次的完整存档评估。下列 `EVAL_A`、`EVAL_B` 和 `SELECTED` 为评估运行编号。用新的 `FIGURE`、`POLICY` 目录分别保存图表和冻结结果。

```bash
scripts/isaac3.sh -m dextoolbench.figure7 plot \
    --campaign "$RESULTS/$EVAL_A/campaign.json" "$RESULTS/$EVAL_B/campaign.json" \
    --output-dir "$FIGURE"
scripts/isaac3.sh -m dextoolbench.figure7 freeze \
    --figure "$FIGURE/figure7.json" --run-id "$SELECTED" --review "$REVIEW" \
    --output-dir "$POLICY"
```

`figure7.png` 左图为程序化工具上的原始平均回合奖励。右图先算每项的平均任务进度，再对 24 项等权平均。横轴为累计训练交互数。第 $e$ 轮日志的轮初计数为 $(e-1)\times393\,216$，两图采用轮末存档的 $e\times393\,216$。评估步、物理子步及复用样本均不计入。奖励来自更新前的采样，存档保存更新后的策略。无已完成回合时奖励留空。另保留 `epochs.csv`、`trials.csv`、`figure7.json` 及原始文件散列。绘图不选模，也不改变训练上限。

右图保留完整的百分比量程。最多 6 个存档时标注各点的训练轮次和平均进度，更多存档仅标注首末两点。星号表示该存档的全部到达都发生在第 0 步零动作预热时。仅在原始目标记录支持该结论时添加星号。标注不改变进度、逐项表或候选列表。见[第 10、16 轮的结果](../.scratch/simtoolreal-reproduction/evidence/20-figure7.md)。

`REVIEW` 指向一次显式判断的 JSON。下列字段记录实际证据，文字不可为空。

| 字段 | 内容 |
|---|---|
| `reward_trend`、`progress_trend`、`tolerance` | 两条曲线各自是否稳定，课程配置容差是否达到 $0.01\,\mathrm m$ |
| `grasp`、`lift`、`manipulation` | 逐项注明观察依据，可引用任务、回合、动作回放或视频及其局限 |
| `convergence`、`selection_reason` | 收敛判断、选择指定存档的理由和剩余问题 |
| `first_run`、`adjustments` | 首轮 `run.json` 的路径，以及按时间顺序记录的调整说明字符串数组。未调整时用空数组 |

## 21、23 和 29 的策略接口

冻结结果为新目录中的 `policy.json`、`config.yaml` 和 `model.pth`。后两份为所选文件的独立副本。源训练存档和评估结果保持原样。用 `from dextoolbench.figure7 import read_frozen_policy` 导入读取器，调用 `read_frozen_policy(Path(POLICY) / "policy.json")` 核对文件散列并返回字典。

| 字段 | 用法 |
|---|---|
| `scope`、`run_id` | 所选评估的 `checkpoint` 和原运行编号。后续正式仿真和真机各用新编号 |
| `platform`、`group_id`、`epoch`、`frame` | `m6s-wuji`、整数 0、训练轮次、累计训练交互数 |
| `inputs.config`、`inputs.checkpoint` | 冻结策略的绝对路径 `path` 和 `sha256`。用这两份文件及指定组号创建 `WujiSapgPlayer` |
| `inputs.m6s_usd`、`inputs.model`、`inputs.dataset` | 仿真机器人、配套参数、B 清单的绝对路径及散列。23 使用相同机器人及明确选定的仿真输入。29 另用现场验收的 C 演示，保留模型差异记录 |
| `policy.training`、`review`、`figure` | 训练运行与存档记录、收敛和选择理由、候选曲线及原始来源 |

正式仿真由任务 21 执行。给出新的 `FORMAL_ID`，不要重复计入图 7 的试验。单任务正式入口相应加 `--scope formal_sim --num_episodes 10 --frozen_policy "$POLICY/policy.json"`。

```bash
FORMAL=(--scope formal_sim --run-id "$FORMAL_ID" --num-episodes 10
    --config-path "$POLICY/config.yaml" --checkpoint-path "$POLICY/model.pth"
    --frozen-policy "$POLICY/policy.json" --output-dir "$RESULTS/$FORMAL_ID")
"${BATCH[@]}" "${FORMAL[@]}" --check-inputs
flock /tmp/simtoolreal-spec-gpu.lock "${BATCH[@]}" "${FORMAL[@]}"
```

`campaign.json` 中的 `campaign.checkpoint_sha256`、`config_sha256` 和 `group_id` 应与冻结清单及任务 29 的相应字段一致。对照时保留仿真与真机各自的阈值、输入和试验范围。策略冻结不授予硬件操作许可。

## 复核正式仿真的 240 次试验

只在上面的正式仿真命令完成后，使用同一目录的 `plan.json` 和 `campaign.json`。复核不启动 Kit 或策略推理。下列命令将重新计算的报告写到标准输出。失败时返回 2，保留原文件。

```bash
CUDA_VISIBLE_DEVICES="" scripts/isaac3.sh -m dextoolbench.eval_m6s verify \
    "$RESULTS/$FORMAL_ID/campaign.json"
```

任务 29 通过同一读取器复核正式仿真。保留冻结的 `policy.json`、候选比较、训练记录、B 文件和回放所在的原路径。

```python
from pathlib import Path
from dextoolbench.eval_m6s import verify_formal_campaign

report = verify_formal_campaign(Path(formal_dir) / "campaign.json")
identity = report["campaign"]
trial = report["tasks"]["hammer/claw_hammer/swing_down"]["trials"][4]
source, digest = trial["source"], report["sources"][trial["source"]]
```

- 正式运行编号须区别于图 7 的候选。各任务均需本次运行的 10 次独立复位、逐次记录和动作回放。用 `identity` 中的 `checkpoint_sha256`、`config_sha256` 和 `group_id` 核对真机策略。每个任务按 `trial` 从 1 编号。上例的 `source` 和 `digest` 对应羊角锤向下挥动第 5 次试验所在的原文件及其 SHA-256。
- 逐次检查工具、起始位姿、抓取框、首个目标和目标顺序。核对每一步的当前目标、下一次动作对应的目标和四对固定关键点的最大距离。仿真用原始记录的 $d\leq0.015\,\mathrm m$ 判定到达。用回放中的位姿重算该距离时，允许 $10^{-5}\,\mathrm m$ 数值差。这个误差限不加到到达阈值上。
- 第 0 步是零动作预热。若此时达到目标，进度按原判据保留，不能归因于随后的动作。存档评估和正式仿真都使用复位前的 `terminal_frame` 核对最后一次判定。每个目标的最小距离须等于实际样本中的最小值。核对进度、完整轨迹成功率、策略用时及终止原因的[逐任务和总体统计](../.scratch/simtoolreal-reproduction/evidence/30-report.md)。
- 试验中断时，使用 `dextoolbench.trial_report` 清点已测、失败、中止及待测项。保留首次运行和复测原因。缺项、存档评估或回归记录均不能通过本入口的完整验收。见[任务 21 核对记录](../.scratch/simtoolreal-reproduction/evidence/21-formal.md)。
