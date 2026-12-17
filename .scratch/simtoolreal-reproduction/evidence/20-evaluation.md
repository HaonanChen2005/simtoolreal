# M6S 与 Wuji 的存档评估、图 7 和策略选择

2026-12-18　[任务 20](../issues/20-figure7.md) · [接口和复跑命令](../../../docs/checkpoint_evaluation.md) · [核对结果](20-evaluation.json) · [本机日志和回放](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20)

[第 10、16 轮对照和图 7](20-figure7.md)记录了续训分支、两轮任务进度和独立回放结果。

## 第 10 轮的真实存档

2026-12-18　[第 10 轮逐任务结果和首次复算](21-e10.md) · [原始评估计划](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns/e000010/plan.json) · [首份存档](17-epoch10.json)

[第 2 次训练](17-train.md)从零开始。第 10 轮的轮初计数为 $3\,538\,944$，轮末计数为 $3\,932\,160$，原始平均回合奖励为 $-2.292584$，课程配置容差为 $0.075\,\mathrm m$。评估使用条件值 0 和种子 42。24 项各测一次，全部超时。每项等权的平均任务进度为

$$
\frac{100\%}{24}\left(\frac{1}{30}+\frac{1}{31}\right)=0.273297\%.
$$

两次到达均发生在带柄板擦的零动作预热阶段。保留原始进度。策略动作开始后到达的目标数为 0，完整轨迹成功率为 $0\%$。重算 $14\,378$ 个动作，最大绝对差为 $1.34\times10^{-7}$。本批只用于图 7，正式仿真仍为 0 次。

[运动记录复查](20-e000010.json)按[五个指腹的位置定义](14-observations.md)重建指腹到工具原点的最近距离。24 项的初始距离中位数为 $194.53\,\mathrm{mm}$。开始执行策略后，每项的最小值都高于对应的初始距离，最小值的中位数为 $198.46\,\mathrm{mm}$。各项工具原点最高时仍比复位时低 $5.62\,\mathrm{mm}$。回放不包含终止后自动复位前的最后一次工具位姿，也不记录接触力。以上结果仅描述回放中的位置变化。

## 首次交接记录

[17](../issues/17-train.md) 的首轮 `m6s-20261218-01` 出现 PhysX 显存分配错误，随后 Critic 前向计算触发 CUDA 显存不足。已复核[首轮审计](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/attempt01-audit.json)和控制台散列。进程返回 1，未完成一轮训练，存档数和 W&B 历史记录数均为 0。第 2 次启动由 17 独立记录。截至本次交接未收到可用于比较的真实存档。图 7、收敛判断和策略冻结均待验收。未生成实验曲线、部署权重或正式仿真分数。

## 评估输入和闭环

1. [发布清单](20-input.md)的 SHA-256 与预期一致。用 [13 的资产](13-robot-validation.md) 和 [14 的临时网络](14-observations.md) 在 CPU 上逐项载入 [24 套 B 输入](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/08-plan.json)。逐项核对目标数、轨迹、工具、碰撞体、网格、抓取框、桌面和策略配置，共 958 个目标。平锅铲翻面使用更新后的 46 个目标。预检不执行试验。
2. [M6S 羊角锤回归记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/regression-only/rollout/eval.json)来自 Isaac Sim 6.2 和 PhysX。使用重算的 v1 工具和 world-01 轨迹。动作、Actor、Critic 分别为 $27/134/156$。显式选条件值 0。权重以固定种子创建，从未训练，轮次和交互计数均为 0。两回合分别用种子 42、43，独立重置环境及 LSTM。实时关节序列和前一步目标一致。读回 4 个碰撞体。可视网格及碰撞体包围框最大误差分别为 $3.74\times10^{-9}\,\mathrm m$ 和 $5.14\times10^{-9}\,\mathrm m$。
3. 两回合各一次零动作预热及 599 个策略步，均在第一个目标超时。均为 $0/37$。四对关键点最大距离的最小值约 $85.96\,\mathrm{mm}$，高于 $15\,\mathrm{mm}$ 判据。按 [19](../issues/19-metrics.md) 的策略步口径每次用时 $599/60\,\mathrm s$。这是闭环诊断。没有由此推断抓取能力或训练效果。
4. 从[压缩动作记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/regression-only/rollout/motion.jsonl.gz)在 CPU 上独立重新推理 1,198 次，重置两次 LSTM。逐项检查实际关节状态、观测和动作。与 GPU 的动作最大绝对差为 $1.01\times10^{-7}$。用四元数和离线目标重算最大关键点距离，最大误差为 $3.31\times10^{-8}\,\mathrm m$。两回合没有发生目标切换，切换判据另见 [19 的受控验证](19-tests.txt)。
5. [KUKA 与 Sharpa 的独立回归](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/kuka-official/eval.json)继续使用原版工具、官方权重和条件值 50。540 步到达全部 37 个目标。逐次结果及目标切换记录逐值等于 [08 的原版对照](08-audit.txt)。上述两个运行均为 `regression`。[30 的汇总入口](../../../dextoolbench/trial_report.py)对两个运行分别按存档评估和正式仿真读取，四次均拒绝。
6. 两次实测从 `48cff16` 上的本地修改启动，各自的 `run.code_sha256` 记录当时文件。后续收紧存档来源检查和正式仿真入口后，重放了已存动作，未再次启动物理仿真。首次命令多传了本入口不接受的 `--headless`，参数解析时退出。改用默认无界面及 `--viz none`。

## 图 7 的受控验证

[逐次统计及绘图测试](../../../dextoolbench/tests/test_figure7.py)在临时目录中写两组受控数据。两套输入均为 24 项，每项 2 次。分别让 6 项和 12 项各有一次完整轨迹，其余为零进度，期望均值分别为 $12.5\%$ 和 $25\%$。这两组数只用于检验计算。未纳入任何实验报告。图表与 CSV 的核对涵盖 96 行逐次记录、两个存档点、未完成回合的空奖励及课程容差。

- 第 $e$ 轮的 `log_frame` 为 $(e-1)\times393\,216$，存档和横轴为 $e\times393\,216$。恢复后沿父存档散列取原分支前缀。拒绝跳轮、重复、重用样本、物理子步、评估步数、任务缺项以及不同种子或代码混用。
- 保存和读取使用 [18 的 CPU 控制场景](18-checkpoints.md)，只重置，禁止采样和参数更新。正例注入受控计数及 Adam 状态，验证独立副本、散列和正式仿真预检。负例确认只有网络与轮次、缺少优化器更新记录的存档不能冻结。实验还需独立核对真实训练来源，文件校验不能证明学习质量。
- 人工指定了受控进度较低的候选，验证程序不会自动改选较高分。缺少抓取、抬升、操作表现、收敛或调整说明时拒绝冻结。保留首次结果。没有修改训练上限或新增早停。

## 本机复核

以下命令仅做 CPU 核对。实际任务入口见[单任务、批量、绘图和冻结说明](../../../docs/checkpoint_evaluation.md)。临时测试文件与实验输出分开。

```bash
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
export M6S_USD="$T/13/asset/m6s.usdc"
export M6S_DATASET="$HOME/Desktop/simtoolreal/outputs/reproduction/B/datasets/b20-v1.json"
export M6S_TRAIN_CONFIG="$T/17/m6s-20261218-01/.hydra/config.yaml"
export PYTHONPATH="$HOME/Desktop/simtoolreal/.cache/issue04/test-deps"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$(mktemp -d)
E=.scratch/simtoolreal-reproduction/evidence
D="$T/20/regression-only"
scripts/isaac3.sh "$E/20-diagnostic.py" audit "$D" "$M6S_USD" "$M6S_DATASET"
scripts/isaac3.sh -m pytest -q -rs -o tmp_path_retention_policy=none \
    dextoolbench/tests/{test_eval_inputs,test_eval_m6s,test_trial_report,test_figure7}.py \
    deployment/tests/test_wuji_sapg.py
```

以下命令在新目录重跑未训练闭环。先释放 GPU 训练锁。沿用本机已有 Kit 许可。实际运行的策略和配置以原始报告中的 SHA-256 为准。

```bash
unset CUDA_VISIBLE_DEVICES
D="$(mktemp -d "$T/20/recheck-XXXXXXXX")/regression-only"
scripts/isaac3.sh "$E/20-diagnostic.py" prepare "$D" "$M6S_USD" "$M6S_DATASET"
flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh -m dextoolbench.eval_isaacsim \
    --platform m6s-wuji --scope regression --run_id issue20-untrained-only \
    --m6s_usd "$M6S_USD" --dataset "$M6S_DATASET" --config_path "$D/config.yaml" \
    --checkpoint_path "$D/untrained.pth" --object_category hammer --object_name claw_hammer \
    --task_name swing_down --num_episodes 2 --eval_seed 42 --trace_goals --viz none \
    --output_dir "$D/rollout"
CUDA_VISIBLE_DEVICES="" scripts/isaac3.sh "$E/20-diagnostic.py" audit "$D" "$M6S_USD" "$M6S_DATASET"
```

[合并后复查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/20/23-combined.log)通过 271 项测试和 16 项子测试。9 条警告来自已有的 OmegaConf 注册、PyTorch JIT 和 AMP 接口。早先两个 pytest 进程共用临时目录，清理时造成一次夹具目录缺失。改为单独目录后整套复查通过。所有受控清单和曲线放在测试临时区。实验目录仅有上述两份回归记录。
