# 工程规范复核

对照 `f330d4d..ad68a26` 的独立工程规范评审，在 `d7b07b7` 起修正。

## 17 新训练目录

原 Python 预检进入回调前，Hydra 已替换同名快照。现用 Hydra 启动回调独占新运行目录。脚本仍先拒绝旧目录，外部监测脚本仍管理自己的日志。独立运行时在新目录内独占创建控制台日志。初始解析配置和运行清单均独占创建。

用虚拟配置在本机单独运行 Hydra。旧配置原值为 `original`，修复前变为 `{}`，修复后退出且仍为原值。另检查新目录、含作业名的插值目录、两个编号的多次运行与旧目录脚本入口。完整预检通过 `scripts/isaac3.sh isaacsimenvs/tests/test_m6s_training_run.py -v` 复查，需设置 17 的 SDK、资产和恢复存档环境。

[实际入口 6 项测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/17/updated-training-preflight.log)通过，覆盖直接预检、脚本启动、原配置、缓存、离线跟踪和续训。预检没有启动训练。

## 20、21 训练来源和可比性

| 评审发现 | 处理和复核 |
| --- | --- |
| 固定目标训练可能入选 | 逐段复核候选和父存档配置、模型文件及运行记录。同步修改固定目标和散列后仍拒绝。真实第 10、16 轮原始配置均通过训练来源检查 |
| 缺少目标记录的回放可能入选 | 两类仿真共用按序重算，详见[规格复核](92-spec.md)。测试夹具生成临时逐帧数据，拒绝伪计数、损坏运动文件和测试标记。独立诊断仍使用 `regression` |
| 版本核对遗漏策略构造和初始关节位姿 | [评估清单](../../../dextoolbench/eval_isaacsim.py)覆盖 63 份源码及配置，包含 `network_builder.py` 和 `m6s/__init__.py`。用已提交内容重算散列。逐任务及跨存档核对提交、机器人、配置、种子和组号。不同版本、改动后的依赖或不同角色均拒绝 |

[仿真、选模与汇总测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/simulation.log)通过 329 项。另 3 项需要加载训练配置，在[独立 CPU 写入与冻结测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/controls-green.log)中全部通过。[双平台输入与策略测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/evaluation-inputs.log)通过 126 项和 16 个子测试。临时结果不计入实验。

## 22、28 输出目录和 30 滚动进度

- 原报告入口仅防止同名文件替换。现[统一保护](../../../dextoolbench/data_paths.py)官方原件、B 和 C 的数据目录、训练目录、存档与冻结副本。识别 `0_m6s_wuji_sapg/nn`、`last` 和 `recovery`。直接路径及目录软链接均已测试。
- 原清点遇到新平台试验会中止。[滚动清点](30-coverage.py)按 `scope` 和 `run_id` 分开复核。两份早期记录各为 $0.273297\%$，两次命中均在预热。[历史清点](30-coverage-reviewed.txt)保留来源限制。[复评过程快照](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/coverage-during-v2.txt)单列未完成运行，未混入正式试验。正式报告由 30 随复评进度刷新。

## 三项维护建议

1. 仿真和 ROS 部署共用固定场景设置。前者读取固定序列，后者由目标节点推进。[配置对照](../../../dextoolbench/tests/test_eval_m6s.py)核对姿态、扰动和关键点参数。
2. 现场索引、系统辨识与真机导入共用[批次字段](../../../simtoolreal_shared/site_batch.py)。空白和非文字的开放项均拒绝。各用途继续分别查验权限和来源。索引 6 项通过，[辨识和实机记录测试](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/site-batches.log)通过 141 项及 20 个子测试。没有使用现场设备。
3. 训练任务负责[课程快照与恢复](../../../isaacsimenvs/tasks/simtoolreal/utils/curriculum.py)，适配器只安排首次复位。版本字段拒绝布尔值。存档格式和课程推进逻辑不变。[17 项 CPU 检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/92/curriculum-green.log)通过。对[第 200 轮真实存档](92-e200-restored.json)独立恢复后和第一次复位后，11 类状态的散列均与存档一致。

本机已确认 Kit 许可。以下命令仅用 CPU 做受控恢复，不运行物理步或更新策略。

```bash
T="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets"
E=.scratch/simtoolreal-reproduction/evidence
V="$T/17/m6s-20261218-04/verified/epoch-000200-last/m6s-20261218-04/verified.json"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" OMNI_KIT_ACCEPT_EULA=YES scripts/isaac3.sh "$E/92-restore.py" "$V" \
    | cmp - "$E/92-e200-restored.json"
```
