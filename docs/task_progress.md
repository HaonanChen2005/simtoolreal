# Issue 19　任务进度核验

[任务与验收条件](../.scratch/simtoolreal-reproduction/issues/19-metrics.md) · [到达判据](adr/0010-evaluation-scope.md) · [测试记录](../.scratch/simtoolreal-reproduction/evidence/19-tests.txt) · [逐次记录样例](../.scratch/simtoolreal-reproduction/evidence/19-trials.json)

## 到达条件

同一坐标系下的工具位姿和目标位姿均用米、`xyzw` 四元数表示。四个关键点在工具坐标系下的偏移为 $(\pm105.75,\pm22.6875,\pm20.325)\,\mathrm{mm}$。前两项同号，第三项独立取正负。它们使用固定尺寸 $(141,30.25,27.1)\,\mathrm{mm}$ 的半长，各乘一次 $1.5$。抓取框尺寸不参与到达判定。

设当前位姿为 $(p,R)$，当前目标为 $(p_g,R_g)$，四个偏移为 $r_i$。计算四对对应关键点的最大距离

$$
d=\max_{1\le i\le4}\left\|(p-p_g)+(R-R_g)r_i\right\|_2.
$$

| 评估 | 配置容差 | 缩放一次后的条件 | 略低于阈值 | 等于阈值 | 略高于阈值 |
| --- | --- | --- | --- | --- | --- |
| 仿真 | $1\,\mathrm{cm}$ | $d\leq1.5\,\mathrm{cm}$ | 推进 | 推进 | 保持 |
| 真机闭环 | $2\,\mathrm{cm}$ | $d<3\,\mathrm{cm}$ | 推进 | 保持 | 保持 |

[Isaac Sim](../isaacsimenvs/tasks/simtoolreal/utils/obs_utils.py) 用 `float32`，[目标位姿节点](../deployment/goal_pose_node.py) 用 `float64`。上表的相邻值取对应精度下与阈值相邻的浮点数。先加偏移再减两个世界坐标会引入舍入误差。例如，沿 $x$ 轴平移 $15\,\mathrm{mm}$ 时，旧版仿真可能判为超限。评估时分别计算平移差和旋转后的偏移差，再相加。保留原比较符和训练阶段的运算顺序。

## 目标推进和逐次记录

[TaskProgress](../simtoolreal_shared/task_progress.py) 对每个有效观测只检查当前目标。满足一次就推进一个目标。闭环节点每条相机消息最多使用一次。相邻目标相同时，必须等下一条有效消息。开环仍按固定周期推进。对长度为 $K>0$ 的目标位姿序列，按顺序到达 $k$ 个目标时，任务进度为 $P=100\%\times k/K$。到达 $8/10$ 后中止，保留 $80\%$。空序列无有效分数。

[仿真入口](../dextoolbench/eval_isaacsim.py) 把各次试验保存在 `eval.json` 的 `trials` 中。计数和终止原因取自环境在自动重置前发布的 `episode_final`。保持原版计时口径，策略步数除以 $60\,\mathrm{Hz}$，不含零动作预热。预热时若已结束，记录该次结果。

| 字段 | 含义 |
| --- | --- |
| `scope` | 回归 `regression`、训练中存档评估 `checkpoint`、正式仿真 `formal_sim`、真机 `real`。分别统计 |
| `platform`、`checkpoint`、`trajectory` | 机器人平台、存档和轨迹版本。仿真入口保留两份文件的 SHA-256，路径见 `inputs` |
| `object_category`、`object_name`、`task_name`、`trial` | 工具类别、工具实例、任务和从 1 开始的试验编号 |
| `tolerance_m`、`keypoint_scale`、`threshold_m`、`comparison` | 配置容差、缩放系数、实际阈值和比较符 |
| `goals_reached`、`total_goals`、`progress_pct` | $k$、$K$ 和百分数 |
| `policy_steps`、`elapsed_sec`、`status`、`termination_reason` | 仿真策略步数、耗时、结果分类和具体终止原因 |

`trial_record` 区分完整轨迹 `completed`、失败 `failed`、中止 `aborted` 和缺项 `missing`。失败和中止保留已达目标数及进度。缺项的进度与耗时均为 `null`。完成全部目标只表示轨迹完成。

按训练存档、正式仿真和真机分别统计时，使用[多任务汇总入口](../.scratch/simtoolreal-reproduction/evidence/30-report.md)。[当前覆盖率与原版闭环](reproduction_results.md)单列。

## 复查

以下命令在仓库根目录运行。第一组使用现有本机测试依赖。[逐次记录](../.scratch/simtoolreal-reproduction/evidence/19-trials.json)使用合成位姿和模拟时间，标有 `test_only`。

```bash
evidence=.scratch/simtoolreal-reproduction/evidence
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PWD/.cache/issue04/test-deps" scripts/isaac3.sh -m pytest -q simtoolreal_shared/tests/test_task_progress.py
scripts/isaac3.sh "$evidence/19-trials.py" | cmp - "$evidence/19-trials.json"
```

[仿真检查](../.scratch/simtoolreal-reproduction/evidence/19-isaac.py)沿用 [Isaac Lab 3 启动方式](isaac3_baseline.md#启动)。测试体原点与质心重合，重力和随机外力关闭。这样可以隔离刚体变换的舍入误差。两次试验分别在 $8/10$ 时超时和 $10/10$ 时完成。

```bash
scripts/isaac3.sh "$evidence/19-isaac.py"
```

[目标位姿节点检查](../.scratch/simtoolreal-reproduction/evidence/19-goal-node.py)使用 ROS 1 的 `PoseStamped` 消息，在导入节点前隔离 `rospy` 通信。所需 Ubuntu 软件包仅解包到本机缓存，版本见测试记录。检查不启动 ROS 通信，不连接真机。以上结果均不计入正式评估。

```bash
PYTHONPATH="$PWD/.cache/issue04/test-deps:$PWD/.cache/issue04/axes/pytest-aux:$PWD/.cache/issue19/ros1-typecheck/usr/lib/python3/dist-packages" \
  scripts/isaac3.sh "$evidence/19-goal-node.py"
```

[单任务入口复核](../.scratch/simtoolreal-reproduction/evidence/19-eval.py)使用官方羊角锤和两条诊断序列。预热时到达唯一目标的两次记录均为 $1/1$，策略步数为 0。让工具自由下落时，两次均在第 8 个目标后跌落，保留 $8/10$、$80\%$ 和 `fall`。[入口记录](../.scratch/simtoolreal-reproduction/evidence/19-eval.txt)仅用于验证计数与终止原因。

```bash
scripts/isaac3.sh "$evidence/19-eval.py"
```

[受控中止检查](../.scratch/simtoolreal-reproduction/evidence/19-interrupt.py)在 Isaac Sim 的两次实际步进间触发 `KeyboardInterrupt`。指定 `--output_dir` 时，入口先写入 `eval.json`，再传递中止信号。[三次试验记录](../.scratch/simtoolreal-reproduction/evidence/19-interrupt.txt)依次为完成 $10/10$、中止 $8/10$、未开始。前两次按实际进度计算，均值为 $90\%$。未开始的试验不进入均值。这个检查不覆盖进程被强制终止或断电的情况。

```bash
scripts/isaac3.sh "$evidence/19-interrupt.py"
```
**启动异常。** 一次 Kit 启动在环境重置前以 139 退出。Kit 自动向 NVIDIA 上传了崩溃转储，服务端返回 HTTP 200。该次未产生试验结果。随后仅在复跑进程中隔离外网，并核对了缓存的地面资源。两次受控中止均按预期返回 130，所有试验字段相同。详见[启动与复测记录](../.scratch/simtoolreal-reproduction/evidence/19-startup.txt)。
