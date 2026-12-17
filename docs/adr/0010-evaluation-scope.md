# 用任务进度评估主方法，分开报告仿真和真机结果

为与论文的轨迹跟踪实验对照，以平均任务进度为主要指标，另记录完整轨迹成功率、执行时间和失败原因。任务进度衡量按序到达目标位姿的比例，不能据此认定工具已完成实际功能。

DexToolBench 的 24 个工具与任务组合各进行 10 次仿真评估和 5 次真机评估，共 240 次仿真和 120 次真机试验。真机按条件分批验证。当前范围仅覆盖 SimToolReal 主方法，暂不复现对比和消融实验。

## 目标位姿到达判据

为复现官方代码的闭环评估行为，保留仿真和真机各自的配置及比较符。两者均使用固定尺寸的四个关键点。关键点相对工具原点的偏移量和配置阈值各乘一次 $1.5$。以当前位姿和目标位姿下四对对应关键点的最大欧氏距离 $d$ 判定到达。满足条件一次即推进到下一个目标。

| 评估环境 | 配置阈值 | 缩放后判据 |
|---|---:|---:|
| Isaac Gym 和 Isaac Sim | 1 cm | $d \leq 1.5\,\mathrm{cm}$ |
| 真机闭环部署 | 2 cm | $d < 3\,\mathrm{cm}$ |

仅用于评估，训练阶段另按课程调整容差。可查阅 [Isaac Gym 判定](../../isaacgymenvs/tasks/simtoolreal/env.py#L2606)、[Isaac Sim 评估配置](../../dextoolbench/eval_isaacsim.py#L158)、[Isaac Sim 判定](../../isaacsimenvs/tasks/simtoolreal/utils/obs_utils.py#L192)和[真机目标节点](../../deployment/goal_pose_node.py#L77)。
