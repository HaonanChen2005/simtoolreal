# 13　天机 M6S 与 Wuji 左手的运动学和接触

2026-12-18 在 Isaac Sim 6.2、Isaac Lab 3.0、PhysX 和 `cuda:0` 上验证了[任务 13](../issues/13-robot-validation.md)。脚本通过 Gym 的 `reset` 和 `step` 控制机器人。没有启动训练、连接实机或发送 ROS 指令。

## 后续任务使用的资产和初始姿态

使用 [13 的 USD](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/asset/m6s.usdc) 和[同目录的参数](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/asset/model.json)。保留 11 的原始资产供对照。两版 `model.json` 逐字节相同。新版本修正了腕部碰撞形状。载入桌面任务时，先检查 USD 的实际碰撞体，再复制环境。旧版 USD 会被拒绝。[旧版拒绝记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/obsolete-11.log)

```python
cfg.assets.robot_profile = "m6s-wuji"
cfg.assets.m6s_usd = "/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/asset/m6s.usdc"
env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
```

- 任务继续使用世界坐标系 $W$。桌体中心为 $(0,0,0.38)\,\mathrm m$，桌面为 $z=0.53\,\mathrm m$。操作侧和工具方向参照 [06 的羊角锤首帧](06-audit.txt)。复验物体的水平位置取 $(0.09,0.08)\,\mathrm m$，手柄正向取首帧 $+X$ 轴在桌面的投影，偏航约 $-170.5^\circ$。工具先从 $z=0.56\,\mathrm m$ 自由下落。没有旋转或镜像任务轨迹。
- 仿真安装假设为 `base_link` 在 $W$ 中的位置 $(-0.102785696,0.747333257,0)\,\mathrm m$，偏航 $-80.5^\circ$。四元数按 $(x,y,z,w)$ 排列为 $(0,0,-0.646123980,0.763232470)$。设备基座脚最低点比基准低 $82\,\mathrm{mm}$，故仅将 M6S 场景地面降到 $z=-0.082\,\mathrm m$。实际安装和外参由 27 核对。
- [按关节名称记录的任务初值](../../../isaacsimenvs/tasks/simtoolreal/m6s/__init__.py)与[逐轴读数](13-audit.json)采用弧度。无复位扰动时，7 个臂关节依次为 $(-1.20859308,1.55320253,-0.03822735,-1.85663569,1.21415639,0.07164255,-0.71639073)$。手座 `l_mount` 上的参考点 $(0.006,-0.085,-0.103)\,\mathrm m$ 位于板擦中心上方 $210\,\mathrm{mm}$。`Link7_L` 的预期世界位置为 $(0.069237,0.240430,0.929019)\,\mathrm m$。单独调用 `m6s_articulation_cfg` 仍以装配零位启动。Gym 任务自动选择 `table_approach=True`。
- 本页使用的 `fixed_start_pose` 和 `fixed_goal_pose` 由测试单独设置，配置四元数按 $(w,x,y,z)$ 排列。录制的物体、桌体和连杆位姿均按 $(x,y,z,q_x,q_y,q_z,q_w)$ 排列。

## 故障、修复和复测

1. [首次腕部检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/red-wrist.log)中，8 个姿态有 6 处假碰撞。取 $(q_6,q_7)=(0.5,0)$ 时，厂家 STL 间距为 $2.687\,\mathrm{mm}$，11 的凸包重叠 $6.173\,\mathrm{mm}$。每侧先试用 5 个凸包，接近限位时仍有假碰撞。[修正后的构建器](../../../isaacsimenvs/tasks/simtoolreal/m6s/geometry.py)沿叉口截面切开三角面。5、7 号连杆各用 9、16 个凸包，保留自碰撞。全机由 87 个碰撞体增至 125 个。质量、惯量、驱动、厂家排除对和关节限值不变。[PhysX 读回和复位](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/runtime.json)
2. [独立核对](../../../isaacsimenvs/tests/test_m6s_asset.py)用 Pinocchio 直接加载组合 URDF，用 Coal 比较厂家三角面与 USD 凸包。按 $13\times19$ 个姿态采样 $q_6\in[-1.047,1.047]$ 和 $q_7\in[-1.570,1.570]$。厂家网格有 211 组分离、36 组相交。旧凸包有 187 组假碰撞。新版在全部样本上与厂家网格的相交判断一致。分离样本的间距平均绝对差为 $0.327\,\mathrm{mm}$，最大为 $1.127\,\mathrm{mm}$。[逐点对照](13-wrist-grid.csv)只覆盖这些采样点。实机第 6、7 轴的耦合行程仍待核实。
3. [旧场景的腕部复位偏差](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/red-pose.log)最大为 $0.24043\,\mathrm m$。按上面的基座与手臂姿态修正。首次沿用旧控制测试时，非零手指初值使未复位环境的平滑目标在第 91 步仍会变化。按 $0.9q_{90}+0.1q_{\mathrm{hand}}$ 核对后，两平台均通过独立复位和延迟测试。
4. 按默认 $10\%$ 关节复位幅度，从模型限位之间均匀采样 $\tilde q$，取 $0.9q_0+0.1\tilde q$。固定 NumPy 种子 26，离线检查 2,000 组姿态。[初次检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/random-check.log)有 25 组指间重叠，最深 $1.74\,\mathrm{mm}$。将食、中、无名、小指的初始掌指关节外展角依次改为 $(-0.20,-0.05,0.09,0.26)\,\mathrm{rad}$。复位噪声不变。复验这 2,000 组时，最小自碰间隙为 $2.44\,\mathrm{mm}$，与最高默认桌面 $z=0.54\,\mathrm m$ 的最小间隙为 $18.94\,\mathrm{mm}$。这个抽样只检查机器人和桌面，不保证任意随机生成的工具都无初始穿透。

## 独立运动学和接触验证

[单轴与自碰撞测试](../../../isaacsimenvs/tests/test_m6s_axes.py)同时运行 54 个场景。每个场景只移动一轴，分别给出 $\pm0.015\,\mathrm{rad}$。90 个策略步后，27 轴方向都正确，最大位置误差为 $4.43\times10^{-6}\,\mathrm{rad}$。按名称与原始 URDF 核对位置、速度及力矩限值。位置限值最大差为 $1.01\times10^{-7}\,\mathrm{rad}$。另让食指与中指相向运动，实测两远端指节的法向接触力峰值为 $0.423\,\mathrm N$。张开后，接触力归零，关节回到起点附近。

[离线复算](13-audit.py)用 Pinocchio 3.9.0 在原始双臂 URDF 上输入逐帧读回的左侧关节位置，右侧保持零位。以独立设定的 $T_{WB}$ 计算参考结果。对每个原始坐标系 $F$，比较该参考结果与 PhysX 所属连杆 $L$ 的实测位姿乘以固定偏移 $T_{LF}$ 的结果。覆盖全部 88 个坐标系。固定坐标系的偏移另由 [11](11-model.md) 与原件核对。共比较 54 个单轴末态，另核对两次抓取的 2,302 个策略步，位置最大误差为 $1.54\,\mathrm{\mu m}$，转角最大误差为 $2.66\times10^{-6}\,\mathrm{rad}$。

[抓取测试](../../../isaacsimenvs/tests/test_m6s_grasp.py)以 $120\,\mathrm{Hz}$ 运行物理仿真，按 $60\,\mathrm{Hz}$ 发送归一化动作。按三次样条插值 8 组逆运动学姿态，按 [12 的位置控制](12-profiles.md)反算动作。两件物体共用同一组动作，最大动作绝对值为 $0.948$。运动中左臂相对位置目标的最大跟踪误差为 $0.00704\,\mathrm{rad}$。握紧目标由接触点雅可比和关节刚度估算，真实受力取自 PhysX。仅在复位时写入初始状态。动作期间未施加辅助力、焊接、直接赋予工具位姿或重写关节状态。机器人仍使用 11 的重力补偿，工具承受 $9.81\,\mathrm{m/s^2}$ 的重力。启动后首个策略步的竖直速度为 $-0.1635\,\mathrm{m/s}$。

两次诊断均使用默认摩擦。读回的静、动摩擦系数在 10 个远端指节碰撞体上均为 $1.5$，其余 115 个机器人碰撞体、工具和桌面均为 $0.5$。诊断关闭了复位扰动、动作延迟和随机外力及力矩。每次记录 1,151 步，约 $19.18\,\mathrm s$，含 $2\,\mathrm s$ 悬停及松手验证。只在该诊断中将回合上限增至 $30\,\mathrm s$。未更改训练回合时长。这次验证不计入策略评估。

| 物体与实测回放 | 质量 | 落稳后的桌面支撑 | 悬停最小抬升 | 悬停高度极差 | 离桌后相对手座的最大位移与转角 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [长方体板擦视频](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/validated/eraser/replay.mp4) · [记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/validated/eraser/replay.npz) | $48.96\,\mathrm g$ | $0.4803\,\mathrm N$ | $209.400\,\mathrm{mm}$ | $0.177\,\mathrm{mm}$ | $0.036\,\mathrm{mm}$，$0.00106\,\mathrm{rad}$ |
| [螺丝刀视频](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/validated/screwdriver/replay.mp4) · [记录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/validated/screwdriver/replay.npz) | $53.94\,\mathrm g$ | $0.5292\,\mathrm N$ | $209.385\,\mathrm{mm}$ | $0.178\,\mathrm{mm}$ | $0.349\,\mathrm{mm}$，$0.01828\,\mathrm{rad}$ |

- 板擦为 $75\times34\times48\,\mathrm{mm}$ 的程序化长方体，密度为 $400\,\mathrm{kg/m^3}$。螺丝刀来自原始程序化训练池。按种子 42 生成 12 种形状各 100 件，再取打乱后从零编号的第 540 项。按握把宽度接近本次夹持跨度选择。握把为 $78.87\times33.18\times39.77\,\mathrm{mm}$，工具头长 $98.19\,\mathrm{mm}$。整体质心沿工具 $+X$ 偏移 $25.61\,\mathrm{mm}$。保留原池输出的几何、惯量和密度。
- 位移以首次高出静止位置 $2\,\mathrm{mm}$ 的抬升采样为参考，在手座坐标系计算到悬停结束的最大变化。此段 4 个远端指节持续受力，小指无接触，桌面支撑力为零。松手后工具自由落回桌面。悬停时，法向力和摩擦力的竖直合力平均值与物重相符。
- [完整读数摘要及散列](13-audit.json)包含两次轨迹的间隙、受力、滑移与逐轴结果。Coal 3.0.2 核对每个采样时刻的 5,047 对自碰撞候选及所有碰撞体到桌体的距离。排除同刚体、关节直连连杆和厂家排除对。两次抓取的最小自碰间隙为 $2.47\,\mathrm{mm}$，最小机器人到桌面间隙为 $9.49\,\mathrm{mm}$。记录频率为 $60\,\mathrm{Hz}$，没有将采样结果外推到采样间隔内。
- [视频生成程序](13-render.py)以实际读回的位姿和 USD 外观网格离线渲染左臂与左手特写，重新着色以区分部件。每 4 步取 1 帧，按 $15\,\mathrm{Hz}$ 播放。视频中的高度、接触力和阶段均从相同记录读取。

命令行选项 `--replay` 只重发归一化动作。两件物体分别重放 1,151 步，本机各步的位置目标、关节角、连杆位姿、物体位姿、法向力与摩擦力均与首次记录一致。[逐项复验结果](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/validated/replay-diff.log)

## 合并观测后的复查

已合入 14 的观测实现，保留[原验收记录](14-observations.md)。用本次最终初始姿态和 13 的 USD 运行 6 个环境，在复位后和接下来的 8 步逐列比较仿真与部署端输入。134 列 Actor 的最大绝对差为 $7.60\times10^{-7}$，Critic 历史距离最大差为 $6.16\times10^{-7}\,\mathrm m$，掌心速度最大分量差为 $2.42\times10^{-7}$。启用默认随机化，未训练的 SAPG 网络在 6 个程序化工具环境中前向运行了 16 步。动作和价值输出分别为 $(6,27)$ 和 $(6,1)$，均为有限值。

[实测摘要](13-tests.txt)另含 Hydra、离线输入和部署测试。原版 KUKA 与 Sharpa 在 8 个环境各运行 600 步，全部曾抬升，累计到达 38 个目标，每步平均奖励 9.047。原版行为与 12 的记录一致。独立测试的日志和回放保存在[本次验证目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/validated)和[合并后的回归目录](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/13/merge14)。

## 复查命令

在任务仓库根目录执行。已接受许可的主机沿用原有 Kit 许可记录。生成文件全部写到新目录。独立 OpenUSD、Kit 和离线渲染分别在不同进程运行。

```bash
export M6S_URDF="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
export WUJI_MJCF="$HOME/Desktop/simtoolreal/outputs/reproduction/hardware/issue10-sources/wuji-left-2.2-v2026.11.26.xml"
export OPENBLAS_NUM_THREADS=1
out=$(mktemp -d "$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/13/recheck-XXXXXXXX")
evidence=.scratch/simtoolreal-reproduction/evidence
scripts/isaac3.sh isaacsimenvs/tests/test_m6s_asset.py
scripts/isaac3.sh scripts/build_m6s.py --urdf "$M6S_URDF" --hand-mjcf "$WUJI_MJCF" --output-dir "$out/asset"
export M6S_USD="$out/asset/m6s.usdc"
run_validation() {
    OMNI_KIT_ACCEPT_EULA=YES flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh "$@"
}
run_validation isaacsimenvs/tests/test_m6s_runtime.py --asset "$M6S_USD" --report "$out/runtime.json"
run_validation isaacsimenvs/tests/test_m6s_axes.py --asset "$M6S_USD" --output "$out/axes"
for tool in eraser screwdriver; do
    run_validation isaacsimenvs/tests/test_m6s_grasp.py --tool "$tool" --asset "$M6S_USD" --output "$out/$tool"
    EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES="" \
        scripts/isaac3.sh "$evidence/13-render.py" --asset "$M6S_USD" --trial "$out/$tool"
done
scripts/isaac3.sh "$evidence/13-audit.py" --urdf "$M6S_URDF" --asset "$M6S_USD" \
    --axes "$out/axes" --trial "$out/eraser" --trial "$out/screwdriver" --report "$out/audit.json"
run_validation isaacsimenvs/tests/test_m6s_grasp.py --tool screwdriver --asset "$M6S_USD" \
    --output "$out/repeat" --replay "$out/screwdriver/replay.npz"
run_validation isaacsimenvs/tests/test_robot_control.py --robot_profile m6s-wuji --m6s_usd "$M6S_USD"
run_validation isaacsimenvs/tests/test_wuji_observations.py --m6s_usd "$M6S_USD" --urdf "$M6S_URDF"
run_validation isaacsimenvs/tests/test_wuji_sapg_runtime.py --m6s_usd "$M6S_USD" --output "$out"
run_validation isaacsimenvs/tests/test_pretrained_rollout.py
```
