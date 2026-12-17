# 双平台关节映射与位置控制

2026-12-18 在本机的 Isaac Lab 3.0、Isaac Sim 6.2 和 PhysX 上检查了[任务 12](../issues/12-profiles.md)。两套机器人使用同一个 Gym 任务。设备侧用本机驱动的离线数据类型和纯计算函数核对，未建立 SDK 或 ROS 连接，未训练策略。

## 选择机器人

[共享配置](../../../simtoolreal_shared/robot_profile.py)把策略列与设备轴号、仿真关节名对应起来。默认配置保留 KUKA 与 Sharpa。用下列设置在原入口选择天机左臂与 Wuji 2.2 左手。须保留 [11 的 USD 与同目录的 model.json](11-model.md)。

```python
cfg.assets.robot_profile = "m6s-wuji"
cfg.assets.m6s_usd = "/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/asset/m6s.usdc"
env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
profile = env.unwrapped.robot_profile
```

在已有的 `launch_simulation` 作用域内创建环境。Hydra 对应选项为 `env.assets.robot_profile=m6s-wuji` 和 `env.assets.m6s_usd=/绝对路径/m6s.usdc`。原平台用 `kuka-sharpa`。任务构造时根据已选机器人的关节数设置动作维度，按观测字段列表计算张量宽度。读取 PhysX 关节名，逐轴核对位置和速度限值。关节缺失、重复、限位不符或输入动作形状错误时拒绝继续。原版策略不能用于新平台。

| 机器人 | 策略顺序 | 设备离线接口 |
| --- | --- | --- |
| 天机 M6S 与 Wuji | 先 `Joint1_L` 至 `Joint7_L`，再按拇、食、中、无名、小指各 4 轴，共 27 维 | SDK A 左臂 1 至 7，角度用度，速度用度每秒。左手使用弧度和弧度每秒。依次使用 NID 1–4、6–9、11–14、16–19、21–24。各指第 5 个槽保留 |
| KUKA 与 Sharpa | 原版 `JOINT_NAMES_ISAACGYM`，7 轴加 22 轴，共 29 维 | 原版 JointState 使用弧度。臂为 `iiwa_joint_1` 至 `iiwa_joint_7`，手指令为 `joint_0.0` 至 `joint_21.0`。反馈也接受原版 Sharpa 节点发布的 22 个英文关节名，节点已将读数从度换为弧度 |

`profile.sim_order(robot.joint_names)` 返回两个索引。用 `q_sim[:, order.to_policy]` 读取策略顺序，用 `q_policy[:, order.to_sim]` 写入仿真顺序。Wuji 的第一个拇指关节在 PhysX 第 7 列，下一关节在第 12 列，列号从 0 开始。按同一关节的局部轴正向转换，不对左手另做符号翻转。仿真端用弧度和弧度每秒。

`profile.to_device(q)` 接受一组按策略顺序排列的绝对关节目标，返回臂和手两组 `(轴号或名称, 数值)` 对。`profile.from_device(arm, hand)` 接受带编号的反馈，可分别传位置和速度，返回策略顺序的弧度或弧度每秒。保留越界反馈供故障检测。重复、缺失、保留编号及非有限值会报错。

## 限位差异

仿真沿用各自 URDF 的 `lower`、`upper` 和 `velocity`。[离线核对](12-device.py)检查了 [11 的输入散列及运行读数](11-runtime.json)，并对照天机 `ArmState.checked_copy` 和 Wuji `map_feedback`。用每轴单独的 $\pm 0.2\,\mathrm{rad}$ 以及整组上下界共 56 组样本，打乱回读顺序。位置往返最大误差为 $2.78\times 10^{-17}\,\mathrm{rad}$。另核对正负速度。PhysX 与模型位置限值最大差为 $1.01\times 10^{-7}\,\mathrm{rad}$。

设备命令采用模型与本机交接参考范围的交集。策略顺序的 `command_lower`、`command_upper` 均用弧度，超界时拒绝转换。天机参考采用 [10 核对的 ccs_m6_40.MvKDCfg](10-hardware.md)，其第 1、3、5 轴为 $\pm170^\circ$，小于 URDF 的约 $\pm178^\circ$。第 4 轴参考为 $[-145,60]^\circ$。Wuji 的 `hand2_control.DEGREE_LIMITS` 与 URDF 端点最大差为 $0.0007963\,\mathrm{rad}$。拇指屈曲、外展的 URDF 下限比驱动参考表各低 $0.0001761$ 和 $0.0004701\,\mathrm{rad}$。

这些范围仅供离线核对。天机 [SDK 源码](/home/daisy/tianji-wuji-ik/tianji/control/src/tianji_control/state.py)和 [Wuji 映射表](/home/daisy/tianji_tele/dex-teleop-tianji/src/wujihandros2/wujihand_driver/wujihand_driver/hand2_control.py)不能确认本机实际零点、关节方向、耦合行程或现场批准的限值。[22](../issues/22-ros2.md)仍需验证部署端的位置、速度、相邻变化量和超时保护。[27](../issues/27-site.md)核实现场身份、轴向、限位与防护，尤其是第 6、7 轴耦合。

## 动作与复位

[共享动作计算](../../../simtoolreal_shared/joint_control.py)接收归一化动作和上一步关节目标。策略周期为 $\Delta t=1/60\,\mathrm{s}$。设 $C$ 表示逐关节限位，$q$ 为上一步目标，$a$ 为动作。默认速度缩放为 $s=1.5\,\mathrm{rad/s}$，臂和手平滑系数均为 $0.1$，可分别设置。

$$
r_{\mathrm{arm}}=C(q+s\Delta t\,a),\qquad
r_{\mathrm{hand}}=q_{\min}+\frac{a+1}{2}(q_{\max}-q_{\min}),\qquad
q'=C((1-\alpha)q+\alpha r).
$$

每个策略步更新一次目标，两个 $120\,\mathrm{Hz}$ 物理步共用这一目标。复位时用本环境的新位置初始化目标。延迟队列采用策略顺序，在新回合首步填入当前动作。

[双平台实测](../../../isaacsimenvs/tests/test_robot_control.py)在两个环境中使用不同方向或幅度，前 12 步给臂位置增量，后 78 步保持臂目标，手部保持同一绝对目标。逐步比较解析结果、执行器指令和策略读到的前一步目标。直接从父子刚体相对旋转计算角度变化，与按模型轴方向计算的关节变化核对。分别在关闭和开启动作延迟时只让第二个环境超时，核对两个环境的后续指令。

| 平台 | 最大指令误差（rad） | 末步最大位置误差（rad） | 最大相对旋转误差（rad） |
| --- | ---: | ---: | ---: |
| [M6S 与 Wuji](12-m6s.json) | $9.97\times10^{-8}$ | $2.62\times10^{-5}$ | $3.67\times10^{-7}$ |
| [KUKA 与 Sharpa](12-kuka.json) | $9.54\times10^{-7}$ | $1.74\times10^{-4}$ | $5.55\times10^{-7}$ |

## 后续任务

- 13 使用 `assets.m6s_base_pos`。本次为避开桌体，暂将底座放在环境局部 $(-0.6,0,0)\,\mathrm{m}$，以装配零姿态开始，关闭关节复位噪声。桌面、任务起始姿态、抓取与抬升仍需验证。姿态帧已按当前平台输出关节名，原版 HTML 查看器仍引用 KUKA 网格。
- 14 使用 `profile.palm_body` 和 `profile.fingertip_bodies`。当前 M6S 取 `Link7_L` 和五个远端刚体，指序与原版观测相同，为食、中、无名、拇、小指。已适配关节列和维度。掌心及指腹偏移仍沿用原版，须以 11 的坐标变换和网格重新确定。当前不能据此训练。
- 17 使用上述选择项并从零训练。原版回归的 8 个环境只用于验证官方权重，不改变正式训练规模。22 可直接调用 `load_robot_profile` 和 `joint_targets`，不需要启动 Kit。

## 原版回归和复查

[测试摘要](12-tests.txt)包含驱动源码散列、离线核对和运行结果。另存[完整日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/12)。KUKA 与 Sharpa 的原版动作对照运行 20 步，与作者 NumPy 实现的最大目标差为 $3.32\times10^{-6}\,\mathrm{rad}$。原版 Actor、Critic 和动作维度仍为 140、162 和 29。保持 [03 的 Critic 字段记录](../issues/03-isaac3.md)，存档中第 152 列与旧版普通关键点距离一致，和固定尺寸版本最大差为 0.214413，留给 14 复核。

默认官方权重分别在 8 个并行环境中执行 600 个策略步，8 个环境都出现了抬升，累计到达 38 个目标，每步平均奖励 9.047。这是程序化工具上的策略回归测试，未计入正式评估。

以下命令在仓库根目录执行。该机已有 Kit 许可记录，环境变量限于本次仿真。

```bash
export M6S_USD=/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/asset/m6s.usdc
out=$(mktemp -d /home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/12/recheck-XXXXXXXX)
scripts/isaac3.sh simtoolreal_shared/tests/test_robot_profile.py -v
scripts/isaac3.sh .scratch/simtoolreal-reproduction/evidence/12-device.py --m6s_usd "$M6S_USD"
run_robot_check() {
    OMNI_KIT_ACCEPT_EULA=YES flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh "$@"
}
run_robot_check isaacsimenvs/tests/test_robot_control.py --robot_profile m6s-wuji --m6s_usd "$M6S_USD" --report "$out/m6s.json"
run_robot_check isaacsimenvs/tests/test_robot_control.py --robot_profile kuka-sharpa --report "$out/kuka.json"
for check in gym_register action_pipeline transfer_invariants obs_action_spec dextoolbench_reset pretrained_rollout; do
    run_robot_check "isaacsimenvs/tests/test_${check}.py" || break
done
```
