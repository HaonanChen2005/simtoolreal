# M6S 与 Wuji 的策略观测和 SAPG 前向检查

2026-12-18 在本机完成[任务 14](../issues/14-observations.md)。使用 [11 的 USD 与参数](11-model.md)、[12 的关节顺序](12-profiles.md)、Isaac Lab 3.0、Isaac Sim 6.2 和 PhysX。另在 13 的新版碰撞资产上复验。两份 `model.json` 的 SHA-256 一致。本次场景仍用 12 的临时底座位置与装配姿态。检查另覆盖旋转和平移后的底座。现场安装、反馈时延和接触稳定性不在本次验收内。

[实测摘要](14-tests.txt) · [完整日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/14) · [字段定义](../../../simtoolreal_shared/observation_layout.py) · [部署输入](../../../simtoolreal_shared/policy_inputs.py) · [仿真观测](../../../isaacsimenvs/tasks/simtoolreal/utils/obs_utils.py)

## 输入顺序和来源

下表按零起始列号列出左闭右开区间。所有空间量都用任务坐标系的轴。仿真先减去各环境原点，部署先把基座、工具和目标变换到同一任务坐标系。位置用米，角度用弧度。四元数用 $(x,y,z,w)$，新平台统一选 $w\ge 0$。若 $w=0$，向量部分首个非零分量为正。配置中的固定起始和目标位姿仍按 $(w,x,y,z)$ 填写。

| 字段 | Actor | Critic | 物理含义与数据来源 |
|---|---|---|---|
| `joint_pos` | `0:27` | `0:27` | 天机左臂和 Wuji 左手位置反馈，经 `profile.from_device` 转换。按模型上下限计算 $2(q-q_{\min})/(q_{\max}-q_{\min})-1$ |
| `joint_vel` | `27:54` | `27:54` | 同一组关节的速度反馈，单位为 $\mathrm{rad/s}$。实际采样质量待现场核对 |
| `prev_action_targets` | `54:81` | `54:81` | 策略节点上一拍平滑、限位后的绝对关节目标。复位使用当前关节位置 |
| `palm_pos` | `81:84` | `81:84` | 基座外参、关节反馈和源 URDF 正向运动学给出的掌心表面位置 |
| `palm_rot` | `84:88` | `84:88` | 由同一正向运动学得到的 `l_wrist` 朝向 |
| `palm_vel` | — | `88:94` | 仿真掌心线速度和角速度。按 $v_P=v_C+\omega\times(p_P-p_C)$ 从法兰合并刚体质心 $C$ 换算至掌心 $P$ |
| `object_rot` | `88:92` | `94:98` | 感知节点给出的当前工具朝向。部署需用已标定的相机外参 |
| `object_vel` | — | `98:104` | 仿真工具质心线速度和角速度 |
| `fingertip_pos_rel_palm` | `92:107` | `104:119` | 用正向运动学计算五个指腹表面位置，各自减掌心位置。指序为食、中、无名、拇、小指 |
| `keypoints_rel_palm` | `107:119` | `119:131` | 感知节点提供工具位姿，抓取框提供尺寸。四个工具关键点各自减掌心位置 |
| `keypoints_rel_goal` | `119:131` | `131:143` | 目标位姿节点提供当前目标。四个工具关键点各自减对应的目标关键点 |
| `object_scales` | `131:134` | `143:146` | 视觉流程给出的抓取框三条全长，各除以 $0.04\,\mathrm m$ |
| `closest_keypoint_max_dist` | — | `146:147` | 当前目标下，四对关键点最大距离的历史最小值。默认使用固定尺寸 |
| `closest_fingertip_dist` | — | `147:152` | 本回合内，五个厂家指尖点各自到工具原点的历史最小距离。由 [15](15-reward.md) 修正，换目标后保留 |
| `lifted_object` | — | `152:153` | 本回合曾抬升的标记 |
| `progress` | — | `153:154` | 当前计时步数 $t$ 的 $\log(1+t/10)$ |
| `successes` | — | `154:155` | 本回合累计到达数 $k$ 的 $\log(1+k)$ |
| `reward` | — | `155:156` | 仿真最近一次奖励乘 $0.01$ |

关节顺序为左臂 7 轴，再按拇、食、中、无名、小指各 4 轴。控制顺序和指腹观测顺序不同。设 $J$ 为关节数，Actor 宽度为 $3J+53$，Critic 宽度为 $3J+75$。两组输入都裁剪到 $[-10,10]$。启动时按字段计算宽度，拼接前再逐项检查。新平台拒绝同宽错序和将训练专用字段传给策略的配置。

## 手部和工具几何

- 在 `l_wrist` 和各 `*_tip_sensor_frame` 的源碰撞网格中，取局部 $X,Z$ 包围区间的中点。从 $Y=-0.1\,\mathrm m$ 沿 $+Y$ 发射射线，取掌侧的首个交点。采用这个几何参考点，不推断实际压力中心。下面列出毫米值。
- [仿真](../../../isaacsimenvs/tasks/simtoolreal/m6s/observation.py)从 `model.json` 读取 `body_from_frame`，分别将掌心及腕部朝向变换到 `Link7_L`，把垫面点及厂家指尖点变换到五个末节刚体。奖励、终止和历史距离都使用 `*_tip` 的原点，保留横向偏移。Actor 使用指腹。两者相距 $11.63$ 至 $16.65\,\mathrm{mm}$。
- [离线检查](../../../simtoolreal_shared/tests/test_policy_inputs.py)核对网格散列，用 Pinocchio 和射线交点独立验证部署端的 yourdfpy 正向运动学。基座平移 $(-0.12,0.68,0.081)\,\mathrm m$，偏航 $-0.8\,\mathrm{rad}$。检查零姿态和 27 个非零关节角。另用工具绕 $Z$ 轴旋转 $90^\circ$、目标绕 $X$ 轴旋转 $180^\circ$ 的算例检查误差方向和顺序。

| 局部坐标系 | $X$ | $Y$ | $Z$ |
|---|---:|---:|---:|
| 掌心，`l_wrist` | −5.244264 | −11.949741 | −37.491810 |
| 食、中、无名指的垫面 | 0.000475 | −7.279778 | −15.413289 |
| 拇指的垫面 | 0.000563 | −9.594285 | −17.434475 |
| 小指的垫面 | 0.000475 | −6.939190 | −15.438203 |

抓取框以工具原点为中心。设全长为 $b$，四个符号向量依次为 $(1,1,1)$、$(1,1,-1)$、$(-1,-1,1)$ 和 $(-1,-1,-1)$。位姿 $(p,R)$ 对应的第 $i$ 个点为

$$
k_i(p,R)=p+R\left(\frac{1.5}{2} b\odot c_i\right).
$$

[Gym 对照](../../../isaacsimenvs/tests/test_wuji_observations.py)使用官方羊角锤抓取框 $b=(0.10,0.0225,0.015)\,\mathrm m$。6 个环境随机复位，沿两组相反方向步进 8 次。逐列比较实时观测和离线重算值。Actor 最大绝对差为 $7.60\times10^{-7}$。Critic 的 6 个历史距离与独立计算的最大差为 $4.68\times10^{-7}\,\mathrm m$。另从法兰原点换算掌心速度，最大分量差为 $2.68\times10^{-7}$。所有输入、奖励和前向输出均为有限值。

## 与原平台的差异

1. [原版 Isaac Gym](../../../isaacgymenvs/tasks/simtoolreal/env.py)用带偏移的指腹计算距离。当前 Lab 的 KUKA 任务沿用其原有的末节刚体原点距离。新平台采用 Wuji 厂家定义的指尖点。供 [15](../issues/15-reward.md) 复查。
2. 原版 Gym 和 Lab KUKA 的 Critic 也使用扰动后的抓取框。新平台把抓取框估计误差限定在 Actor，保留训练专用的真实尺寸。测试将全长统一放大 $20\%$，只改变 Actor 的两组关键点和尺度。该值是诊断输入。[16](../issues/16-randomization.md) 负责训练扰动范围。
3. [03 的已知差异](../../../docs/isaac3_baseline.md#导入与回归)已复现。官方存档 `states[:, 152]` 与普通尺寸的历史最小距离完全一致，与固定尺寸版本最大相差 $0.214413\,\mathrm m$。保留当前源码的 `fixed_size_keypoint_reward=True`。M6S 对应列为 `146`，在上述试验末步与普通尺寸版本最大相差 $0.046746\,\mathrm m$。该字段仅供 Critic 使用。未证明原训练与当前实现等价。
4. 原版 KUKA 保留 140 维 Actor、162 维 Critic 和 29 维动作。原策略在 8 个环境各执行 600 步，全部曾抬升，累计到达 38 个目标，每步平均奖励 9.047。结果与 [12](12-profiles.md) 一致。

## 存档和部署入口

[加载器](../../../deployment/wuji_sapg.py)使用训练运行的 `.hydra/config.yaml`、指定存档和所选机器人配置。启动时检查平台、列顺序、尺度、组数、权重和归一化张量。若存档包含采样记录，还检查两组输入宽度和组号顺序。仅读取指定文件。训练前 Hydra 使用 JSON 字符串存储的 $29/140/162$ 为占位值，加载时按模型及字段重新计算，并严格核对存档。也接受已写入真实宽度的配置。

[训练代码](../../../rl_games/rl_games/common/a2c_common.py)按顺序生成组号 $50,40,30,20,10,0$。在这套配置中，记录回合统计的是末组，即组号 $0$。原版 [RlPlayer](../../../deployment/rl_player.py) 固定填入 $50$，保留该行为供 KUKA 回归。新平台必须传入组号。本次使用 $0$，与训练统计口径相同。[20](../issues/20-figure7.md)、[21](../issues/21-sim-eval.md) 和 [22](../issues/22-ros2.md) 应在各自记录里保存实际使用的 `group_id`。组号是条件值，不能用组下标代替。

下例说明部署所需参数。单环境输入先增加批次维度。关节状态先按 [12](12-profiles.md) 的映射转换。工具和目标位姿都用任务坐标系。策略节点保留上一步目标，按回合复位 LSTM。返回值仍须经过动作计算和设备侧检查。

```python
from deployment.wuji_sapg import WujiSapgPlayer
from simtoolreal_shared.policy_inputs import WujiPolicyInputs

inputs = WujiPolicyInputs(m6s_usd, urdf, base_pose=task_from_base_xyzxyzw)
player = WujiSapgPlayer(config_path, checkpoint_path, profile=inputs.profile, group_id=0)
player.reset()
obs = inputs.actor(q=q, qd=qd, previous=previous, object_pose=tool_xyzxyzw,
                   goal_pose=goal_xyzxyzw, box_size_m=full_lengths_m)
actions = player.get_normalized_action(obs[None])
```

[离线网络检查](../../../deployment/tests/test_wuji_sapg.py)用原架构生成临时未训练权重。每组独立对照两步 LSTM 及非对称价值网络。另检查局部复位、错误组号、同宽错序、异常输入、错误权重和采样列。[训练接口检查](../../../isaacsimenvs/tests/test_wuji_sapg_runtime.py)在 GPU 上使用 6 个程序化工具环境，开启任务默认随机化，连续前向 16 步。环境输出分别为 $(6,134)$ 和 $(6,156)$。加载器在最后一列添加组号。网络输入宽度为 $135$ 和 $157$，动作和价值输出形状为 $(6,27)$ 和 $(6,1)$。临时存档在检查后删除。未训练、未使用设备、未测量任务进度。真实训练存档仍需由 17、18 验收。

## 复查命令

在任务工作区根目录执行。保留现有 `isaac3` 依赖。Kit 许可沿用本机已有记录。换用 13 的资产时，只修改 `M6S_USD` 的目录。每次运行都使用新输出路径。

```bash
export M6S_URDF="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
export M6S_USD="$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/11/asset/m6s.usdc"
out=$(mktemp -d "$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/14/recheck-XXXXXXXX")
scripts/isaac3.sh simtoolreal_shared/tests/test_policy_inputs.py -v
OMP_NUM_THREADS=1 scripts/isaac3.sh deployment/tests/test_wuji_sapg.py -v
OMP_NUM_THREADS=1 scripts/isaac3.sh .scratch/simtoolreal-reproduction/evidence/14-hydra.py \
  env.assets.robot_profile=m6s-wuji env.assets.m6s_usd="$M6S_USD" hydra.run.dir="$out/hydra"
check_policy_inputs() {
    OMNI_KIT_ACCEPT_EULA=YES flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh "$@"
}
check_policy_inputs isaacsimenvs/tests/test_wuji_observations.py --m6s_usd "$M6S_USD" --urdf "$M6S_URDF"
check_policy_inputs isaacsimenvs/tests/test_wuji_sapg_runtime.py --m6s_usd "$M6S_USD" --output "$out"
for test in gym_register transfer_invariants obs_action_spec pretrained_rollout; do
    check_policy_inputs "isaacsimenvs/tests/test_${test}.py" || break
done
```
