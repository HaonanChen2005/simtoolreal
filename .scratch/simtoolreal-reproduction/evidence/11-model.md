# 11　M6S 左臂与 Wuji 2.2 左手的仿真资产

2026-12-18 在本机完成 [11 的验收](../issues/11-model.md)。使用 [10 已确认的组合模型](10-hardware.md)、Isaac Sim 6.2.0.0、Isaac Lab 源码标签 `v3.0.0`、PhysX 和 `cuda:0`。保留两侧安装结构，仿真只驱动左臂和左手。测试未连接设备，未启动训练。

## 直接使用

- [独立 USD](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/asset/m6s.usdc) 内含外观和碰撞几何，默认根为 `/Robot`。无需再执行 URDF 固定关节合并。
- [参数和坐标系](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/asset/model.json) 保存输入散列、原始坐标系到所属刚体的变换、刚体质量属性、连接件估算和各轴参数。保留与 USD 同目录的 `model.json`。
- [PhysX 读数](11-runtime.json) 保存 USD 与参数文件的 SHA-256、实际关节和刚体顺序、碰撞体数量、惯量、驱动、位置响应及各轮复位数据。[运行日志](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/runtime.log) · [离线检查](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/offline.log)

在 `launch_simulation` 内调用 [m6s_articulation_cfg](../../../isaacsimenvs/tasks/simtoolreal/m6s/__init__.py)。下例使用单机位。与项目场景一起复制多个环境时，省略 `prim_path` 即采用 `/World/envs/env_.*/Robot`。

```python
from isaaclab.assets import Articulation
from isaacsimenvs.tasks.simtoolreal.m6s import m6s_articulation_cfg

usd = "/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/asset/m6s.usdc"
robot = Articulation(m6s_articulation_cfg(usd, prim_path="/World/Robot"))
```

## 供 12、13 和 14 使用的约定

- 根坐标系为 `base_link`。本次独立复位时根位姿取世界原点和单位旋转，左右臂及双手各关节角为零。这是装配参考姿态。操作桌、任务起始姿态及可达性另由 13 核对。
- `model.json` 的 `joints` 按源 URDF 顺序排列，先 `Joint1_L` 至 `Joint7_L`，再按拇指、食指、中指、无名指、小指各列 4 个关节。PhysX 读回的手指顺序为同层 5 指，再进入下一层。使用 `robot.joint_names` 按名称建立索引。正向沿 URDF 的局部 `axis`。角度、速度、力矩分别用 $\mathrm{rad}$、$\mathrm{rad/s}$ 和 $\mathrm{N\,m}$。
- `frames[name].body` 给出对应的 PhysX 刚体，`usd_path` 给出 USD 内查询路径。`body_from_frame` 是列向量约定的 $4\times4$ 齐次矩阵。运行时使用 `robot.data.body_link_pose_w.torch`，四元数顺序为 $(x,y,z,w)$。对坐标系 $F$ 和所属刚体 $B$，有 $T_{WF}=T_{WB}T_{BF}$。不要把刚体质心当作连杆原点。
- `TCP_Link_L`、`l_mount` 和 `l_wrist` 均附在 `Link7_L` 上。法兰到手座保留 $\operatorname{Trans}(0,0,0.0168)R_x(\pi)$，单位为米。`tianji_teleop_tcp_L` 保留法兰 $+Z$ 方向 $70\,\mathrm{mm}$ 的独立偏移。掌心参考点需结合任务确认。
- 五个 `*_distal` 刚体各带指节和指腹垫两个碰撞体。`*_tip_sensor_frame` 与各自远端指节原点重合，垫面由网格决定。`*_tip` 是独立查询点，拇指、食中无名三指、小指沿对应远端指节 $Z$ 轴的偏移分别约为 $-29.867$、$-24.595$、$-24.590\,\mathrm{mm}$。使用完整变换保留横向偏移与旋转。

## 来源、参数差异和实测

构建器按 10 的散列核对组合 URDF、厂家左手 MJCF、来源清单和 130 个网格。仿真后复核原件散列一致。`isaac3` 的 293 个包清单 SHA-256 为 `30af8179869b108ee3160910cb243303ae70a3b1a0829484cf14826c97880250`，与 [03 的记录](03-audit.txt)相同。

| 项目 | 处理和验证结果 |
| --- | --- |
| 结构和尺度 | 保留 88 个连杆坐标系和 76 个外观网格。固定根部和右侧 27 个关节，把固定子树并入所属刚体。得到 28 个刚体和 27 个可驱动关节。USD 采用米和 $Z$ 向上。按原始 87 个关节逐一比较父子变换，最大平移差 $5.67\times10^{-16}\,\mathrm m$，最大旋转差 $9.61\times10^{-12}\,\mathrm{rad}$ |
| 质量属性 | 将各连杆的原惯量张量旋转至所属刚体系，按平行轴定理合并。总质量 $98.16292\,\mathrm{kg}$。包含固定右侧和相机的根刚体为 $86.04696\,\mathrm{kg}$。`Link7_L` 合并法兰、连接件、手座和腕部后为 $1.16902\,\mathrm{kg}$。28 组主惯量均为正且满足三角不等式，最小主惯量 $2.94\times10^{-7}\,\mathrm{kg\,m^2}$ |
| 连接件估算 | 原 STL 未闭合，按源文件缩放 $0.001$，用边长 $0.5\,\mathrm{mm}$ 的体素填充，表面体素计半。假设均匀密度 $2700\,\mathrm{kg/m^3}$，每侧约 $181.66\,\mathrm g$。左侧质心在法兰系为 $(10.339,-0.00675,10.102)\,\mathrm{mm}$。右侧按镜像关系处理。实际材料和含紧固件的质量待测。厂家暂估的指腹垫质量按原值保留 |
| 碰撞 | 87 个凸碰撞体均由 PhysX 读回。底座分脚座、控制箱、立柱、上部外壳。保留头部、右侧和左侧几何。连接件按法兰和伸出支架分开建模，替代直径约 $0.01\,\mathrm{mm}$ 的 TCP 坐标标记碰撞体。接触偏移 $1\,\mathrm{mm}$，静止偏移为零。自碰撞开启。厂家手部的 10 对手腕与近端指节排除项保留，另 5 对指腹与远端指节同属一个刚体 |
| 形状近似 | 每个凸包最多 63 个顶点。核对底座、连接件及拇指垫尺寸。对左手 27 个源碰撞网格，各采 642 个方向比较支撑距离，最大差 $0.559\,\mathrm{mm}$，其中指腹垫最大差 $0.371\,\mathrm{mm}$。凸包会填平孔槽和凹面，工具接触仍需在 13 验证 |
| 位置驱动 | 关节位置、速度和力矩限值沿用 URDF。Wuji 的 $k_p$、$k_d$ 及转子等效惯量取 10 的厂家 MJCF。机械臂暂用原项目七轴增益，$k_p=(600,600,500,400,200,200,200)$，$k_d\approx(27.027,27.027,24.672,22.067,9.753,9.148,9.148)$，单位分别为 $\mathrm{N\,m/rad}$ 和 $\mathrm{N\,m\,s/rad}$。机器人使用原项目的理想重力补偿。实际增益、响应、延迟和限位耦合待现场核对及 28 辨识 |

从 PhysX 读回后，与导入参数逐项比较。质量、质心分量和惯量分量的最大绝对差分别为 $1.41\times10^{-6}\,\mathrm{kg}$、$6.61\times10^{-9}\,\mathrm m$ 和 $7.67\times10^{-7}\,\mathrm{kg\,m^2}$。角度、速度、力矩限值的最大差分别为 $1.02\times10^{-7}\,\mathrm{rad}$、$3.82\times10^{-7}\,\mathrm{rad/s}$ 和 $2.39\times10^{-8}\,\mathrm{N\,m}$。刚度与阻尼最大差分别为 $2.86\times10^{-8}\,\mathrm{N\,m/rad}$ 和 $1.57\times10^{-6}\,\mathrm{N\,m\,s/rad}$。

## 故障和复验

首次复位时，5、7 号连杆的单凸包填满腕部叉口。偏移姿态下最大关节误差 $0.312\,\mathrm{rad}$。将两侧各自的叉口分成三个凸包后，保留 5 与 7 之间的碰撞检查。机器人启用重力时仍有 $0.0819\,\mathrm{rad}$ 的偏差。按原场景仅对机器人启用重力补偿后稳定。未禁用场景重力。[首次运行](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/red-08b.log) · [单独修正叉口后](/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/11/probe-08c.log)

最终用 $120\,\mathrm{Hz}$、TGS、8 次位置迭代和 0 次速度迭代运行。先从零姿态向全部 27 轴发出 $0.02\,\mathrm{rad}$ 的目标，120 步后最大误差为 $2.34\times10^{-4}\,\mathrm{rad}$。再进行 5 轮复位。每轮写入正负交替的偏移姿态并保持 12 步，随后写回零姿态并保持 120 步。660 步的关节位置、速度及刚体位姿均为有限值。相对写入值的最大角度偏差和最大关节速度读数均为零。`Link7_L` 在两种偏移姿态下的世界 $Y$ 坐标约为 $+65.36$ 与 $-65.43\,\mathrm{mm}$，每次均回到 $(0.801500,0,1.121002)\,\mathrm m$ 附近。

## 复查命令

在仓库根目录执行。构建和仿真报告使用新的输出路径。已接受 Omniverse Kit 许可的本机按 [08 的记录](../issues/08-hammer-loop.md)使用单次进程环境变量。独立 OpenUSD 与 Kit 分进程运行。

```bash
export M6S_URDF="$HOME/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"
export WUJI_MJCF="$HOME/Desktop/simtoolreal/outputs/reproduction/hardware/issue10-sources/wuji-left-2.2-v2026.11.26.xml"
out=$(mktemp -d "$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/11/recheck-XXXXXXXX")
scripts/isaac3.sh isaacsimenvs/tests/test_m6s_asset.py
scripts/isaac3.sh scripts/build_m6s.py --urdf "$M6S_URDF" --hand-mjcf "$WUJI_MJCF" --output-dir "$out/asset"
OMNI_KIT_ACCEPT_EULA=YES flock /tmp/simtoolreal-spec-gpu.lock scripts/isaac3.sh \
    isaacsimenvs/tests/test_m6s_runtime.py --asset "$out/asset/m6s.usdc" --report "$out/runtime.json"
```
