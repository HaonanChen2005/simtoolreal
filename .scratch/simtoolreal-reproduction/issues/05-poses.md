Status: ready-for-agent
Blocked by: 04

# 05: FoundationPose 位姿估计与跟踪

> 旧记录中提到的外参核实由 [06](06-baseline.md) 验收。本项保留相机坐标系下的跟踪结果。

**What to build:** 用独立重建的羊角锤网格和首帧掩码，在原始 RGB-D 视频中配准并跟踪工具，输出相机坐标系下的工具位姿。

前置任务　[04](04-mesh.md)

[项目规格](../spec.md) · [ADR-0004](../../../docs/adr/0004-reprocess-official-demonstrations.md)

## 验收标准

- [x] 确认输入来自同一版本，核对深度单位、内参、网格坐标轴和掩码帧号。
- [x] 保存逐帧位姿、时间戳与失跟记录，回放首帧、抬起和末帧的重投影。
- [x] 对照 Issue 04 的首帧复核结果说明偏差，不能用官方位姿填补跟踪失败。

## Comments

- 2026-12-17 已核对 [04 的坐标验收记录](../evidence/04-alignment.txt)。使用 B 阶段当前 v1 的完整网格和第 0 帧掩码，保留已对齐的手柄系。按[规格](../spec.md#testing-decisions)检查三处。输入检查核对帧号、来源、单位和坐标，不能说明跟踪精度。逐帧输出检查相机位姿、相对时间和失跟记录，不能验证外参。重投影与 [04 的可见表面复核](../evidence/04-depth.txt)检查图像与深度残差，不能证明遮挡下的真实姿态。原始包没有采集时间戳，相对时间按回放帧率估算并单独标注。
- 2026-12-17 **Issue 05 已完成。** [运行方式与限制](../../../docs/reproduction_poses.md) · [495 帧位姿](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/tracking/fp-03/poses.json) · [重投影回放](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/tracking/fp-03/reprojection.mp4) · [关键帧](../evidence/05-reprojection.png) · [复核记录](../evidence/05-audit.txt) · [两次独立运行和测试](../evidence/05-tests.txt)。两次运行的 6 个输出文件逐字节相同。原有 4,798 个文件的 SHA-256 与两套 Python 依赖清单均未变。
- 495 帧均给出 $T_{CH}$，按记录的筛查规则未标记失跟。首帧 IoU 为 0.759，深度绝对误差中位数为 $7.41\,\mathrm{mm}$。相对 04 的可见表面配准，原点相差 $12.39\,\mathrm{mm}$，旋转相差 $4.80^\circ$。抬起后部分锤柄被手遮挡，末帧存在大深度残差。保留原始估计，无官方位姿填补。[06](06-baseline.md) 使用当前 H 系和估算的相对时间，独立核实外参和采样。
- 2026-12-17 复查后，补充分割记录与源清单的散列绑定。对现有 v1 采用 04 结果包内的已核验配对。独立运行 SAM 2 生成的 495 张掩码与 v1 逐字节相同。将整套分割和重建结果移至另一版本时，跟踪入口会拒绝错配。最终位姿在 `tracking/fp-03/`，复跑记录在 `tracking/fp-04/`。两份运行清单分别记录输出路径。两个完整环境各通过 49 项跟踪测试。
- 2026-12-17 [提交审查与修正记录](../evidence/05-07-19-review.md)。
