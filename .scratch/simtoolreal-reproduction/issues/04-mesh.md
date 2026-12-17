Status: ready-for-agent
Blocked by: 01, 02

# 04　独立重建羊角锤与抓取框

## 目标

核对作者分支与权重。整件分割后从首帧重建，再从渲染视角分割手柄和头部。

## 前置条件

[01](01-environment.md)、[02](02-sources.md)。参见 [ADR-0004](../../../docs/adr/0004-reprocess-official-demonstrations.md) 和[项目规格](../spec.md)。

## 验收标准

导出带尺度网格、手柄变换、抓取框与叠加图。记录提示点及单位。核对完整网格和碰撞资产的坐标关系。

## Comments

- 2026-12-17 已核对 [01](01-environment.md) 和 [02](02-sources.md) 的完成记录。开始检查作者分支与配套权重。使用 B 阶段 `swing_down/v1/demo/` 的 RGB-D 帧和内参，独立生成掩码、网格和抓取框。官方资产只用于后续对照。
- 按本项验收标准和[规格中的数据与视觉检查](../spec.md#testing-decisions)核对三个接口。首帧 RGB-D、内参与掩码检查帧号、单位和独立来源，不能验证跟踪。网格和抓取框导出检查变换方向、手柄轴向、策略尺度和叠加图，不能验证抓取成功率。碰撞资产对照检查坐标、尺度与表面偏差，不能验证仿真接触。
- 2026-12-17 两个 `SimToolReal` 分支与前置记录相符。SAM 2 指定的 `sam2_hiera_large.pt` 已核验。整件工具分割得到 495 张非空掩码。第 0 帧手柄和锤头合计 2,820 个有效深度像素，中位数为 $0.947\,\mathrm m$。[提示点](../../../dextoolbench/prompts/claw_hammer_swing_down.json)采用图像左上角为原点的像素坐标。
- 2026-12-17 已完成合成模型的 120 视角检查。边界误分使直径 $24\,\mathrm{mm}$ 的测试手柄宽度估计增至 $96.30\,\mathrm{mm}$。保留作者的点云极值，另按可见视角投票检查网格表面，测试截面为 $24.00\times24.01\,\mathrm{mm}$。以上仅为算法检查。
- 2026-12-17 **Issue 04 已完成。** [重建结果、提示点与复跑命令](../../../docs/reproduction_mesh.md) · [本机结果包](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/issue04-claw-hammer-v1.zip) · [分割与抓取框](../evidence/04-parts.png) · [深度复核](../evidence/04-depth.png) · [碰撞叠加](../evidence/04-collision.png)。本机原 Hugging Face 登录过期。使用带相同许可的公开再分发包，逐一核验了 Meta 发布版的 [6 份权重和 7 份配置](../evidence/04-weight-sources.tsv)。
- 从第 0 帧独立重建出 170,864 个三角面。环绕渲染 120 帧，分别分割黑色握持段和灰色锤头。抓取框为 $116.42\times33.85\times21.30\,\mathrm{mm}$，策略尺度约为 $(2.91052,0.84634,0.53246)$。B 的 4 个凸碰撞体与完整网格同系。官方模型绕接近手柄轴的方向相差 $179.85^\circ$，不得直接混用位姿。[模型和输入检查](../evidence/04-audit.txt) · [URDF 检查](../evidence/04-urdf.txt) · [两环境各 57 项测试](../evidence/04-tests.txt) · [重复运行](../evidence/04-repeat.txt) · [结果包校验](../evidence/04-export.txt)。
- [Issue 05](05-poses.md) 可使用 `v1/mesh/mesh_handle_frame/mesh_handle_frame.obj` 和 `v1/demo/masks/frame_0000.png`。SAM 3D 原始位姿的射线轮廓 IoU 为 0.281。用可见表面刚体配准后为 0.746，重叠区域的绝对深度误差中位数为 $2.81\,\mathrm{mm}$。这仅是[首帧复核](../evidence/04-depth.txt)。FoundationPose 配准、跟踪和外参仍由 05 验证。
- 2026-12-17 用户指定按官方羊角锤的局部坐标轴方向原位覆盖 B 阶段 `swing_down/v1`。沿用上面已约定的验收接口。输入与目录检查防止修改原件，不评价几何精度。网格、抓取框和位姿检查换系前后的物理位置和投影，不验证跟踪。碰撞资产检查凸体、质心和惯量的一致性，不验证接触。下文的新验收结果取代上面的历史数值。
- 2026-12-17 **坐标已统一，已覆盖原路径和结果包。** 当前 $+x$ 指向锤头，$+y$ 指向羊角，$-y$ 指向锤面。[当前方向](../evidence/04-orientation.png) · [交互图](../evidence/04-roll.html) · [验收记录](../evidence/04-alignment.txt)。原 $179.85^\circ$ 旋转和约 $2.15\,\mathrm{mm}$ 的原点偏移已计入导出结果。再次拟合后仅余 $0.0107^\circ$ 和 $0.0123\,\mathrm{mm}$。网格、碰撞体、抓取框、质心、惯量及首帧位姿已同步换算。源帧、掩码和官方资产不变。
- [Issue 05](05-poses.md) 和 [Issue 06](06-baseline.md) 直接使用当前 v1。不要再应用 `mesh/T_H_H0.npy` 或按历史数值翻转。首帧可见表面复核的 IoU 仍为 0.746，深度绝对误差中位数仍为 $2.81\,\mathrm{mm}$。Isaac Sim 单环境加载、重置和步进通过，实际读取 4 个碰撞体与 B 阶段策略尺度。该检查使用测试位姿，未执行目标位姿序列。
