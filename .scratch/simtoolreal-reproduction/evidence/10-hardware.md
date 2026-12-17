# M6S 与 Wuji 建模参数核对

2026-12-17 查阅厂家资料，离线对照 URDF 和既有设备回读记录。

## 实装验收

2026-12-18 用户确认 Issue 10 已检验通过，完整 URDF 与真机一致。本机交接文件为 [tianji_dual_wuji.urdf](/home/daisy/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf)。本次核对文件 SHA-256 为 `63502d28eba6992a30cd0b803784a74425598c9c31f167ae9c7402df331e3c18`，与离线交接记录一致。下文保留各项关节、质量、惯量、碰撞和驱动参数的来源。

## 本机原始资产与装配交接

原始机械臂、灵巧手及连接件模型均已在本机定位。下表给出 Issue 11 可直接读取的文件。原件继续保存在来源目录。

| 部件 | 本机原始资产 | 核对结果 |
| --- | --- | --- |
| 天机双臂 | [用户提供的 Pro-m6-696 V3.0 厂家 ZIP](</home/daisy/regrind-vision-deploy/REGRIND/docs/vision-deploy/Marvin+pro_V3.0_M6_696_SHW5G_TJgripper+urdf.zip>)。解压后的 [双臂 URDF](</home/daisy/regrind-vision-deploy/data/kettleblack/models/tianji_m6_vendor/urdf/Marvin pro_V3.0_M6_696_SHW5G_TJgripper.urdf>) 与网格来自同一资源包 | ZIP CRC 通过。ZIP 内 URDF 与 `tianji-wuji-ik` 的厂家输入散列相同。`_L` 为左臂，`JointTCP_L` 定义其法兰坐标 `TCP_Link_L` |
| Wuji 2.2 左手 | [左手 URDF](/home/daisy/research/wuji-mjlab/src/wuji_mjlab/assets/robots/wuji-description/hand2/hand2_2/body/urdf/left.urdf) 和 [左手安装界面 STEP](/home/daisy/research/wuji-mjlab/src/wuji_mjlab/assets/robots/wuji-description/hand2/hand2_2/attachment/wuji-hand2-description-left-mount_hand2_2_step.STEP)。同一资源包也有 [右手 URDF](/home/daisy/research/wuji-mjlab/src/wuji_mjlab/assets/robots/wuji-description/hand2/hand2_2/body/urdf/right.urdf) | 左手 URDF 与本机 Inspector 和固定的厂家 `v2026.11.26` 左裸手文件逐字节相同。54 处网格引用全部解析到原始 STL。根连杆为 `l_mount` |
| 臂手连接件 | [用户原始法兰 STL](/home/daisy/regrind-vision-deploy/data/kettleblack/models/支架机器人_相机固定件.stl)，另有 [右侧装配 URDF](/home/daisy/regrind-vision-deploy/data/kettleblack/models/tianji_m6_derived/adapter_mesh/tianji_hand2_right_adapter.urdf) 与 [几何记录](/home/daisy/regrind-vision-deploy/data/kettleblack/models/tianji_m6_derived/adapter_mesh/manifest.json) | 原始 STL 与交接仓库的 `adapter_right_source.stl` 逐字节相同。左侧 `adapter_left_mirror.stl` 是沿 CAD 局部 XZ 平面反射的派生件，装配在双臂候选的 `TCP_Link_L` 上 |

现有 [2026-10-17 遥操交接说明](/home/daisy/tianji_tele/handover/model_assets_wuji_tianji/README.md)将本机臂体标为 CCS M6 4.0，来源模型为 Pro-m6-696。其 [运动学配置](/home/daisy/tianji_tele/handover/model_assets_wuji_tianji/tianji_dual_arm/ccs_m6_40.MvKDCfg)记录 J3 偏移 287 mm，支持选择 696 构型。该配置的 J4 限位为 $[-145,60]^\circ$，与另一份 `ccs_m6.MvKDCfg` 的 $[-140,78]^\circ$ 有差异，需保留对应版本。历史 [D435 左右臂叠图记录](/home/daisy/robot-perception-kettleblack/data/vision_calibration/extrinsics_recheck_20261110_2102/result/arm_check.json)用过同一个厂家 URDF。在该单姿态下，左臂实测深度到模型表面的距离中位数在外参拟合前为 $3.46\,\mathrm{mm}$。这项检查覆盖臂链，后续仍需用设备铭牌或交付记录确认完整型号。

从原始 `Link7_L.STL` 提取共面三角形，并转换到法兰系。臂体贴合面位于 $z\approx0$，四组圆形开口中心约在 $(\pm17.677,\pm17.677)\,\mathrm{mm}$，对应连接件圆面上直径 $50\,\mathrm{mm}$ 分度圆的四个孔位。`TCP_Link_L` 的单独 STL 是直径约 $0.01\,\mathrm{mm}$ 的坐标标记。按当前装配变换，连接件圆面在法兰 $z=0$，八边形面在法兰 $z=16.8\,\mathrm{mm}$；原始 `l_mount.STL` 的 $z=0$ 安装面落在后一个平面上。手侧网格有非圆形开口，装配螺孔、紧固方式及安装角需根据实装接口或其图纸确认。旧遥操交接记录称双手掌心朝内，并用其旧模型坐标描述了 $90^\circ$ 滚转。该记录使用 `hand2_beta1` 手部资产，当前 2.2 左手装配使用 `l_mount`，要先对齐坐标系再比较安装角。

## 天机左臂

厂家列出 M6-CCS、M6S CCS-696 和 M6S CCS-809。M6-CCS 与 M6S CCS-696 均为 7 轴、696 mm、额定负载 6 kg。M6S CCS-809 为 7 轴、809 mm、额定负载 5 kg。厂家的 Gento Platform 配置用 `Single-arm 696` 或 `Single-arm 809` 区分臂体。记录实机铭牌、交付配置及界面中的臂型，再选择对应版本的仿真资产。工作半径按 J2 轴线到末端法兰计算。[厂家规格及 D-H 参数](https://docs.gentorobotics.ai/zh-CN/marvin/specifications/) · [厂家辨识说明](https://docs.gentorobotics.ai/zh-CN/software/sdk-quickstart/) · [URDF 下载页](https://docs.gentorobotics.ai/zh-CN/resources/downloads/)

本机双臂组合 URDF 来自标识 `Pro-m6-696` 的 V3.0 厂家模型。与 M6S CCS V4.0 左臂文件逐项对照如下。连杆质量和惯量对照使用对应连杆的惯性坐标系。

| 比较项 | 本机 V3.0 组合候选与 M6S CCS-696 V4.0 | M6S CCS-809 V4.0 |
| --- | --- | --- |
| J1 安装 | 候选 J1 接在躯干 `base_link`，原点 $(0.2005,0,1.121)\,\mathrm{m}$，RPY 约为 $(-90,0,-90)^\circ$。单臂文件接在 `Base_L`，原点 $(0,0,0.1745)\,\mathrm{m}$，RPY 为零 | 同 696 单臂文件 |
| J2 至 J7、末端法兰 | 关节 `origin`、`axis`、`limit` 相同，`JointTCP_L` 的固定变换相同。J1 的局部 `axis` 和 `limit` 也相同 | J3 沿父系 $+Y$ 的偏移从 $287\,\mathrm{mm}$ 增至 $400\,\mathrm{mm}$，其余上述字段相同 |
| 质量与惯量 | `Link1_L` 至 `Link7_L` 及 `TCP_Link_L` 的惯性字段相同。七个运动连杆质量和为 $11.2465\,\mathrm{kg}$。单臂文件计入 `Base_L` 后为 $12.4427\,\mathrm{kg}$ | `Link3_L` 的惯性字段不同，质量从 $1.9242$ 增至 $2.24598712\,\mathrm{kg}$。单臂含底座为 $12.76448712\,\mathrm{kg}$ |
| 碰撞 | `Link1_L` 至 `Link6_L` 和 `TCP_Link_L` 的碰撞 STL 散列相同。`Link7_L` 包围盒边界在 $1\,\mu\mathrm m$ 分辨率上一致，三角面数分别为 51,142 与 59,036 | `Link2_L`、`Link3_L`、`Link6_L` 和 `Link7_L` 的碰撞 STL 与候选散列不同 |

若实机确认 CCS-696，可用厂家 696 文件作为连杆参数对照，按实装尺寸确认躯干、肩部安装和固定部件。若确认 CCS-809，应按 809 文件重建臂链和碰撞几何，同时保留实装躯干坐标。候选 `base_link` 的质量字段为 $73.8\,\mathrm{kg}$，来源为 V3.0 组合底座和躯干模型。固定根部、保留另一侧及头部结构时，按实机工作空间复核相机、外壳、线束及固定关节姿态。

两版左臂 URDF 对 J1–J7 给出速度 $3.1416\,\mathrm{rad/s}$ 及力矩字段 $(108,108,66,66,18,18,18)\,\mathrm{N\,m}$。本机 `ccs_m6.MvKDCfg` 与 URDF 对 J1、J3、J5 的角度上限分别给出 $170^\circ$ 与约 $178^\circ$，J4 分别给出 $[-140,78]^\circ$ 与约 $[-145,60]^\circ$。厂家还指出 CCS 的 J6/J7 行程互相耦合。URDF 关节字段用于模型对照。实机的轴向、零位、耦合限位和驱动上限以该序列号的交付参数及现场验证为准。[厂家关节行程及手册](https://docs.gentorobotics.ai/marvin/specifications/#range-of-motion)

## Wuji 左手及连接件

- 既有 `tianji_tele` 真机部署报告记录两只手各有 20 个关节在线，设备回读固件为 `2.5.1`。报告中的序列号前缀是 `WH2JA01` 和 `WH2KA01`。按序列号第 4 位，`J` 为左、`K` 为右。第 5–7 位 `A01` 将两只手识别为 Hand 2.2（Beta）。同一位置的 `A00` 对应 2.1，`E16` 对应 2.3。建模目标为左手。现场需要将左臂安装的手与该历史设备对应，并确认手指覆盖件、触觉件和线束状态。[Wuji 版本辨识](https://humansx.co.jp/docs/en/wuji/start/identify-version.html) · [Wuji 侧别辨识](https://humansx.co.jp/docs/en/wuji/wuji-sdk/device-connection.html)
- 厂家 `v2026.11.26` 的 2.2 裸手模型在五个远端指节各加一个指腹垫模型。候选 `l_mount` 子树与厂家左裸手的 32 个关节定义、33 个连杆惯性字段逐项一致，其中 20 个关节可驱动，27 个连杆有碰撞网格。候选使用处理过的凸包。厂家裸手模型质量为 $687.8\,\mathrm g$，保护罩和手套外观版本均为 $708.8\,\mathrm g$。厂家标记指腹垫质量为暂估。指尖查询坐标、指腹垫及腕部 IMU 的固定关节均保留原参数，并在仿真中分别检查接触与参考点。[Wuji 2.2 版本说明](https://github.com/wuji-technology/wuji-description/blob/v2026.11.26/README.md#wuji-hand-22)
- 候选左连接件来自右侧 CAD 的镜像。交接模型记录两个贴合面相距 $16.8\,\mathrm{mm}$，两面均按直径 $50\,\mathrm{mm}$ 的分度圆布置八孔。组合模型从左法兰 `TCP_Link_L` 到 `l_mount` 采用 $\operatorname{Trans}(0,0,0.0168)R_x(\pi)$，平移单位为米。独立的遥操 TCP 位于法兰 $+Z$ 方向 $70\,\mathrm{mm}$ 处。左右镜像及 CAD 读数支持离线构型。实机仍需以孔位基准、掌面法向和拇指方向确认安装角，并记录有无垫片、附加法兰、力传感器或其他连接层。厂家手侧连接面可用 STEP 和 PDF 交叉核对。[Wuji 2.2 安装件](https://github.com/wuji-technology/wuji-description/tree/v2026.11.26/hand2/hand2_2/attachment)

## 参数来源与验证

| 参数 | 已取得的值与来源 | 缺项与验证办法 |
| --- | --- | --- |
| 左臂与左手关节 | 厂家 URDF 提供原点、轴、限位、速度和力矩字段。历史回读有双臂 14 个和两手各 20 个关节状态。候选控制路径使用左臂 7 轴、左手 20 轴 | 查交付参数、控制器及手部 SDK 的关节索引，统一使用 m 和 rad。以有记录的参考姿态检查零点、方向和法兰位姿。对照控制器及校准记录核实限位与耦合。现场运动复核按 [Issue 27](../issues/27-site.md) 的许可进行 |
| 质量、质心、惯量 | 左臂和左手各连杆沿用相应型号 URDF 的 `inertial`。厂家给出左手指腹垫暂估质量。安装件质量、质心和惯量当前为空 | 优先取得对应实装版本的厂家质量属性和连接件 CAD。可拆卸连接件用称重核对质量。取得封闭 CAD 与材料后，可估计质心和惯量，并用称重校准密度。记录实际装配件、螺栓及附件的质量来源。检查张量主值与三角不等式 |
| 碰撞与接触 | 天机沿用厂家的 arm STL。手部使用本机凸包，包含 5 个指腹垫。连接件只有 visual | 检查左连接件实际间隙。依据实物 CAD 补连接件碰撞体，检查孔槽、外廓、躯干及固定部件。用实际指腹覆盖与手柄尺寸验收指尖接触。通过 [Issue 13](../issues/13-robot-validation.md) 核对自碰撞、工作空间及稳定抬升 |
| 臂与手的驱动 | 天机 URDF 提供速度和力矩字段。Wuji URDF 给出关节力矩与速度字段。厂家 `v2026.11.26` 左手 MJCF 有 20 个位置驱动，每轴提供 `kp`、`kv`、`forcerange` 与 `ctrlrange` 等仿真参考值 | 交付驱动参数、有效延迟、摩擦与实机响应待测。先确认手部固件与控制模式，再用仿真动作响应测试选初值。按 [Issue 28](../issues/28-identify.md) 的系统辨识验证刚度、阻尼、饱和和延迟。[Wuji 固件兼容表](https://humansx.co.jp/docs/en/wuji/ref/compatibility.html) |

离线核对使用的实测证据来自既有设备回读报告，覆盖身份、固件和反馈关节数。装配变换、厂家估计的惯量及驱动参考值按各自来源记录。

## 离线阶段列出的现场核对项

以下为用户确认验收通过前记录的核对项。当前验收状态见[实装验收](#实装验收)。

1. 机械臂与控制柜铭牌、交付配置或 Gento Platform 臂型截图，补齐现有 696 构型证据的交付型号与硬件版本。
2. 左手腕部铭牌与掌面、指腹、手背的照片，复核历史 2.2 左手的序列号，确认当前覆盖件和附件。
3. 左法兰和手侧安装面的照片或装配图，复核现有 STL 的孔位基准、安装角和附加层。提供实际连接件材料、质量或 CAD 质量属性，并记录测量方法、单位及来源。

## 固定输入

厂家下载件保存在 `outputs/reproduction/hardware/issue10-sources/`。以下散列可在模型选择后用于重复核对。左臂 URDF 从对应 ZIP 中按 `Marvin M6-S-L` 文件名选择。核对比较双方的关节 XML、连杆 `inertial`、碰撞网格散列与 `origin`，网格按各自 URDF 引用定位。两份 ZIP 的 CRC 检查均通过。组合候选通过交接仓库的 `static_model_result()` 检查，其中 88 个连杆均连至 `base_link`，150 处相对网格引用均可解析，左右手安装及遥操 TCP 固定分支符合交接定义。

| 输入 | SHA-256 |
| --- | --- |
| [M6S CCS-696 V4.0 ZIP](https://drive.google.com/file/d/1bRi9uioOwxgSUTVsXkTpfxD6lFzy1L8T/view) | `7141a0d3e375cbf4bb374d78a91c416b46efa86c59c58c696fb9df27b90d48b1` |
| M6S CCS-696 V4.0 左臂 URDF | `63b0432f436bbbd942bacc6592aaa40d2614607f417fc782a390aed296580f1d` |
| [M6S CCS-809 V4.0 ZIP](https://drive.google.com/file/d/1H_RfNx0zfxDaIqF_phrRaJG0eEfrmBTT/view) | `5e93278973b383bfc2d44e2d34dbb953605696d58e8763144ca0acd12a2aed15` |
| M6S CCS-809 V4.0 左臂 URDF | `7a62d8219e65e7c60fefeace0abdb08ba1f5fe28d70296f72e6d12fc832317e5` |
| [Wuji v2026.11.26 左裸手 URDF](https://github.com/wuji-technology/wuji-description/blob/v2026.11.26/hand2/hand2_2/body/urdf/left.urdf) | `1980c678724637c7241d2cf68eeafc74011864718f8723e5ba4ddcc99724186a` |
| [Wuji v2026.11.26 左裸手 MJCF](https://github.com/wuji-technology/wuji-description/blob/v2026.11.26/hand2/hand2_2/body/mjcf/left.xml) | `9276aa40127671318ffd8b381cfb21f98d0758c960734bfd3067ac8f486cb4d8` |
| `tianji-wuji-ik` 的 `models/derived/full/tianji_dual_wuji.urdf` | `63502d28eba6992a30cd0b803784a74425598c9c31f167ae9c7402df331e3c18` |
| `tianji-wuji-ik` 的 `tianji/kinematics/vendor/config/ccs_m6.MvKDCfg` | `ae56bf8a72abf643410d6e702afa3dba0a20986c14f575c9594ee08c8745a636` |
| `tianji-wuji-ik` 的 `models/derived/full/adapter_left_mirror.stl` | `d0746a1420ac04880f99895478e84c65849856a37864e1a8b56272681b4b5fb0` |
| 本机 `Pro-m6-696` 原始 ZIP | `930a00b28141bfc4d25e6eb9414673fb9530dc60bd2e5714382d451ffd4bece9` |
| 本机 `Pro-m6-696` 原始 URDF | `299d8b812d0e042b6334bd125ff085074cdc9835d19a89cfaf4b45454a6fff60` |
| 本机原始 `支架机器人_相机固定件.stl` | `4383b1e943674921189fc9467fb1133da959c1f95c05ae2709ef47bd8778ed35` |
| 本机右侧 `tianji_hand2_right_adapter.urdf` | `dc898b1e2565fc04d519b5b59996f080095bf2edfc872d7ff334864cb8aa2f88` |
| 本机 Wuji 2.2 左手安装界面 STEP | `6f1cd41e2d5b881640013f1872783dcd4a77aa737e0250617d063055316b8010` |
| 本机 `ccs_m6_40.MvKDCfg` | `ce20b1a80974c3ed58cdac4973152625096c8ad93a779e5fd4108c26ce19bd52` |
| `tianji_tele` 的 `docs/real-robot-deployment.md`，2026-10-16 真机部署记录 | `0e37a610718496b79ce742b3cb56d6936349ef6205e72f6ca420b03a6361ba3a` |

本地交接来源为 `~/tianji-wuji-ik` 提交 `85d1bbe4d9ca62c778e0459c34b2c04f2f7b8400` 的 `models/derived/full/manifest.json` 和 `docs/model.md`。历史设备回读来源为 `~/tianji_tele` 提交 `d52ed936eeec6cd971dfcd88836c44fe403162ef` 的部署记录。
