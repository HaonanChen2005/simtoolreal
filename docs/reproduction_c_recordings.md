# C 阶段　ZED 2i 自录演示

2026-12-18 · [Issue 24](../.scratch/simtoolreal-reproduction/issues/24-recordings.md) · [来源与目录](reproduction_sources.md) · [工具和任务键](../dextoolbench/metadata.py)

## 采集批次

下表按工具类别分成六批。每批两件工具、四个组合。现场可以按实物和场地可用时间调整批次。工具名沿用官方任务键。优先取得同型号实物。表中的替代工具是备选，实物品牌、型号、到货和差异均待现场登记。

核对同一任务的官方 RGB-D 回放和任务场景，记录演示者视角、工作面参考方向、起止位置及工具工作端朝向。相机画面的左右随安装而变。保留每个实例原有的动作方向，尤其是横挥、扫入簸箕、字形笔顺、翻面和绕轴旋转。表中动作是采集检查点。具体转动方向和次数以对应实例的官方回放为准。[官方任务版本](../.scratch/simtoolreal-reproduction/evidence/09-results.md)

| 建议批次 | 官方工具 | 任务键 | 动作检查点 | C 演示 |
| --- | --- | --- | --- | --- |
| 锤 | `claw_hammer` | `swing_down` | 抬起后向下挥，打击面朝向目标 | 待录 |
| 锤 | `claw_hammer` | `swing_side` | 抬起后向侧面挥，保持原片的侧向和打击面 | 待录 |
| 锤 | `mallet_hammer` | `swing_down` | 抬起后向下挥，锤头打击面朝向目标 | 待录 |
| 锤 | `mallet_hammer` | `swing_side` | 抬起后向侧面挥，保持原片的侧向和打击面 | 待录 |
| 记号笔 | `sharpie_marker` | `draw_smile` | 笔尖沿原片轨迹画笑脸 | 待录 |
| 记号笔 | `sharpie_marker` | `write_c` | 笔尖沿原片路径写 C，保持开口方向 | 待录 |
| 记号笔 | `staples_marker` | `draw_smile` | 笔尖沿原片轨迹画笑脸 | 待录 |
| 记号笔 | `staples_marker` | `write_c` | 笔尖沿原片路径写 C，保持开口方向 | 待录 |
| 板擦 | `flat_eraser` | `wipe_smile` | 擦面沿原片笑脸轨迹移动 | 待录 |
| 板擦 | `flat_eraser` | `wipe_c` | 擦面沿原片 C 形轨迹移动 | 待录 |
| 板擦 | `handle_eraser` | `wipe_smile` | 握住手柄，擦面沿原片笑脸轨迹移动 | 待录 |
| 板擦 | `handle_eraser` | `wipe_c` | 握住手柄，擦面沿原片 C 形轨迹移动 | 待录 |
| 刷 | `blue_brush` | `sweep_forward` | 用刷毛把桌面材料沿原片前扫方向扫入接料区 | 待录 |
| 刷 | `blue_brush` | `sweep_right` | 用刷毛沿原片侧扫方向扫入侧方簸箕 | 待录 |
| 刷 | `red_brush` | `sweep_forward` | 用刷毛把桌面材料沿原片前扫方向扫入接料区 | 待录 |
| 刷 | `red_brush` | `sweep_right` | 对照此红刷原片，沿原片侧扫方向扫入接料区 | 待录 |
| 铲 | `flat_spatula` | `serve_plate` | 铲面从源盘移向接料盘，保持原片的倾转方向 | 待录 |
| 铲 | `flat_spatula` | `flip_over` | 铲面进入锅中后翻面，保持原片翻转方向 | 待录 |
| 铲 | `spoon_spatula` | `serve_plate` | 勺形铲从锅移向接料盘，保持原片的倾转方向 | 待录 |
| 铲 | `spoon_spatula` | `flip_over` | 勺形铲在锅中按原片方向翻面 | 待录 |
| 螺丝刀 | `long_screwdriver` | `spin_vertical` | 刀杆立起，刀尖朝下，绕刀杆轴旋转 | 待录 |
| 螺丝刀 | `long_screwdriver` | `spin_horizontal` | 刀杆近水平，绕刀杆轴旋转 | 待录 |
| 螺丝刀 | `short_screwdriver` | `spin_vertical` | 刀杆立起，刀尖朝下，绕刀杆轴旋转 | 待录 |
| 螺丝刀 | `short_screwdriver` | `spin_horizontal` | 刀杆近水平，绕刀杆轴旋转 | 待录 |

## 替代工具及差异

登记每件实物的品牌、型号或可追溯编号。若使用替代品，记录下列尺寸、材质或几何的实测差异。在该工具的两个任务中复用同一实物编号。更换实物时记录差异和新录制编号。

| 官方工具 | 备选 | 需比对的差异 |
| --- | --- | --- |
| `claw_hammer` | 相近尺寸的羊角锤 | 总长、柄截面、锤头质量、羊角形状、打击面 |
| `mallet_hammer` | 相近尺寸的双面软头锤 | 锤头材质和硬度、直径、总质量、柄径 |
| `sharpie_marker` | 相近尺寸的圆杆记号笔 | 笔身长度和直径、笔尖形状、帽的状态 |
| `staples_marker` | 与此实例外形相近的记号笔 | 笔身直径、帽和笔尾形状、笔尖形状和颜色 |
| `flat_eraser` | 扁平无柄板擦 | 长宽厚、握持边缘、擦面材质 |
| `handle_eraser` | 相近的带柄板擦 | 柄高和宽度、间隙、擦面面积和材质 |
| `blue_brush` | 相近的宽头刷 | 刷头宽度、刷毛长度和刚度、柄角度 |
| `red_brush` | 相近的窄头长柄刷 | 刷头宽度、刷毛长度和刚度、柄长和偏角 |
| `flat_spatula` | 平面锅铲 | 铲面长宽厚、颈部弯角、柄尺寸、表面反光 |
| `spoon_spatula` | 带凹面的勺形铲 | 勺面曲率和深度、铲缘形状、颈部角度、柄尺寸 |
| `long_screwdriver` | 相近的长杆螺丝刀 | 刀杆长径、刀尖类型、柄轮廓与旋转可见标记 |
| `short_screwdriver` | 相近的短杆螺丝刀 | 刀杆长径、刀尖类型、短柄直径与旋转可见标记 |

## 现场交付材料

1. 每次录制保存相机序列号、分辨率、帧率设置、深度模式、装置位置、光照、背景、台面、道具、工具编号、任务方向和录制软件版本。在 `conditions` 中记录这些条件。录制编号在同一任务下唯一。
2. 原始记录应带相机采集时刻。可保存 SVO2、包含配对图像与 CameraInfo 的消息录包，或同时保存图像、相机图像时间戳和原始元数据的原生采集目录归档。对比实测距离、深度和彩色投影，保留核对数据。移动相机、改变输出分辨率或更换相机后，复查对应的内参和外参。
3. 核对左目光学系到本次机器人基座的标定方向。保存原始标定观测、所用方法、结果和桌面高度依据。记录同一安装下的验证结果，包含测量误差或重投影误差。用独立检查确认方向和尺度。
4. 每条演示保留工具静置起始帧、抬起段、操作和末帧。在回放中查看遮挡、缺帧、时间跳变、起止姿态和实际方向。记录批次、录制编号、回放位置与待重录项，然后交给 Issue 25。使用现场首次验收记录确认录制内容与任务相符。

旧版 FoundationPose `record_video.py` 保存 PNG 和按 30 Hz 编码的预览视频。其输出没有逐帧相机采集时间。现场交付需要从同一次采集中保留真实的相机时间戳和原始记录。预览视频帧序号只能用来定位画面。[项目的采集与处理说明](data_collection_and_processing.md)

## 离线输入契约

使用新的导出目录保存一条演示。原始包可另存副本。导出后在仓库根目录运行命令，仅使用落盘文件。

```text
export/
├── recording.json
├── frames.csv
├── cam_K.txt
├── rgb/          frame_0000.png, frame_0001.png, ...
├── depth/        frame_0000.png, frame_0001.png, ...
└── original/     原始录制、校准与采集记录
```

- RGB 是校正后的左目 RGB PNG。若需要 JPEG 回放副本，完整的 `frame_*.jpg` 可与 PNG 并存。深度与左目像素对齐。深度 PNG 为单通道无符号 16 位，保存光轴方向的 $z$，单位毫米，零表示无效。转换到米时使用 $z_{\mathrm{m}}=z_{\mathrm{mm}}/1000$。
- 三行 `cam_K.txt` 保存导出分辨率的 $K$，使用空白分隔。若导出时缩放或裁剪图像，同步转换内参，并在采集条件中记录。
- `frames.csv` 表头为 `frame_id,rgb_stamp_ns,depth_stamp_ns`。行顺序与连续的文件编号相同。两个时间均为同一采集时钟的整数纳秒。若设备用一次 grab 产生 RGB 和深度，两列保存该次 grab 的同一个源时间戳。配对时保留实际差值和停顿。
- 原生 SVO2 或消息录包先用现场已有的导出工具生成上述 RGB、深度、内参和帧时间表。导出后将原生录包及元数据放入 `original/`。如果原生录制有多个文件，保留完整目录或归档，并让 `original_recording` 指向其中的原始索引或整包。命令输入为上述导出目录。

`recording.json` 使用以下字段。嵌套对象可加采集备注。校准证据的路径均相对导出目录。

| 字段 | 内容 |
| --- | --- |
| `schema_version`, `source_type`, `camera_model` | `1`, `local_zed2i`, `ZED 2i` |
| `task`, `batch_id`, `recording_id` | 表中的 `类别/工具/任务`；现场批次；以字母或数字起头的单段编号，可含 `.`、`_`、`-` |
| `started_at`, `camera_serial`, `capture_software` | 带时区的 ISO 8601 录制时间、序列号、采集和导出软件版本 |
| `conditions`, `task_direction` | 采集和转码条件、沿工作面或参考坐标系记录的任务方向，均为字符串 |
| `original_recording` | `original/` 下的源录制或源录包索引 |
| `tool.make_model`, `tool.match`, `tool.differences` | 现场实物型号或编号；`same_model` 或 `substitute`；替代时写明实测差异 |
| `timebase.source`, `timebase.clock`, `timebase.max_pair_skew_ns` | `camera_capture`；两个采集时间戳共用的时钟；配对允许误差，以整数纳秒记录 |
| `camera.size_wh`, `camera.camera_frame` | `[宽, 高]`；左目光学系名称 |
| `camera.axes`, `camera.projection` | `x_right_y_down_z_forward`, `rectified_pinhole` |
| `camera.depth_aligned_to`, `camera.depth_unit`, `camera.depth_representation`, `camera.depth_invalid` | `left_rectified_rgb`, `mm`, `optical_z`, `0` |
| `calibration.camera_serial`, `calibration.camera_frame` | 与本次录制的序列号和左目光学系相同 |
| `calibration.robot_frame`, `calibration.world_frame` | 本次使用的机器人基座系 $R$ 和任务世界系 $W$ 的名称 |
| `calibration.position_unit`, `calibration.quaternion_order`, `calibration.extrinsic_status` | `m`, `xyzw`, `independent` |
| `calibration.T_R_C`, `calibration.T_W_R` | 两个 $4\times4$ 齐次刚体矩阵，方向分别为相机到机器人、机器人到世界。若机器人系与世界系相同，第二个矩阵为单位矩阵 |
| `calibration.table_z_world_m` | 以米计的桌面 $z$，参考系为 $W$ |
| `calibration.intrinsics_source`, `calibration.extrinsic_source`, `calibration.table_source` | `original/` 下的标定与桌面测量证据文件路径 |

### 发布和复查

```bash
python3 -m dextoolbench.local_recordings import --source /path/to/export --root /path/to/reproduction
python3 -m dextoolbench.local_recordings validate --recording /path/to/reproduction/C/raw/hammer/claw_hammer/swing_down/take-01
```

导入将完整的导出包复制到 `C/raw/<类别>/<工具>/<任务>/<录制编号>/`，写入 `manifest.json` 后发布。若目标已存在，使用新录制编号。校验重新检查原始包、图像、时间、坐标约定及文件 SHA-256，不写文件。根据输出的最大相邻帧间隔检查录制停顿。现场人员仍需从原始数据核对真实比例、标定准确度、遮挡与操作方向。

### Issue 25 接口

`dextoolbench.local_recordings.validate_recording(recording: Path) -> dict` 返回与 CLI 相同的 JSON 对象。

- 使用 `task`、`recording_id` 和原件 `manifest.json` 的 SHA-256 标识输入。逐文件散列见 `sha256`，相对路径以录制目录为根。将 `rgb/`、`depth/` 和 `cam_K.txt` 复制到 `C/derived/<类别>/<工具>/<任务>/<版本>/demo/`，再在副本上分割、重建和跟踪。
- `frame_count`、`first_frame`、`last_frame`、`size_wh`、`K` 和 `depth_unit` 与 B 阶段准备入口语义相同。`timestamps_s` 为相对首个 RGB 采集时刻的实测秒数。它和连续帧号一一对应。`timebase` 还给出实际最大配对时间差与两路最大帧间隔。
- `calibration` 提供本次安装的矩阵、桌面高度和证据路径。对相机系工具位姿 $T_{CH}$，应用 $T_{WH}=T_{WR}T_{RC}T_{CH}$。Issue 25 可将 `task` 和派生版本的 `sources_sha256` 加入轨迹导出标定副本，并给既有导出器传入零历史偏移。时间采样使用本次 `timestamps_s`。记录首帧、抬起和末帧的回放检查。

详细步骤见[自录演示离线处理与回放](reproduction_c_processing.md)。
