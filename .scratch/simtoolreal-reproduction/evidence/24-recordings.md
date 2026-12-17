# Issue 24　离线测试边界与采集证据

## 已批准的公开测试边界

- `dextoolbench.local_recordings.import_recording` 验证完整导出包的发布路径、逐帧配对、只读来源和版本隔离。失败时检查目录未发布，不访问相机或驱动。
- `dextoolbench.local_recordings.validate_recording` 验证已发布原始包的内容、散列、实际采样时间和标定契约。校验不写入任何文件。此入口无法判断实物操作方向、安装状态或场景是否与人工记录相符。
- 测试使用临时合成图像和元数据。测试数据不计入 C 阶段的采集或验收。

## 本机来源核对

2026-12-18 在原仓库和集成仓库核对 C 原始数据目录。原仓库 `/home/daisy/Desktop/simtoolreal/outputs/reproduction/C/raw/` 为空。集成仓库同名目录尚不存在。`recorded_data/` 包含读取和可视化代码。检查本机感知项目的录制与结果目录，发现水壶录制审计、剪刀回放和 ZED 2i 的静态、动态及标定实验。可读的标定资料包含 ZED 左目光学系到 `base_link` 的一次桌面板求解，现场安装适用性和独立留出摆放仍需核对。以上材料均未提供本清单中的已采集演示。[本机标定记录](/home/daisy/robot-perception-data/results/zed-board-extrinsic-20261210T0225Z/README.md) · [水壶感知记录](/home/daisy/robot-perception-kettleblack/result/zed2i-live-20261212T095428Z/README.md)

已核对 Issue 09 的 24 个官方数据组合，并从官方 RGB 序列抽取每个组合的七个时点，核对清单中的工具与动作。抽检图保存在任务外部产物目录 `/home/daisy/Desktop/simtoolreal-integration/outputs/spec-tickets/24/official-*-contact.png`。官方数据仅作为任务方向和场景对照。平锅铲翻面的 B 重算结果仍列为诊断。[B 阶段逐项审计](09-results.md) · [C 阶段清单](../../../docs/reproduction_c_recordings.md)

## 验收进度

C 实录 0/24，已核验 0/24。六批的实物型号、替代品实测差异、当前安装标定和可回放演示均待现场记录。未连接设备、启动相机或驱动、运行真机指令或使用网络。本机离线测试只验证数据契约。Issue 25 可通过只读入口读取后续验收通过的录制。

## 离线测试

```bash
python3 -m pytest -q dextoolbench/tests/test_local_recordings.py
python3 -m pytest -q dextoolbench/tests simtoolreal_shared/tests
./scripts/isaac3.sh -m dextoolbench.local_recordings --help
```

目标测试覆盖配对缺失、配对时间差、时间单调性、毫米深度、空深度、坐标方向声明、刚体矩阵、相机序列号、现场证据、原件散列、权限、并发导入和目录隔离。测试中的合成录制只保存在 pytest 临时目录。

复查结果为目标测试 29 通过，全量离线回归 155 通过、54 跳过。现有网格测试报告 6 条 NumPy 数组转换警告。Isaac3 的入口帮助正常显示。将采集清单中的工具和任务键与 `DEXTOOLBENCH_DATA_STRUCTURE` 逐项核对，24 个组合一致且无重复。
