Status: ready-for-agent
Blocked by: none

# 02　分离数据来源并准备羊角锤样本

## 目标

盘点官方工具、轨迹、预训练权重及下载入口。为官方数据、B、C 和运行结果指定不同目录。

## 前置条件

无。参见 [ADR-0014](../../../docs/adr/0014-robot-profiles-and-data.md) 和[项目规格](../spec.md)。

## 验收标准

记录羊角锤向下挥动的原始帧、深度、内参、外参线索及权重来源。重复运行不覆盖官方或自录原件。

## Comments

- 2026-12-17 开始盘点官方数据和下载入口。按 ADR-0014 分离各来源，先核对羊角锤向下挥动样本和权重，再验证重复运行不会覆盖原件。
- 2026-12-17 按本项验收标准检查两个入口。样本准备命令检查帧配对、内参和来源隔离，重复运行检查原件内容和修改时间。下载入口检查已有目录和异常压缩包的处理。外参只记录证据，标定和跟踪验收归 05。
- 2026-12-17 已核对 [24 个数据包及策略地址](../evidence/02-downloads.tsv)，正在下载羊角锤样本和策略。策略通过完整性检查后放入 `pretrained_policy/`。官方 495 条位姿按原算法处理，起始位姿和 37 个目标与仓库轨迹相同。旧版 FoundationPose 在坐标转换后还对位置加了 $(5,0,10)\,\mathrm{mm}$，详见[外参线索](../../../docs/reproduction_sources.md#4-外参线索)。
- 2026-12-17 **Issue 02 已完成。** [来源、目录与复查命令](../../../docs/reproduction_sources.md) · [实测记录](../evidence/02-audit.txt) · [重复运行记录](../evidence/02-repeat.txt) · [测试结果](../evidence/02-tests.txt)。羊角锤包 1,982 个文件及官方策略 2 个文件均与原包匹配。两个下载入口和准备命令重复运行，原件及工作副本未变。C 尚未录制，非空自录目录用临时样本验证。Python 3.10 和 3.12 下各通过 34 项测试。
- [Issue 04](04-mesh.md) 的 B 阶段输入在 `outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1/demo/`，共 495 对 RGB-D 帧及内参，未带入官方掩码和位姿。SAM 2 指定版本及 SAM 3D Objects 权重还需落实。外参线索由 [Issue 05](05-poses.md) 复核。
