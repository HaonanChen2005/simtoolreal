Status: ready-for-agent
Blocked by: none

# 01　核对软件环境与原版入口

## 目标

记录 isaac3、SimToolReal、内置 rl_games、ROS 2 和视觉工具的版本、来源与冲突。

## 前置条件

无。参见 [ADR-0002](../../../docs/adr/0002-target-isaac3.md) 和[项目规格](../spec.md)。

## 验收标准

输出依赖对照表与安装预演结果。列出 Python 3.12 限制和需适配的 API。确认核心依赖未变。

## Comments

- 2026-12-17 开始核对。按 ADR-0002 保留现有 isaac3，安装命令只做预演。
- 2026-12-17 已完成 Issue 01 的核对与预演。[依赖对照表、原版入口和 API 清单](../../../docs/isaac3_environment.md) · [复查脚本](../evidence/01-audit.sh) · [预演输出](../evidence/01-audit.txt)。预演前后 293 个包的版本及来源清单完全一致。原有 fsspec 和 urllib3 冲突保留。未安装或降级依赖。
- [Issue 03](03-isaac3.md) 的前置核对已完成。原版任务导入受 PhysxCfg 路径影响，策略导入缺少 gym。仿真重置、步进与推理尚未验收。按规格约定，顶部标签表示执行方式，完成记录见本节。
