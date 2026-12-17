Status: ready-for-agent
Blocked by: 14

# 16: 域随机化

**What to build:** 在程序化工具仿真中复现论文采用的观测误差、控制延迟和物理扰动。

前置任务　[14](14-observations.md)

[项目规格](../spec.md) · [ADR-0009](../../../docs/adr/0009-zero-shot-transfer-and-calibration.md)

## 验收标准

- [ ] 对比启用和关闭随机化的可观测行为，记录动作与观测延迟、位姿噪声和抓取框扰动的实际范围。
- [ ] 验证外力和力矩的单位、质量缩放与生效条件。记录论文和默认实现差异，保留初始配置供实测后对照。

## Comments
