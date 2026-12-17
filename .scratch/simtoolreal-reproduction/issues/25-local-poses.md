Status: ready-for-agent
Blocked by: 24

# 25: 自录演示离线处理

**What to build:** 用与 B 阶段相同的视觉流程把自录演示转换成可回放的任务输入。

前置任务　[24](24-recordings.md)

[项目规格](../spec.md) · [ADR-0004](../../../docs/adr/0004-reprocess-official-demonstrations.md)

## 验收标准

- [ ] 每条任务独立生成完整网格、抓取框、工具位姿和目标位姿序列，核对 C 阶段本机标定与采样时间。
- [ ] 复核首帧、抬起和末帧投影及工具坐标方向，分批记录版本，确保官方和自录原件均不受覆盖。

## Comments
