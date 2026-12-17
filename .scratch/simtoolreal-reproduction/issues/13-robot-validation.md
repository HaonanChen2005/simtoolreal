Status: ready-for-agent
Blocked by: 12

# 13: 运动学与接触行为验证

**What to build:** 独立验证新平台从复位、接近到抓取和稳定抬升的全过程。

前置任务　[12](12-profiles.md)

[项目规格](../spec.md) · [ADR-0006](../../../docs/adr/0006-model-and-validate-installed-robot.md)

## 验收标准

- [ ] 将初始姿态、关节方向、限位和正向运动学与参考结果逐项比较。
- [ ] 验证位置控制、自碰撞、环境碰撞和接触稳定性，保存可回放的抓取与抬升。
- [ ] 记录失败原因和修复后复验结果，未通过前不启动正式训练。

## Comments
