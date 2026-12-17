# 在 M6S 左臂和 Wuji 二代左手上复现 SimToolReal

为验证 SimToolReal 方法能否迁移到另一套机器人，使用 Tianji Marvin Pro M6S 左臂和 Wuji 二代左手，在仿真中从零训练通用策略。保留原任务方向，记录针对新平台修改的观测、动作、控制和奖励设置。

仿真评估覆盖 DexToolBench 全部 24 个工具与任务组合。真机按实物和现场条件分批验证全部组合，未测试的组合保留为待验收项。
