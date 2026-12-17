# Issue 03　在 Isaac Lab 3.0 运行 KUKA 与 Sharpa

2026-12-17 · [任务](../.scratch/simtoolreal-reproduction/issues/03-isaac3.md) · [环境核对](isaac3_environment.md) · [官方数据](reproduction_sources.md) · [复查脚本](../.scratch/simtoolreal-reproduction/evidence/03-audit.sh) · [验收输出](../.scratch/simtoolreal-reproduction/evidence/03-audit.txt)

## 实测结果

本机使用 RTX 3090、Python 3.12.14、Isaac Sim 6.2 和 Isaac Lab 3.0，后端为 PhysX。11 项无视频检查全部通过。测试前后，`isaac3` 的 293 个包清单相同。Issue 01 记录的 fsspec 和 urllib3 版本冲突仍在。

| 检查 | 实测结果 |
| --- | --- |
| 注册、资产和重置 | 两个环境重置后执行一步。14 个环境轮用 12 个程序化工具模型，连续 30 步的观测和奖励均为有限值。手动重置及超时自动重置后，羊角锤位姿和首个目标均与输入一致 |
| 观测和动作 | 140 维 Actor 观测对照误差最大为 $7.96\times10^{-5}$。4 个环境连续 20 步，29 个关节目标的最大绝对误差为 $3.32\times10^{-6}\,\mathrm{rad}$ |
| 预训练推理 | 随机种子为 0。8 个环境各执行 600 个策略步。8 个环境都曾抬起工具，共到达 38 个目标 |
| 官方羊角锤向下挥动 | 使用官方轨迹进行单项回归。一次试验按顺序到达全部 37 个目标，执行 540 个策略步，耗时 9 秒仿真时间 |

[本机回放 MP4](../outputs/reproduction/runs/kuka-sharpa/issue03-zBUfU1od/recorded/hammer/claw_hammer/swing_down/videos/clip_0000.mp4) · [单次评估 JSON](../outputs/reproduction/runs/kuka-sharpa/issue03-zBUfU1od/evals/hammer/claw_hammer/swing_down/eval.json) · [录制核对记录](../.scratch/simtoolreal-reproduction/evidence/03-video.txt)

录制和不录制得到的评估文件一致。羊角锤的结果仅验证原版入口，不计入正式评估。[Issue 08](../.scratch/simtoolreal-reproduction/issues/08-hammer-loop.md) 仍须使用重新提取的目标位姿序列和抓取框。

## 启动

本机已完成准备。在仓库根目录运行以下命令。启动器使用 `~/.venvs/isaac3/bin/python` 和仓库内的 `rl_games/`。脚本不修改全局配置。首次启动时按提示确认 NVIDIA Omniverse 许可协议。仅在已接受协议时，可在单条命令前加 `OMNI_KIT_ACCEPT_EULA=YES`。

```bash
# 创建两个环境，重置并执行一步零动作
./scripts/isaac3.sh

# 用官方预训练策略控制 8 个环境，每个环境执行 600 步
./scripts/isaac3.sh isaacsimenvs/tests/test_pretrained_rollout.py

# 运行所有无视频检查，包括一次官方羊角锤回归
bash .scratch/simtoolreal-reproduction/evidence/03-audit.sh
```

每次完整检查都会在 `outputs/reproduction/runs/kuka-sharpa/` 下新建目录，分别保存日志、输入文件散列和评估结果。脚本按顺序启动 Kit 进程。使用 `train.py` 入口复查策略时，保留 `--test` 并显式指定 SAPG 配置和权重。完整命令见复查脚本。

## 复现官方羊角锤回归

```bash
base=outputs/reproduction/runs/kuka-sharpa
mkdir -p "$base"
run=$(mktemp -d "$base/issue03-XXXXXXXX")
./scripts/isaac3.sh dextoolbench/eval_isaacsim.py \
  --object_category hammer --object_name claw_hammer --task_name swing_down \
  --num_episodes 1 --output_dir "$run/evals/hammer/claw_hammer/swing_down" \
  --capture_video
```

去掉 `--capture_video` 可跳过录制。录制时隐藏目标模型，防止它遮挡工具。目标位姿和判定逻辑保持不变。视频保存在评估目录的 `videos/` 下，最多记录前 600 步。此上限只影响录制。

该命令读取官方[碰撞模型](../assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_decomposed.urdf)、[抓取框尺寸](../dextoolbench/objects.py)、[目标位姿序列](../dextoolbench/trajectories/hammer/claw_hammer/swing_down.json)和 `pretrained_policy/{config.yaml,model.pth}`。沿用原版评估入口的普通桌面和 3 cm 起始高度偏移。每次达到目标后切换到下一组工具位姿。

## 核对观测和动作

注册名为 `Isaacsimenvs-SimToolReal-Direct-v0`。物理频率为 120 Hz，策略频率为 60 Hz。下表使用 Python 切片，左端包含，右端不包含。字段顺序与[原任务配置](../isaacgymenvs/cfg/task/SimToolReal.yaml)和官方策略配置一致。

| 字段 | Actor | Critic |
| --- | --- | --- |
| 归一化关节位置 | `0:29` | `0:29` |
| 关节速度 | `29:58` | `29:58` |
| 上一步关节位置目标 | `58:87` | `58:87` |
| 掌心位置、手掌四元数 | `87:90`、`90:94` | `87:90`、`90:94` |
| 手掌线速度、角速度 | 无 | `94:100` |
| 工具四元数 | `94:98` | `100:104` |
| 工具线速度、角速度 | 无 | `104:110` |
| 五个指腹相对掌心的位置 | `98:113` | `110:125` |
| 四个关键点相对掌心的位置 | `113:125` | `125:137` |
| 四个关键点相对目标的位移 | `125:137` | `137:149` |
| 抓取框的三个归一化尺寸 | `137:140` | `149:152` |
| 最近关键点距离、五个最近指尖距离 | 无 | `152:153`、`153:158` |
| 抬升标志、进度、已达目标数、奖励 | 无 | `158:162` |

环境输出为 140 维观测和 162 维状态。官方存档另存了 SAPG 组编号，各组依次为 50、40、30、20、10、0，每组 4,096 行。[部署播放器](../deployment/rl_player.py)在推理前追加编号 50。调用方直接传入 140 维观测。

**动作顺序。** `0:7` 为 KUKA 的 7 个关节。Sharpa 左手依次为拇指 `7:12`、食指 `12:16`、中指 `16:20`、无名指 `20:24`、小指 `24:29`。完整名称见[原版关节表](../isaacgymenvs/utils/observation_action_utils_sharpa.py)。机械臂累加位置增量，手指使用绝对位置目标。两者都执行平滑和限位。指腹观测依次为食指、中指、无名指、拇指、小指。

**四元数。** Lab 3、策略和回放使用 `xyzw`。重置接口保留原配置的 `fixed_start_pose`、`fixed_goal_pose` 和轨迹文件的 `quat_wxyz`，读取时转换。没有修改原始轨迹。

## 导入与回归

- 先注册任务和加载配置，启动 Kit 后再导入 USD 场景代码。用 Lab 3 的复制接口将每件工具、对应的目标模型和抓取框尺寸分配到同一环境。
- 在临时 URDF 中解析网格绝对路径。Isaac Sim 6.2 合并固定关节时，在俯仰角为 $-\pi/2$ 的位置翻转了四个指腹的网格。现在把指腹网格按原固定关节变换附到末节指骨，保留原惯量合并和自碰撞过滤。程序化工具的圆柱碰撞体在派生 USD 中转为胶囊。
- [迁移测试](../isaacsimenvs/tests/test_transfer_invariants.py)核对 29 个关节、30 个刚体、34 个碰撞体、五个指腹变换及摩擦属性。它用独立 URDF 正向运动学核对重置和步进后的观测。关节归一化使用训练 URDF 的限位，部署辅助函数中的限位表只有四位小数。测试分别打印两种误差。
- [动作测试](../isaacsimenvs/tests/test_action_pipeline.py)将相同动作送入 `env.step()` 和原版 NumPy 函数，按关节名比较执行器目标和返回观测。无噪声检查关闭观测和动作延迟。默认重置测试保留域随机化。

**已知差异。** 官方存档的 `states[:, 152]` 与当时的 `closest_keypoint_max_dist` 一致。当前[原版源码](../isaacgymenvs/tasks/simtoolreal/env.py)和本项目的 Isaac Sim 实现在启用固定尺寸奖励时使用固定尺寸关键点。该字段只进入 Critic。本次保留原奖励设置，未验证训练等价性。官方权重配置的关节速度观测噪声标准差为 0.01，仓库任务默认值为 0.1。预训练推理回归与羊角锤单项评估都将它设为 0。

## 在相同的 isaac3 基础环境中重新准备

以下步骤只在缺少项目依赖或权重时需要。沿用 [ADR-0002](adr/0002-target-isaac3.md)，不安装根项目的旧版固定依赖。以源码运行项目和内置 `rl_games`。两份 Python 包元数据仍保留原版版本范围。

```bash
PY="$HOME/.venvs/isaac3/bin/python"
uv --no-config pip install --python "$PY" --target .cache/isaac3-deps \
  --no-deps -r isaacsimenvs/requirements-isaac3-inference.txt
"$PY" download_pretrained_policy.py

# 只有录制 MP4 时才需要
uv --no-config pip install --python "$PY" --target .cache/isaac3-video \
  --no-deps moviepy==1.0.3 imageio-ffmpeg==0.8.2 proglog==0.1.12
```

启动器只为当前进程设置模块搜索路径。Gymnasium 负责注册环境，内置 `rl_games` 仍使用 Gym 0.23.1。启动时会显示旧 Gym 的维护提示。地面资源由 Isaac Lab 下载并缓存，首次录制还要编译 RTX 着色器。
