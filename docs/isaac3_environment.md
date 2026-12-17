# Issue 01　软件环境与原版入口核对

2026-12-17 · [任务](../.scratch/simtoolreal-reproduction/issues/01-environment.md) · [ADR-0002](adr/0002-target-isaac3.md) · [预演脚本](../.scratch/simtoolreal-reproduction/evidence/01-audit.sh) · [原始输出](../.scratch/simtoolreal-reproduction/evidence/01-audit.txt)

**保留现有 isaac3。** 预演前后，293 个包的版本和安装来源清单逐字节一致。原版任务导入停在 `PhysxCfg`，策略导入停在 `gym`。本次只核对环境和入口。任务注册、重置、执行一步和策略推理留给 [Issue 03](../.scratch/simtoolreal-reproduction/issues/03-isaac3.md)。

## 1. 仿真与训练依赖

本机为 Ubuntu 22.04.5，RTX 3090，显存 24 GiB，驱动 580.196.07。解释器为 `~/.venvs/isaac3/bin/python`。实测 `torch.cuda.is_available()` 返回 `True`。

| 组件 | [原版 Isaac Sim 安装说明](isaacsim_installation.md)或项目声明 | 本机版本和来源 | 对接影响 |
|---|---|---|---|
| Python | 原版仿真使用 3.11 | uv 管理的 CPython 3.12.14 | 本机 Isaac Lab 工作区要求 `>=3.12,<3.13` |
| Isaac Sim | 5.x | 6.2.0.0，本地 cp312 wheel | 使用现有 Kit、PhysX 和 URDF 导入器 |
| Isaac Lab | `2.3.2.post1` | [isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab/tree/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4) 的 `v3.0.0`，`~/IsaacLab-3.0` 可编辑安装 | `VERSION` 为 3.0.0。各分发包独立编号，`isaaclab` 为 28.0.0，`isaaclab-physx` 为 8.0.0，`isaaclab-rl` 为 1.5.1 |
| PyTorch | 2.7.x + cu126 | torch 2.11.0+cu130、torchvision 0.26.0+cu130，本地 wheel | 保留现有 CUDA 构建 |
| SimToolReal | [根项目](../pyproject.toml) 0.1.0，`>=3.8,<3.12` | `HaonanChen2005/simtoolreal`，`main@313d5ae`，源码未安装 | [setup.py](../setup.py) 另写 `>=3.6`，两个声明不一致 |
| 内置 rl_games | [1.6.1](../rl_games/pyproject.toml)，`>=3.7.1,<3.12` | 同一仓库的 `rl_games/`，Git 树 `e8632c9`，未安装 | 保留项目的 PPO/SAPG 实现。Lab 的 `rl-games` 可选组指向另一仓库 `isaac-sim/rl_games@5cf4f9f` |
| 数值与几何 | 根项目固定 NumPy 1.23.0、Warp 0.10.1、trimesh 3.23.5、CoACD 1.0.5 | 依次为 2.3.1、1.17.0、4.11.1、1.0.7 | 四项均冲突。原版 Sim 安装说明对根项目使用 `--no-deps` |
| 配置与环境 | Hydra ≥1.2、OmegaConf、Gym 0.23.1 | hydra-core 1.4.0.dev10、OmegaConf 2.4.0、Gymnasium 1.3.0，缺 Gym | 环境用 Gymnasium，内置 Runner 和 [RlPlayer](../deployment/rl_player.py) 仍导入 Gym |
| 日志与工具 | 内置包要求 TensorBoard ≥2.8、TensorBoardX ≥2.5、setproctitle ≥1.2.2、W&B ≥0.12.11 | TensorBoard 2.21.0，后三项缺失。另缺 termcolor、yourdfpy、tyro、imageio-ffmpeg | 根项目另固定 W&B 0.12.21。预演使用原版 Sim 的未固定版本 |
| OpenCV | 内置包要求 `opencv-python>=4.5.5` | `isaacsim-core` 固定 `opencv-python-headless-noffmpeg==4.14.0.94rc3`，实测可导入 `cv2` 4.14.0 | 分发包名不同，解析器仍会添加另一个提供 `cv2` 的包，存在文件覆盖风险 |

预演前后 `uv pip check` 都报告两项既有冲突。`isaacsim-core` 要求 fsspec 2026.2.0，实际为 2026.6.0。`isaacsim-kernel` 要求 urllib3 2.7.0，实际为 2.8.0。本次未调整这两项。

## 2. 安装预演与证据

在仓库根目录执行 `bash .scratch/simtoolreal-reproduction/evidence/01-audit.sh`。脚本使用 uv 0.12.19 和 pip 26.3.1，记录每次检查的退出码。脚本末尾的比较只验证环境是否变化。解析结果可能随索引更新而变化。

| 检查 | 实测结果 |
|---|---|
| uv 完整解析 `-e .` | 失败。此次索引仅找到 PyTorch3D 0.7.4 的 cp38、cp39、cp310 wheel，无 cp312。根项目还包含旧版 Isaac Gym 依赖 |
| uv 完整解析 `-e ./rl_games` | 计划安装 14 个包，含 `opencv-python 5.1.0.95`。计划中没有 Gym |
| uv `--no-deps -e . -e ./rl_games` | 仅列出两个本地包，未验证构建后元数据及运行时兼容性 |
| pip 离线读取临时目录中的构建声明，使用现有 setuptools 81.0.0 | 根项目生成的 `Requires-Python` 为 `>=3.6`，依赖采用 pyproject.toml。内置包以 `<3.12,>=3.7.1` 拒绝 3.12.14。不能只依据 uv 的计划判断能否安装 |
| 固定全部已装版本，预演原版 Sim 的推理依赖、CoACD 和 typing-extensions | 计划新增 25 个包。再加 TensorBoardX 和 setproctitle 共新增 27 个，无替换或删除。未包含本地两个包或第二套 OpenCV，尚未验证运行 |
| 同样固定已装版本，分别要求旧 Lab 和旧 NumPy | 两次均失败。分别与 `isaaclab==28.0.0` 和 `numpy==2.3.1` 冲突 |

`uv pip freeze` 清单前后 SHA-256 均为 `30af8179869b108ee3160910cb243303ae70a3b1a0829484cf14826c97880250`。另用 `uv pip list --format freeze` 比较含可编辑包版本的清单，前后 SHA-256 均为 `bfb17452ba51898ab40ad5bcb822b6e869daa377bc2eda7f33b93b475a7f45c3`。未执行实际安装。

## 3. 原版入口与 API 差异

导入探针只在子进程设置 `PYTHONPATH="$PWD:$PWD/rl_games"`。这样可定位仓库源码及内置包。单独执行 `train.py --help` 和 `test_gym_register.py` 时，当前会话在 Kit 许可确认处退出。未代为接受许可，未启动仿真。

| 入口 | 核对结果 |
|---|---|
| [任务注册](../isaacsimenvs/tasks/simtoolreal/__init__.py) | `import isaacsimenvs` 触发导入。在注册 `Isaacsimenvs-SimToolReal-Direct-v0` 前，旧的 `PhysxCfg` 导入已失败 |
| [训练](../isaacsimenvs/train.py) | 默认 `rl_games_cfg_entry_point` 加载 PPO。复现 SAPG 要显式选择 `--agent rl_games_sapg_cfg_entry_point`。独立导入内置 `Runner` 报缺少 `gym` |
| [单项评估](../dextoolbench/eval_isaacsim.py)与[批量评估](../dextoolbench/run_all_evals_isaacsim.py) | 单项入口调用 `deployment.rl_player.RlPlayer`，独立导入也缺 `gym`。默认 `pretrained_policy/{config.yaml,model.pth}` 未就位，来源核对归 Issue 02 |
| [注册测试](../isaacsimenvs/tests/test_gym_register.py)、[重置与步进](../isaacsimenvs/tests/test_simtoolreal_env_smoke.py)、[预训练推理](../isaacsimenvs/tests/test_pretrained_rollout.py) | 供 Issue 03 逐项回归。本次未通过这些测试 |

下表按本机 [Isaac Lab 固定提交](https://github.com/isaac-sim/IsaacLab/tree/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4/source) 核对。除标明实测的项目外，结论来自源码对照。

| 项目调用 | Isaac Lab 3.0 适配点 |
|---|---|
| [仿真配置](../isaacsimenvs/tasks/simtoolreal/simtoolreal_env_cfg.py#L515)和[任务 YAML](../isaacsimenvs/cfg/task/SimToolReal.yaml#L18) | 实测 `from isaaclab_physx.physics import PhysxCfg` 和 `SimulationCfg(physics=PhysxCfg())` 可用。同步修改 Python 的 `physx=` 和 YAML 的 `sim.physx`，避免配置覆盖时保留旧键 |
| [轨迹输入](../dextoolbench/eval_isaacsim.py#L80)、[重置](../isaacsimenvs/tasks/simtoolreal/utils/reset_utils.py#L184)、[观测](../isaacsimenvs/tasks/simtoolreal/utils/obs_utils.py#L303) | Lab 3 使用 `xyzw`，实测零角旋转返回 `[0,0,0,1]`。旧轨迹文件用 `quat_wxyz`，策略输入用 `xyzw`。读取旧文件时转换一次，核对初始姿态、目标采样、观测与[测试断言](../isaacsimenvs/tests/test_transfer_invariants.py#L153)，防止重复换序 |
| [场景和材质](../isaacsimenvs/tasks/simtoolreal/utils/scene_utils.py#L1575) | 状态字段多为 `ProxyArray`，使用 `.torch` 获取张量视图。PhysX 材质改用 `root_view`，按 `isaaclab_physx/envs/mdp/events.py` 的实现，用 `wp.to_torch` 读取，用 `wp.from_torch` 写回材质与 CPU int32 索引。核对后端刚体顺序 |
| [URDF 转换](../isaacsimenvs/tasks/simtoolreal/utils/scene_utils.py#L1425) | `UrdfConverter` 和 `JointDriveCfg.PDGainsCfg` 仍存在。新版导入器对 `replace_cylinders_with_capsules=True` 仅警告，不执行替换。检查生成的碰撞体、驱动及脚本假定的 `configuration/*_physics.usd` 路径 |
| [环境回调](../isaacsimenvs/tasks/simtoolreal/simtoolreal_env.py)与[外力](../isaacsimenvs/tasks/simtoolreal/utils/action_utils.py#L126) | `DirectRLEnv` 的重置、动作、奖励和观测回调仍在。旧写入方法保留兼容层。迁移时核对 `write_root_pose_to_sim_index`、`actuators.target_command.set_position_index` 和 `permanent_wrench_composer` 的重置及施力时序 |
| [启动和录制](../isaacsimenvs/train.py) | `AppLauncher` 已弃用，仍可见。新接口为 `add_launcher_args` 和 `launch_simulation`。`DirectRLEnv.render()` 在 `rgb_array` 模式返回 `None`。启用视频时需改用 `VideoRecorderCfg`。无视频的单步验证可独立进行 |

## 4. ROS 2 与视觉工具

| 组件 | 版本和来源 | 本机核对结果 |
|---|---|---|
| ROS 2 Humble | Ubuntu 的 `/opt/ros/humble`，ros-base 0.10.0、ros2cli 0.18.20、rclpy 3.3.22 | 在子进程加载 `setup.bash` 后，系统 Python 3.10.12 可创建 `JointState` 和 `PoseStamped`。isaac3 找不到 cp312 版 `_rclpy_pybind11`，系统提供的是 cp310 |
| Isaac Sim 内置 Humble | `isaacsim.ros2.core` 1.11.2，内含 rclpy 3.3.21，`isaacsim.ros2.bridge` 5.1.4 | 单独向 Python 3.12 子进程提供 `humble/rclpy` 和 `humble/lib`，上述两种消息均可创建。未测试通信。原版[策略](../deployment/rl_policy_node.py)、[目标位姿](../deployment/goal_pose_node.py)和感知节点均使用 ROS 1 的 `rospy`，后续按 [ADR-0012](adr/0012-ros2-and-local-demonstrations.md) 迁移 |
| SAM 2 | 作者 `SimToolReal` 分支 [309907a](https://github.com/tylerlum/segment-anything-2-real-time/blob/309907a5099be73561eb2f8cad38055f9f55e4a6/README.md)，包版本 1.0。安装示例用 Python 3.10、cu126，需编译 `sam2._C` | 本机 `~/robot-perception-data/models/sam2` 是 `facebookresearch/sam2@2b90b9f`。已有 `sam2.1_hiera_large.pt`。[作者脚本](https://github.com/tylerlum/segment-anything-2-real-time/blob/309907a5099be73561eb2f8cad38055f9f55e4a6/video_sam2.py#L68-L72) 指定 `sam2_hiera_large.pt` 和 `sam2_hiera_l.yaml`，不能直接认定匹配 |
| SAM 3D Objects | 作者 `SimToolReal` 分支 [9afa095](https://github.com/tylerlum/sam-3d-objects/blob/9afa095816b2c4de7a5c3ad6a741b6d42f9fd7a3/README.md)，包版本 0.0.1。作者因 `bpy==4.3.0` 兼容问题选用 Python 3.11、torch 2.5.1+cu121 | 主目录下未找到该分支及配套的 `checkpoints/hf/pipeline.yaml` 权重目录。现有 SAM 3 分割模型和 DONIC 的 MV-SAM3D 配置不能证明该流程已就绪 |
| FoundationPose | [项目指定分支来源](data_collection_and_processing.md)，本机 `~/Desktop/simtoolreal_FoundationPose` 为 `HaonanChen2005/simtoolreal_FoundationPose@75d331c`。其说明使用 Python 3.9、CUDA 11.8、GCC 11、torch 2.0.0+cu118、Warp 1.0.2、trimesh 4.2.2 | 与 isaac3 冲突。此副本缺 `weights/` 和编译好的 `mycpp`。另有 `NVlabs/FoundationPose@a1b694b`、cp38 的 `mycpp` 和 Docker 镜像 `wenbowen123/foundationpose@sha256:22837f81c0cfc1906b96daa344f8e80919c7619b816fcab487a024f1f566c215`。未验证镜像能运行项目分支 |
| ZED 2i | FoundationPose 的 `record_video.py` 与 `live_tracking_with_ros.py` 导入 `pyzed.sl` | 在主目录、`/opt` 和 `/usr/local` 未找到 ZED SDK 库或 pyzed，版本未确认。离线 `extract_poses.py` 从文件读取 RGB-D，不直接导入 pyzed |

按[原版演示处理说明](data_collection_and_processing.md)，SAM 2、SAM 3D Objects 和 FoundationPose 分开运行。核对[网格入口](https://github.com/tylerlum/segment-anything-2-real-time/blob/309907a5099be73561eb2f8cad38055f9f55e4a6/run_mesh_pipeline.sh#L38)时发现，脚本默认把掩码写入演示目录。后续应把掩码放到派生目录，保留原始帧。

**FoundationPose 权重核对。** 在 `~/robot-perception-data/models/FoundationPose/weights/` 找到两组 `config.yml` 和 `model_best.pth`。本机项目分支的 readme 把两者的用途写反了。下表依据 `learning/training/predict_pose_refine.py:96` 和 `predict_score.py:119` 的实际加载路径。只核对了文件和散列，未加载模型。

| 目录 | 用途 | 本机 model_best.pth 的 SHA-256 |
|---|---|---|
| `2023-10-28-18-33-37` | 位姿精化 | `774700586ddc435d408fc01c9809c43e151232936369dfbea0f0f964ba471d60` |
| `2024-01-11-20-02-45` | 候选位姿评分 | `81924d384bf5c26c646ee4783104982ae3d1e049c181c36641b6a7aeae494c26` |

`extract_poses.py` 默认交互分割使用 `facebook/sam-vit-base`，也支持通过 `--mask_path` 传入首帧掩码。后者可跳过交互选择，仍需满足脚本顶层的模块导入要求。
