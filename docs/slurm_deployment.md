# Slurm 集群环境部署与 RTX 6000D 训练指南

本文档面向 **Slurm CPU 计算节点离线部署环境 + RTX 6000D GPU 节点启动满规模 SAPG 训练** 的标准流程（也可直接交由自动化 Agent / `grok bot` 按顺序执行）。

核心设计原则：
- **零 GPU 消耗配环境**：Python 3.12、Isaac Sim 6.2.0.0、Isaac Lab 3.0.0（固定提交 `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`）、PyTorch `2.11.0+cu130`（原生包含 Blackwell `sm_120` 核函数）和所有附加依赖均在 **CPU 节点** 安装并完成离线校验。
- **零 `sudo` 权限需求**：`uv`、Python 解释器、缓存和虚拟环境全部安装在跨节点共享存储目录 `$SIMTOOLREAL_CLUSTER_ROOT` 下，不挤占小配额 `$HOME/.cache`。
- **不装无关视觉环境**：云端仅承担 SAPG 训练与仿真评估（Issue 17 / 20 / 21），无需安装 SAM 2、SAM 3D、FoundationPose、ZED SDK 或 ROS 2。
- **Slurm 进程组兼容**：[`scripts/supervise_m6s.py`](../scripts/supervise_m6s.py) 在无用户态 `systemd` 的 Slurm 计算节点上自动回退为进程组监管，并支持墙钟时间（Walltime）到期前 `SIGUSR1` 安全写盘暂停。

---

## 目录与脚本一览

| 脚本 | 运行位置 | 作用 |
| --- | --- | --- |
| [`scripts/slurm/env.example.sh`](../scripts/slurm/env.example.sh) | Slurm 集群仓库内（复制为 `env.sh`） | 集中配置共享存储目录、资产路径、W&B 模式与 Slurm 分区 |
| [`scripts/slurm/01_inspect_cpu_node.sh`](../scripts/slurm/01_inspect_cpu_node.sh) | **Slurm CPU 节点** | 检查 `x86_64`、`glibc >= 2.35`、共享盘剩余空间（建议 $\ge 50\,\mathrm{GB}$）、Slurm 分区与外网连通性 |
| [`scripts/slurm/02_setup_isaac3_cpu.sh`](../scripts/slurm/02_setup_isaac3_cpu.sh) | **Slurm CPU 节点** | 自动安装 `uv`、Python 3.12、Isaac Lab 3.0 + Isaac Sim 6.2 + PyTorch `2.11.0+cu130` 及 `.cache/isaac3-deps` |
| [`scripts/slurm/03_sync_assets_from_local.sh`](../scripts/slurm/03_sync_assets_from_local.sh) | **本地工作站（如 `daisy`）** | 通过 `rsync` 将非 Git 资产（`m6s.usdc`、`model.json`、`baked-tools.tar`、可选 `B` 评估集）同步到集群并校验 SHA-256 |
| [`scripts/slurm/04_verify_cpu_env.sh`](../scripts/slurm/04_verify_cpu_env.sh) | **Slurm CPU 节点** | 零 GPU 校验包导入、`sm_120` 架构支持、M6S 腕部碰撞体、`train_m6s.sh --check-config` 与 CPU 单元测试 |
| [`scripts/slurm/sbatch_smoke_6000d.sh`](../scripts/slurm/sbatch_smoke_6000d.sh) | Slurm 提交至 **1×6000D** | 5 分钟单卡 GPU / Kit / PhysX 冒烟测试 |
| [`scripts/slurm/sbatch_train_m6s_6000d.sh`](../scripts/slurm/sbatch_train_m6s_6000d.sh) | Slurm 提交至 **1×6000D** | 满规模（24,576 环境、TGS `32/1`）受看护 SAPG 正式训练 |

---

## 执行步骤（供人工或 `grok bot` 按序执行）

### 第 1 步：在 Slurm CPU 节点克隆代码并配置 `env.sh`

SSH 登录到你常驻的 Slurm CPU 节点，选择一个 **CPU 节点与 6000D GPU 节点共享且空间充足（$\ge 50\,\mathrm{GB}$）** 的目录：

```bash
git clone https://github.com/HaonanChen2005/simtoolreal.git
cd simtoolreal
git checkout integration/simtoolreal-reproduction

cp scripts/slurm/env.example.sh scripts/slurm/env.sh
# 编辑 scripts/slurm/env.sh：
# 1) 将 SIMTOOLREAL_CLUSTER_ROOT 改为集群大容量共享目录（例如 /share/$USER/simtoolreal-cluster）
# 2) 若计算节点无外网，保持 WANDB_MODE=offline；若需代理下载，可在 env.sh 中导出 HTTPS_PROXY
```

随后运行预检：

```bash
bash scripts/slurm/01_inspect_cpu_node.sh
```

> **注意**：`isaacsim==6.2.0.0` 官方 wheel 为 `manylinux_2_35_x86_64`，要求宿主机 `glibc >= 2.35`（Ubuntu 22.04/24.04、Rocky/Alma/RHEL 9 均满足）。若集群宿主机系统过旧（如 CentOS 7），请在 Ubuntu 22.04/24.04 的 Apptainer/Singularity 容器内执行后续步骤。

---

### 第 2 步：在 Slurm CPU 节点一键部署 `isaac3` 环境

仍在 Slurm CPU 节点运行（无需 GPU、无需 `sudo`）：

```bash
# 如需录制评估 MP4 视频可加 --with-video；如需顺带下载官方 KUKA 预训练策略可加 --with-pretrained-policy
bash scripts/slurm/02_setup_isaac3_cpu.sh
```

> **无外网 CPU 节点的离线兜底方案**：如果 `01_inspect_cpu_node.sh` 提示 CPU 节点无法访问 PyPI / NVIDIA PyPI / GitHub，可直接在本地工作站（`daisy`）先运行一次 `02_setup_isaac3_cpu.sh`（或直接将本地现成的 `~/IsaacLab-3.0`、`$UV_CACHE_DIR` 和仓库 `.cache/isaac3-deps` 通过 `rsync` 传到集群 `$SIMTOOLREAL_CLUSTER_ROOT`），避免在集群侧拉取外网。

---

### 第 3 步：从本地工作站（`daisy`）同步非 Git 机器人与工具资产

在**本地工作站**（拥有 `/home/daisy/...` 原始产物的那台机器）终端执行：

```bash
# 用法：bash scripts/slurm/03_sync_assets_from_local.sh <SSH主机别名> <集群SIMTOOLREAL_CLUSTER_ROOT路径> [--with-b-dataset]
bash scripts/slurm/03_sync_assets_from_local.sh <你的slurm主机名> /你的共享目录/simtoolreal-cluster --with-b-dataset
```

该脚本会自动定位并同步：
1. Issue 13 验证通过的 `m6s.usdc` 与同目录 `model.json`（完全独立，不含外部绝对网格路径引用）；
2. 程序化工具预烘焙缓存 `baked-tools.tar`（省去首次启动现场转换 USD 的时间）；
3. （加 `--with-b-dataset` 时）`outputs/reproduction/B/`（含 `datasets/b20-v1.json`，供第 2 张 6000D 卡并行跑 Issue 20 阶段存档评估并绘制 Figure 7）。

---

### 第 4 步：在 Slurm CPU 节点执行完整离线校验

资产同步完成后，回到 **Slurm CPU 节点** 运行：

```bash
bash scripts/slurm/04_verify_cpu_env.sh
```

当末尾输出 `[PASS] Slurm CPU node environment verification succeeded!` 时，说明：
- Python 3.12 + Isaac Sim 6.2 + Isaac Lab 3.0 + `rl_games` 导入全部正常；
- PyTorch `2.11.0+cu130` 已确认编译包含 RTX 6000D（Blackwell `sm_120`）算子；
- `m6s.usdc` 腕部碰撞体（`Link5_L=9`、`Link7_L=16`）与 `baked-tools.tar` SHA-256 全部匹配；
- `train_m6s.sh --check-config` 已成功解析 24,576 环境 + TGS `32/1` 的完整 SAPG 训练配置并通过 CPU 单元测试。

---

### 第 5 步：提交 RTX 6000D 冒烟测试与正式 SAPG 训练

1. **先提交 5 分钟单卡冒烟作业**（验证 GPU 节点驱动 $\ge 570/580$、CUDA 初始化和 Kit 首次着色器缓存）：
   ```bash
   sbatch -p <6000D分区名> --gres=gpu:1 scripts/slurm/sbatch_smoke_6000d.sh
   ```

2. **冒烟通过后，提交单卡满规模受看护 SAPG 训练**：
   ```bash
   sbatch -p <6000D分区名> --gres=gpu:1 --time=7-00:00:00 \
     scripts/slurm/sbatch_train_m6s_6000d.sh m6s-6000d-01
   ```
   - 看护脚本每 **25 轮** 更新崩溃恢复存档（`recovery`），每 **2,000 轮** 自动核验并只读归档 `verified/epoch-XXXXXX-{last,best}/`。
   - 若作业接近 Slurm 时间上限，脚本提前 300 秒捕获 `SIGUSR1` 写入 `pause-after-rolling` 与 `.STOP`，在写完并校验下一个常规存档后安全退出；续训时只需带上 `--resume <verified_model.pth> --resume-epoch <N> --next-attempt 2` 重新 `sbatch` 即可。
