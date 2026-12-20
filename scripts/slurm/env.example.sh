#!/usr/bin/env bash
# Copy to scripts/slurm/env.sh and adjust for your Slurm cluster before running 01..04.
# All Slurm deployment and sbatch scripts automatically source scripts/slurm/env.sh if present.

# 1. Shared persistent storage directory visible to BOTH CPU and 6000D GPU nodes.
#    Prefer a large shared Lustre/GPFS/NFS project directory over a quota-limited $HOME.
export SIMTOOLREAL_CLUSTER_ROOT="${SIMTOOLREAL_CLUSTER_ROOT:-$HOME/simtoolreal-cluster}"

# 2. Keep uv's Python toolchain & wheel cache on the large shared directory (avoids $HOME quota overflow).
export UV_INSTALL_DIR="${UV_INSTALL_DIR:-$SIMTOOLREAL_CLUSTER_ROOT/bin}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$SIMTOOLREAL_CLUSTER_ROOT/uv-python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SIMTOOLREAL_CLUSTER_ROOT/uv-cache}"
export PATH="$UV_INSTALL_DIR:$PATH"

# 3. Pinned Isaac Lab 3.0 checkout and Python 3.12 virtual environment.
export ISAACLAB_REPO_URL="${ISAACLAB_REPO_URL:-https://github.com/isaac-sim/IsaacLab.git}"
export ISAACLAB_COMMIT="${ISAACLAB_COMMIT:-e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4}" # v3.0.0
export ISAACLAB_DIR="${ISAACLAB_DIR:-$SIMTOOLREAL_CLUSTER_ROOT/IsaacLab-3.0}"
export ISAAC3_VENV="${ISAAC3_VENV:-$SIMTOOLREAL_CLUSTER_ROOT/venvs/isaac3}"
export ISAAC3_PYTHON="${ISAAC3_PYTHON:-$ISAAC3_VENV/bin/python}"

# 4. Non-Git M6S robot & tool assets synced from local workstation (03_sync_assets_from_local.sh).
export M6S_ASSET_DIR="${M6S_ASSET_DIR:-$SIMTOOLREAL_CLUSTER_ROOT/assets/m6s}"
export M6S_USD="${M6S_USD:-$M6S_ASSET_DIR/m6s.usdc}"
export M6S_TOOL_CACHE="${M6S_TOOL_CACHE:-$SIMTOOLREAL_CLUSTER_ROOT/assets/baked-tools.tar}"
export M6S_TOOL_CACHE_SHA256="${M6S_TOOL_CACHE_SHA256:-13da3efed657581d9cf929bbfe92c90ba092f81d2f6bbcdb015690ecfef0da79}"

# Optional: DexToolBench B-phase dataset root for Checkpoint / Figure 7 evaluation on a second GPU.
export DEXTOOLBENCH_REPRO_ROOT="${DEXTOOLBENCH_REPRO_ROOT:-$SIMTOOLREAL_CLUSTER_ROOT/outputs/reproduction}"

# 5. Training runs output root on shared storage.
export M6S_RUNS_ROOT="${M6S_RUNS_ROOT:-$SIMTOOLREAL_CLUSTER_ROOT/runs/issue17}"

# 6. Runtime / Slurm defaults for GPU nodes (RTX 6000D).
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
# Set WANDB_MODE=online if compute nodes have internet access (and run `wandb login` first).
export WANDB_MODE="${WANDB_MODE:-offline}"

# Slurm sbatch resource defaults (override via env or sbatch CLI flags).
export SLURM_GPU_PARTITION="${SLURM_GPU_PARTITION:-gpu}"
export SLURM_GPU_GRES="${SLURM_GPU_GRES:-gpu:1}"
