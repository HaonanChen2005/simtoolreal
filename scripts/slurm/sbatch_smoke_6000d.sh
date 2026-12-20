#!/usr/bin/env bash
#SBATCH --job-name=m6s-smoke
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
#
# Quick 5-minute GPU smoke test on a single RTX 6000D node before starting long SAPG training.
# Override partition / gres at submission time if needed, e.g.:
#   sbatch -p <gpu_partition> --gres=gpu:1 scripts/slurm/sbatch_smoke_6000d.sh
set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/isaac3.sh" ]]; then
    REPO_ROOT="$SLURM_SUBMIT_DIR"
else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/scripts/slurm/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/scripts/slurm/env.sh"
else
    # shellcheck disable=SC1091
    source "$REPO_ROOT/scripts/slurm/env.example.sh"
fi

# Put Omniverse shader/kernel cache and TMPDIR on node-local fast storage to avoid NFS contention.
NODE_SCRATCH="${SLURM_TMPDIR:-/tmp/$USER-m6s-$SLURM_JOB_ID}"
mkdir -p "$NODE_SCRATCH/ov_cache" "$NODE_SCRATCH/tmp"
trap 'rm -rf "$NODE_SCRATCH/tmp"' EXIT
export OMNI_KIT_CACHE_PATH="${OMNI_KIT_CACHE_PATH:-$NODE_SCRATCH/ov_cache}"
export TMPDIR="$NODE_SCRATCH/tmp"
export OMNI_KIT_ACCEPT_EULA=YES

echo "=== Node & GPU Info ==="
hostname
nvidia-smi

echo "=== PyTorch CUDA / Blackwell sm_120 Execution Check ==="
./scripts/isaac3.sh - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is not available on this GPU node!"
dev = torch.cuda.get_device_properties(0)
print(f"GPU 0: {dev.name} | capability={dev.major}.{dev.minor} | VRAM={dev.total_memory / (1024**3):.2f} GiB")
x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
y = (x @ x.T).sum().item()
print("FP16 matmul probe:", y)
PY

echo "=== M6S Isaac Sim / PhysX Training Smoke Test ==="
smoke_out="$M6S_RUNS_ROOT/smoke-${SLURM_JOB_ID:-manual}"
mkdir -p "$smoke_out"
M6S_USD="$M6S_USD" M6S_TEST_DIR="$smoke_out" \
    ./scripts/isaac3.sh isaacsimenvs/tests/test_m6s_training_run.py -v

echo "[PASS] 6000D GPU smoke test passed! Ready for full SAPG training (sbatch_train_m6s_6000d.sh)."
