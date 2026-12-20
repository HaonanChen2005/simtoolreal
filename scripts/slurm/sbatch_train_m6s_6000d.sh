#!/usr/bin/env bash
#SBATCH --job-name=m6s-sapg
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=%x-%j.out
#SBATCH --signal=B:USR1@300
#
# Full-scale (24,576 envs, 6x4,096 SAPG, TGS 32/1) supervised M6S + Wuji 2.2 training on 1x RTX 6000D.
#
# Fresh run example:
#   sbatch -p <gpu_partition> --gres=gpu:1 --time=7-00:00:00 \
#     scripts/slurm/sbatch_train_m6s_6000d.sh m6s-6000d-01
#
# Resume across Slurm walltime jobs from a verified checkpoint:
#   sbatch -p <gpu_partition> --gres=gpu:1 --time=7-00:00:00 \
#     scripts/slurm/sbatch_train_m6s_6000d.sh m6s-6000d-01 \
#     --resume /path/to/verified/epoch-020000-last/.../model.pth --resume-epoch 20000 --next-attempt 2
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: sbatch ... $0 <RUN_NAME> [extra supervise_m6s.py args, e.g. --resume CKPT --resume-epoch N]" >&2
    exit 2
fi
RUN_NAME="$1"
shift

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

if [[ ! -f "$M6S_USD" || ! -f "$(dirname "$M6S_USD")/model.json" ]]; then
    echo "[ERROR] Missing M6S asset ($M6S_USD or sibling model.json). Sync via 03_sync_assets_from_local.sh first." >&2
    exit 1
fi
if [[ ! -f "${M6S_TOOL_CACHE:-}" ]]; then
    echo "[WARN] M6S_TOOL_CACHE not found at ${M6S_TOOL_CACHE:-<unset>}; unsetting so tools bake from scratch."
    unset M6S_TOOL_CACHE M6S_TOOL_CACHE_SHA256
fi

NODE_SCRATCH="${SLURM_TMPDIR:-/tmp/$USER-m6s-${SLURM_JOB_ID:-$$}}"
mkdir -p "$NODE_SCRATCH/ov_cache" "$NODE_SCRATCH/tmp" "$M6S_RUNS_ROOT"
export OMNI_KIT_CACHE_PATH="${OMNI_KIT_CACHE_PATH:-$NODE_SCRATCH/ov_cache}"
export TMPDIR="$NODE_SCRATCH/tmp"
export OMNI_KIT_ACCEPT_EULA=YES
export HYDRA_FULL_ERROR=1
export M6S_SUPERVISOR_BACKEND=process

RUN_DIR="$M6S_RUNS_ROOT/$RUN_NAME"

# Optional graceful pre-walltime pause: Slurm sends SIGUSR1 300s before time limit (#SBATCH --signal=B:USR1@300).
# Request a clean rolling-save pause and create .STOP so supervise_m6s.py exits cleanly after verification.
on_pre_walltime() {
    echo "[SLURM] Received SIGUSR1 near walltime; requesting clean rolling checkpoint pause for $RUN_DIR ..."
    touch "${RUN_DIR}.STOP"
    for active in "$RUN_DIR" "$RUN_DIR"-r*; do
        if [[ -d "$active" && ! -f "${active}-monitor/exit.json" ]]; then
            printf '%s\n' "$(basename "$active")" > "$active/pause-after-rolling" || true
        fi
    done
}
trap on_pre_walltime USR1

echo "============================================================"
echo " Starting Supervised M6S SAPG Training"
echo " Host       : $(hostname)"
echo " Slurm Job  : ${SLURM_JOB_ID:-none}"
echo " Asset      : $M6S_USD"
echo " Run Dir    : $RUN_DIR"
echo " W&B Mode   : ${WANDB_MODE:-online}"
echo "============================================================"
nvidia-smi

./scripts/isaac3.sh scripts/supervise_m6s.py "$M6S_USD" "$RUN_DIR" "$@" &
sup_pid=$!
wait "$sup_pid"
