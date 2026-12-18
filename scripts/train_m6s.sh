#!/usr/bin/env bash
# Start a fresh M6S/Wuji attempt, optionally resuming one verified checkpoint. See issue 17 for the GPU lock and host guard.
set -euo pipefail
usage() {
    echo "Usage: $0 M6S_USD NEW_RUN_DIR [--check-config] [--resume CHECKPOINT] [--recovery-copies]" >&2
    exit 2
}
(( $# >= 2 )) || usage
asset=$(realpath -e -- "$1")
run=$(realpath -m -- "$2")
shift 2
flags=()
check_only=false
while (( $# )); do
    case "$1" in
        --check-config) flags+=(--check_config); check_only=true ;;
        --recovery-copies) flags+=(+agent.params.config.recovery_interval=25) ;;
        --resume)
            (( $# >= 2 )) || usage
            parent=$(realpath -e -- "$2")
            flags+=(--checkpoint "$parent" --checkpoint_load_mode resume)
            shift ;;
        *) usage ;;
    esac
    shift
done
if [[ -n ${M6S_WANDB_GROUP:-} ]]; then
    flags+=(--wandb_group "$M6S_WANDB_GROUP")
fi
if [[ -n ${M6S_TOOL_CACHE:-} ]]; then
    flags+=("env.assets.m6s_tool_cache='$(realpath -e -- "$M6S_TOOL_CACHE")'"
            "env.assets.m6s_tool_cache_sha256='${M6S_TOOL_CACHE_SHA256:?provide the verified source and archive digest}'")
fi
# Hydra reserves the resolved directory before writing any logs or snapshots.
if [[ -e $run ]]; then
    echo "Training directory already exists: $run" >&2
    exit 1
fi
if [[ $check_only == false ]]; then
    if [[ -z ${M6S_CONSOLE_LOG:-} ]]; then
        M6S_CONSOLE_LOG="$run/console.log"
        printf 'Training output %s\n' "$M6S_CONSOLE_LOG"
    fi
    flags+=(--physx_log "$M6S_CONSOLE_LOG")
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Epoch 70 of m6s-20261218-07 ran out of memory in rollout inference with 589 MiB
# allocated and 4 GiB reserved: fragmented segments that empty_cache cannot return
# to PhysX. Expandable segments change allocation only, not results.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
exec scripts/isaac3.sh isaacsimenvs/train.py \
    --task Isaacsimenvs-SimToolReal-M6S-Direct-v0 --agent rl_games_sapg_cfg_entry_point \
    --headless --viz none --wandb_metrics_only --wandb_project simtoolreal "${flags[@]}" \
    "env.assets.m6s_usd='$asset'" "hydra.run.dir='$run'" \
    +agent.params.config.motion_telemetry=true \
    +agent.params.config.release_rollout_storage=true \
    +agent.params.network.activation_checkpointing=true \
    +agent.params.config.central_value_config.network.activation_checkpointing=true \
    +agent.params.network.activation_chunk_rows=16384 \
    +agent.params.config.central_value_config.network.activation_chunk_rows=16384 \
    agent.params.config.name=0_m6s_wuji_sapg agent.params.config.expl_reward_coef_scale=0.005
