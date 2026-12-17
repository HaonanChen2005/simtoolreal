#!/usr/bin/env bash
# Start a fresh M6S/Wuji experiment. See issue 17 for the GPU lock and host guard.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 || (${3:-} != '' && ${3:-} != --check-config) ]]; then
    echo "Usage: $0 M6S_USD NEW_RUN_DIR [--check-config]" >&2
    exit 2
fi
asset=$(realpath -e -- "$1")
run=$(realpath -m -- "$2")
flags=()
if [[ ${3:-} == --check-config ]]; then
    flags+=(--check_config)
fi
if [[ -n ${M6S_TOOL_CACHE:-} ]]; then
    flags+=("env.assets.m6s_tool_cache='$(realpath -e -- "$M6S_TOOL_CACHE")'"
            "env.assets.m6s_tool_cache_sha256='${M6S_TOOL_CACHE_SHA256:?provide the verified source and archive digest}'")
fi
mkdir -- "$run"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/isaac3.sh isaacsimenvs/train.py \
    --task Isaacsimenvs-SimToolReal-M6S-Direct-v0 --agent rl_games_sapg_cfg_entry_point \
    --headless --viz none --wandb_metrics_only --wandb_project simtoolreal "${flags[@]}" \
    "env.assets.m6s_usd='$asset'" "hydra.run.dir='$run'" \
    +agent.params.config.release_rollout_storage=true \
    +agent.params.network.activation_checkpointing=true \
    +agent.params.config.central_value_config.network.activation_checkpointing=true \
    agent.params.config.name=0_m6s_wuji_sapg agent.params.config.expl_reward_coef_scale=0.005
