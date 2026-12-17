#!/usr/bin/env bash
# Each test launches its own Kit process. Keep the full logs outside the source tree.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
python_bin="${ISAAC3_PYTHON:-$HOME/.venvs/isaac3/bin/python}"
base=outputs/reproduction/runs/kuka-sharpa
mkdir -p "$base"
out=$(mktemp -d "$base/issue03-XXXXXXXX")
printf 'Started %s\nLogs %s\n' "$(date -Is)" "$out"
git rev-parse HEAD
uv pip freeze --python "$python_bin" > "$out/before.txt"
sha256sum "$out/before.txt"
sha256sum pretrained_policy/{config.yaml,model.pth} \
    assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf \
    assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_decomposed.urdf \
    dextoolbench/trajectories/hammer/claw_hammer/swing_down.json > "$out/inputs.sha256"
cat "$out/inputs.sha256"
scripts/isaac3.sh - <<'PY'
import importlib.metadata as metadata
import sys
import torch
import rl_games
print("Python", sys.version.split()[0], "PyTorch", torch.__version__, torch.cuda.get_device_name(0))
for package in ("isaacsim", "isaaclab", "isaaclab-physx", "numpy", "warp-lang", "gymnasium",
                "gym", "gym-notices", "tensorboardX", "yourdfpy", "lxml"):
    print(package, metadata.version(package))
print("rl_games", rl_games.__file__)
PY

run_check() {
    local log="$out/$1.log"
    shift
    printf '\n$ scripts/isaac3.sh'
    printf ' %q' "$@"
    printf '\n'
    if ! scripts/isaac3.sh "$@" > "$log" 2>&1; then
        tail -40 "$log" >&2
        return 1
    fi
    grep -E '^(\[test\]|\[eval\]|\[smoke\] (OK|reset)|Isaac Sim load OK|=> loading checkpoint|Started to play|steps:|num_episodes:)' "$log"
    printf 'PASS\n'
}

run_check register isaacsimenvs/tests/test_gym_register.py
run_check kit isaacsimenvs/tests/test_load_isaacsim.py
run_check smoke isaacsimenvs/tests/test_simtoolreal_env_smoke.py --num_envs 2 --num_assets_per_type 1 --steps 1
run_check variants isaacsimenvs/tests/test_simtoolreal_env_smoke.py --num_envs 14 --num_assets_per_type 1 --steps 30
run_check transfer isaacsimenvs/tests/test_transfer_invariants.py
run_check actions isaacsimenvs/tests/test_action_pipeline.py
run_check reset isaacsimenvs/tests/test_dextoolbench_reset.py
run_check spaces isaacsimenvs/tests/test_obs_action_spec.py
run_check rollout isaacsimenvs/tests/test_pretrained_rollout.py --num_envs 8 --num_assets_per_type 2 --num_steps 600
run_check player isaacsimenvs/train.py --test --headless --viz none \
    --task Isaacsimenvs-SimToolReal-Direct-v0 --agent rl_games_sapg_cfg_entry_point \
    --checkpoint pretrained_policy/model.pth env.scene.num_envs=2 env.assets.num_assets_per_type=1 \
    env.episode_length_s=0.0333333333 agent.params.config.player.deterministic=True \
    agent.params.config.player.games_num=1 hydra.run.dir="$out/hydra"
run_check hammer dextoolbench/eval_isaacsim.py --object_category hammer --object_name claw_hammer \
    --task_name swing_down --num_episodes 1 --output_dir "$out/evals/hammer/claw_hammer/swing_down" --viz none

sha256sum -c "$out/inputs.sha256"
uv pip freeze --python "$python_bin" > "$out/after.txt"
cmp "$out/before.txt" "$out/after.txt"
sha256sum "$out/after.txt"
printf 'Finished %s\n' "$(date -Is)"
