#!/usr/bin/env bash
# Launch from the repository root with the vendored SAPG implementation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${ISAAC3_PYTHON:-$HOME/.venvs/isaac3/bin/python}"
export PYTHONPATH="$PWD:$PWD/rl_games:$PWD/.cache/isaac3-deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ " $* " == *" --capture_video "* ]]; then
    export PYTHONPATH="$PWD/.cache/isaac3-video:$PYTHONPATH"
fi
if (( $# == 0 )); then
    set -- isaacsimenvs/tests/test_simtoolreal_env_smoke.py \
        --num_envs 2 --num_assets_per_type 1 --steps 1
fi
exec "$python_bin" -u "$@"
