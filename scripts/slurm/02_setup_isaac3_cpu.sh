#!/usr/bin/env bash
# Step 2 (Run on Slurm CPU node): Bootstrap Python 3.12, Isaac Sim 6.2, Isaac Lab 3.0,
# PyTorch 2.11.0+cu130 (Blackwell/6000D sm_120 ready), and SimToolReal repo-local caches.
# Requires NO root/sudo and NO GPU on the installation node.
set -euo pipefail

SLURM_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SLURM_SCRIPT_DIR/../.." && pwd)"
if [[ -f "$SLURM_SCRIPT_DIR/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$SLURM_SCRIPT_DIR/env.sh"
else
    # shellcheck disable=SC1091
    source "$SLURM_SCRIPT_DIR/env.example.sh"
fi

WITH_VIDEO=false
WITH_PRETRAINED_POLICY=false
while (( $# )); do
    case "$1" in
        --with-video) WITH_VIDEO=true ;;
        --with-pretrained-policy) WITH_PRETRAINED_POLICY=true ;;
        -h|--help)
            echo "Usage: $0 [--with-video] [--with-pretrained-policy]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
    shift
done

mkdir -p "$SIMTOOLREAL_CLUSTER_ROOT" "$UV_INSTALL_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" \
         "$M6S_ASSET_DIR" "$M6S_RUNS_ROOT"

echo "=== [1/6] Ensuring uv package manager ==="
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv into $UV_INSTALL_DIR ..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$UV_INSTALL_DIR" sh
fi
uv --version

echo "=== [2/6] Installing managed CPython 3.12 via uv ==="
uv python install 3.12

echo "=== [3/6] Preparing Isaac Lab v3.0.0 ($ISAACLAB_COMMIT) ==="
if [[ ! -d "$ISAACLAB_DIR/.git" ]]; then
    git clone "$ISAACLAB_REPO_URL" "$ISAACLAB_DIR"
fi
git -C "$ISAACLAB_DIR" fetch --tags origin
git -C "$ISAACLAB_DIR" checkout "$ISAACLAB_COMMIT"

echo "=== [4/6] Syncing Isaac Lab 3.0 + Isaac Sim 6.2 + PyTorch 2.11.0+cu130 into $ISAAC3_VENV ==="
# IsaacLab v3.0.0's uv.lock + [tool.uv].override-dependencies pins:
#   isaacsim[all,extscache]==6.2.0.0, torch==2.11.0+cu130, torchvision==0.26.0+cu130,
#   warp-lang==1.17.0, usd-exchange==3.0.1, newton[sim]==1.6.1, coacd>=1.0.7, and editable isaaclab* packages.
(
    cd "$ISAACLAB_DIR"
    UV_PROJECT_ENVIRONMENT="$ISAAC3_VENV" uv sync --frozen --extra isaacsim --extra importers
)

echo "=== [5/6] Populating SimToolReal sidecar dependencies (.cache/isaac3-deps) ==="
# Keep core isaac3 site-packages untouched (avoiding OpenCV/NumPy overrides).
# Constrain sidecar additions against the synced isaac3 environment so existing packages are not duplicated.
tmp_constraints="$(mktemp)"
trap 'rm -f "$tmp_constraints"' EXIT
uv --no-config pip list --format freeze --python "$ISAAC3_PYTHON" \
    | grep -vE '^(isaaclab|simtoolreal|rl-games)' > "$tmp_constraints"

mkdir -p "$REPO_ROOT/.cache/isaac3-deps"
# 1) Exact pinned inference shims from docs/isaac3_baseline.md
uv --no-config pip install --python "$ISAAC3_PYTHON" --target "$REPO_ROOT/.cache/isaac3-deps" \
    --no-deps --upgrade -r "$REPO_ROOT/isaacsimenvs/requirements-isaac3-inference.txt"

# 2) Training telemetry, CLI, and offline CPU test runner packages (constrained so core packages never drift)
uv --no-config pip install --python "$ISAAC3_PYTHON" --target "$REPO_ROOT/.cache/isaac3-deps" \
    -c "$tmp_constraints" --upgrade \
    "wandb>=0.26.1" "setproctitle>=1.2.2" "termcolor>=2.4" "tyro>=0.9" "pytest>=8.0"

if [[ "$WITH_VIDEO" == true ]]; then
    echo "Installing optional MP4 video recording packages into .cache/isaac3-video ..."
    mkdir -p "$REPO_ROOT/.cache/isaac3-video"
    uv --no-config pip install --python "$ISAAC3_PYTHON" --target "$REPO_ROOT/.cache/isaac3-video" \
        --no-deps --upgrade moviepy==1.0.3 imageio-ffmpeg==0.8.2 proglog==0.1.12
fi

if [[ "$WITH_PRETRAINED_POLICY" == true ]]; then
    echo "Downloading official KUKA/Sharpa pretrained policy for baseline smoke checks ..."
    (cd "$REPO_ROOT" && ISAAC3_PYTHON="$ISAAC3_PYTHON" ./scripts/isaac3.sh download_pretrained_policy.py)
fi

echo "=== [6/6] Writing cluster activation helper $SIMTOOLREAL_CLUSTER_ROOT/activate_isaac3.sh ==="
cat > "$SIMTOOLREAL_CLUSTER_ROOT/activate_isaac3.sh" <<EOF
# Source this file in interactive shells or Slurm jobs:
#   source "$SIMTOOLREAL_CLUSTER_ROOT/activate_isaac3.sh"
export SIMTOOLREAL_CLUSTER_ROOT="$SIMTOOLREAL_CLUSTER_ROOT"
export ISAACLAB_DIR="$ISAACLAB_DIR"
export ISAAC3_VENV="$ISAAC3_VENV"
export ISAAC3_PYTHON="$ISAAC3_PYTHON"
export M6S_ASSET_DIR="$M6S_ASSET_DIR"
export M6S_USD="$M6S_USD"
export M6S_TOOL_CACHE="$M6S_TOOL_CACHE"
export M6S_TOOL_CACHE_SHA256="$M6S_TOOL_CACHE_SHA256"
export DEXTOOLBENCH_REPRO_ROOT="$DEXTOOLBENCH_REPRO_ROOT"
export M6S_RUNS_ROOT="$M6S_RUNS_ROOT"
export OMNI_KIT_ACCEPT_EULA="YES"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PATH="$UV_INSTALL_DIR:\$PATH"
EOF

echo
echo "[DONE] Isaac3 CPU environment setup complete!"
echo "       Python binary : $ISAAC3_PYTHON"
echo "       Activation    : source $SIMTOOLREAL_CLUSTER_ROOT/activate_isaac3.sh"
echo "       Next          : sync M6S assets (03_sync_assets_from_local.sh) and run 04_verify_cpu_env.sh"
