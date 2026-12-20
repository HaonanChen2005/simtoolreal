#!/usr/bin/env bash
# Step 4 (Run on Slurm CPU node): Offline verification of Python packages, Blackwell sm_120 support,
# M6S wrist collision asset integrity, Hydra SAPG training config resolution, and CPU unit tests.
# Requires ZERO GPUs (runs with CUDA_VISIBLE_DEVICES='').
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

export CUDA_VISIBLE_DEVICES=""
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd "$REPO_ROOT"

if [[ ! -x "$ISAAC3_PYTHON" ]]; then
    echo "[ERROR] ISAAC3_PYTHON not found or not executable: $ISAAC3_PYTHON" >&2
    echo "        Run bash scripts/slurm/02_setup_isaac3_cpu.sh first." >&2
    exit 1
fi

echo "=== [1/4] Verifying Core Imports & Blackwell (RTX 6000D sm_120) Kernel Support ==="
./scripts/isaac3.sh - <<'PY'
import platform
from importlib import metadata
import torch
import numpy as np
import gym
import gymnasium
import hydra
import omegaconf
import tensorboardX
import wandb
import yourdfpy
from pxr import Usd, UsdPhysics
from isaaclab.sim import SimulationCfg
from isaaclab_physx.physics import PhysxCfg
from rl_games.torch_runner import Runner
from deployment.wuji_sapg import WujiSapgPlayer

print("Python     :", platform.python_version())
for pkg in ("isaacsim", "isaaclab", "isaaclab-physx", "isaaclab-rl", "torch", "torchvision", "warp-lang", "numpy", "wandb"):
    print(f"{pkg:15s}: {metadata.version(pkg)}")

archs = torch.cuda.get_arch_list()
print("CUDA archs :", archs)
if not any(a.startswith("sm_120") or a.startswith("compute_120") for a in archs):
    raise SystemExit(
        f"[ERROR] Installed PyTorch ({torch.__version__}) does not list sm_120 (Blackwell / RTX 6000D)! Archs: {archs}"
    )
print("[OK] PyTorch includes Blackwell sm_120 kernel support for RTX 6000D.")
PY

echo
echo "=== [2/4] Verifying M6S Asset & Baked Tool Cache (if synced) ==="
if [[ -f "$M6S_USD" && -f "$(dirname "$M6S_USD")/model.json" ]]; then
    ./scripts/isaac3.sh - "$M6S_USD" <<'PY'
import sys
from pathlib import Path
from isaacsimenvs.tasks.simtoolreal.m6s import _check_wrist

usd = Path(sys.argv[1]).resolve(strict=True)
_check_wrist(usd)
print(f"[OK] Verified Issue 13 wrist colliders (Link5_L=9, Link7_L=16) in {usd}")
PY
    if [[ -f "$M6S_TOOL_CACHE" ]]; then
        actual_sha="$(sha256sum "$M6S_TOOL_CACHE" | awk '{print $1}')"
        if [[ "$actual_sha" != "$M6S_TOOL_CACHE_SHA256" ]]; then
            echo "[ERROR] M6S_TOOL_CACHE SHA-256 mismatch: got $actual_sha, expected $M6S_TOOL_CACHE_SHA256" >&2
            exit 1
        fi
        echo "[OK] Verified baked-tools.tar SHA-256 ($actual_sha)"
    else
        echo "[INFO] M6S_TOOL_CACHE ($M6S_TOOL_CACHE) not present; unsetting for config check (tools will bake at first launch)."
        unset M6S_TOOL_CACHE M6S_TOOL_CACHE_SHA256
    fi

    echo
    echo "=== [3/4] Running Full M6S SAPG Hydra Config Preflight (--check-config, zero GPU) ==="
    tmp_dir="$(mktemp -d)"
    trap 'rm -rf "$tmp_dir"' EXIT
    ./scripts/train_m6s.sh "$M6S_USD" "$tmp_dir/preflight-run" --check-config --recovery-copies
    test -f "$tmp_dir/preflight-run/resolved.yaml"
    test -f "$tmp_dir/preflight-run/run.json"
    echo "[OK] train_m6s.sh --check-config resolved 24,576-env TGS 32/1 SAPG config and wrote run.json."
else
    echo "[WARN] M6S asset not yet synced at $M6S_USD (skipping step 2 & 3 asset preflight)."
    echo "       Sync from your local machine using scripts/slurm/03_sync_assets_from_local.sh, then re-run this script."
fi

echo
echo "=== [4/4] Running Offline CPU Unit Tests ==="
./scripts/isaac3.sh -m unittest -v \
    isaacsimenvs/tests/test_m6s_supervisor.py \
    isaacsimenvs/tests/test_sapg_replay.py
./scripts/isaac3.sh -m pytest -q \
    simtoolreal_shared/tests \
    deployment/tests/test_wuji_sapg.py

echo
echo "[PASS] Slurm CPU node environment verification succeeded!"
