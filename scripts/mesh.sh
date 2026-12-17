#!/usr/bin/env bash
# Keep each author's Python stack and checkpoint cache separate from Isaac Lab.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
tools="$(realpath "${SIMTOOLREAL_VISION:-$root/.cache/issue04}")"
export PYTHONPATH="$root" MPLBACKEND=Agg OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python="$tools/sam2/bin/python"
if [[ "${1:-}" == reconstruct ]]; then
    python="$tools/sam3d/bin/python"
    export CUDA_HOME="$tools/cuda121" TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=4
    export PATH="$tools/sam3d/bin:$CUDA_HOME/bin:$PATH"
    export TORCH_HOME="$tools/torch" TORCH_EXTENSIONS_DIR="$tools/extensions"
    export HF_HOME="$tools/hfhome" HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False
    export ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=xformers
fi
exec "$python" -u -m dextoolbench.reconstruct_mesh "$@" --tools "$tools"
