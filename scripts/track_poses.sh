#!/usr/bin/env bash
# Run the author's GPU tracker without modifying the Isaac environment.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
vision="$(realpath "${SIMTOOLREAL_VISION:-$root/.cache/issue04}")"
tools="$(realpath "${SIMTOOLREAL_TRACKER:-$root/.cache/issue05}")"
export PYTHONPATH="$root:$tools/deps" MPLBACKEND=Agg
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1
# The upstream module exports a scratch OBJ with fixed material names in /tmp.
exec bwrap --dev-bind / / --tmpfs /tmp -- "$vision/sam3d/bin/python" -u \
    -m dextoolbench.track_poses --foundationpose "$tools/FoundationPose" "$@"
