#!/usr/bin/env bash
# Match the isolated FoundationPose runtime from scripts/track_poses.sh.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
vision="$(realpath "${SIMTOOLREAL_VISION:-$root/.cache/issue04}")"
tools="$(realpath "${SIMTOOLREAL_TRACKER:-$root/.cache/issue05}")"
export PYTHONPATH="$root:$tools/deps" MPLBACKEND=Agg
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1
exec bwrap --dev-bind / / --tmpfs /tmp --unshare-net -- "$vision/sam3d/bin/python" -u \
    -m deployment.tool_tracking --foundationpose "$tools/FoundationPose" "$@"
