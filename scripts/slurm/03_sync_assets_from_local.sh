#!/usr/bin/env bash
# Step 3 (Run on your LOCAL workstation, e.g. daisy, NOT inside the cluster):
# Sync non-Git M6S simulation assets (m6s.usdc + model.json), baked procedural tool cache,
# and optional B-phase DexToolBench evaluation dataset to the Slurm CPU node via rsync over SSH.
set -euo pipefail

usage() {
    cat >&2 <<EOF
Usage:
  $0 <SLURM_SSH_HOST> <REMOTE_CLUSTER_ROOT> [--with-b-dataset]

Environment overrides on local machine:
  LOCAL_M6S_ASSET_DIR   Directory containing m6s.usdc and model.json
                        (default auto-detects under ~/Desktop/simtoolreal-integration/outputs/spec-tickets/13)
  LOCAL_TOOL_CACHE      Path to baked-tools.tar
                        (default: ~/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/baked-tools.tar)
  LOCAL_REPRO_B_DIR     Path to outputs/reproduction/B for Issue 20/21 evaluation
                        (default: ~/Desktop/simtoolreal/outputs/reproduction/B)
EOF
    exit 2
}

(( $# >= 2 )) || usage
REMOTE_HOST="$1"
REMOTE_ROOT="${2%/}"
shift 2

SYNC_B_DATASET=false
while (( $# )); do
    case "$1" in
        --with-b-dataset) SYNC_B_DATASET=true ;;
        *) usage ;;
    esac
    shift
done

# Auto-locate verified Issue 13 M6S asset directory (must contain m6s.usdc + model.json).
if [[ -z "${LOCAL_M6S_ASSET_DIR:-}" ]]; then
    for candidate in \
        "$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/13/asset" \
        "$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/11/asset"; do
        if [[ -f "$candidate/m6s.usdc" && -f "$candidate/model.json" ]]; then
            LOCAL_M6S_ASSET_DIR="$candidate"
            break
        fi
    done
    if [[ -z "${LOCAL_M6S_ASSET_DIR:-}" && -d "$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/13" ]]; then
        found="$(find "$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/13" -name m6s.usdc -print -quit || true)"
        if [[ -n "$found" && -f "$(dirname "$found")/model.json" ]]; then
            LOCAL_M6S_ASSET_DIR="$(dirname "$found")"
        fi
    fi
fi

if [[ -z "${LOCAL_M6S_ASSET_DIR:-}" || ! -f "$LOCAL_M6S_ASSET_DIR/m6s.usdc" || ! -f "$LOCAL_M6S_ASSET_DIR/model.json" ]]; then
    echo "[ERROR] Could not locate m6s.usdc + model.json locally. Set LOCAL_M6S_ASSET_DIR=/path/to/asset" >&2
    exit 1
fi

LOCAL_TOOL_CACHE="${LOCAL_TOOL_CACHE:-$HOME/Desktop/simtoolreal-integration/outputs/spec-tickets/17/m6s-20261218-01-monitor/baked-tools.tar}"
LOCAL_REPRO_B_DIR="${LOCAL_REPRO_B_DIR:-$HOME/Desktop/simtoolreal/outputs/reproduction/B}"
EXPECTED_TOOL_SHA="13da3efed657581d9cf929bbfe92c90ba092f81d2f6bbcdb015690ecfef0da79"

echo "=== Preparing remote directories on $REMOTE_HOST:$REMOTE_ROOT ==="
ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_ROOT/assets/m6s' '$REMOTE_ROOT/outputs/reproduction'"

echo "=== [1/3] Syncing M6S USD articulation & model.json ==="
local_usd_sha="$(sha256sum "$LOCAL_M6S_ASSET_DIR/m6s.usdc" | awk '{print $1}')"
local_json_sha="$(sha256sum "$LOCAL_M6S_ASSET_DIR/model.json" | awk '{print $1}')"
rsync -avP "$LOCAL_M6S_ASSET_DIR/m6s.usdc" "$LOCAL_M6S_ASSET_DIR/model.json" \
    "$REMOTE_HOST:$REMOTE_ROOT/assets/m6s/"

ssh "$REMOTE_HOST" "cd '$REMOTE_ROOT/assets/m6s' && printf '%s  m6s.usdc\n%s  model.json\n' '$local_usd_sha' '$local_json_sha' | sha256sum -c -"

echo "=== [2/3] Syncing procedural baked-tools.tar cache ==="
if [[ -f "$LOCAL_TOOL_CACHE" ]]; then
    local_tool_sha="$(sha256sum "$LOCAL_TOOL_CACHE" | awk '{print $1}')"
    if [[ "$local_tool_sha" != "$EXPECTED_TOOL_SHA" ]]; then
        echo "[WARN] Local baked-tools.tar SHA-256 ($local_tool_sha) differs from default ($EXPECTED_TOOL_SHA)." >&2
        echo "       Update M6S_TOOL_CACHE_SHA256=$local_tool_sha in scripts/slurm/env.sh on the cluster." >&2
    fi
    rsync -avP "$LOCAL_TOOL_CACHE" "$REMOTE_HOST:$REMOTE_ROOT/assets/baked-tools.tar"
    ssh "$REMOTE_HOST" "printf '%s  %s/assets/baked-tools.tar\n' '$local_tool_sha' '$REMOTE_ROOT' | sha256sum -c -"
else
    echo "[WARN] $LOCAL_TOOL_CACHE not found locally; skipping (training will generate tool USDs at startup; unset M6S_TOOL_CACHE if omitted)."
fi

if [[ "$SYNC_B_DATASET" == true ]]; then
    echo "=== [3/3] Syncing DexToolBench B-phase dataset (b20-v1) for checkpoint evaluation ==="
    if [[ ! -d "$LOCAL_REPRO_B_DIR" ]]; then
        echo "[ERROR] LOCAL_REPRO_B_DIR not found: $LOCAL_REPRO_B_DIR" >&2
        exit 1
    fi
    rsync -avP "$LOCAL_REPRO_B_DIR/" "$REMOTE_HOST:$REMOTE_ROOT/outputs/reproduction/B/"
else
    echo "=== [3/3] Skipping B-phase evaluation dataset (pass --with-b-dataset when needed for Issue 20/21) ==="
fi

echo
echo "[DONE] Asset transfer and remote SHA-256 verification succeeded."
