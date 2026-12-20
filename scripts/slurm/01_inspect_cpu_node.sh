#!/usr/bin/env bash
# Step 1 (Run on Slurm CPU node): Non-destructive cluster, OS, glibc, storage, and network audit.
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

echo "============================================================"
echo " SimToolReal Slurm CPU Node Preflight Audit"
echo "============================================================"
echo "Timestamp           : $(date -Is)"
echo "Hostname            : $(hostname)"
echo "User                : $(whoami) (uid=$(id -u))"
echo "Repo Root           : $REPO_ROOT"
echo "Git Revision        : $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
echo "Cluster Storage Root: $SIMTOOLREAL_CLUSTER_ROOT"
echo

echo "--- [1/5] OS, Architecture & glibc Check ---"
arch_name="$(uname -m)"
echo "Kernel / Arch       : $(uname -sr) / $arch_name"
if [[ -f /etc/os-release ]]; then
    . /etc/os-release
    echo "Distro              : ${PRETTY_NAME:-unknown}"
fi
if [[ "$arch_name" != "x86_64" ]]; then
    echo "[ERROR] Expected x86_64 for RTX 6000D cluster, got $arch_name." >&2
    exit 1
fi

glibc_ver="$(ldd --version | head -n 1 | grep -oE '[0-9]+\.[0-9]+$' || echo '0.0')"
echo "glibc Version       : $glibc_ver (isaacsim 6.2.0.0 requires >= 2.35, e.g. Ubuntu 22.04+ / Rocky 9+)"
if ! awk -v v="$glibc_ver" 'BEGIN { exit !(v + 0 >= 2.35) }'; then
    echo "[ERROR] Host glibc ($glibc_ver) is older than 2.35!" >&2
    echo "        isaacsim-6.2.0.0 wheels are manylinux_2_35. Run inside an Ubuntu 22.04/24.04 Apptainer/Singularity container." >&2
    exit 1
fi
echo "[OK] Architecture and glibc meet Isaac Sim 6.2 requirements."
echo

echo "--- [2/5] Shared Filesystem & Free Space Check ---"
mkdir -p "$SIMTOOLREAL_CLUSTER_ROOT"
df -hT "$SIMTOOLREAL_CLUSTER_ROOT" "$REPO_ROOT"
avail_gb="$(df -BG --output=avail "$SIMTOOLREAL_CLUSTER_ROOT" | tail -n 1 | tr -dc '0-9')"
if (( avail_gb < 40 )); then
    echo "[WARN] Only ${avail_gb} GB free on $SIMTOOLREAL_CLUSTER_ROOT. Recommend >= 50 GB for Isaac Sim 6.2 + PyTorch cu130 + uv cache." >&2
else
    echo "[OK] ${avail_gb} GB available on $SIMTOOLREAL_CLUSTER_ROOT."
fi
echo

echo "--- [3/5] Slurm Partitions & GPU Resources ---"
if command -v sinfo >/dev/null 2>&1; then
    sinfo -o "%20P %6a %12l %6D %24G %10m %8c" || true
else
    echo "[WARN] 'sinfo' not found on PATH (check if Slurm client module needs loading)."
fi
echo

echo "--- [4/5] Base CLI Tools ---"
for tool in git curl tar rsync flock tmux uv; do
    if command -v "$tool" >/dev/null 2>&1; then
        printf "  %-8s : %s\n" "$tool" "$(command -v "$tool")"
    else
        printf "  %-8s : MISSING\n" "$tool"
    fi
done
echo

echo "--- [5/5] Outbound Network Reachability (Package Indexes & GitHub) ---"
net_ok=true
for url in \
    "https://pypi.org/simple/" \
    "https://pypi.nvidia.com/isaacsim/" \
    "https://download.pytorch.org/whl/cu130/" \
    "https://github.com/isaac-sim/IsaacLab"; do
    if curl -fsSLI --connect-timeout 8 --max-time 15 "$url" >/dev/null 2>&1; then
        printf "  [OK]   %s\n" "$url"
    else
        printf "  [FAIL] %s\n" "$url"
        net_ok=false
    fi
done

if [[ "$net_ok" == false ]]; then
    echo
    echo "[WARN] One or more package indexes are unreachable from this CPU node."
    echo "       Configure HTTPS_PROXY / HTTP_PROXY in scripts/slurm/env.sh, or sync ~/.venvs/isaac3 / uv-cache from your local machine."
else
    echo
    echo "[READY] CPU node passed all preflight checks. Next: bash scripts/slurm/02_setup_isaac3_cpu.sh"
fi
