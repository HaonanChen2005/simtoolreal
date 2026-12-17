#!/usr/bin/env bash
# Run Humble with the Isaac3 Python ABI, private loopback, IPC and shared memory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if (( $# == 0 )); then
    echo "Usage: scripts/ros2_offline.sh -m deployment.ros2.replay --help" >&2
    exit 2
fi
python_bin="${ISAAC3_PYTHON:-$HOME/.venvs/isaac3/bin/python}"
mapfile -t paths < <("$python_bin" -I -c 'import sysconfig
print(sysconfig.get_path("purelib"))
print(sysconfig.get_config_var("LIBDIR"))')
humble="${paths[0]}/isaacsim/exts/isaacsim.ros2.core/humble"
test -d "$humble/rclpy" && test -d "$humble/lib" || exit 1

# Do not inherit discovery servers, middleware profiles, shell overlays or remaps.
parent="$(stat -Lc '%i' /proc/self/ns/{net,ipc,mnt} | paste -sd, -),$(stat -c '%d' /dev/shm)"
exec env -i HOME="$HOME" PATH=/usr/sbin:/usr/bin:/bin LANG=C.UTF-8 \
    STR_SIM_ASSET_ROOT="${ISAACSIM_ASSET_ROOT:-/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2}" \
    OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-}" \
    STR_OFFLINE_PARENT="$parent" ROS_LOCALHOST_ONLY=1 ROS_DISTRO=humble \
    ROS_DOMAIN_ID="$((10 + RANDOM % 89))" RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    ROS_HOME=/dev/shm/ros SKIP_DEFAULT_XML=1 CUDA_VISIBLE_DEVICES="" \
    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    ISAAC3_PYTHON="$python_bin" LD_LIBRARY_PATH="$humble/lib:${paths[1]}" \
    PYTHONPATH="$humble/rclpy" M6S_USD="${M6S_USD:-}" M6S_URDF="${M6S_URDF:-}" \
    unshare --user --map-root-user --net --ipc --mount --propagation private \
    bash -euc '
        mount -t tmpfs -o mode=1777,nosuid,nodev tmpfs /dev/shm
        ip link set lo up
        if [[ "$1" == --sim2sim ]]; then
            shift
            # Offline Kit must use local assets, including the ground textures.
            [[ "$STR_SIM_ASSET_ROOT" == /* ]] || exit 1
            export ISAACSIM_ASSET_ROOT="$STR_SIM_ASSET_ROOT"
            if [[ " $* " != *" --check-inputs "* ]]; then
                # This process is root only inside the private user namespace.
                export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ALLOW_ROOT=1
            fi
            exec scripts/isaac3.sh -m deployment.ros2.sim2sim "$@"
        fi
        exec scripts/isaac3.sh "$@"
    ' offline "$@"
