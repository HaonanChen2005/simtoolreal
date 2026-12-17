#!/usr/bin/env bash
# 从项目根目录运行。每条预演保留退出码。脚本最后比较预演前后的包清单。
set -euo pipefail
P=${ISAAC3_PYTHON:-"$HOME/.venvs/isaac3/bin/python"}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
snapshot() {
    uv --no-config pip freeze --python "$P" > "$tmp/$1.freeze"
    uv --no-config pip list --format freeze --python "$P" > "$tmp/$1.versions"
    printf '%s ' "$1"
    wc -l < "$tmp/$1.versions"
    (cd "$tmp" && sha256sum "$1.freeze" "$1.versions")
}
probe() {
    printf '\n$ '
    printf '%q' "$1"
    printf ' %q' "${@:2}"
    printf '\n'
    local rc=0
    "$@" 2>&1 || rc=$?
    echo "exit=$rc"
}
preview() {
    probe uv --no-config pip install --python "$P" --dry-run "$@"
}
date -Is
git rev-parse HEAD HEAD:rl_games
uv --version
"$P" -IB -m pip --version
snapshot before
"$P" -IB - <<'PY'
import tomllib
from importlib import metadata
from pathlib import Path
from packaging.requirements import Requirement

for path in ("pyproject.toml", "rl_games/pyproject.toml"):
    project = tomllib.loads(Path(path).read_text())["project"]
    print(path, project["version"], project["requires-python"])
    for dep in project["dependencies"]:
        req = Requirement(dep)
        try:
            ver = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            ver = "-"
        print(f"{dep:32} {ver}")
PY
probe uv --no-config pip check --python "$P"
preview -e .
preview -e ./rl_games
preview --no-deps -e . -e ./rl_games
# 只复制构建元数据，避免 setuptools 在仓库内生成构建文件。
mkdir "$tmp/rl_games"
cp pyproject.toml setup.py README.md "$tmp/"
cp rl_games/{pyproject.toml,README.md} "$tmp/rl_games/"
(
    cd "$tmp"
    for pkg in . ./rl_games; do
        probe "$P" -IB -m pip --isolated --disable-pip-version-check install \
            --dry-run --no-index --no-build-isolation --no-deps --report report.json -e "$pkg"
        if test -f report.json; then
            grep '"requires_python":' report.json
            rm report.json
        fi
    done
)
# 保持已安装版本不变。对照原版安装说明，另测内置 rl_games 缺少的包。
extras=(omegaconf hydra-core 'gym==0.23.1' scipy numpy yourdfpy requests tqdm tyro
        'imageio[ffmpeg]' wandb termcolor coacd 'typing_extensions>=4.13')
preview -c "$tmp/before.versions" "${extras[@]}"
preview -c "$tmp/before.versions" "${extras[@]}" 'tensorboardX>=2.5' 'setproctitle>=1.2.2'
preview -c "$tmp/before.versions" 'isaaclab[isaacsim,all]==2.3.2.post1'
preview -c "$tmp/before.versions" 'numpy==1.23.0'
export PYTHONPATH="$PWD:$PWD/rl_games"
probe "$P" -B -c 'import isaacsimenvs'
probe "$P" -B -c 'from rl_games.torch_runner import Runner'
probe "$P" -B -c 'from deployment.rl_player import RlPlayer'
probe "$P" -IB -c '
import torch, cv2
from isaaclab.sim import SimulationCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab.utils.math import quat_from_angle_axis
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
print(torch.__version__, torch.cuda.is_available(), cv2.__version__)
print(type(SimulationCfg(physics=PhysxCfg()).physics))
print(quat_from_angle_axis(torch.zeros(1),torch.tensor([[0., 0., 1.]])))'
unset PYTHONPATH
ros_probe='import rclpy
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
print(rclpy.__file__, JointState(), PoseStamped())'
(
    set +u
    source /opt/ros/humble/setup.bash
    probe /usr/bin/python3 -B -c "$ros_probe"
    probe "$P" -B -c "$ros_probe"
)
humble=$("$P" -IB -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/isaacsim/exts/isaacsim.ros2.core/humble
probe env PYTHONPATH="$humble/rclpy" LD_LIBRARY_PATH="$humble/lib" "$P" -B -c "$ros_probe"
probe uv --no-config pip check --python "$P"
snapshot after
cmp "$tmp/before.freeze" "$tmp/after.freeze"
cmp "$tmp/before.versions" "$tmp/after.versions"
echo 'Identical package versions and sources.'
