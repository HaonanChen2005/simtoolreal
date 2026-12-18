"""Run the original #13 controls with only the M6S solver settings replaced."""

import argparse
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

from isaacsimenvs.tasks.simtoolreal import SimToolRealEnvCfg, m6s_training_cfg
from isaacsimenvs.tests import test_m6s_axes, test_m6s_grasp, test_robot_control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validated", type=Path, required=True, help="Directory containing the #13 free grasps"
    )
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", choices=("control", "axes", "screwdriver", "eraser"), required=True)
    parser.add_argument("--position", type=int)
    parser.add_argument("--velocity", type=int)
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    args.m6s_usd = str(args.asset)
    args.robot_profile = "m6s-wuji"
    args.num_envs = {"control": 2, "axes": 54}.get(args.probe, 1)
    args.report = args.output / "control.json"
    if args.probe == "control":
        args.output.mkdir(parents=True, exist_ok=False)
        check = test_robot_control.check
    elif args.probe == "axes":
        check = test_m6s_axes.check
    else:
        args.tool = args.probe
        args.replay = args.validated / args.probe / "replay.npz"
        check = test_m6s_grasp.check

    cfg = SimToolRealEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.assets.num_assets_per_type = 1
    cfg.seed = 0
    physics = cfg.sim.physics = m6s_training_cfg().sim.physics
    if args.position is not None:
        physics.min_position_iteration_count = physics.max_position_iteration_count = args.position
    if args.velocity is not None:
        physics.min_velocity_iteration_count = physics.max_velocity_iteration_count = args.velocity
    print("TGS iterations", physics.min_position_iteration_count, physics.min_velocity_iteration_count)
    with launch_simulation(cfg, args):
        check(cfg, args)


if __name__ == "__main__":
    main()
