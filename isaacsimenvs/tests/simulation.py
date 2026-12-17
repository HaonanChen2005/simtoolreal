"""Run a KUKA/Sharpa check in one Isaac Lab 3 process."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from isaaclab.app import add_launcher_args, launch_simulation

from isaacsimenvs.tasks.simtoolreal import SimToolRealEnvCfg


def run_sim_test(
    parser: argparse.ArgumentParser,
    check: Callable[[SimToolRealEnvCfg, argparse.Namespace], None],
) -> None:
    parser.add_argument("--seed", type=int, default=0)
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    if args.num_envs < 1 or args.num_assets_per_type < 1:
        parser.error("num_envs and num_assets_per_type must be positive")
    if getattr(args, "steps", 1) < 1 or getattr(args, "num_steps", 1) < 1:
        parser.error("at least one step is required")
    cfg = SimToolRealEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.assets.num_assets_per_type = args.num_assets_per_type
    cfg.seed = args.seed
    with launch_simulation(cfg, args):
        check(cfg, args)
