"""Load and replay the exported goal sequence in one Isaac Lab environment."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from isaaclab.app import add_launcher_args, launch_simulation

from isaacsimenvs.tasks.simtoolreal import SimToolRealEnvCfg


def check(cfg, args) -> None:
    import gymnasium as gym
    import numpy as np
    import torch

    from dextoolbench.eval_inputs import resolve_inputs
    from dextoolbench.eval_isaacsim import _verify_reset, _write_isaac_trajectory
    from isaacsimenvs.tasks.simtoolreal.pose_viewer import capture_pose_viewer_frame
    from isaacsimenvs.tasks.simtoolreal.utils.reset_utils import _reset_goal_pose

    work = args.trajectory.resolve().parents[1]
    mesh = work / "mesh"
    inputs = resolve_inputs(
        "hammer/claw_hammer/swing_down",
        object_urdf=mesh / "mesh_handle_frame/mesh_handle_frame_decomposed.urdf",
        grasp_box=mesh / "grasp_box.json",
        trajectory_path=args.trajectory,
        z_offset=0,
    )
    cfg.assets.object_urdf = inputs.object_urdf.path
    cfg.assets.object_scale = inputs.policy_scale
    cfg.assets.table_urdf = inputs.table_urdf.path
    cfg.reset.table_reset_z_range = 0.0
    cfg.reset.start_arm_higher = True
    cfg.domain_randomization.use_obs_delay = False
    cfg.domain_randomization.use_object_state_delay_noise = False
    pose = inputs.start_pose
    cfg.reset.fixed_start_pose = (*pose[:3], pose[6], *pose[3:6])

    with TemporaryDirectory() as tmp:
        cfg.reset.fixed_trajectory_file = _write_isaac_trajectory(
            inputs.goals, Path(tmp)
        )
        with gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg) as env:
            obs, _ = env.reset()
            inner = env.unwrapped
            print("[06] Reset", _verify_reset(inner, obs, inputs))
            env_id = torch.tensor([0], device=inner.device)
            for index, goal in enumerate(inputs.goals):
                if index:
                    _reset_goal_pose(inner, env_id, mode="delta")
                frame = capture_pose_viewer_frame(inner, 0)
                np.testing.assert_allclose(frame["goal_pose"], goal, rtol=0, atol=1e-6)
                if index in (0, len(inputs.goals) - 1):
                    print(
                        f"[06] Goal {index + 1}/{len(inputs.goals)}", frame["goal_pose"]
                    )
            np.testing.assert_allclose(
                frame["robot_base_pose"], [0, 0.8, 0, 0, 0, 0, 1], rtol=0, atol=1e-6
            )
            print("[06] Robot base W", frame["robot_base_pose"])
            print("[06] Sim table link W", frame["table_pose"])
            print(f"[06] Verified {len(inputs.goals)} goals in simulator order")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    cfg = SimToolRealEnvCfg()
    cfg.scene.num_envs = 1
    cfg.assets.num_assets_per_type = 1
    cfg.seed = 0
    with launch_simulation(cfg, args):
        check(cfg, args)
