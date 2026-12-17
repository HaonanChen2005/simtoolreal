"""Exercise reward and goal lifetimes through Gym, with controlled free-space poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from isaacsimenvs.tests.simulation import run_sim_test


def step_at(env, x):
    task = env.unwrapped
    pose = torch.tensor([[v, -0.30, 0.85, 0, 0, 0, 1] for v in x], device=task.device)
    pose[:, :3] += task.scene.env_origins
    task.object.write_root_pose_to_sim_index(root_pose=pose)
    return env.step(torch.zeros((task.num_envs, 27), device=task.device))


def check_goal_switch(env):
    env.reset()
    step_at(env, [-0.04, -0.04])
    obs, _, term, trunc, info = step_at(env, [-0.23, -0.16])
    assert not (term | trunc).any()
    np.testing.assert_array_equal(info["episode_final"]["successes"].cpu(), [1, 0])
    # Both tools start 20 cm from goal A. The first hits A at 1 cm.
    # Its last 19 cm of progress must be paid before issuing goal B.
    progress = info["episode_cumulative"]["keypoint_rew"].cpu()
    np.testing.assert_allclose(progress, [38, 24], atol=1e-4)
    np.testing.assert_allclose(obs["critic"][:, 146].cpu(), [-1, 0.08], atol=1e-6)
    np.testing.assert_allclose(obs["critic"][:, 153].cpu(), [0, np.log1p(0.2)], atol=1e-6)
    np.testing.assert_array_equal(info["episode_cumulative"]["bonus_rew"].cpu(), [1000, 0])
    print("[test] score before advancing", progress.tolist())

    obs, _, _, _, info = step_at(env, [-0.23, -0.05])
    np.testing.assert_array_equal(info["episode_cumulative"]["keypoint_rew"].cpu(), [0, 0])
    np.testing.assert_allclose(obs["critic"][:, 146].cpu(), [0.37, 0.08], atol=1e-6)
    _, _, _, _, info = step_at(env, [-0.09, -0.16])
    np.testing.assert_allclose(info["episode_cumulative"]["keypoint_rew"].cpu(), [28, 0], atol=1e-4)
    obs, _, term, trunc, info = step_at(env, [0.14, -0.16])
    np.testing.assert_array_equal(term.cpu(), [True, False])
    assert not trunc.any()
    np.testing.assert_array_equal(info["episode_final"]["successes"].cpu(), [2, 0])
    np.testing.assert_array_equal(obs["critic"][0, 146:152].cpu(), -1)
    np.testing.assert_allclose(info["episode_cumulative"]["keypoint_rew"].cpu(), [46, 0], atol=1e-4)
    print("[test] goal B first sample, progress, terminal reward: 0, 28, 46")


def check_finger_history(env):
    # The Lab training task permits a goal hit before lifting. Do not give
    # a second approach reward for returning to the same fingertip distance.
    cfg = env.unwrapped.cfg
    cfg.reset.fixed_start_pose = (0, -0.30, 0.85, 1, 0, 0, 0)
    env.reset()
    obs, _, _, _, _ = step_at(env, [0.09, 0.09])
    tips = obs["critic"][:, 147:152].clone()
    obs, _, _, _, info = step_at(env, [-0.24, -0.24])
    np.testing.assert_array_equal(info["episode_final"]["successes"].cpu(), [1, 1])
    assert torch.all(obs["critic"][:, 147:152] > 0), "A hit must preserve fingertip distances"
    assert torch.all(obs["critic"][:, 147:152] <= tips)
    print("[test] per-episode fingertip minima survived goal A")


def check(cfg, args):
    import gymnasium as gym

    from isaacsimenvs.tasks.simtoolreal.utils.generate_objects import generate_handle_urdf

    cfg.assets.robot_profile = "m6s-wuji"
    cfg.assets.m6s_usd = str(args.asset)
    cfg.sim.gravity = (0.0, 0.0, 0.0)
    cfg.reset.fixed_start_pose = (0, -0.30, 0.63, 1, 0, 0, 0)
    cfg.termination.eval_success_tolerance = 0.01
    cfg.termination.success_steps = 1
    cfg.termination.max_consecutive_successes = 2
    dr = cfg.domain_randomization
    dr.use_action_delay = dr.use_obs_delay = dr.use_object_state_delay_noise = False
    dr.force_scale = dr.torque_scale = dr.joint_velocity_obs_noise_std = 0.0
    with TemporaryDirectory() as tmp:
        tool = Path(tmp) / "tool.urdf"
        generate_handle_urdf(tool, (0.04, 0.04, 0.04), handle_density=400.0)
        cfg.assets.object_urdf = str(tool)
        cfg.assets.object_scale = (1.0, 1.0, 1.0)
        path = Path(tmp) / "goals.json"
        path.write_text(json.dumps({
            "pos": [[[-0.24, -0.30, 0.85], [0.14, -0.30, 0.85]]],
            "quat_wxyz": [[[1, 0, 0, 0], [1, 0, 0, 0]]],
        }))
        cfg.reset.fixed_trajectory_file = str(path)
        with gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg) as env:
            check_goal_switch(env)
            check_finger_history(env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(num_envs=2, num_assets_per_type=1)
    parser.add_argument("--asset", type=Path, required=True)
    run_sim_test(parser, check)
