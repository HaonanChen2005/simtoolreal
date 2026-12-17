"""Exercise reward and goal lifetimes through Gym, with controlled free-space poses."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from isaacsimenvs.tests.simulation import run_sim_test


def step_at(env, x, *, rotation=None):
    task = env.unwrapped
    pose = torch.tensor([[v, -0.30, 0.85, 0, 0, 0, 1] for v in x], device=task.device)
    pose[:, :3] += task.scene.env_origins
    if rotation is not None:
        pose[:, 3:] = pose.new_tensor(rotation)
    task.object.write_root_pose_to_sim_index(root_pose=pose)
    return env.step(hold_action(task))


def hold_action(task):
    # Keep the robot at the same nominal posture for the entire probe.
    robot = task.robot
    order = task.robot_profile.sim_order(robot.joint_names).to_policy[7:]
    lo, hi = robot.data.joint_pos_limits.torch[:, order].unbind(-1)
    action = torch.zeros((task.num_envs, 27), device=task.device)
    action[:, 7:] = 2 * (robot.data.default_joint_pos.torch[:, order] - lo) / (hi - lo) - 1
    return action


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


def check_rotation(env):
    # Roll about the long axis moves the extremal keypoint less than pitch.
    # Both tools share the target centre. Euler angles are never subtracted.
    env.reset()
    s = 0.5**0.5
    x = [-0.24, -0.24]
    obs, _, _, _, info = step_at(env, x, rotation=[[s, 0, 0, s], [0, s, 0, s]])
    np.testing.assert_array_equal(info["episode_final"]["successes"].cpu(), [0, 0])
    np.testing.assert_allclose(obs["critic"][:, 146].cpu(), [0.0430773324, 0.1522903025], atol=1e-6)
    s, c = np.sin(np.deg2rad(10)), np.cos(np.deg2rad(10))
    _, _, _, _, info = step_at(env, x, rotation=[[s, 0, 0, c], [0, s, 0, c]])
    np.testing.assert_array_equal(info["episode_final"]["successes"].cpu(), [1, 0])
    np.testing.assert_array_equal(info["episode_cumulative"]["bonus_rew"].cpu(), [1000, 0])
    reward = info["episode_cumulative"]["keypoint_rew"].cpu()
    np.testing.assert_allclose(reward, [6.499718, 22.978304], atol=1e-4)
    print("[test] roll vs pitch 90 to 20 deg progress", reward.tolist(), "hits [1, 0]")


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
    step_at(env, [-0.24, -0.24])
    _, _, _, _, info = step_at(env, [0.09, 0.09])
    repeat = info["episode_cumulative"]["fingertip_delta_rew"].cpu()
    np.testing.assert_allclose(repeat, 0, atol=2e-4)
    print("[test] per-episode fingertip minima survived goal A, repeat bonus", repeat.tolist())


def check_evaluation_boundary(env):
    task = env.unwrapped
    cfg = task.cfg
    # Choose a horizontal coordinate with zero origin. World-space addition
    # must not round three adjacent float32 inputs to the same coordinate.
    axis = int(torch.where((task.scene.env_origins[:, :2] == 0).all(dim=0))[0][0])
    centre = [-0.30, -0.30, 0.85]
    centre[axis] = 0.0
    cfg.reset.fixed_goal_pose = (*centre, 1, 0, 0, 0)
    previous_duration = cfg.episode_length_s
    cfg.episode_length_s = 2 * task.step_dt
    env.reset()
    limit = np.float32(0.015)
    lower = np.nextafter(limit, np.float32(0))
    higher = np.nextafter(limit, np.float32(1))

    def probe(x, y):
        pose = task.goal_viz.data.root_link_pose_w.torch.clone()
        pose[:, axis] = pose.new_tensor([x, y])
        task.object.write_root_pose_to_sim_index(root_pose=pose)
        _, _, term, trunc, info = env.step(hold_action(task))
        assert info["current_success_tolerance"] == 0.01
        return term, trunc, info["episode_final"]["successes"].cpu()

    _, _, hits = probe(higher, higher)
    np.testing.assert_array_equal(hits, [0, 0])
    term, trunc, hits = probe(limit, higher)
    np.testing.assert_array_equal(hits, [1, 0])
    assert not term.any()
    np.testing.assert_array_equal(trunc.cpu(), [False, True])
    term, trunc, hits = probe(lower, limit)
    np.testing.assert_array_equal(hits, [2, 1])
    np.testing.assert_array_equal(term.cpu(), [True, False])
    assert not trunc.any()
    print("[test] lower / equal / higher", [float(v) for v in (lower, limit, higher)],
          "hit / hit / miss, timeout extended only for the hit")
    cfg.reset.fixed_goal_pose = None
    cfg.episode_length_s = previous_duration


def check_training(env, training):
    # A fixed evaluation rule must never overwrite the training tolerance.
    cfg = env.unwrapped.cfg
    cfg.termination = training
    env.reset()
    _, _, _, _, info = step_at(env, [-0.14, -0.14])
    assert info["current_success_tolerance"] == 0.075, info["current_success_tolerance"]
    np.testing.assert_array_equal(info["episode_cumulative"]["bonus_rew"].cpu(), [100, 100])
    print("[test] after fixed evaluation, training tolerance", info["current_success_tolerance"])

    for consecutive in (False, True):
        if consecutive:
            training.force_consecutive_near_goal_steps = True
        env.reset()
        # Nine hits, one miss, then ten hits. The other environment misses throughout.
        bonuses = []
        for t in range(1, 21):
            x = -0.04 if t == 10 else -0.14
            _, _, term, trunc, info = step_at(env, [x, -0.04])
            assert not (term | trunc).any()
            hits = t >= (20 if consecutive else 11)
            np.testing.assert_array_equal(info["episode_final"]["successes"].cpu(), [int(hits), 0])
            bonuses.append(float(info["episode_cumulative"]["bonus_rew"][0]))
        expected = [0] * 19 + [1000] if consecutive else [100] * 9 + [0, 100] + [0] * 9
        assert bonuses == expected, bonuses
        print("[test] consecutive", consecutive, "hit stream", bonuses)


def check_curriculum(env, full):
    task = env.unwrapped
    term = task.cfg.termination
    # Let real episode resets deliver the latest number of successes.
    # Identical consecutive targets permit an unchanged free-space pose.
    task.cfg.reset.fixed_goal_pose = task.cfg.reset.fixed_start_pose = (0, -0.30, 0.85, 1, 0, 0, 0)
    if not full:
        term.max_consecutive_successes = 3
    action = hold_action(task)
    env.reset()
    steps = 0

    def advance(count, expected):
        nonlocal steps
        for _ in range(count):
            _, _, _, truncated, info = env.step(action)
            steps += 1
            assert abs(info["current_success_tolerance"] - expected) < 1e-12, (steps, info)
            assert not truncated.any()
        print("[test] step", steps, "previous hits", info["successes"].tolist(),
              "active tolerance", info["current_success_tolerance"])
        return info

    # The first deadline always uses the unchanged 3000-step configuration.
    advance(2999, 0.075)
    first = advance(1, 0.0675)
    if full:
        np.testing.assert_array_equal(first["successes"].cpu(), [50, 50])
        start, current, interval = 2, 0.0675, 3000
    else:
        np.testing.assert_array_equal(first["successes"].cpu(), [3, 3])

        interval = 60
        term.tolerance_curriculum_interval = interval
        term.max_consecutive_successes = 2
        at_gate = advance(interval, 0.0675)
        np.testing.assert_array_equal(at_gate["successes"].cpu(), [2, 2])

        # Delay the second env by one step. At the first 4/2 split the mean
        # qualifies immediately; a failed check must not restart the timer.
        term.max_consecutive_successes = 4
        step_at(env, [0, 0.2])
        step_at(env, [0, 0])
        steps += 2
        advance(38, 0.0675)
        qualified = advance(1, 0.06075)
        np.testing.assert_array_equal(qualified["successes"].cpu(), [4, 2])

        # Evaluation can run past a deadline without consuming training steps.
        term.eval_success_tolerance = 0.01
        advance(interval + 1, 0.01)
        term.eval_success_tolerance = None
        current = 0.06075
        start = 3
    for i in range(start, 21):
        advance(interval - 1, current)
        current = max(0.01, 0.075 * 0.9**i)
        advance(1, current)
    advance(interval, 0.01)
    print("[test] curriculum reached floor after 20 reductions and stayed there")


def check(cfg, args):
    import gymnasium as gym

    from isaacsimenvs.tasks.simtoolreal.utils.generate_objects import (
        generate_handle_urdf,
    )

    cfg.assets.robot_profile = "m6s-wuji"
    cfg.assets.m6s_usd = str(args.asset)
    cfg.sim.gravity = (0.0, 0.0, 0.0)
    cfg.reset.fixed_start_pose = (0, -0.30, 0.63, 1, 0, 0, 0)
    training = deepcopy(cfg.termination)
    cfg.reset.reset_dof_pos_random_interval_arm = cfg.reset.reset_dof_pos_random_interval_fingers = 0.0
    cfg.reset.reset_dof_vel_random_interval = 0.0
    if not args.course:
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
        if not args.course:
            cfg.reset.fixed_trajectory_file = str(path)
        with gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg) as env:
            if args.course:
                check_curriculum(env, args.course == "full")
            else:
                check_evaluation_boundary(env)
                # A fixed target sequence takes precedence over random sampling.
                cfg.reset.goal_sampling_type = "absolute"
                check_goal_switch(env)
                cfg.reset.goal_sampling_type = "delta"
                check_rotation(env)
                check_finger_history(env)
                check_training(env, training)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(num_envs=2, num_assets_per_type=1)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--course", choices=("short", "full"), help="Keep 3000 steps for first or all intervals")
    run_sim_test(parser, check)
