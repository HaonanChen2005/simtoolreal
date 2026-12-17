"""Compare the M6S Gym task with a deployment sample reconstructed from joints."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaacsimenvs.tests.simulation import run_sim_test


def check(cfg, args):
    import gymnasium as gym
    import numpy as np
    import torch

    from dextoolbench.objects import NAME_TO_OBJECT
    from simtoolreal_shared.policy_inputs import WujiPolicyInputs
    from simtoolreal_shared.task_progress import keypoint_distance

    cfg.assets.robot_profile = "m6s-wuji"
    cfg.assets.m6s_usd = str(args.m6s_usd)
    hammer = NAME_TO_OBJECT["claw_hammer"]
    cfg.assets.object_urdf = str(hammer.decomposed_urdf_path)
    cfg.assets.object_scale = hammer.scale
    # Config quaternions use wxyz. Live poses, deployment and policy use xyzw.
    s = 0.5**0.5
    cfg.reset.fixed_start_pose = (0.01, -0.02, 0.72, -s, 0.0, 0.0, -s)
    cfg.reset.fixed_goal_pose = (0.11, 0.02, 0.88, 0.0, 1.0, 0.0, 0.0)
    dr = cfg.domain_randomization
    dr.use_obs_delay = dr.use_object_state_delay_noise = dr.use_action_delay = False
    dr.joint_velocity_obs_noise_std = dr.force_scale = dr.torque_scale = 0.0
    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    try:
        task = env.unwrapped
        robot = task.robot
        assert (cfg.action_space, cfg.observation_space, cfg.state_space) == (27, 134, 156)
        n = args.num_envs
        obs, _ = env.reset()

        def poses(asset):
            pose = asset.data.root_link_pose_w.torch.clone()
            pose[:, :3] -= task.scene.env_origins
            return pose.cpu().numpy()

        base = poses(robot)
        np.testing.assert_allclose(base, np.repeat(base[:1], n, axis=0), atol=1e-6)
        inputs = WujiPolicyInputs(args.m6s_usd, args.urdf, base_pose=base[0])
        # A checkpoint or ROS policy node can inspect the actual field
        # order before consuming a single observation.
        assert list(task.observation_layout.actor.items()) == list(inputs.layout.actor.items())
        assert list(task.observation_layout.critic.items()) == list(inputs.layout.critic.items())
        print("[test] Actor", task.observation_layout.actor)
        print("[test] Critic", task.observation_layout.critic)
        order = [robot.joint_names.index(name) for name in inputs.profile.joint_names]
        max_actor_error = max_tracker_error = max_palm_speed_error = 0.0
        flange = robot.body_names.index("Link7_L")
        best = np.full((n, 6), np.inf)
        ordinary = np.full(n, np.inf)
        for step in range(args.steps + 1):
            if step:
                action = torch.linspace(-0.7, 0.7, 27, device=task.device).repeat(n, 1)
                action[1::2].neg_()
                obs, reward, terminated, truncated, _ = env.step(action)
                assert not (terminated | truncated).any()
            assert obs["policy"].shape == (n, 134) and obs["critic"].shape == (n, 156)
            assert all(torch.isfinite(x).all() for x in obs.values())
            q = robot.data.joint_pos.torch[:, order].cpu().numpy()
            qd = robot.data.joint_vel.torch[:, order].cpu().numpy()
            previous = robot.actuators.target_command.position.torch[:, order].cpu().numpy()
            obj, goal = poses(task.object), poses(task.goal_viz)
            expected = np.stack([
                inputs.actor(q=q[i], qd=qd[i], previous=previous[i], object_pose=obj[i],
                             goal_pose=goal[i], box_size_m=(0.10, 0.0225, 0.015))
                for i in range(n)
            ])
            actual = obs["policy"].cpu().numpy()
            max_actor_error = max(max_actor_error, float(np.abs(actual - expected).max()))
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0, err_msg=f"actor step {step}")
            critic = obs["critic"].cpu().numpy()
            np.testing.assert_allclose(critic[:, :88], expected[:, :88], atol=1e-5, rtol=0)
            np.testing.assert_allclose(critic[:, 94:98], expected[:, 88:92], atol=1e-5, rtol=0)
            np.testing.assert_allclose(critic[:, 104:146], expected[:, 92:], atol=1e-5, rtol=0)
            np.testing.assert_allclose(critic[:, 98:104], task.object.data.root_com_vel_w.torch.cpu().numpy().clip(-10, 10))
            # Independently transport velocity from the flange origin to
            # the measured palm centre, both expressed in task axes.
            link = robot.data.body_link_vel_w.torch[:, flange].cpu().numpy()
            origin = robot.data.body_link_pose_w.torch[:, flange, :3] - task.scene.env_origins
            v = link[:, :3] + np.cross(link[:, 3:], expected[:, 81:84] - origin.cpu().numpy())
            speed = np.column_stack((v, link[:, 3:])).clip(-10, 10)
            max_palm_speed_error = max(max_palm_speed_error, float(np.abs(critic[:, 88:94] - speed).max()))
            np.testing.assert_allclose(critic[:, 88:94], speed, atol=1e-5, rtol=0)
            np.testing.assert_array_equal(critic[:, [152, 154]], 0)  # no lift or goal
            np.testing.assert_allclose(critic[:, 153], np.log1p(step / 10), atol=1e-6)
            np.testing.assert_allclose(critic[:, 155], (reward.cpu().numpy()*0.01).clip(-10, 10) if step else 0)
            tracker = critic[:, 146:152]
            if not step:
                np.testing.assert_array_equal(tracker, -1)
                continue
            for i in range(n):
                tips = inputs.hand_pose(q[i]).tips
                distances = np.linalg.norm(tips - obj[i, :3], axis=1)
                current = np.r_[keypoint_distance(obj[i], goal[i]), distances]
                best[i] = np.minimum(best[i], current)
                ordinary[i] = min(ordinary[i], keypoint_distance(obj[i], goal[i], size_m=(0.10, 0.0225, 0.015)))
            max_tracker_error = max(max_tracker_error, float(np.abs(tracker - best).max()))
            np.testing.assert_allclose(tracker, best, atol=1e-5, rtol=0, err_msg=f"critic distances step {step}")
        size_difference = float(np.abs(tracker[:, 0] - ordinary).max())
        assert size_difference > 1e-3, "Test must distinguish fixed-size from tool-specific distances"
        print(f"[test] max palm speed error = {max_palm_speed_error:.8g}")
        print(f"[test] max critic distance error = {max_tracker_error:.8g} m, "
              f"tool-specific discrepancy = {size_difference:.8g} m")
        print(f"[test] {n} envs, steps 0..{args.steps}, max 134-column actor error = {max_actor_error:.8g}")
        # Isolate bbox uncertainty. Both actor point sets must move with
        # the perturbed box, while the critic sees the physical dimensions.
        dr.object_scale_noise_multiplier_range = (1.2, 1.2)
        obs, _ = env.reset()
        q = robot.data.joint_pos.torch[:, order].cpu().numpy()
        qd = robot.data.joint_vel.torch[:, order].cpu().numpy()
        obj, goal = poses(task.object), poses(task.goal_viz)
        for i in range(n):
            sample = dict(q=q[i], qd=qd[i], previous=q[i], object_pose=obj[i], goal_pose=goal[i])
            clean = inputs.actor(**sample, box_size_m=(0.10, 0.0225, 0.015))
            noisy = inputs.actor(**sample, box_size_m=(0.12, 0.027, 0.018))
            np.testing.assert_allclose(obs["policy"][i].cpu().numpy(), noisy, atol=1e-5, rtol=0)
            np.testing.assert_allclose(obs["critic"][i, 119:146].cpu().numpy(), clean[107:], atol=1e-5, rtol=0)
        print("[test] +20% box changes only the actor keypoints and scale")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m6s_usd", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=6)
    parser.add_argument("--num_assets_per_type", type=int, default=1)
    parser.add_argument("--steps", type=int, default=8)
    run_sim_test(parser, check)
