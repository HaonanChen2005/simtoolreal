"""Exercise both directions of every axis and intentional finger contact in PhysX."""

from __future__ import annotations

import numpy as np


def verify_axis_probes(start, measured):
    # The first 27 scenes each move a single axis in the positive direction.
    # The other 27 send the same displacement with the opposite sign.
    expected = np.concatenate((np.eye(27), -np.eye(27))) * 0.015
    delta = np.asarray(measured) - np.asarray(start)
    np.testing.assert_allclose(delta, expected, atol=0.0005, rtol=0)
    print("Max individual axis error (rad)", np.max(np.abs(delta - expected)))


def sense_hand(env, env_ids):
    from isaaclab.sim import activate_contact_sensors

    activate_contact_sensors("/World/envs/env_0/Robot")


def finger_contact(env, output):
    import torch
    import warp as wp

    task = env.unwrapped
    robot = task.robot
    order = task.robot_profile.sim_order(robot.joint_names).to_policy
    finger = "/World/envs/env_0/Robot/l_"
    contact = task.sim.physics_sim_view.create_rigid_contact_view(
        finger + "index_finger_distal", filter_patterns=[finger + "middle_finger_distal"]
    )
    env.reset()
    start = robot.data.joint_pos.torch[:, order]
    low, high = robot.data.joint_pos_limits.torch[:, order, :][:, 7:].unbind(dim=-1)
    actions = torch.zeros_like(start)
    records = []
    for step in range(160):
        goal = start.clone()
        if 10 <= step < 80:
            goal[0, task.robot_profile.joint_names.index("l_index_finger_mcp_abd")] += 0.18
            goal[0, task.robot_profile.joint_names.index("l_middle_finger_mcp_abd")] -= 0.18
        actions[:, 7:] = 2 * (goal[:, 7:] - low) / (high - low) - 1
        _, _, term, trunc, _ = env.step(actions)
        assert not (term | trunc).any()
        normal = wp.to_torch(contact.get_normal_contact_force_matrix(task.physics_dt))[0, 0]
        records.append(torch.cat((normal, robot.data.joint_pos.torch[0, order], goal[0])))
    data = torch.stack(records).cpu().numpy()
    force = np.linalg.norm(data[:, :3], axis=-1)
    np.savez_compressed(output / "finger-contact.npz", normal=data[:, :3], joint=data[:, 3:30], goal=data[:, 30:])
    print("Peak finger contact (N)", force.max())
    assert force[:10].max() == 0
    assert force[60:80].min() > 0.05
    assert force[-10:].max() == 0
    np.testing.assert_allclose(data[-1, 3:30], data[-1, 30:], atol=0.0005)


def check(cfg, args):
    import gymnasium as gym
    import torch
    from isaaclab.managers import EventTermCfg

    from isaacsimenvs.tasks.simtoolreal.utils.generate_objects import (
        generate_handle_urdf,
    )

    args.output.mkdir(parents=True, exist_ok=False)
    cfg.assets.robot_profile = "m6s-wuji"
    cfg.assets.m6s_usd = str(args.asset)
    cfg.assets.object_urdf = str(generate_handle_urdf(args.output / "box.urdf", (0.08, 0.04, 0.04)))
    cfg.assets.object_scale = (2.0, 1.0, 1.0)
    cfg.reset.fixed_start_pose = (0.0, 0.0, 0.56, 1.0, 0.0, 0.0, 0.0)
    cfg.reset.fixed_goal_pose = (-0.15, 0.0, 0.93, 1.0, 0.0, 0.0, 0.0)
    cfg.reset.table_reset_z_range = 0.0
    cfg.reset.reset_dof_pos_random_interval_arm = 0.0
    cfg.reset.reset_dof_pos_random_interval_fingers = 0.0
    cfg.reset.reset_dof_vel_random_interval = 0.0
    cfg.domain_randomization.use_action_delay = False
    cfg.events = {"finger": EventTermCfg(func=sense_hand, mode="prestartup")}
    with gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg) as env:
        task = env.unwrapped
        robot = task.robot
        order = task.robot_profile.sim_order(robot.joint_names).to_policy
        env.reset()
        start = robot.data.joint_pos.torch[:, order]
        limits = robot.data.joint_pos_limits.torch[:, order]
        low, high = limits[:, 7:].unbind(dim=-1)
        action = torch.zeros_like(start)
        goal = start.clone()
        for i in range(len(start)):
            sign = 1 if i < 27 else -1
            if i % 27 < 7:
                action[i, i % 27] = sign
            else:
                goal[i, i % 27] += sign * 0.015
        action[:, 7:] = 2 * (goal[:, 7:] - low) / (high - low) - 1
        for step in range(90):
            if step == 6:
                action[:, :7] = 0
            _, _, term, trunc, _ = env.step(action)
            assert not (term | trunc).any()
        measured = robot.data.joint_pos.torch[:, order]
        verify_axis_probes(start.cpu().numpy(), measured.cpu().numpy())
        bodies = robot.data.body_link_pose_w.torch.clone()
        bodies[:, :, :3] -= task.scene.env_origins[:, None]
        np.savez_compressed(
            args.output / "axes.npz",
            joints=task.robot_profile.joint_names,
            body_names=robot.body_names,
            limits=limits[0].cpu().numpy(),
            speed=robot.data.joint_vel_limits.torch[0, order].cpu().numpy(),
            effort=robot.data.joint_effort_limits.torch[0, order].cpu().numpy(),
            start=start.cpu().numpy(),
            joint=measured.cpu().numpy(),
            bodies=bodies.cpu().numpy(),
            target=robot.actuators.target_command.position.torch[:, order].cpu().numpy(),
        )
        finger_contact(env, args.output)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from isaacsimenvs.tests.simulation import run_sim_test

    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(num_envs=54, num_assets_per_type=1)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run_sim_test(parser, check)
