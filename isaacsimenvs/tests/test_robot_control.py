"""Exercise the selected robot through the shared Gym task in PhysX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaacsimenvs.tests.simulation import run_sim_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--num_assets_per_type", type=int, default=1)
    parser.add_argument("--robot_profile", choices=("m6s-wuji", "kuka-sharpa"), required=True)
    parser.add_argument("--m6s_usd", default="")
    parser.add_argument("--report", type=Path)
    run_sim_test(parser, check)


def check_rotations(cfg, robot, profile, initial_bodies, joint_delta):
    """Read physical rotations about the local model axes independently of the encoders."""
    import xml.etree.ElementTree as ET

    import numpy as np
    from scipy.spatial.transform import Rotation

    if profile.name == "m6s-wuji":
        model = json.loads(Path(cfg.assets.m6s_usd).with_name("model.json").read_text())
        axes = model["joints"]
        parents = {name: frame["body"] for name, frame in model["frames"].items()}
    else:
        joints = ET.parse(cfg.assets.robot_urdf).findall("joint")
        parents = {j.find("child").get("link"): j.find("parent").get("link") for j in joints}
        axes = {
            j.get("name"): dict(
                axis=np.fromstring(j.find("axis").get("xyz"), sep=" "),
                parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            ) for j in joints if j.get("type") == "revolute"
        }
    before = Rotation.from_quat(initial_bodies[:, 3:])
    after = Rotation.from_quat(robot.data.body_link_pose_w.torch[0, :, 3:].cpu().numpy())
    error = 0.0
    for name, dq in zip(profile.joint_names, joint_delta, strict=True):
        axis = axes[name]
        parent = axis["parent"]
        while parent not in robot.body_names:
            parent = parents[parent]  # a merged fixed link
        i = robot.body_names.index(parent)
        j = robot.body_names.index(axis["child"])
        initial = before[i].inv() * before[j]
        final = after[i].inv() * after[j]
        rotvec = (initial.inv() * final).as_rotvec()
        error = max(error, float(np.linalg.norm(rotvec - dq * np.asarray(axis["axis"]))))
    print(f"[test] max relative rotation error: {error} rad")
    assert error < 2e-5
    return error


def check(cfg, args):
    import gymnasium as gym
    import torch

    cfg.from_dict({"assets": {"robot_profile": args.robot_profile, "m6s_usd": args.m6s_usd}})
    cfg.reset.fixed_start_pose = (0.0, 0.0, 0.63, 1.0, 0.0, 0.0, 0.0)
    cfg.reset.fixed_goal_pose = (0.15, 0.1, 0.95, 1.0, 0.0, 0.0, 0.0)
    cfg.reset.reset_dof_pos_random_interval_arm = 0.0
    cfg.reset.reset_dof_pos_random_interval_fingers = 0.0
    cfg.reset.reset_dof_vel_random_interval = 0.0
    cfg.domain_randomization.use_obs_delay = False
    cfg.domain_randomization.use_action_delay = False
    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    try:
        task = env.unwrapped
        robot = task.robot
        profile = task.robot_profile
        count = 27 if args.robot_profile == "m6s-wuji" else 29
        assert task.action_space.shape == (args.num_envs, count)
        assert abs(task.physics_dt - 1 / 120) < 1e-9
        assert abs(task.step_dt - 1 / 60) < 1e-9
        order = [robot.joint_names.index(j) for j in profile.joint_names]
        assert len(order) == robot.num_joints == count
        obs, _ = env.reset()
        start = robot.data.joint_pos.torch[:, order]
        torch.testing.assert_close(start, robot.data.default_joint_pos.torch[:, order])
        if args.robot_profile == "m6s-wuji":
            assert (start[:, 3] < -1.8).all()  # elbow flexion at the M6S table approach
        torch.testing.assert_close(obs["policy"][:, 2 * count:3 * count], start)
        print(f"[test] {profile.name} reset OK. Joint names: {robot.joint_names}")
        # Selecting the wrong policy must not silently omit the extra hand axes.
        try:
            env.step(torch.zeros(args.num_envs, 29 if count == 27 else 27, device=task.device))
        except ValueError as exc:
            assert "shape" in str(exc)
        else:
            raise AssertionError("Wrong-platform action reached the robot")
        limits = robot.data.joint_pos_limits.torch[:, order, :]
        expected = limits.new_tensor([profile.lower, profile.upper]).T
        torch.testing.assert_close(limits, expected.expand_as(limits), atol=1e-6, rtol=0)
        speed = robot.data.joint_vel_limits.torch[:, order]
        torch.testing.assert_close(speed, speed.new_tensor(profile.velocity).expand_as(speed), atol=1e-5, rtol=0)
        assert args.num_envs >= 2
        arm = torch.linspace(0.45, 0.95, 7, device=task.device).expand(args.num_envs, -1).clone()
        arm[1::2].neg_()
        lo, hi = expected[7:, 0], expected[7:, 1]
        hand = torch.linspace(0.01, 0.022, count - 7, device=task.device).expand_as(start[:, 7:]).clone()
        hand[1::2] *= torch.where(lo < -0.03, -1.0, 0.7)
        actions = torch.cat((arm, 2 * (hand - lo) / (hi - lo) - 1), dim=1)
        errors = []
        initial_bodies = robot.data.body_link_pose_w.torch[0].cpu().numpy().copy()
        for step in range(1, 91):
            if step == 13:
                actions[:, :7] = 0.0
            obs, rewards, terminated, truncated, _ = env.step(actions)
            assert not (terminated | truncated).any(), (step, terminated, truncated)
            assert all(torch.isfinite(t).all() for t in (*obs.values(), rewards))
            # At 60 Hz and default gains the arm adds 0.0025 rad per unit input.
            # With a constant absolute hand goal, the residual decays by 0.9 per step.
            wanted = torch.cat((
                start[:, :7] + 0.0025 * min(step, 12) * arm,
                hand + (start[:, 7:] - hand) * 0.9 ** step,
            ), dim=1)
            actual = robot.actuators.target_command.position.torch[:, order]
            torch.testing.assert_close(obs["policy"][:, 2 * count:3 * count], actual)
            errors.append((actual - wanted).abs().max())
        command_error = torch.stack(errors).max().item()
        measured = robot.data.joint_pos.torch[:, order]
        drive_error = (measured - actual).abs().max().item()
        signed = (measured - start) * (actual - start)
        print(f"[test] command_error={command_error} drive_error={drive_error} min_signed={signed.min()}")
        print(f"[test] final positions: {measured.tolist()}")
        assert command_error < 2e-5 and drive_error < 0.005 and (signed > 0).all()
        rotation_error = check_rotations(cfg, robot, profile, initial_bodies, (measured[0] - start[0]).tolist())
        from isaacsimenvs.tasks.simtoolreal.pose_viewer import capture_pose_viewer_frame

        frame = capture_pose_viewer_frame(task, 0)
        assert tuple(frame["robot_joint_names"]) == profile.joint_names, frame["robot_joint_names"]
        torch.testing.assert_close(torch.from_numpy(frame["robot_joint_pos"]), measured[0].cpu())
        base = cfg.assets.m6s_base_pos if profile.name == "m6s-wuji" else (0.0, 0.8, 0.0)
        torch.testing.assert_close(torch.from_numpy(frame["robot_base_pose"][:3]), torch.tensor(base))
        # Force just one member of the batch to time out through the public episode counter.
        task.episode_length_buf[1] = task.max_episode_length - 1
        obs, _, term, trunc, _ = env.step(actions)
        assert not term.any() and trunc.sum() == 1 and trunc[1]
        reset_targets = robot.actuators.target_command.position.torch[:, order]
        torch.testing.assert_close(reset_targets[1], start[1])
        torch.testing.assert_close(reset_targets[0, :7], actual[0, :7], atol=2e-6, rtol=0)
        # The unreset hand continues its absolute-position smoothing from step 90.
        torch.testing.assert_close(reset_targets[0, 7:], 0.9 * actual[0, 7:] + 0.1 * hand[0], atol=2e-6, rtol=0)
        torch.testing.assert_close(obs["policy"][:, 2 * count:3 * count], reset_targets)
        actions[1, :7] = 1.0
        obs, _, _, _, _ = env.step(actions)
        torch.testing.assert_close(obs["policy"][1, 2 * count:2 * count + 7], start[1, :7] + 0.0025)
        print("[test] independent reset and next targets OK")
        # Refill the randomized delay buffer at an episode boundary. A command
        # left over from env 1 must never affect its first step after reset.
        cfg.domain_randomization.use_action_delay = True
        env.reset()
        actions[:, :7] = -1.0
        for _ in range(3):
            env.step(actions)
        task.episode_length_buf[1] = task.max_episode_length - 1
        env.step(actions)
        actions[1, :7] = 1.0
        obs, _, _, _, _ = env.step(actions)
        delayed = obs["policy"][:, 2 * count:3 * count]
        torch.testing.assert_close(delayed[0, :7], start[0, :7] - 0.0125, atol=2e-6, rtol=0)
        torch.testing.assert_close(delayed[1, :7], start[1, :7] + 0.0025, atol=2e-6, rtol=0)
        torch.testing.assert_close(delayed[1, 7:], start[1, 7:] * 0.9 + hand[1] * 0.1, atol=2e-6, rtol=0)
        print("[test] independent delayed targets OK")
        if args.report:
            record = dict(
                robot=profile.name, joints=profile.joint_names, sim_order=robot.joint_names,
                device=task.device, physics_dt=task.physics_dt, step_dt=task.step_dt,
                steps=90, base_pose=frame["robot_base_pose"].tolist(), delayed_reset=True,
                start=start.tolist(), final_target=actual.tolist(), measured=measured.tolist(),
                max_rotation_error=rotation_error,
                max_command_error=command_error, max_drive_error=drive_error, reset_env=1,
            )
            with args.report.open("x") as output:
                json.dump(record, output, indent=2, allow_nan=False)
                output.write("\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
