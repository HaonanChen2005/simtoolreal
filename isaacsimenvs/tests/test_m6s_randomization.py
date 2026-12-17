"""Measure training perturbations through Gym observations, commands and PhysX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

from isaacsimenvs.tasks.simtoolreal import SimToolRealEnvCfg

TASK = "Isaacsimenvs-SimToolReal-M6S-Direct-v0"


def check_worlds(env):
    """Replicated tools must share their robot, table, goal and matching grasp box."""
    import tempfile
    import xml.etree.ElementTree as ET

    from isaacsimenvs.tasks.simtoolreal.utils.generate_objects import (
        generate_handle_head_urdfs,
    )

    task = env.unwrapped
    obs, _ = env.reset()
    for asset in (task.robot, task.object, task.table, task.goal_viz):
        paths = asset.root_view.prim_paths
        assert [p.split("/")[3] for p in paths] == [f"env_{i}" for i in range(task.num_envs)], paths
    base = task.robot.data.root_pos_w.torch - task.scene.env_origins
    torch.testing.assert_close(base, base.new_tensor(task.cfg.assets.m6s_base_pos).expand_as(base))
    mass = task.object.data.body_mass.torch[:, 0]
    with tempfile.TemporaryDirectory() as tmp:
        tools, scales = generate_handle_head_urdfs(task.cfg.assets.handle_head_types, 1, tmp)
        expected = [float(ET.parse(path).findall(".//mass")[0].attrib["value"]) for path in tools]
    assert len(tools) == 12
    torch.testing.assert_close(mass, mass.new_tensor(expected).repeat(4), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(obs["critic"][:, 143:146], base.new_tensor(scales).repeat(4, 1))
    print("[test] 12 procedural tools × 4, matching actor roots, origins, masses and critic scales")
    return mass[:12].tolist()


def pose_tool(task, x, z=0.78):
    """Place the free tool away from the hand, without changing the lift flag."""
    n = task.num_envs
    pose = torch.zeros((n, 7), device=task.device)
    pose[:, 0], pose[:, 1], pose[:, 2], pose[:, 6] = x, -0.32, z, 1.0
    pose[:, :3] += task.scene.env_origins
    task.object.write_root_pose_to_sim_index(root_pose=pose)
    task.object.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(pose[:, :6]))


def tool_center(sample, *, actor):
    first = 107 if actor else 119
    return sample[:, 81:84] + sample[:, first:first + 12].view(-1, 4, 3).mean(1)


def stats(values):
    values = values.double()
    return {"min": values.min().item(), "max": values.max().item(),
            "mean": values.mean().item(), "std": values.std().item()}


def check_sensor_resets(env, archive):
    """At reset the delay lines contain only the current pose. Isolate sensor error."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    task = env.unwrapped
    robot = task.robot
    origin = task.scene.env_origins
    order = task.robot_profile.sim_order(robot.joint_names).to_policy
    samples = []
    for _ in range(64):
        obs, _ = env.reset()
        actor, critic = obs["policy"], obs["critic"]
        obj = task.object.data.root_link_pose_w.torch.clone()
        obj[:, :3] -= origin
        table_z = task.table.data.root_pos_w.torch[:, 2] - origin[:, 2]
        goal = task.goal_viz.data.root_pos_w.torch - origin
        goal[:, 2] -= table_z + 0.15
        pos = robot.data.joint_pos.torch[:, order]
        vel = robot.data.joint_vel.torch[:, order]
        torch.testing.assert_close(critic[:, 27:54], vel)
        torch.testing.assert_close(critic[:, 54:81], pos)
        torch.testing.assert_close(tool_center(critic, actor=False), obj[:, :3], atol=2e-6, rtol=0)
        torch.testing.assert_close((critic[:, 94:98] * obj[:, 3:]).sum(1).abs(), torch.ones_like(table_z))
        samples.append((actor, critic, obj, table_z, goal, pos))
    actor, critic, obj, table_z, goal, pos = (torch.cat(cols) for cols in zip(*samples, strict=True))
    delta = pos - robot.data.default_joint_pos.torch[0, order]
    np.savez_compressed(archive, joints=task.robot_profile.joint_names, q=pos.cpu().numpy(),
                        tool=obj.cpu().numpy(), table_z=table_z.cpu().numpy())
    assert delta.min(0).values.max() < -0.098 and delta.max(0).values.min() > 0.098
    assert delta.abs().max() < 0.10001 and obj[:, :2].abs().max() < 0.10001
    assert obj[:, :2].min(0).values.max() < -0.098 and obj[:, :2].max(0).values.min() > 0.098
    assert 0.36999 <= table_z.min() < 0.3701 and 0.3899 < table_z.max() <= 0.39001
    torch.testing.assert_close(obj[:, 2], table_z + 0.25)
    low = goal.new_tensor([-0.35, -0.1, 0.15])
    high = goal.new_tensor([0.35, 0.2, 0.52])
    assert ((goal >= low - 1e-5) & (goal <= high + 1e-5)).all()
    assert (goal.min(0).values - low).max() < 0.005 and (high - goal.max(0).values).max() < 0.005
    displacement = tool_center(actor, actor=True) - obj[:, :3]
    velocity = actor[:, 27:54] - critic[:, 27:54]
    error = Rotation.from_quat(actor[:, 88:92].cpu().numpy()) * Rotation.from_quat(obj[:, 3:].cpu().numpy()).inv()
    angle = torch.from_numpy(np.rad2deg(error.magnitude()))
    ratio = actor[:, 131:134] / critic[:, 143:146]
    result = {
        "samples": len(obj), "joint_delta_rad": stats(delta), "joint_speed_rad_s": stats(critic[:, 27:54]),
        "tool_x_m": stats(obj[:, 0]), "tool_y_m": stats(obj[:, 1]), "tool_z_m": stats(obj[:, 2]),
        "tabletop_z_m": stats(table_z + 0.15), "goal_min_m": goal.amin(0).tolist(),
        "goal_max_m": goal.amax(0).tolist(), "velocity_error_rad_s": stats(velocity),
        "position_error_m": [stats(col) for col in displacement.T], "angle_abs_deg": stats(angle),
        "angle_rms_deg": angle.square().mean().sqrt().item(), "box_ratio": [stats(col) for col in ratio.T],
    }
    print("[test] sensor resets", result)
    assert displacement.mean(0).abs().max() < 0.001
    assert (displacement.std(0) - 0.01).abs().max() < 0.001
    assert abs(velocity.mean()) < 0.002 and 0.098 < velocity.std() < 0.102
    assert 4.7 < result["angle_rms_deg"] < 5.3 and angle.max() > 10
    assert np.abs(error.as_rotvec(degrees=True).mean(0)).max() < 0.3
    assert ratio.min() >= 0.89999 and ratio.max() <= 1.10001
    assert ratio.amin(0).max() < 0.901 and ratio.amax(0).min() > 1.099
    assert (torch.corrcoef(ratio.T) - torch.eye(3, device=task.device)).abs().max() < 0.1

    # Every environment keeps its own box until a full episode reset.
    box = actor[-task.num_envs:, 131:134].clone()
    commands = torch.zeros((task.num_envs, 27), device=task.device)
    for _ in range(5):
        obs, _, done, timeout, _ = env.step(commands)
        assert not (done | timeout).any()
        torch.testing.assert_close(obs["policy"][:, 131:134], box)
    task.episode_length_buf[::2] = task.max_episode_length - 1
    obs, _, done, timeout, _ = env.step(commands)
    assert not done.any() and timeout[::2].all() and not timeout[1::2].any()
    changed = (obs["policy"][:, 131:134] != box).any(1)
    assert torch.equal(changed, timeout)
    return result


def check_goal_walk(env):
    """Drive one known hit well away from contact, then inspect the new goals."""
    task = env.unwrapped
    cfg = task.cfg
    original_steps = cfg.termination.success_steps
    cfg.termination.success_steps = 1
    cfg.reset.fixed_goal_pose = (-0.24, -0.075, 0.96, 1.0, 0.0, 0.0, 0.0)
    env.reset()
    cfg.reset.fixed_goal_pose = None
    old = task.goal_viz.data.root_link_pose_w.torch.clone()
    task.object.write_root_pose_to_sim_index(root_pose=old)
    task.object.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(old[:, :6]))
    obs, _, done, timeout, _ = env.step(torch.zeros((task.num_envs, 27), device=task.device))
    assert not (done | timeout).any()
    assert (obs["critic"][:, 154] > 0).all()
    new = task.goal_viz.data.root_link_pose_w.torch
    dx = (new[:, :3] - old[:, :3]).norm(dim=1)
    angle = (new[:, 3:] * old[:, 3:]).sum(1).abs().clamp(max=1).acos().rad2deg() * 2
    assert 0.085 < dx.max() <= 0.10001 and 75 < angle.max() <= 90.001
    cfg.termination.success_steps = original_steps
    print("[test] next goals", stats(dx), stats(angle))
    return {"distance_m": stats(dx), "angle_deg": stats(angle)}


def check_delays(env, enabled):
    """Encode the step in a joint increment and a free tool's x coordinate."""
    task = env.unwrapped
    dr = task.cfg.domain_randomization
    dr.use_obs_delay = dr.use_action_delay = dr.use_object_state_delay_noise = enabled
    dr.object_state_xyz_noise_std = dr.object_state_rotation_noise_degrees = 0.0
    dr.joint_velocity_obs_noise_std = 0.0
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    task.cfg.reset.reset_dof_pos_random_interval_arm = task.cfg.reset.reset_dof_pos_random_interval_fingers = 0.0
    task.cfg.reset.reset_dof_vel_random_interval = 0.0
    task.cfg.reset.fixed_start_pose = (-0.2, -0.32, 0.78, 1.0, 0.0, 0.0, 0.0)
    task.cfg.reset.fixed_goal_pose = (0.3, 0.12, 0.95, 1.0, 0.0, 0.0, 0.0)
    env.reset()
    commands = task.robot.actuators.target_command
    first = task.robot.joint_names.index("Joint1_L")
    target = commands.position.torch[:, first].clone()
    actions = torch.zeros((task.num_envs, 27), device=task.device)
    history, samples = [target], []
    for step in range(1, 73):
        x = -0.2 + 0.004 * step
        pose_tool(task, x)
        actions[:, 0] = 0.2 + 0.01 * step
        obs, _, done, timeout, _ = env.step(actions)
        assert not (done | timeout).any(), (step, done, timeout, task.object.data.root_pos_w.torch - task.scene.env_origins)
        actor, critic = obs["policy"], obs["critic"]
        target = commands.position.torch[:, first].clone()
        if not enabled:
            torch.testing.assert_close(actor[:, :88], critic[:, :88])
            torch.testing.assert_close(actor[:, 88:92], critic[:, 94:98])
            torch.testing.assert_close(actor[:, 92:], critic[:, 104:146])
        # At 60 Hz the arm gain and EMA give 0.0025 rad per unit action.
        applied = (target - history[-1]) / 0.0025
        action_age = step - ((applied - 0.2) / 0.01).round()
        history.append(target)
        torch.testing.assert_close(critic[:, 54], target)
        torch.testing.assert_close(tool_center(critic, actor=False)[:, 0], torch.full_like(target, x))
        # Every arm target is unique because the increments are positive.
        diff, frame_age = (torch.stack(history[-4:][::-1]) - actor[:, 54]).abs().min(0)
        assert diff.max() < 1e-6
        dx = x - tool_center(actor, actor=True)[:, 0]
        total_age = (dx / 0.004).round()
        assert (dx - total_age * 0.004).abs().max() < 1e-5
        tool_age = total_age - frame_age
        assert (action_age >= 0).all() and (action_age < step).all()
        assert (tool_age >= 0).all() and (total_age <= step).all()
        if step > 13:
            samples.append(torch.stack([action_age, frame_age, tool_age, total_age], dim=1))
    values = torch.cat(samples).long().cpu()
    counts = {k: col.bincount().tolist() for k, col in zip(
        ["action", "actor", "tool", "combined_tool"], values.T, strict=True
    )}
    print("[test] delay histograms", enabled, counts)
    assert values.min(0).values.tolist() == [0] * 4
    assert values.max(0).values.tolist() == ([3, 3, 10, 13] if enabled else [0] * 4)
    assert all(min(c) > 0 for c in counts.values())
    # Reset only the even rows. A new first command must not use older
    # positive actions. The reset Actor must have its own current tool.
    task.episode_length_buf[::2] = task.max_episode_length - 1
    pose_tool(task, x=0.09)
    obs, _, done, timeout, _ = env.step(actions)
    assert not done.any() and timeout[::2].all() and not timeout[1::2].any()
    actor_x = tool_center(obs["policy"], actor=True)[:, 0]
    assert (actor_x[::2] + 0.2).abs().max() < 1e-5 and (actor_x[1::2] > 0).all()
    start = commands.position.torch[:, first].clone()
    actions[:, 0] = -1
    env.step(actions)
    delta = commands.position.torch[:, first] - start
    assert (delta[::2] + 0.0025).abs().max() < 1e-6
    if enabled:
        assert (delta[1::2] > 0).any()
    return counts


def check_wrench(env):
    """Read the actual world-frame wrench and the free rigid body's response."""
    import warp as wp

    task = env.unwrapped
    dr = task.cfg.domain_randomization
    mass = wp.to_torch(task.object.root_view.get_masses()).flatten().to(task.device)
    inertia = wp.to_torch(task.object.root_view.get_inertias()).reshape(-1, 3, 3).to(task.device)
    composer = task.object.permanent_wrench_composer
    actions = torch.zeros((task.num_envs, 27), device=task.device)
    dr.use_obs_delay = dr.use_action_delay = dr.use_object_state_delay_noise = False
    task.cfg.reset.fixed_start_pose = (0.0, -0.32, 0.63, 1.0, 0.0, 0.0, 0.0)

    def advance(z=0.80):
        pose_tool(task, x=0.0, z=z)
        obs, _, done, timeout, _ = env.step(actions)
        assert not (done | timeout).any()
        force = wp.to_torch(composer.global_force_at_com_w)[:, 0].clone()
        torque = wp.to_torch(composer.global_torque_w)[:, 0].clone()
        assert not wp.to_torch(composer.global_force_w).any()
        return force, torque, obs["critic"][:, 152]

    # Normal event probability, including independent force and torque draws.
    env.reset()
    force, torque, lifted = advance()
    assert lifted.all() and not force.any() and not torque.any()
    events = torch.stack([torch.stack([v.any(1) for v in advance()[:2]], dim=1) for _ in range(128)])
    rates = events.float().mean((0, 1))
    assert ((rates > 0.003) & (rates < 0.07)).all() and (events[:, :, 0] != events[:, :, 1]).any()
    result = {"event_rates": rates.tolist(), "mass_min_max_kg": [mass.min().item(), mass.max().item()]}
    assert mass.max() > 3 * mass.min()

    # With certain firing, before lift, on the lift step, and after lowering.
    dr.force_prob_range = dr.torque_prob_range = (1.0, 1.0)
    env.reset()
    for height, flag in ((0.69, 0), (0.8, 1)):
        force, torque, lifted = advance(height)
        assert (lifted == flag).all() and not force.any() and not torque.any()
    force, torque, lifted = advance(0.72)
    assert lifted.all() and force.any(1).all() and torque.any(1).all()
    task.episode_length_buf[::2] = task.max_episode_length - 1
    pose_tool(task, x=0.0, z=0.8)
    _obs, _, done, timeout, _ = env.step(actions)
    assert not done.any() and timeout[::2].all() and not timeout[1::2].any()
    # Lab returns a live timeout buffer which changes on the next step.
    continuing = ~timeout
    for buffer in (composer.global_force_at_com_w, composer.global_torque_w):
        assert torch.equal(wp.to_torch(buffer)[:, 0].any(1), continuing)
    force, torque, lifted = advance()
    assert lifted.all() and torch.equal(force.any(1), continuing) and torch.equal(torque.any(1), continuing)

    # In both modes compare the two distinct extreme masses independently.
    for key, by_mass, force_scale, torque_scale in (("paper", False, 5.0, 0.5), ("source", True, 20.0, 2.0)):
        if by_mass:
            dr.wrench_scale_by_mass = True
            dr.force_scale, dr.torque_scale = force_scale, torque_scale
        readings = torch.stack([torch.cat(advance()[:2], dim=1) for _ in range(128)])
        summary = {}
        for name, m in (("light", mass.min()), ("heavy", mass.max())):
            raw = readings[:, mass == m]
            summary[name] = {"force_N": stats(raw[:, :, :3]), "torque_Nm": stats(raw[:, :, 3:])}
            normalized = raw / m if by_mass else raw
            assert (normalized[:, :, :3].std((0, 1)) / force_scale - 1).abs().max() < 0.15
            assert (normalized[:, :, 3:].std((0, 1)) / torque_scale - 1).abs().max() < 0.15
        result[key] = summary
        print("[test] measured wrench", key, summary)

    # The two 120 Hz substeps must integrate the same 60 Hz wrench. Small
    # diagnostic torque keeps all objects below PhysX angular speed limits.
    dr.wrench_scale_by_mass = False
    dr.force_scale, dr.torque_scale = 5.0, 1e-4
    force, torque, _ = advance()
    velocity = task.object.data.root_com_vel_w.torch
    gravity = velocity.new_tensor([0, 0, -9.81])
    measured = mass[:, None] * (velocity[:, :3] * 60 - gravity)
    moment = torch.bmm(inertia, velocity[:, 3:, None]).squeeze(-1) * 60
    result["max_force_error_N"] = (measured - force).abs().max().item()
    result["max_torque_error_Nm"] = (moment - torque).abs().max().item()
    print("[test] rigid-body readback", result["max_force_error_N"], result["max_torque_error_Nm"])
    torch.testing.assert_close(measured, force, atol=2e-4, rtol=0.001)
    torch.testing.assert_close(moment, torque, atol=2e-6, rtol=0.01)

    dr.force_scale = dr.torque_scale = 0.0
    force, torque, _ = advance()
    assert not force.any() and not torque.any()
    expected = torch.zeros_like(velocity)
    expected[:, 2] = -9.81 / 60
    torch.testing.assert_close(task.object.data.root_com_vel_w.torch, expected, atol=1e-5, rtol=0)
    print("[test] disabled wrench, free fall and partial reset verified")
    return result


def check_release(env, filtered):
    """Let the tools fall freely while the robot holds its reset pose."""
    task = env.unwrapped
    cfg = task.cfg
    # Restore the random scene, excluding force and torque perturbations.
    from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg

    cfg.reset = m6s_training_cfg().reset
    if not filtered:
        cfg.reset.tool_pose_attempts = 0
    terminated = dropped = lifted = moving = 0
    for seed in range(16, 20):
        obs, _ = env.reset(seed=seed)
        actions = torch.zeros((task.num_envs, 27), device=task.device)
        actions[:, 7:] = obs["critic"][:, 7:27]
        failed = torch.zeros(task.num_envs, device=task.device, dtype=torch.bool)
        crossed = torch.zeros_like(failed)
        falls = torch.zeros_like(failed)
        for _ in range(90):
            obs, _, done, timeout, info = env.step(actions)
            assert not timeout.any()
            falls |= info["episode_final"]["done_fall"].bool() & ~failed
            failed |= done
            crossed |= obs["critic"][:, 152].bool() & ~failed
        terminated += failed.sum().item()
        dropped += falls.sum().item()
        lifted += crossed.sum().item()
        speed = task.object.data.root_com_vel_w.torch[:, :3].norm(dim=1)
        moving += ((speed > 0.01) & ~failed).sum().item()
    result = {"trials": task.num_envs * 4, "terminated": terminated, "fall": dropped,
              "lifted": lifted, "moving": moving}
    print("[test] free release after 90 steps", filtered, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m6s_usd", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    assert isinstance(cfg, SimToolRealEnvCfg)
    cfg.assets.m6s_usd = str(args.m6s_usd)
    cfg.scene.num_envs = 48
    cfg.assets.num_assets_per_type = 1
    cfg.seed = 16
    report = {
        "seed": cfg.seed, "num_envs": cfg.scene.num_envs, "task": TASK,
        "reset": vars(cfg.reset).copy(), "domain_randomization": vars(cfg.domain_randomization).copy(),
    }
    with launch_simulation(cfg, args), gym.make(TASK, cfg=cfg) as env:
        task = env.unwrapped
        assert not task.cfg.assets.object_urdf
        assert task.robot_profile.name == "m6s-wuji"
        assert abs(task.step_dt - 1 / 60) < 1e-8 and abs(task.physics_dt - 1 / 120) < 1e-8
        report["tool_masses_kg"] = check_worlds(env)
        report["resets"] = check_sensor_resets(env, args.report.with_suffix(".npz"))
        report["goals"] = check_goal_walk(env)
        report["disabled_delays"] = check_delays(env, False)
        report["delays"] = check_delays(env, True)
        report["wrench"] = check_wrench(env)
        report["release"] = check_release(env, filtered=True)
        report["unfiltered_release"] = check_release(env, filtered=False)
        with args.report.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
