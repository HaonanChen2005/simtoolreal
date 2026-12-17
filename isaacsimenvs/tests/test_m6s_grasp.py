"""Run the M6S/Wuji table grasp through the shared Gym task in PhysX."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import warp as wp

from isaacsimenvs.tests.simulation import run_sim_test

# Pinocchio inverse kinematics samples, 30 mm apart from the table grasp.
# Joint order is the named M6S/Wuji policy order. Units are rad.
ARM = np.array([
    [-1.31328557, 1.49308609, 0.06503196, -1.13868655, 1.30229823, -0.03135936, -0.06029426],
    [-1.29881862, 1.53393835, 0.05444269, -1.28351382, 1.29205099, -0.01632207, -0.16329238],
    [-1.28476787, 1.56198224, 0.04302860, -1.40938854, 1.28126244, -0.00215945, -0.26039900],
    [-1.27073125, 1.57920818, 0.03041805, -1.52072708, 1.26970914, 0.01174168, -0.35401428],
    [-1.25639491, 1.58660265, 0.01629068, -1.61999449, 1.25726236, 0.02579925, -0.44560669],
    [-1.24146348, 1.58463226, 0.00034517, -1.70861369, 1.24385079, 0.04032790, -0.53614788],
    [-1.22564091, 1.57348178, -0.01772588, -1.78736996, 1.22946734, 0.05555491, -0.62627775],
    [-1.20859308, 1.55320253, -0.03822735, -1.85663569, 1.21415639, 0.07164255, -0.71639073],
])
TOUCH = np.array([
    1.141363, -1.029103, 0.306078, 0.527102,
    0.729776, -0.068488, 1.064564, 0.376910,
    0.864296, 0.017053, 0.958080, 0.322235,
    0.745089, 0.071946, 0.945444, 0.312837,
    0.691177, 0.078937, 0.350979, 0.630443,
])
SQUEEZE = np.array([
    1.215274, -0.877657, 0.506673, 0.610536,
    0.825046, -0.080905, 1.135546, 0.410439,
    0.967319, 0.016639, 1.038640, 0.355551,
    0.851445, 0.082271, 1.021883, 0.344476,
    0.691177, 0.078937, 0.350979, 0.630443,
])


def plan(start):
    from scipy.interpolate import CubicSpline

    curve = CubicSpline(np.arange(8) * 0.03, ARM)
    grid = np.linspace(0, 0.21, 1001)
    distance = np.r_[0, np.cumsum(np.abs(np.diff(curve(grid), axis=0)).max(axis=1))]
    speed = np.minimum(1, np.minimum(np.arange(1, 361), np.arange(360, 0, -1)) / 24)
    heights = np.interp(np.cumsum(speed) / speed.sum() * distance[-1], distance, grid)
    opened = start[7:]

    def blend(t):
        return t**3 * (10 - 15 * t + 6 * t**2)

    for _ in range(30):
        yield "settle", start
    for h in np.r_[heights[:-1][::-1], np.zeros(30)]:
        yield "approach", np.r_[curve(h), opened]
    for t in np.r_[np.linspace(0, 1, 45), np.ones(15)]:
        yield "close", np.r_[ARM[0], opened + (TOUCH - opened) * blend(t)]
    for t in np.r_[np.linspace(0, 1, 42), np.ones(30)]:
        yield "grip", np.r_[ARM[0], TOUCH + (SQUEEZE - TOUCH) * blend(t)]
    for h in heights:
        yield "lift", np.r_[curve(h), SQUEEZE]
    for _ in range(120):
        yield "hold", np.r_[ARM[-1], SQUEEZE]
    for t in np.r_[np.linspace(0, 1, 60), np.ones(60)]:
        yield "release", np.r_[ARM[-1], SQUEEZE + (opened - SQUEEZE) * blend(t)]


def actions(task, start, limits, replay):
    profile = task.robot_profile
    robot = task.robot
    order = profile.sim_order(robot.joint_names).to_policy
    hand_lo, hand_hi = limits[:, 7:].unbind(dim=-1)
    if replay:
        # Only the normalized commands are replayed. The solver evolves the robot
        # and tool independently of the stored positions and contacts.
        with np.load(replay) as recorded:
            np.testing.assert_array_equal(recorded["joints"], profile.joint_names)
            np.testing.assert_allclose(recorded["start"], start[0].cpu().numpy(), atol=1e-6)
            commands = recorded["action"]
            assert commands.shape[1:] == (27,) and np.max(np.abs(commands)) <= 1
            yield from zip(recorded["phase"], start.new_tensor(commands)[:, None], strict=True)
        return
    # Invert the shared 60 Hz action smoothing for the next desired position.
    for phase, q in plan(start[0].cpu().numpy()):
        desired = start.new_tensor(q).unsqueeze(0)
        previous = robot.actuators.target_command.position.torch[:, order]
        arm = (desired[:, :7] - previous[:, :7]) / 0.0025
        hand = previous[:, 7:] + (desired[:, 7:] - previous[:, 7:]) / 0.1
        yield phase, torch.cat((arm, 2 * (hand - hand_lo) / (hand_hi - hand_lo) - 1), dim=-1).clamp(-1, 1)


def grasp(env, output, start, limits, contact, replay):
    task = env.unwrapped
    profile = task.robot_profile
    robot = task.robot
    order = profile.sim_order(robot.joint_names).to_policy
    frames = []
    phases = []
    start_tool = task.object.data.root_link_pose_w.torch[0].clone()
    for step, (phase, action) in enumerate(actions(task, start, limits, replay)):
        obs, reward, term, trunc, info = env.step(action)
        assert not (term | trunc).any(), (phase, step)
        assert torch.isfinite(action).all()
        normal = wp.to_torch(contact.get_normal_contact_force_matrix(task.physics_dt))[0]
        friction = wp.to_torch(contact.get_friction_contact_force_matrix(task.physics_dt))[0]
        frame = {
            "action": action[0],
            "target": robot.actuators.target_command.position.torch[0, order],
            "joint": robot.data.joint_pos.torch[0, order],
            "velocity": robot.data.joint_vel.torch[0, order],
            "bodies": robot.data.body_link_pose_w.torch[0],
            "tool": task.object.data.root_link_pose_w.torch[0],
            "tool_velocity": task.object.data.root_link_vel_w.torch[0],
            "normal": normal,
            "friction": friction,
            "goal": task.goal_viz.data.root_link_pose_w.torch[0],
            "gym_reward": reward[0],
            "critic_history": obs["critic"][0, 146:153],
            **{key: value[0] for key, value in info["episode_cumulative"].items()},
        }
        frames.append({key: value.clone() for key, value in frame.items()})
        phases.append(phase)
        if step % 40 == 0:
            print(phase, step, "tool", frame["tool"].cpu().numpy().round(4),
                  "tip N", normal[-5:].norm(dim=1).cpu().numpy().round(3),
                  "table N", round(float(normal[0, 2]), 3))
    data = {k: torch.stack([f[k] for f in frames]).cpu().numpy() for k in frames[0]}
    np.savez_compressed(
        output / "replay.npz", phase=phases, joints=profile.joint_names,
        body_names=robot.body_names, contacts=contact.filter_paths[0], start=start[0].cpu().numpy(),
        start_tool=start_tool.cpu().numpy(),
        gravity=task.cfg.sim.gravity, physics_dt=task.physics_dt, step_dt=task.step_dt,
        table=task.table.data.root_link_pose_w.torch[0].cpu().numpy(),
        robot_materials=wp.to_torch(robot.root_view.get_material_properties())[0].numpy(),
        tool_materials=wp.to_torch(task.object.root_view.get_material_properties())[0].numpy(),
        table_materials=wp.to_torch(task.table.root_view.get_material_properties())[0].numpy(),
        mass=wp.to_torch(task.object.root_view.get_masses()).flatten()[0].item(),
        **data,
    )


def verify(data, mass, resting):
    phase = np.asarray(data["phase"])
    z = data["tool"][:, 2]
    n = data["normal"]
    f = data["friction"]
    # Independent Pinocchio solution for a 210 mm approach above the grip centre.
    wrist = data["bodies"][29, list(data["body_names"]).index("Link7_L"), :3]
    np.testing.assert_allclose(wrist, [0.069237, 0.240430, 0.929019], atol=2e-5)
    np.testing.assert_allclose(data["joint"][29], data["start"], atol=2e-5, rtol=0)
    print("M6S task reset OK", wrist)
    settle = phase == "settle"
    assert settle.sum() == 30 and z[0] > resting + 0.003
    assert data["tool_velocity"][0, 2] < -0.1
    assert abs(z[settle][-1] - resting) < 0.001
    print("Table support (N)", n[29, 0, 2])
    assert abs(n[29, 0, 2] - mass * 9.81) < 0.015
    resting = z[settle][-1]
    approach = phase == "approach"
    hold = phase == "hold"
    grasped = phase == "grip"
    # Normal readings come from the object, directed away from the contacting body.
    names = [p.rsplit("/", 1)[-1] for p in data["contacts"]]
    thumb = n[:, names.index("l_thumb_distal")]
    others = sum(n[:, names.index(f"l_{s}_finger_distal")] for s in ("index", "middle", "ring"))
    assert np.max(np.abs(n[approach, 1:])) == 0
    assert np.max(np.abs(z[approach] - resting)) < 0.001
    assert np.max(np.linalg.norm(thumb[grasped], axis=-1)) > 0.5
    assert hold.sum() == 120
    assert np.min(z[hold]) > resting + 0.15
    assert np.max(np.abs(n[hold, 0])) == 0
    assert np.all(np.sum(thumb[hold] * others[hold], axis=1) < -0.25)
    np.testing.assert_allclose((n + f)[hold].sum(axis=1).mean(axis=0), [0, 0, mass * 9.81], atol=0.02)
    assert np.ptp(z[hold]) < 0.002
    print("Lift (m)", np.min(z[hold]) - resting, "hold spread (m)", np.ptp(z[hold]))
    # Opening the fingers must return the free object to the table.
    assert abs(z[-1] - resting) < 0.003, z[-1]
    assert abs(n[-1, 0, 2] - mass * 9.81) < 0.02
    assert np.max(np.abs(n[-1, 1:])) == 0


def reports(env, env_ids):
    from isaaclab.sim import activate_contact_sensors

    for i in range(env.num_envs):
        activate_contact_sensors(f"/World/envs/env_{i}/Object")


def check(cfg, args):
    import gymnasium as gym
    from isaaclab.managers import EventTermCfg

    from isaacsimenvs.tasks.simtoolreal.utils.generate_objects import (
        generate_handle_head_urdfs,
        generate_handle_urdf,
    )

    args.output.mkdir(parents=True, exist_ok=False)
    tool = args.output / f"{args.tool}.urdf"
    if args.tool == "screwdriver":
        # Exact entry in the shuffled 1,200-tool training pool. Preserve the
        # original inertia, offset and density of the head as well as the grip.
        with TemporaryDirectory() as tmp:
            paths, scales = generate_handle_head_urdfs(cfg.assets.handle_head_types, 100, tmp)
            shutil.copyfile(paths[540], tool)
            size = tuple(x * 0.04 for x in scales[540])
        assert hashlib.sha256(tool.read_bytes()).hexdigest() == (
            "43c2daaf7003dda176f1a387a9238d23143430d261cf838fd6d388cb12cb22eb"
        )
    else:
        size = (0.075, 0.034, 0.048)
        generate_handle_urdf(tool, size, handle_density=400.0)
    cfg.assets.robot_profile = "m6s-wuji"
    cfg.assets.m6s_usd = str(args.asset)
    cfg.assets.object_urdf = str(tool)
    cfg.assets.object_scale = tuple(x / cfg.reward.object_base_size for x in size)
    cfg.reset.fixed_start_pose = (0.09, 0.08, 0.560, 0.0828082075, 0.0, 0.0, -0.9965655025)
    cfg.reset.fixed_goal_pose = (-0.15, 0.0, 0.93, 1.0, 0.0, 0.0, 0.0)
    cfg.reset.reset_dof_pos_random_interval_arm = 0.0
    cfg.reset.reset_dof_pos_random_interval_fingers = 0.0
    cfg.reset.reset_dof_vel_random_interval = 0.0
    cfg.reset.table_reset_z_range = 0.0
    cfg.domain_randomization.use_action_delay = False
    cfg.domain_randomization.force_scale = 0.0
    cfg.domain_randomization.torque_scale = 0.0
    cfg.events = {"contact": EventTermCfg(func=reports, mode="prestartup")}
    cfg.episode_length_s = 30.0
    with gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg) as env:
        task = env.unwrapped
        robot = task.robot
        profile = task.robot_profile
        order = profile.sim_order(robot.joint_names).to_policy
        contact = task.sim.physics_sim_view.create_rigid_contact_view(
            [task.object.root_view.prim_paths[0]],
            filter_patterns=[[task.table.root_view.prim_paths[0], *robot.root_view.link_paths[0]]],
        )
        assert contact.filter_count == 1 + robot.num_bodies
        env.reset()
        start = robot.data.joint_pos.torch[:, order]
        limits = robot.data.joint_pos_limits.torch[:, order]
        mass = wp.to_torch(task.object.root_view.get_masses()).flatten()[0].item()
        resting = 0.53 + size[2] / 2
        if args.tool == "screwdriver":
            assert task.object.root_view.max_shapes == 2
            assert abs(mass - 0.0539416631) < 1e-6
            assert abs(resting - 0.549885) < 0.001
        else:
            assert task.object.root_view.max_shapes == 1
            assert abs(mass - 0.04896) < 1e-6
            assert abs(resting - 0.554) < 0.001
        grasp(env, args.output, start, limits, contact, args.replay)
        with np.load(args.output / "replay.npz") as replay:
            verify(replay, mass, resting)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(num_envs=1, num_assets_per_type=1)
    parser.add_argument("--replay", type=Path, help="Run the normalized actions from a saved replay.npz")
    parser.add_argument("--tool", choices=("eraser", "screwdriver"), default="eraser")
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run_sim_test(parser, check)


if __name__ == "__main__":
    main()
