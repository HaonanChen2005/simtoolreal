"""Replay a recorded M6S campaign through Gym without writing measured states."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def enable_reports(env, env_ids):
    from isaaclab.sim import activate_contact_sensors

    activate_contact_sensors("/World/envs/env_0/Robot")


def replay(cfg, inputs, args, original, rows):
    import gymnasium as gym
    import omni.physx
    import torch
    import warp as wp
    from isaaclab.managers import EventTermCfg

    from dextoolbench.eval_isaacsim import configure_evaluation_scene, read_m6s_solver

    goals = inputs.goals
    traj = args.output / "trajectory.json"
    traj.write_text(
        json.dumps(
            {
                "pos": [[p[:3] for p in goals]],
                "quat_wxyz": [[[p[6], *p[3:6]] for p in goals]],
            }
        )
    )
    configure_evaluation_scene(cfg, inputs, trajectory_file=str(traj))
    cfg.events = {"contact": EventTermCfg(func=enable_reports, mode="prestartup")}
    with gym.make("Isaacsimenvs-SimToolReal-M6S-Direct-v0", cfg=cfg) as env:
        task = env.unwrapped
        robot = task.robot
        names = original["reset"]["robot_joint_names"]
        assert list(task.robot_profile.joint_names) == names
        order = [robot.joint_names.index(n) for n in names]
        urdf = ET.parse(args.urdf)
        fields = ["lower", "upper", "velocity", "effort"]
        source = np.array(
            [[float(urdf.find(f"joint[@name='{name}']/limit").attrib[k]) for k in fields] for name in names]
        )
        limits = robot.data.joint_pos_limits.torch[0, order].cpu().numpy()
        speed = robot.data.joint_vel_limits.torch[0, order].cpu().numpy()
        effort = robot.data.joint_effort_limits.torch[0, order].cpu().numpy()
        np.testing.assert_allclose(np.c_[limits, speed, effort], source, atol=1e-6, rtol=0)
        assert task.physics_dt == 1 / 120 and task.step_dt == 1 / 60
        model = json.loads(Path(inputs.model.path).read_text())
        for attribute, key in [
            ("joint_stiffness", "kp"),
            ("joint_damping", "kd"),
            ("joint_armature", "armature"),
        ]:
            measured = getattr(robot.data, attribute).torch[0, order].cpu().numpy()
            expected = [model["joints"][name][key] for name in names]
            np.testing.assert_allclose(measured, expected, rtol=1e-5, atol=1e-8)
        scene = read_m6s_solver(task)
        print("Scene", scene)
        paths = list(robot.root_view.link_paths[0])
        filters = [task.table.root_view.prim_paths[0], task.object.root_view.prim_paths[0], *paths]
        contact = task.sim.physics_sim_view.create_rigid_contact_view(
            paths, filter_patterns=[filters] * len(paths)
        )
        assert list(contact.sensor_paths) == paths
        assert all(list(row) == filters for row in contact.filter_paths)
        assert contact.sensor_count == len(paths) and contact.filter_count == len(filters)
        env.reset(seed=cfg.seed)
        plan = [[0.0] * 27] + [r["action"] for r in rows]
        actions = torch.tensor(plan, device=task.device)
        old = rows + [original["trials"][0]["terminal_frame"]]
        frames, steps = [], []
        view = robot.root_view

        def record(dt):
            # The second physical substep precedes Gym's automatic reset. Capture
            # raw PhysX samples here so the terminal speed and contacts survive.
            frame = {
                "q": wp.to_torch(view.get_dof_positions())[0, order],
                "v": wp.to_torch(view.get_dof_velocities())[0, order],
                "target": wp.to_torch(view.get_dof_position_targets())[0, order],
            }
            if len(frames) % 2:
                frame.update(
                    bodies=wp.to_torch(view.get_link_transforms())[0],
                    normal=wp.to_torch(contact.get_normal_contact_force_matrix(dt)),
                    friction=wp.to_torch(contact.get_friction_contact_force_matrix(dt)),
                )
            frames.append({name: value.clone() for name, value in frame.items()})

        subscription = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
            record, pre_step=False, order=0
        )
        try:
            for action in actions:
                _, _, term, trunc, info = env.step(action[None])
                final = info["episode_final"]
                steps.append((final["q_rad"][0].clone(), final["scored_poses"][0, :7].clone()))
                done = (term | trunc)[0].item()
                if done:
                    break
        finally:
            subscription.unsubscribe()
        assert len(frames) == 2 * len(steps)
        data = {k: torch.stack([f[k] for f in frames[1::2]]).cpu().numpy() for k in frames[1]}
        data["action"] = actions[: len(steps)].cpu().numpy()
        for k in ("q", "v", "target"):
            data[k + "_first"] = torch.stack([f[k] for f in frames[::2]]).cpu().numpy()
        scored, data["tool"] = (torch.stack(col).cpu().numpy() for col in zip(*steps, strict=True))
        np.testing.assert_array_equal(data["q"], scored)
        np.testing.assert_array_equal(data["target"], data["target_first"])
        matched = min(len(steps), len(rows))
        np.testing.assert_array_equal(data["target"][:matched], [r["actor"][54:81] for r in rows[:matched]])
        assert all(np.isfinite(array).all() for array in data.values())
        np.savez_compressed(
            args.output / "raw.npz",
            **data,
            names=names,
            body_names=robot.body_names,
            source=source,
            limits=limits,
            speed=speed,
            effort=effort,
            sensors=contact.sensor_paths,
            filters=contact.filter_paths[0],
            table=task.table.data.root_link_pose_w.torch[0].cpu().numpy(),
        )

        def outside(array):
            return np.maximum(source[:, 0] - array, array - source[:, 1])

        reference = np.array([r["q_rad"] for r in old])
        q, v = data["q"], data["v"]
        error = outside(q)
        i, j = np.unravel_index(error.argmax(), error.shape)
        result = {
            "scene": scene,
            "first_substep_max_rad": float(outside(data["q_first"]).max()),
            "first_substep_speed_max_excess": float((np.abs(data["v_first"]) - source[:, 2]).max()),
            "task": inputs.task,
            "solver": cfg.sim.physics.solver_type,
            "last": cfg.sim.physics.solve_articulation_contact_last,
            "position": cfg.sim.physics.min_position_iteration_count,
            "velocity": cfg.sim.physics.min_velocity_iteration_count,
            "samples": len(q),
            "done": done,
            "old_max_delta": float(np.max(np.abs(q - reference[: len(q)]))),
            "worst": [int(i), names[j], float(q[i, j])],
            "max_rad": float(error.max()),
            "target_max_rad": float(outside(data["target"]).max()),
            "counts": {
                str(limit): int((error > limit).sum()) for limit in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1)
            },
            "speed_max_excess": float((np.abs(v) - source[:, 2]).max()),
            "speed_count": int((np.abs(v) > source[:, 2] + 1e-6).sum()),
        }
        print("Summary", json.dumps(result))
        (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        assert result["target_max_rad"] <= 1e-6
        assert len(q) == len(reference), "Incomplete comparison, replay terminated early"
        if args.check == "reproduction":
            np.testing.assert_array_equal(q, reference)
        elif args.check == "reduction":
            # Favor smaller peak and total error on the same sequence. This
            # comparison does not assert compliance with any safety interlock.
            recorded = outside(reference)
            assert error.max() < recorded.max()
            assert np.maximum(0, error).sum() < np.maximum(0, recorded).sum()
        else:
            assert result["max_rad"] <= 1e-6 and result["first_substep_max_rad"] <= 1e-6, result
            assert result["speed_max_excess"] <= 1e-6 and result["first_substep_speed_max_excess"] <= 1e-6, (
                result
            )


def main():
    from isaaclab.app import add_launcher_args, launch_simulation

    from dextoolbench.eval_inputs import resolve_inputs
    from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", choices=("limits", "reproduction", "reduction"), default="limits")
    parser.add_argument("--position", type=int)
    parser.add_argument("--velocity", type=int)
    parser.add_argument("--pgs", action="store_true")
    parser.add_argument("--contact-last", action="store_true")
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    original = json.loads((args.recording / "eval.json").read_text())
    manifest = original["inputs"]
    motion = args.recording / "motion.jsonl.gz"
    assert hashlib.sha256(motion.read_bytes()).hexdigest() == original["run"]["motion"]["sha256"]
    with gzip.open(motion, "rt") as file:
        rows = [json.loads(line) for line in file]
    assert [r["step"] for r in rows] == list(range(original["trials"][0]["policy_steps"]))
    inputs = resolve_inputs(
        manifest["task"],
        platform="m6s-wuji",
        m6s_usd=Path(manifest["m6s_usd"]["path"]),
        dataset=Path(manifest["dataset"]["path"]),
        config_path=Path(manifest["config"]["path"]),
        checkpoint_path=Path(manifest["checkpoint"]["path"]),
    )
    for key in (
        "m6s_usd",
        "model",
        "dataset",
        "config",
        "checkpoint",
        "trajectory",
        "object_urdf",
        "table_urdf",
    ):
        assert getattr(inputs, key).sha256 == manifest[key]["sha256"]
    assert (
        hashlib.sha256(args.urdf.read_bytes()).hexdigest()
        == json.loads(Path(inputs.model.path).read_text())["sources"]["urdf"]
    )
    cfg = m6s_training_cfg()
    physics = cfg.sim.physics
    if args.position is not None:
        physics.min_position_iteration_count = physics.max_position_iteration_count = args.position
    if args.velocity is not None:
        physics.min_velocity_iteration_count = physics.max_velocity_iteration_count = args.velocity
    if args.pgs:
        physics.solver_type = 0
    if args.contact_last:
        physics.solve_articulation_contact_last = True
    cfg.assets.m6s_usd = inputs.m6s_usd.path
    cfg.scene.num_envs = 1
    cfg.seed = original["trials"][0]["seed"]
    args.output.mkdir(parents=True, exist_ok=False)
    with launch_simulation(cfg, args):
        replay(cfg, inputs, args, original, rows)


if __name__ == "__main__":
    main()
