"""Load a built asset in Isaac Sim 6.2 and audit the live PhysX articulation."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _audit(sim, robot, model):
    assert robot.is_fixed_base
    joints = list(robot.joint_names)
    bodies = list(robot.body_names)
    assert len(joints) == 27 and set(joints) == set(model["joints"])
    assert len(bodies) == 28 and set(bodies) == set(model["bodies"])
    print("Runtime order", joints)
    shapes = {}
    for path in robot.root_view.link_paths[0]:
        shapes[path.split("/")[-1]] = sim.physics_sim_view.create_rigid_body_view(path).max_shapes
    print("Collision shapes", shapes)
    from pxr import Usd, UsdPhysics

    root = sim.stage.GetPrimAtPath("/World/Robot")
    for body, count in shapes.items():
        expected = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(root.GetChild(body)))
        assert count == expected and count > 0, (body, count, expected)
    assert sum(shapes.values()) == robot.root_view.max_shapes
    assert sum(shapes[b] == 2 for b in bodies if b.endswith("_distal")) == 5
    data = robot.data
    parameters = {}
    for field, key in (
        ("joint_stiffness", "kp"),
        ("joint_damping", "kd"),
        ("joint_armature", "armature"),
        ("joint_effort_limits", "effort"),
        ("joint_vel_limits", "velocity"),
    ):
        values = getattr(data, field).torch[0].cpu().numpy()
        expected = np.array([model["joints"][name][key] for name in joints])
        np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-8, err_msg=field)
        parameters[key] = values.tolist()
    limits = data.joint_pos_limits.torch[0].cpu().numpy()
    target = [[model["joints"][name][k] for k in ("lower", "upper")] for name in joints]
    np.testing.assert_allclose(limits, target, atol=1e-6)
    mass = data.body_mass.torch[0].cpu().numpy()
    pose = data.body_com_pose_b.torch[0].cpu().numpy()
    inertia = data.body_inertia.torch[0].cpu().numpy().reshape(-1, 3, 3)
    axes = Rotation.from_quat(pose[:, 3:]).as_matrix()
    # PhysX returns the complete tensor in link axes. The COM rotation
    # independently identifies its principal axes.
    principal = axes.transpose(0, 2, 1) @ inertia @ axes
    moments = np.linalg.eigvalsh(inertia)
    assert (moments[:, 0] > 0).all()
    assert (moments[:, 2] <= moments[:, 0] + moments[:, 1]).all()
    np.testing.assert_allclose(principal, moments[:, :, None] * np.eye(3), rtol=1e-5, atol=3e-6)
    for key, values in (("mass", mass), ("com", pose[:, :3]), ("inertia", inertia)):
        target = np.array([model["bodies"][name][key] for name in bodies])
        np.testing.assert_allclose(values, target, rtol=1e-4, atol=2e-8, err_msg=key)
    return {
        "joints": joints,
        "bodies": bodies,
        "collision_counts": shapes,
        "drives": parameters,
        "limits": limits.tolist(),
        "mass": mass.tolist(),
        "com": pose[:, :3].tolist(),
        "inertia": inertia.tolist(),
    }


def _drive_response(sim, robot):
    """Use only the live position drives to move away from the reference pose."""
    import torch

    zero = torch.zeros_like(robot.data.default_joint_pos.torch)
    robot.write_joint_position_to_sim_index(position=zero)
    robot.write_joint_velocity_to_sim_index(velocity=zero)
    robot.reset()
    robot.actuators.target_command.set_position_index(value=zero + 0.02)
    samples = []
    for _ in range(120):
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.get_physics_dt())
        samples.append(robot.data.joint_pos.torch.clone())
    history = torch.cat(samples).cpu().numpy()
    assert np.isfinite(history).all()
    error = float(np.abs(history[-1] - 0.02).max())
    print("Maximum drive error after 120 steps (rad)", error)
    assert error < 0.001
    return {"target": 0.02, "steps": 120, "max_error": error, "final_position": history[-1].tolist()}


def _check_resets(sim, robot):
    import torch

    zeros = robot.data.default_joint_pos.torch.clone()
    assert torch.count_nonzero(zeros) == 0
    offsets = torch.linspace(0.015, 0.035, 27, device=zeros.device).reshape_as(zeros)
    offsets[:, robot.joint_names.index("Joint2_L")] = 0.10
    records = []
    for cycle in range(5):
        for phase, target, steps in (
            ("offset", (-1) ** cycle * offsets, 12),
            ("reference", zeros, 120),
        ):
            robot.write_joint_position_to_sim_index(position=target)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(zeros))
            robot.reset()
            robot.actuators.target_command.set_position_index(value=target)
            readings = []
            for _ in range(steps):
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(sim.get_physics_dt())
                readings.append(
                    torch.cat(
                        (
                            robot.data.joint_pos.torch - target,
                            robot.data.joint_vel.torch,
                            robot.data.body_link_pose_w.torch.flatten(1),
                        ),
                        dim=1,
                    )
                )
            history = torch.cat(readings, dim=0).cpu().numpy()
            assert np.isfinite(history).all()
            error = float(np.max(np.abs(history[:, :27])))
            speed = float(np.max(np.abs(history[:, 27:54])))
            locations = history[:, 54:].reshape(steps, 28, 7)
            index = robot.body_names.index("Link7_L")
            link = locations[-1, index, :3]
            print(f"cycle={cycle} phase={phase} steps={steps} max_error={error} speed={speed} Link7_L={link}")
            if error >= 1e-4:
                print(
                    "Peak deviations",
                    dict(zip(robot.joint_names, np.abs(history[:, :27]).max(axis=0).tolist())),
                )
            records.append(
                {
                    "phase": phase,
                    "steps": steps,
                    "max_error": error,
                    "max_speed": speed,
                    "link7_xyz": link.tolist(),
                    "target": target[0].tolist(),
                }
            )
            np.testing.assert_allclose(locations[:, robot.body_names.index("base_link"), :3], 0, atol=1e-6)
            if phase == "reference":
                np.testing.assert_allclose(link, [0.8015, 0, 1.121], atol=1e-4)
            else:
                expected = (
                    [0.79759856, 0.06535910, 1.12207266]
                    if cycle % 2 == 0
                    else [0.79821795, -0.06542666, 1.12207369]
                )
                np.testing.assert_allclose(link, expected, atol=1e-4)
            assert error < 1e-4 and speed < 1e-3
    return records


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_physx.physics import PhysxCfg

    from isaacsimenvs.tasks.simtoolreal.m6s import m6s_articulation_cfg

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    model = json.loads(args.asset.with_name("model.json").read_text())
    cfg = SimulationCfg(
        dt=1 / 120,
        physics=PhysxCfg(
            solver_type=1,
            min_position_iteration_count=8,
            max_position_iteration_count=8,
            min_velocity_iteration_count=0,
            max_velocity_iteration_count=0,
        ),
    )
    with launch_simulation(cfg, args):
        from isaaclab.assets import Articulation

        sim = SimulationContext(cfg)
        robot = Articulation(m6s_articulation_cfg(args.asset, prim_path="/World/Robot"))
        sim.reset()
        report = _audit(sim, robot, model)
        report["versions"] = {name: version(name) for name in ("isaacsim", "isaaclab", "isaaclab-physx")}
        report["device"] = str(sim.device)
        report["dt"] = sim.get_physics_dt()
        report["sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.asset, args.asset.with_name("model.json"))
        }
        report["response"] = _drive_response(sim, robot)
        report["resets"] = _check_resets(sim, robot)
        with args.report.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print("M6S runtime audit passed", args.report)


if __name__ == "__main__":
    main()
