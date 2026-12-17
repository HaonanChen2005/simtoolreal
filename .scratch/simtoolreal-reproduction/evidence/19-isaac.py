"""Replay a controlled sequence with Isaac Lab 3, without a policy or hardware."""

import argparse
import json
import math
import tempfile
from pathlib import Path

from isaacsimenvs.tests.simulation import run_sim_test


def yaw(degrees):
    half_angle = math.radians(degrees) / 2
    return [math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)]  # wxyz


def check(cfg, args):
    import gymnasium as gym
    import torch
    from isaaclab.envs import DirectRLEnv

    from simtoolreal_shared.task_progress import SIMULATION

    # Suspend a test body with origin at its COM. Off-centre meshes acquire
    # small pose errors in the PhysX link-to-COM conversion even at rest.
    cfg.assets.object_scale = (1.0, 1.0, 1.0)
    cfg.sim.gravity = (0.0, 0.0, 0.0)
    cfg.domain_randomization.force_scale = cfg.domain_randomization.torque_scale = 0.0
    cfg.reset.fixed_start_pose = (0.0, -0.35, 0.8, 1.0, 0.0, 0.0, 0.0)
    cfg.termination.eval_success_tolerance = SIMULATION.tolerance_m
    cfg.termination.success_steps = 1
    cfg.termination.max_consecutive_successes = 10
    cfg.episode_length_s = 2 * cfg.sim.dt * cfg.decimation

    # With fixed offsets, yaw 7.9 deg gives 14.901 mm, 8 deg gives 15.089 mm.
    threshold = torch.tensor(0.015, dtype=torch.float32)
    below = torch.nextafter(threshold, torch.tensor(0.0)).item()
    above = torch.nextafter(threshold, torch.tensor(1.0)).item()
    print(f"[test] X translations in metres: {below}, {threshold.item()}, {above}")
    dx = [below, threshold.item()] + [0.0] * 6 + [above, 0.0]
    angles = [0.0, 0.0] + [7.9] * 6 + [0.0, 8.0]
    pos = [[x, -0.35, 0.8] for x in dx]
    quat = [yaw(a) for a in angles]
    with tempfile.TemporaryDirectory() as tmp:
        urdf = Path(tmp) / "probe.urdf"
        urdf.write_text("""<robot name="probe"><link name="probe">
          <visual><geometry><box size="0.04 0.04 0.04"/></geometry></visual>
          <collision><geometry><box size="0.04 0.04 0.04"/></geometry></collision>
          <inertial><mass value="0.075"/>
            <inertia ixx="2e-5" iyy="2e-5" izz="2e-5" ixy="0" ixz="0" iyz="0"/>
          </inertial>
        </link></robot>""")
        cfg.assets.object_urdf = str(urdf)
        path = Path(tmp) / "trajectory.json"
        path.write_text(json.dumps({"pos": [pos], "quat_wxyz": [quat]}))
        cfg.reset.fixed_trajectory_file = str(path)
        env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg).unwrapped
        assert isinstance(env, DirectRLEnv)
        try:
            env.reset()
            action = torch.zeros((1, cfg.action_space), device=env.device)
            for i, wanted in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 8, 8], start=1):
                _, _, terminated, truncated, info = env.step(action)
                final = info["episode_final"]
                count = int(final["successes"][0].item())
                print(f"[test] step={i}, hits={count}/10, timeout={bool(truncated[0])}")
                assert count == wanted and not terminated[0]
                assert bool(truncated[0]) == (i == 10)
            assert final["done_timeout"][0] and not final["all_goals_hit"][0]
            print("[test] Auto-reset preserves the 8/10 timeout count.")

            # Reach the ninth goal on the next trial, then test the yaw limit.
            for i, wanted in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10], start=1):
                if i >= 9:
                    x = above if i == 9 else 0.0
                    w, _, _, z = yaw(8.0 if i == 11 else 0.0)
                    pose = [[x, -0.35, 0.8, 0.0, 0.0, z, w]]
                    env.scene.rigid_objects["object"].write_root_pose_to_sim_index(
                        root_pose=torch.tensor(pose, device=env.device)
                    )
                _, _, terminated, truncated, info = env.step(action)
                final = info["episode_final"]
                count = int(final["successes"][0].item())
                print(f"[test] step={i}, hits={count}/10, done={bool(terminated[0])}")
                assert count == wanted and not truncated[0]
                assert bool(terminated[0]) == (i == 11)
            assert final["done_max_successes"][0] and final["all_goals_hit"][0]
            print(
                "[test] 8 degrees blocked progress until the tool rotated. Completed 10/10."
            )
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(num_envs=1, num_assets_per_type=1)
    run_sim_test(parser, check)
