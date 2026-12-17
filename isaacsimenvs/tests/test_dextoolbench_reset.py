"""Check the official claw hammer, fixed poses and automatic reset in Lab 3."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from isaacsimenvs.tests.simulation import run_sim_test


def check(cfg, args) -> None:
    import gymnasium as gym
    import numpy as np
    import torch

    from dextoolbench._isaacsim_interactive_worker import _sim_get_state
    from dextoolbench.objects import NAME_TO_OBJECT
    from isaacsimenvs.tasks.simtoolreal.pose_viewer import capture_pose_viewer_frame

    repo = Path(__file__).resolve().parents[2]
    trajectory = repo / "dextoolbench/trajectories/hammer/claw_hammer/swing_down.json"
    data = json.loads(trajectory.read_text())
    start = np.array(data["start_pose"])
    start[2] += 0.03  # Match the evaluation entry point's initial clearance.
    goal = np.array(data["goals"][0])
    hammer = NAME_TO_OBJECT["claw_hammer"]
    cfg.assets.object_urdf = str(hammer.decomposed_urdf_path)
    cfg.assets.object_scale = tuple(hammer.scale)
    cfg.reset.fixed_start_pose = tuple(start[[0, 1, 2, 6, 3, 4, 5]].tolist())
    cfg.reset.fixed_goal_pose = tuple(goal[[0, 1, 2, 6, 3, 4, 5]].tolist())
    cfg.reset.start_arm_higher = True
    cfg.reset.table_reset_z_range = 0.0
    cfg.episode_length_s = 2 * cfg.sim.dt * cfg.decimation
    dr = cfg.domain_randomization
    dr.use_obs_delay = dr.use_object_state_delay_noise = dr.use_action_delay = False
    dr.joint_velocity_obs_noise_std = 0.0

    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    inner = env.unwrapped
    shapes = inner.object.root_view.max_shapes
    assert shapes == len(ET.parse(hammer.decomposed_urdf_path).findall("link/collision")) > 0
    print(f"[test] claw hammer: {shapes} collision shapes from {hammer.decomposed_urdf_path}")

    def check_pose(obs, phase):
        frame = capture_pose_viewer_frame(inner, 0)
        joints, object_pose, goal_pose = _sim_get_state(inner, obs)
        policy = obs["policy"][0].cpu().numpy()
        np.testing.assert_allclose(policy[94:98], start[3:], atol=1e-6)
        np.testing.assert_allclose(policy[137:140], hammer.scale, atol=1e-6)
        np.testing.assert_allclose(frame["object_pose"], start, atol=1e-6)
        np.testing.assert_allclose(frame["goal_pose"], goal, atol=1e-6)
        np.testing.assert_allclose(object_pose, start, atol=1e-6)
        np.testing.assert_allclose(goal_pose, goal, atol=1e-6)
        np.testing.assert_allclose(joints, frame["robot_joint_pos"], atol=1e-6)
        print(f"[test] {phase}: policy, viewer and worker match the official poses")

    obs, _ = env.reset()
    check_pose(obs, "reset")
    for step in (1, 2):
        obs, reward, terminated, truncated, _ = env.step(torch.zeros(1, 29, device=inner.device))
        assert not terminated.any() and truncated.item() == (step == 2)
        assert torch.isfinite(reward).all()
    check_pose(obs, "timeout reset")
    obs, _ = env.reset()
    check_pose(obs, "second manual reset")
    env.close()
    print("[test] DexToolBench reset OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(num_envs=1, num_assets_per_type=1)
    run_sim_test(parser, check)
