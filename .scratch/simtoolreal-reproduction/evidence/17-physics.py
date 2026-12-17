"""Check Isaac Lab/PhysX telemetry on a pair of procedural scenes, without a trainer."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation

from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg


def probe():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True, type=Path)
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    cfg = m6s_training_cfg()
    cfg.assets.m6s_usd = str(args.asset)
    cfg.scene.num_envs = 2
    cfg.assets.num_assets_per_type = 1
    cfg.seed = 42
    with launch_simulation(cfg, args):
        from rl_games.common import vecenv

        from isaacsimenvs.utils.rlgames_utils import register_rlgames_env

        with gym.make("Isaacsimenvs-SimToolReal-M6S-Direct-v0", cfg=cfg) as env:
            register_rlgames_env(env, name="physx_probe")
            wrapped = vecenv.create_vec_env("physx_probe", cfg.scene.num_envs)
            wrapped.reset()
            actions = torch.zeros((2, 27), device=env.unwrapped.device)
            for _ in range(2):
                obs, reward, _, _ = wrapped.step(actions)
                assert obs["obs"].isfinite().all() and reward.isfinite().all()
            before = env.unwrapped.robot.data.joint_pos.torch.clone()
            stats = wrapped.physics_usage()
            print("[probe]", json.dumps(stats, sort_keys=True))
            assert stats is not None and stats["nb_articulations"] == 2 and stats["gpu_mem_heap"] > 0
            torch.testing.assert_close(env.unwrapped.robot.data.joint_pos.torch, before, atol=0, rtol=0)
            print("[probe] solver telemetry read without changing joint positions")


if __name__ == "__main__":
    probe()
