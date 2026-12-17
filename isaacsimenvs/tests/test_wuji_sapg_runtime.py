"""Run a forward-only SAPG check on procedural tools through the training wrapper."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

from isaacsimenvs.tests.simulation import run_sim_test


def check(cfg, args):
    import gymnasium as gym
    import torch

    from deployment.tests.test_wuji_sapg import untrained_archive
    from deployment.wuji_sapg import WujiSapgPlayer
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env

    cfg.assets.robot_profile = "m6s-wuji"
    cfg.assets.m6s_usd = str(args.m6s_usd)
    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    try:
        task = env.unwrapped
        batch = args.num_envs
        wrapped = register_rlgames_env(env, rl_device=task.device, clip_obs=10, clip_actions=1)
        info = wrapped.get_env_info()
        assert info["observation_space"].shape == (134,)
        assert info["state_space"].shape == (156,)
        assert info["action_space"].shape == (27,)
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            actor, critic, config, path = untrained_archive(Path(tmp), cfg.assets.m6s_usd, batch)
            player = WujiSapgPlayer(config, path, profile=task.robot_profile, group_id=0,
                                    device=task.device, num_envs=batch)
            del actor, critic
        print(f"[test] untrained SAPG on {task.device}, selected group {player.group_id} of {player.group_ids}")
        samples = wrapped.reset()
        for _ in range(args.steps):
            assert samples["obs"].shape == (batch, 134)
            assert samples["states"].shape == (batch, 156)
            assert all(torch.isfinite(x).all() for x in samples.values())
            actions = player.get_normalized_action(samples["obs"])
            values = player.get_value(samples["states"])
            assert actions.shape == (batch, 27) and actions.abs().max() <= 1
            assert values.shape == (batch, 1) and torch.isfinite(values).all()
            samples, rewards, done, _ = wrapped.step(actions)
            assert torch.isfinite(rewards).all()
            player.reset(done)
        print(f"[test] procedural objects, {batch} envs, {args.steps} forward steps with default DR, "
              f"action {tuple(actions.shape)}, central value {tuple(values.shape)}, finite")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m6s_usd", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num_envs", type=int, default=6)
    parser.add_argument("--num_assets_per_type", type=int, default=1)
    parser.add_argument("--steps", type=int, default=16)
    run_sim_test(parser, check)
