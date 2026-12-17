"""Tier-1 contract test: obs/action dimensions match the pretrained policy.

The dims are read from the pretrained checkpoint itself (running_mean_std
shape for obs, mu-head shape for actions) rather than hardcoded, so this test
fails if either the env obs layout or the checkpoint changes incompatibly.
Also asserts observations are finite after reset and after random-action steps.

    python isaacsimenvs/tests/test_obs_action_spec.py \\
      --num_envs 4 --num_assets_per_type 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaacsimenvs.tests.simulation import run_sim_test

REPO_ROOT = Path(__file__).resolve().parents[2]


def _dims_from_checkpoint(checkpoint_path: str) -> tuple[int, int, int]:
    """Read the official asymmetric SAPG policy and saved rollout shapes."""
    import numpy as np
    import torch

    # The checkpoint includes NumPy scalars serialized before NumPy 2.
    with torch.serialization.safe_globals([
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
        np.dtypes.Int64DType, np.dtypes.Int32DType,
    ]):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # SAPG checkpoints are rank-keyed: {0: {...}, 1: {...}}; take rank 0.
    if isinstance(state, dict) and 0 in state:
        state = state[0]
    model = state.get("model", state)
    num_obs = None
    num_act = None
    for key, tensor in model.items():
        if key.endswith("running_mean_std.running_mean") and "value" not in key:
            assert tensor.dim() == 1, f"{key}: {tensor.shape}"
            num_obs = int(tensor.shape[0])
        if key.endswith("a2c_network.mu.bias"):
            num_act = int(tensor.shape[0])
    assert num_obs is not None, "obs running_mean_std not found in checkpoint"
    assert num_act is not None, "mu head not found in checkpoint"
    critic = state["assymetric_vf_nets"]["model.running_mean_std.running_mean"]
    num_states = critic.numel()
    saved = state["obs"]
    # The extra column selects the SAPG block and is outside the env spaces.
    assert saved["obs"].shape[1] == num_obs + 1
    assert saved["states"].shape[1] == num_states + 1
    torch.testing.assert_close(saved["obs"][:, -1], saved["states"][:, -1])
    ids, counts = torch.unique_consecutive(saved["obs"][:, -1], return_counts=True)
    assert ids.tolist() == [50, 40, 30, 20, 10, 0]
    env_state = state["env_state"]
    states = saved["states"]
    bodies = env_state["rigid_body_states"]
    torch.testing.assert_close(states[:, 58:87], env_state["prev_targets"])
    torch.testing.assert_close(states[:, 90:94], bodies[:, 7, 3:7])
    torch.testing.assert_close(states[:, 100:104], bodies[:, 30, 3:7])
    torch.testing.assert_close(states[:, 153:158], env_state["closest_fingertip_dist"])
    print(f"[test] saved SAPG IDs {ids.tolist()}, block sizes {counts.tolist()}")
    # Record the two historical definitions of this critic-only field.
    for key in ("closest_keypoint_max_dist", "closest_keypoint_max_dist_fixed_size"):
        error = (states[:, 152] - env_state[key]).abs().max().item()
        print(f"[test] saved critic[152] vs {key}: max difference {error:.6g}")
    return num_obs, num_states, num_act


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--num_assets_per_type", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument(
        "--checkpoint", default=str(REPO_ROOT / "pretrained_policy/model.pth")
    )
    run_sim_test(parser, check)


def check(cfg, args) -> None:
    import gymnasium as gym
    import torch

    from isaacsimenvs.tasks.simtoolreal.utils.obs_utils import compute_obs_dim

    expected_obs, expected_states, expected_act = _dims_from_checkpoint(args.checkpoint)
    print(f"[test] checkpoint expects obs={expected_obs}, states={expected_states}, actions={expected_act}")

    assert compute_obs_dim(cfg.obs.obs_list) == expected_obs, (
        f"obs_list sums to {compute_obs_dim(cfg.obs.obs_list)}, "
        f"checkpoint expects {expected_obs}"
    )

    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    inner = env.unwrapped

    assert inner.cfg.observation_space == expected_obs, (
        f"env observation_space={inner.cfg.observation_space}, expected {expected_obs}"
    )
    assert inner.cfg.action_space == expected_act, (
        f"env action_space={inner.cfg.action_space}, expected {expected_act}"
    )
    assert inner.cfg.state_space == expected_states

    obs, _ = env.reset()
    policy_obs = obs["policy"]
    assert policy_obs.shape == (args.num_envs, expected_obs), policy_obs.shape
    assert obs["critic"].shape == (args.num_envs, expected_states)
    assert torch.isfinite(policy_obs).all(), "non-finite obs after reset"
    print(f"[test] reset obs shape {tuple(policy_obs.shape)}, all finite")

    for step in range(args.steps):
        actions = torch.rand(
            (args.num_envs, expected_act), device=inner.device
        ) * 2.0 - 1.0
        obs, rew, _, _, _ = env.step(actions)
        policy_obs = obs["policy"]
        assert policy_obs.shape == (args.num_envs, expected_obs), policy_obs.shape
        assert torch.isfinite(policy_obs).all(), f"non-finite obs at step {step}"
        assert torch.isfinite(obs["critic"]).all(), f"non-finite critic state at step {step}"
        assert torch.isfinite(rew).all(), f"non-finite reward at step {step}"
    print(f"[test] {args.steps} random steps: obs/reward finite")

    print("[test] obs/action spec test OK")
    env.close()


if __name__ == "__main__":
    main()
