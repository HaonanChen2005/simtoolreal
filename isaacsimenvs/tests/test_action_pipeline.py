"""Tier-1 contract test: sim action pipeline matches gym compute_joint_pos_targets.

Feed actions through env.step with delays disabled. Compare the live
actuator commands and the targets reported to the policy against the
original NumPy implementation, using joint names to recover policy order.

    python isaacsimenvs/tests/test_action_pipeline.py \\
      --num_envs 4 --num_assets_per_type 1
"""

from __future__ import annotations

import argparse

from isaacsimenvs.tests.simulation import run_sim_test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--num_assets_per_type", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    run_sim_test(parser, check)


def check(cfg, args) -> None:
    import gymnasium as gym
    import numpy as np
    import torch

    from isaacgymenvs.utils.observation_action_utils_sharpa import (
        JOINT_NAMES_ISAACGYM,
        compute_joint_pos_targets,
    )

    cfg.domain_randomization.use_action_delay = False
    cfg.domain_randomization.use_obs_delay = False

    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    inner = env.unwrapped
    obs, _ = env.reset()
    order = [inner.robot.joint_names.index(name) for name in JOINT_NAMES_ISAACGYM]
    prev_canon = inner.robot.data.joint_pos.torch[:, order].cpu().numpy()
    np.testing.assert_allclose(obs["policy"][:, 58:87].cpu().numpy(), prev_canon, atol=1e-6)

    rng = np.random.default_rng(args.seed)
    N = args.num_envs

    dt = float(inner.step_dt)
    act_cfg = inner.cfg.action

    max_err = 0.0
    for step in range(args.steps):
        actions_canon = rng.uniform(-1.0, 1.0, size=(N, 29)).astype(np.float32)

        # --- sim side ---
        obs, _, terminated, truncated, _ = env.step(torch.tensor(actions_canon, device=inner.device))
        assert not (terminated | truncated).any(), f"unexpected reset at step {step}"
        targets = inner.robot.actuators.target_command.position.torch[:, order]
        torch.testing.assert_close(obs["policy"][:, 58:87], targets)
        sim_targets_canon = targets.cpu().numpy()

        # --- gym reference (numpy, canonical order) ---
        gym_targets = compute_joint_pos_targets(
            actions=actions_canon.astype(np.float64),
            prev_targets=prev_canon.astype(np.float64),
            hand_moving_average=act_cfg.hand_moving_average,
            arm_moving_average=act_cfg.arm_moving_average,
            hand_dof_speed_scale=act_cfg.dof_speed_scale,
            dt=dt,
        )

        err = np.abs(sim_targets_canon - gym_targets).max()
        max_err = max(max_err, float(err))
        assert err < 1e-4, (
            f"step {step}: max target divergence {err:.2e}\n"
            f"sim: {sim_targets_canon[0].round(4)}\n"
            f"gym: {gym_targets[0].round(4)}"
        )

        # Chain: next step continues from the sim targets (both agreed).
        prev_canon = sim_targets_canon.astype(np.float32)

    print(f"[test] {args.steps} chained steps, max |sim - gym| target error = {max_err:.2e}")
    print("[test] action pipeline test OK")
    env.close()


if __name__ == "__main__":
    main()
