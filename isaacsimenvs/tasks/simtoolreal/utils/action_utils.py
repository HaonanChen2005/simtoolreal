"""Action processing and random object wrench helpers."""

from __future__ import annotations

import math

import torch

from simtoolreal_shared.joint_control import joint_targets


def sample_log_uniform(lo_hi: tuple[float, float], n: int) -> torch.Tensor:
    """Log-uniform sample on CPU (caller moves to device)."""
    lo, hi = lo_hi
    return torch.exp(
        torch.empty(n).uniform_(math.log(lo + 1e-12), math.log(hi + 1e-12))
    )


def apply_action_pipeline(env, actions: torch.Tensor) -> None:
    """Apply delay, canonical-to-Lab mapping, smoothing, and target clamps."""
    # Debug replay path accepts an already Lab-order target.
    replay_target = getattr(env, "_replay_target_lab_order", None)
    if replay_target is not None:
        env._cur_targets[:] = replay_target
        env._prev_targets = env._cur_targets.clone()
        return

    dr = env.cfg.domain_randomization
    act_cfg = env.cfg.action
    dt = env.step_dt  # policy step (= decimation * sim.dt = 1/60 s)

    if actions.shape != env._cur_targets.shape:
        raise ValueError(f"Expected action shape {env._cur_targets.shape}, got {actions.shape}")
    actions = actions.to(env.device)

    # Keep the delay queue in policy order.
    if dr.use_action_delay and dr.action_delay_max > 0:
        episode_start = (env.episode_length_buf == 0) & (env._successes == 0)
        if episode_start.any():
            env._action_queue[episode_start] = actions[episode_start].unsqueeze(1)
        env._action_queue = torch.roll(env._action_queue, shifts=1, dims=1)
        env._action_queue[:, 0, :] = actions
        delay_idx = torch.randint(
            0, env._action_queue.shape[1], (env.num_envs,), device=env.device
        )
        actions = env._action_queue[
            torch.arange(env.num_envs, device=env.device), delay_idx
        ]

    targets = joint_targets(
        actions, env._prev_targets[:, env._perm_lab_to_canon],
        lower=env._joint_lower_canon, upper=env._joint_upper_canon,
        arm_count=len(env.robot_profile.arm_names), dt=dt,
        dof_speed_scale=act_cfg.dof_speed_scale,
        arm_moving_average=act_cfg.arm_moving_average,
        hand_moving_average=act_cfg.hand_moving_average,
    )
    env._cur_targets[:] = targets[:, env._perm_canon_to_lab]
    env._prev_targets.copy_(env._cur_targets)


def apply_wrench_dr(env) -> None:
    """Apply decayed random force/torque impulses to the object."""
    dr = env.cfg.domain_randomization
    dt_pol = env.step_dt

    # Decay previous wrench.
    if dr.force_decay > 0.0:
        env._object_forces *= dr.force_decay ** (dt_pol / dr.force_decay_interval)
    else:
        env._object_forces.zero_()
    if dr.torque_decay > 0.0:
        env._object_torques *= dr.torque_decay ** (dt_pol / dr.torque_decay_interval)
    else:
        env._object_torques.zero_()

    # Sample new wrench with per-env probability.
    force_fire = (
        torch.rand(env.num_envs, device=env.device) < env._random_force_prob
    ).view(-1, 1, 1)
    torque_fire = (
        torch.rand(env.num_envs, device=env.device) < env._random_torque_prob
    ).view(-1, 1, 1)
    factor = env._object_mass.unsqueeze(-1) if dr.wrench_scale_by_mass else 1.0
    new_force = (
        torch.randn(env.num_envs, 1, 3, device=env.device) * factor * dr.force_scale
    )
    new_torque = (
        torch.randn(env.num_envs, 1, 3, device=env.device) * factor * dr.torque_scale
    )
    env._object_forces = torch.where(force_fire, new_force, env._object_forces)
    env._object_torques = torch.where(torque_fire, new_torque, env._object_torques)

    # _lifted_object is from the previous step because rewards update later.
    if dr.force_only_when_lifted:
        env._object_forces *= env._lifted_object.float().view(-1, 1, 1)
    if dr.torque_only_when_lifted:
        env._object_torques *= env._lifted_object.float().view(-1, 1, 1)

    # Optional task-level gate: subclasses can disable wrench DR per env (e.g.
    # peg_in_hole zeros impulses once the final insert is achieved so the part
    # doesn't fly out of the hole during retract). Same opt-in convention as
    # _curriculum_eligible_mask in termination_utils.
    if hasattr(env, "_wrench_dr_active_mask"):
        active = env._wrench_dr_active_mask()
        if active is not None:
            active_f = active.float().view(-1, 1, 1)
            env._object_forces *= active_f
            env._object_torques *= active_f

    env.object.permanent_wrench_composer.set_forces_and_torques_index(
        forces=env._object_forces,
        torques=env._object_torques,
        is_global=True,
    )


__all__ = ["apply_action_pipeline", "apply_wrench_dr", "sample_log_uniform"]
